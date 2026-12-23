package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestWarmCacheStaysAppendOnlyUntilHardCapThenCompactsInPlace(t *testing.T) {
	ws := t.TempDir()
	largeToolOut := strings.Repeat("func inspectPipelineStep() int { return 42 }\n", 80) // ~3600 bytes > minToolLen
	var history []Message
	history = append(history, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Audit the pipeline"}}})
	for i := 0; i < 6; i++ {
		id := fmt.Sprintf("hist_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"pipe.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}

	var observedStep2HasUnprunedHistory bool
	var compactionCalls int
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 24_000, // trigger=18,000, hardCap=19,200 (after 4,800 output reserve)
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			var allContent strings.Builder
			if msgs, ok := body["messages"].([]any); ok {
				for _, m := range msgs {
					if mm, ok := m.(map[string]any); ok {
						if c, ok := mm["content"].(string); ok {
							allContent.WriteString(c)
							allContent.WriteByte('\n')
						}
					}
				}
			}
			rawStr := allContent.String()
			switch call {
			case 1:
				// Step 1 reports 18,500 tokens (> trigger 18,000, <= hardCap 19,200) WITH warm cache!
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18500,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":17000}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 2:
				// Step 2 MUST NOT have mutated older tool outputs (strict append-only)!
				if strings.Contains(rawStr, "[tool output pruned:") {
					t.Errorf("warm-cache step between trigger and hardCap must not mutate history in place")
				}
				observedStep2HasUnprunedHistory = strings.Contains(rawStr, "inspectPipelineStep")
				// Now report 20,500 tokens (> hardCap 19,904, < 24,000-2,048 headroom) -> Step 3 must compact in place!
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"t2","function":{"name":"glob","arguments":"{\"pattern\":\"*.md\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20500,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":19000}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 3:
				// In-place compaction call on unmodified warm prefix!
				compactionCalls++
				if !strings.Contains(rawStr, "<context_compaction_request>") {
					t.Errorf("expected in-place compaction call at hardCap, got: %s", rawStr[:min(400, len(rawStr))])
				}
				if strings.Contains(rawStr, "[tool output pruned:") {
					t.Errorf("in-place compaction must run on unmodified warm prefix, not pruned history")
				}
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"## Checkpoint\n- Pipeline audited cleanly"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20100,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":19800}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 4:
				// Post-compaction step receives checkpoint and finishes cleanly.
				if !strings.Contains(rawStr, "<context_checkpoint>") {
					t.Errorf("expected compacted checkpoint in final step")
				}
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Finished audit."},"finish_reason":"stop"}],"usage":{"prompt_tokens":2500,"completion_tokens":20}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			default:
				return "", fmt.Errorf("unexpected call %d", call)
			}
		},
	}

	var falseDrops []*llm.PromptCacheDrop
	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_warm_append_only",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gemini-4-neon-xhigh",
		History:     history,
		UserPrompt:  "Continue",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTurnUsage && evt.Usage != nil && evt.Usage.CacheDrop != nil {
				falseDrops = append(falseDrops, evt.Usage.CacheDrop)
			}
		}),
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if !observedStep2HasUnprunedHistory {
		t.Fatal("expected Step 2 to keep unpruned history prefix")
	}
	if compactionCalls != 1 {
		t.Fatalf("expected 1 warm-cache in-place compaction at hardCap, got %d", compactionCalls)
	}
	if len(falseDrops) != 0 {
		t.Fatalf("intentional in-place compaction must not emit a false CacheDrop on the next step, got %+v", falseDrops[0])
	}
}

func TestColdCacheStillPrunesAtTriggerTokens(t *testing.T) {
	ws := t.TempDir()
	largeToolOut := strings.Repeat("func coldRelayToolBody() int { return 7 }\n", 100) // ~4200 bytes > minToolLen
	var history []Message
	history = append(history, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Inspect"}}})
	for i := 0; i < 12; i++ {
		id := fmt.Sprintf("cold_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"cold.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}

	var step2Pruned, step3Pruned bool
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://cold-relay.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 24_000, // trigger=18,000, hardCap=19,200
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			var allContent strings.Builder
			if msgs, ok := body["messages"].([]any); ok {
				for _, m := range msgs {
					if mm, ok := m.(map[string]any); ok {
						if c, ok := mm["content"].(string); ok {
							allContent.WriteString(c)
							allContent.WriteByte('\n')
						}
					}
				}
			}
			rawStr := allContent.String()
			switch call {
			case 1:
				// Cold Step 1 reports CacheRead=0 and 18,400 prompt tokens (> trigger 18,000).
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18400,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":0}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 2:
				// Step 2 probes once without mutating prefix; a second CacheRead=0 confirms the relay is uncached.
				step2Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"glob","arguments":"{\"pattern\":\"*.md\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18600,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":0}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 3:
				step3Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Done on cold relay."},"finish_reason":"stop"}],"usage":{"prompt_tokens":12000,"completion_tokens":15}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			default:
				return "", fmt.Errorf("unexpected call %d", call)
			}
		},
	}

	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_cold_prune",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "cold-relay",
		ModelID:     "custom-model",
		History:     history,
		UserPrompt:  "Continue",
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if step2Pruned {
		t.Fatal("expected Step 2 to defer pruning for one implicit-cache warmup probe step")
	}
	if !step3Pruned {
		t.Fatal("expected confirmed cold uncached relay (2 consecutive CacheRead=0 steps) to prune old tool outputs at triggerTokens")
	}
}

func TestColdStartDefersPruneForOneProbeStepToHitImplicitCache(t *testing.T) {
	ws := t.TempDir()
	largeToolOut := strings.Repeat("func implicitCacheWarmupLine() int { return 11 }\n", 80)
	var history []Message
	history = append(history, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Audit"}}})
	for i := 0; i < 6; i++ {
		id := fmt.Sprintf("imp_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"imp.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}

	var step2Pruned, step3Pruned bool
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 24_000, // trigger=18,000, hardCap=19,200
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			var allContent strings.Builder
			if msgs, ok := body["messages"].([]any); ok {
				for _, m := range msgs {
					if mm, ok := m.(map[string]any); ok {
						if c, ok := mm["content"].(string); ok {
							allContent.WriteString(c)
							allContent.WriteByte('\n')
						}
					}
				}
			}
			rawStr := allContent.String()
			switch call {
			case 1:
				// Resumed after idle/restart: Step 1 populates implicit cache but reports CacheRead=0.
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"i1","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18400,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":0}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 2:
				// Step 2 MUST stay append-only so it hits the cache Step 1 just warmed!
				step2Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"i2","function":{"name":"glob","arguments":"{\"pattern\":\"*.md\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18600,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":18200}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 3:
				step3Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Warm cache preserved."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18900,"completion_tokens":15,"prompt_tokens_details":{"cached_tokens":18500}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			default:
				return "", fmt.Errorf("unexpected call %d", call)
			}
		},
	}

	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_implicit_probe",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gemini-4-neon-xhigh",
		History:     history,
		UserPrompt:  "Continue",
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if step2Pruned || step3Pruned {
		t.Fatalf("expected implicit-caching probe to keep Step 2 and Step 3 unpruned (step2Pruned=%v step3Pruned=%v)", step2Pruned, step3Pruned)
	}
}

func TestWarmCachePreservesApplyPatchToolSchemaAfterCompactionUntilTTLExpires(t *testing.T) {
	ws := t.TempDir()
	now := time.Date(2026, 12, 1, 19, 57, 0, 0, time.UTC)

	hasApplyPatchTool := func(body map[string]any) bool {
		tools, _ := body["tools"].([]any)
		for _, raw := range tools {
			tm, _ := raw.(map[string]any)
			fn, _ := tm["function"].(map[string]any)
			if name, _ := fn["name"].(string); name == "apply_patch" {
				return true
			}
		}
		return false
	}

	var turnTools []bool
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 200_000,
			OutputLimit:  8192,
		},
		reply: func(call int, body map[string]any) (string, error) {
			turnTools = append(turnTools, hasApplyPatchTool(body))
			return strings.Join([]string{
				`data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":40000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":38000}}}`,
				`data: [DONE]`,
			}, "\n") + "\n", nil
		},
	}

	eng := NewDefaultEngine(client)
	eng.nowFn = func() time.Time { return now }

	// Turn 1: Legacy history still contains apply_patch -> apply_patch is exposed and warms cache.
	legacyHistory := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Fix bug"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "p1", Name: "apply_patch", Input: json.RawMessage(`{"patch":"..."}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "p1", Text: "ok"}}},
	}
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_warm_tools",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gemini-4-neon-xhigh",
		History:     legacyHistory,
		UserPrompt:  "Continue",
	}); err != nil {
		t.Fatalf("Turn 1 failed: %v", err)
	}

	// Turn 2 (+30s, within warm TTL): History was compacted so apply_patch no longer appears in History.
	// Must still keep apply_patch in toolSpecs so toolsHash stays identical and avoids tools_changed!
	now = now.Add(30 * time.Second)
	compactedHistory := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "<context_checkpoint>\nCompacted summary\n</context_checkpoint>\nContinue working from this compacted session checkpoint."}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "ok"}}},
	}
	var turn2Drops []*llm.PromptCacheDrop
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_warm_tools",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gemini-4-neon-xhigh",
		History:     compactedHistory,
		UserPrompt:  "Next check",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTurnUsage && evt.Usage != nil && evt.Usage.CacheDrop != nil {
				turn2Drops = append(turn2Drops, evt.Usage.CacheDrop)
			}
		}),
	}); err != nil {
		t.Fatalf("Turn 2 failed: %v", err)
	}

	// Turn 3 (+10m, past warm TTL): Warm cache expired -> cleanly drops apply_patch.
	now = now.Add(10 * time.Minute)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_warm_tools",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gemini-4-neon-xhigh",
		History:     compactedHistory,
		UserPrompt:  "Later check",
	}); err != nil {
		t.Fatalf("Turn 3 failed: %v", err)
	}

	if len(turnTools) != 3 {
		t.Fatalf("expected 3 turns recorded, got %d", len(turnTools))
	}
	if !turnTools[0] || !turnTools[1] || turnTools[2] {
		t.Fatalf("expected apply_patch exposure [true, true, false] across warm->expired turns, got %v", turnTools)
	}
	if len(turn2Drops) != 0 {
		t.Fatalf("expected zero cache drops on Turn 2, got %+v", turn2Drops[0])
	}
}

func TestHistoryMutatedCacheDropSetsAvoidInPlacePruneAcrossTurns(t *testing.T) {
	now := time.Date(2026, 12, 1, 10, 0, 0, 0, time.UTC)
	target := llm.StreamTarget{ProviderID: "ainode-pro", ModelID: "gemini-4-neon-xhigh", Protocol: llm.ProtocolOpenAI}
	specs := []ToolSpec{{Name: "read"}}
	msgs1 := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "go"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "step 1"}}},
	}
	msgs2 := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "[tool output pruned: mutated]"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "step 1"}}},
	}

	tr := newContextTokenTracker()
	tr.nowFn = func() time.Time { return now }
	tr.onDiagnostic = func(DiagnosticEntry) {}
	tr.ObserveStep(msgs1, "sys", specs, TokenUsage{Input: 5000, CacheRead: 150000, ReportedCacheInput: 155000})
	if drop := tr.ObservePrefixCacheStability("ses_drop", target, "ses_drop", "sys", specs, msgs1, TokenUsage{Input: 5000, CacheRead: 150000, ReportedCacheInput: 155000}); drop != nil {
		t.Fatalf("unexpected initial drop: %+v", drop)
	}
	drop := tr.ObservePrefixCacheStability("ses_drop", target, "ses_drop", "sys", specs, msgs2, TokenUsage{Input: 130000, CacheRead: 20000, ReportedCacheInput: 150000})
	if drop == nil || !strings.Contains(drop.Cause, "history_mutated_at=") {
		t.Fatalf("expected history_mutated_at drop, got %+v", drop)
	}
	if !tr.avoidInPlacePrune {
		t.Fatal("expected history_mutated cache drop to latch avoidInPlacePrune")
	}

	snap, ok := tr.Snapshot()
	if !ok || !snap.avoidInPlacePrune {
		t.Fatalf("expected snapshot to preserve avoidInPlacePrune, got %+v", snap)
	}
	next := newContextTokenTracker()
	// Even past cache TTL, the learned avoidInPlacePrune policy must persist.
	next.SeedFromPriorTurn(snap, now.Add(30*time.Minute), "ses_drop", "sys", specs, msgs2)
	if !next.avoidInPlacePrune {
		t.Fatal("expected avoidInPlacePrune to persist across turns beyond warm TTL")
	}
}

func TestNoLongContextCliffUnlocksFlatPricingThresholds(t *testing.T) {
	defaultGem := resolveTurnContextThresholds(llm.StreamTarget{
		ModelID: "gemini-4-neon-xhigh", ContextLimit: 1_000_000, OutputLimit: 65_536,
	})
	if defaultGem.triggerTokens != cliffRegularCompactTriggerTokens || defaultGem.hardCapTokens != cliffRegularCompactHardCapTokens {
		t.Fatalf("default 1M gemini thresholds = %+v, want cliff caps (%d/%d)", defaultGem, cliffRegularCompactTriggerTokens, cliffRegularCompactHardCapTokens)
	}

	flatTarget := applyConfigContextTargetOptions(llm.StreamTarget{
		ModelID: "gemini-4-neon-xhigh", ContextLimit: 1_000_000, OutputLimit: 65_536,
	}, map[string]any{"no_long_context_cliff": true})
	flatGem := resolveTurnContextThresholds(flatTarget)
	if flatGem.triggerTokens != largeWindowCompactTriggerTokens || flatGem.hardCapTokens != largeWindowCompactHardCapTokens {
		t.Fatalf("flat-pricing 1M gemini thresholds = %+v, want large-window caps (%d/%d)", flatGem, largeWindowCompactTriggerTokens, largeWindowCompactHardCapTokens)
	}
}

func TestWarmCacheCompactionFailureFallsBackToEmergencyPrune(t *testing.T) {
	ws := t.TempDir()
	largeToolOut := strings.Repeat("func fallbackPruneSafetyLine() int { return 99 }\n", 90)
	var history []Message
	history = append(history, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Investigate"}}})
	for i := 0; i < 12; i++ {
		id := fmt.Sprintf("fb_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"fb.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}

	var sawEmergencyPrune bool
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 24_000, // hardCap = 19,904
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			var allContent strings.Builder
			if msgs, ok := body["messages"].([]any); ok {
				for _, m := range msgs {
					if mm, ok := m.(map[string]any); ok {
						if c, ok := mm["content"].(string); ok {
							allContent.WriteString(c)
							allContent.WriteByte('\n')
						}
					}
				}
			}
			rawStr := allContent.String()
			switch call {
			case 1:
				// Report 20,500 tokens (> hardCap) with warm cache -> Step 2 attempts compaction.
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"f1","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20500,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":19000}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 2, 3:
				// Both in-place compaction and standalone summarizer fail.
				return "", fmt.Errorf("compaction upstream 503")
			case 4:
				// Main Step 2 MUST have fallen back to emergency pruning before sending!
				sawEmergencyPrune = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Recovered via emergency prune."},"finish_reason":"stop"}],"usage":{"prompt_tokens":11000,"completion_tokens":15}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			default:
				return "", fmt.Errorf("unexpected call %d", call)
			}
		},
	}

	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_warm_fb",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gemini-4-neon-xhigh",
		History:     history,
		UserPrompt:  "Continue",
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if !sawEmergencyPrune {
		t.Fatal("expected emergency prune fallback when warm-cache proactive compaction fails")
	}
}

func TestCrossTurnProbePreservesExtendedCacheAndPartialPrefixBeforePruning(t *testing.T) {
	ws := t.TempDir()
	now := time.Date(2026, 12, 3, 12, 30, 0, 0, time.UTC)
	largeToolOut := strings.Repeat("func extendedCacheKeepLine() int { return 123 }\n", 80) // ~3840B > minToolLen

	var history []Message
	history = append(history, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Review project"}}})
	// 11 reads (~42KB => ~14K est tokens: below trigger=18K on cold Turn 1, and ~18.5K once scaled by Turn 1's 18,500 usage).
	for i := 0; i < 11; i++ {
		id := fmt.Sprintf("ext_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"ext.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}

	var turn1Pruned, turn2Pruned, turn3Pruned bool
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 24_000, // trigger=18,000, hardCap=19,200
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			var allContent strings.Builder
			if msgs, ok := body["messages"].([]any); ok {
				for _, m := range msgs {
					if mm, ok := m.(map[string]any); ok {
						if c, ok := mm["content"].(string); ok {
							allContent.WriteString(c)
							allContent.WriteByte('\n')
						}
					}
				}
			}
			rawStr := allContent.String()
			switch call {
			case 1:
				// Turn 1 ends above triggerTokens (18,500 > 18,000, <= hardCap 19,200) with warm cache.
				turn1Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Turn 1 done."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18500,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":17500}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 2:
				// Turn 2 runs 10 minutes later (> 5m TTL): Step 1 MUST probe unpruned prefix so extended cache hits!
				turn2Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Turn 2 hit extended cache."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18600,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":18100}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 3:
				// Turn 3 runs 30s later with slight tail drift: Step 1 MUST still probe instead of pruning index 2!
				turn3Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Turn 3 hit partial prefix."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18700,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":17900}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			default:
				return "", fmt.Errorf("unexpected call %d", call)
			}
		},
	}

	eng := NewDefaultEngine(client)
	eng.nowFn = func() time.Time { return now }

	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_ext_probe",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gpt-6.2-sol",
		History:     history,
		UserPrompt:  "Turn 1",
	}); err != nil {
		t.Fatalf("Turn 1 failed: %v", err)
	}
	if turn1Pruned {
		t.Fatal("test setup bug: Turn 1 should stay unpruned so snapshot has prunedInTurn=false")
	}

	// Turn 2 (+10m, past 5m crossTurnCacheWarmTTL) with exact history replay.
	now = now.Add(10 * time.Minute)
	history2 := append(append([]Message(nil), history...),
		Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Turn 1"}}},
		Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "Turn 1 done."}}},
	)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_ext_probe",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gpt-6.2-sol",
		History:     history2,
		UserPrompt:  "Turn 2",
	}); err != nil {
		t.Fatalf("Turn 2 failed: %v", err)
	}
	if turn2Pruned {
		t.Fatal("Turn 2 Step 1 pruned before probing extended upstream prompt cache past 5m TTL")
	}

	// Turn 3 (+30s) with tail-only drift (leading prefix 0..len-2 intact, last message differs).
	now = now.Add(30 * time.Second)
	history3 := append(append([]Message(nil), history2...),
		Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Turn 2 (replayed tail variant)"}}},
		Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "Turn 2 hit extended cache."}}},
	)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_ext_probe",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gpt-6.2-sol",
		History:     history3,
		UserPrompt:  "Turn 3",
	}); err != nil {
		t.Fatalf("Turn 3 failed: %v", err)
	}
	if turn3Pruned {
		t.Fatal("Turn 3 Step 1 pruned from early history before probing partial prefix cache on tail-only drift")
	}

	// Rejection checks for shouldProbeCrossTurnCache: system change, index-0 mutation, prunedInTurn, and confirmedColdRelay must not probe.
	specs := []ToolSpec{{Name: "read"}}
	fpBase := computePrefixFingerprint("ses_ext_probe", "sys-a", specs, history2, 18000)
	fpSysChanged := computePrefixFingerprint("ses_ext_probe", "sys-b", specs, history2, 0)
	mutHead := append([]Message(nil), history2...)
	mutHead[0] = Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "completely different root"}}}
	fpHeadChanged := computePrefixFingerprint("ses_ext_probe", "sys-a", specs, mutHead, 0)

	warmSnap := turnContextSnapshot{prefixCacheWarm: true, lastUsage: TokenUsage{CacheRead: 18000}, lastFingerprint: fpBase}
	if shouldProbeCrossTurnCache(warmSnap, fpBase, fpSysChanged) {
		t.Fatal("system_changed must not trigger cross-turn cache probe")
	}
	if shouldProbeCrossTurnCache(warmSnap, fpBase, fpHeadChanged) {
		t.Fatal("mutated msgs[0] must not trigger cross-turn cache probe")
	}
	if shouldProbeCrossTurnCache(turnContextSnapshot{prefixCacheWarm: true, prunedInTurn: true, lastFingerprint: fpBase}, fpBase, fpBase) {
		t.Fatal("prunedInTurn snapshot must not probe unpruned prefix")
	}
	if shouldProbeCrossTurnCache(turnContextSnapshot{confirmedColdRelay: true, lastUsage: TokenUsage{CacheRead: 18000}, lastFingerprint: fpBase}, fpBase, fpBase) {
		t.Fatal("confirmedColdRelay must not trigger cross-turn cache probe")
	}
}

func TestColdEngineRestartProbesWarmCacheBeforePruningHistory(t *testing.T) {
	ws := t.TempDir()
	// ContextLimit=40,000 / OutputLimit=4,096 => trigger=30,000, hardCap=35,904.
	// Build history so system + tools + history lands strictly in (trigger, hardCap].
	largeToolOut := strings.Repeat("func persistedRestartWarmHistoryLine() int { return 42 }\n", 88) // ~5016 bytes (~1337 est tokens)
	var history []Message
	history = append(history, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Audit service"}}})
	for i := 0; i < 20; i++ {
		id := fmt.Sprintf("rst_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"svc.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}

	var step1Pruned, step2Pruned bool
	client := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 40_000, // trigger=30,000, hardCap=35,904
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			raw, _ := json.Marshal(body["messages"])
			rawStr := string(raw)
			switch call {
			case 1:
				step1Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"r1","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}}]}}]}`,
					`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":32000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":31000}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			case 2:
				step2Pruned = strings.Contains(rawStr, "[tool output pruned:")
				return strings.Join([]string{
					`data: {"choices":[{"delta":{"content":"Warm cache hit after restart."},"finish_reason":"stop"}],"usage":{"prompt_tokens":32300,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":31800}}}`,
					`data: [DONE]`,
				}, "\n") + "\n", nil
			default:
				return "", fmt.Errorf("unexpected call %d", call)
			}
		},
	}

	// Sanity check: confirm history alone exceeds trigger=30,000 once system+tools are added,
	// so Step 1 would definitely prune if cold-restart probing were disabled.
	eng := NewDefaultEngine(client)
	thresholds := resolveTurnContextThresholds(client.target)
	estHist := estimateTokens(history, "")
	if estHist < 26_000 || estHist > thresholds.hardCapTokens-2_000 {
		t.Fatalf("test setup out of (trigger, hardCap] band: estHist=%d thresholds=%+v", estHist, thresholds)
	}

	// Brand-new Engine simulates a Hoxi restart with an empty in-memory turnContextCache.
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_restart_warm_probe",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gpt-6.3-astra",
		History:     history,
		UserPrompt:  "Continue after restart",
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if step1Pruned || step2Pruned {
		t.Fatalf("restarted engine with history between trigger and hardCap must probe warm cache before pruning (step1Pruned=%v step2Pruned=%v)", step1Pruned, step2Pruned)
	}

	// Safety rejection check: if persisted history already exceeds hardCap, Step 1 must still prune/compact.
	overCapHistory := append([]Message(nil), history...)
	for i := 20; i < 30; i++ {
		id := fmt.Sprintf("rst_%d", i)
		overCapHistory = append(overCapHistory,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: json.RawMessage(`{"filePath":"svc.go"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: largeToolOut}}},
		)
	}
	var overCapPruned bool
	overCapClient := &inPlaceCompactionClient{
		target: llm.StreamTarget{
			BaseURL:      "https://api.ainode.example/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 40_000,
			OutputLimit:  4096,
		},
		reply: func(call int, body map[string]any) (string, error) {
			raw, _ := json.Marshal(body["messages"])
			if strings.Contains(string(raw), "[tool output pruned:") || strings.Contains(string(raw), "<context_checkpoint>") {
				overCapPruned = true
			}
			return strings.Join([]string{
				`data: {"choices":[{"delta":{"content":"Bounded over-cap history."},"finish_reason":"stop"}],"usage":{"prompt_tokens":20000,"completion_tokens":15}}`,
				`data: [DONE]`,
			}, "\n") + "\n", nil
		},
	}
	if err := NewDefaultEngine(overCapClient).RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_restart_over_cap",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gpt-6.3-astra",
		History:     overCapHistory,
		UserPrompt:  "Continue",
	}); err != nil {
		t.Fatalf("over-cap RunTurn failed: %v", err)
	}
	if !overCapPruned {
		t.Fatal("expected over-hardCap restarted history to still prune or compact on Step 1")
	}
}
