package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestCodeIndexToolSchemaGatesLSPActions(t *testing.T) {
	reg := newToolRegistry()

	findCodeIndex := func(specs []ToolSpec) ToolSpec {
		t.Helper()
		for _, s := range specs {
			if s.Name == "hoxi_code_index" {
				return s
			}
		}
		t.Fatal("missing hoxi_code_index in tool specs")
		return ToolSpec{}
	}

	// Default catalog (codeIndexLSP=false) omits disabled LSP actions and column.
	noLSP := newHostToolCatalog(nil)
	noLSPSpec := findCodeIndex(noLSP.specs(reg, "build", 0))
	props, _ := noLSPSpec.Parameters["properties"].(map[string]any)
	actionObj, _ := props["action"].(map[string]any)
	actions, _ := actionObj["enum"].([]string)
	for _, forbidden := range []string{"symbols", "definition", "hover", "implementations", "diagnostics"} {
		if slices.Contains(actions, forbidden) {
			t.Fatalf("expected non-LSP hoxi_code_index schema to omit %q, got %v", forbidden, actions)
		}
	}
	if _, hasCol := props["column"]; hasCol {
		t.Fatalf("expected non-LSP hoxi_code_index schema to omit column parameter")
	}
	if strings.Contains(noLSPSpec.Description, "LSP") {
		t.Fatalf("expected non-LSP hoxi_code_index description to omit LSP wording, got %q", noLSPSpec.Description)
	}
	if len(actions) != 8 || actions[0] != "map" {
		t.Fatalf("expected 8 graph actions starting with map, got %v", actions)
	}

	// Opt-in LSP catalog restores all 13 actions + column.
	withLSP := newHostToolCatalog(nil)
	withLSP.codeIndexLSP = true
	lspSpec := findCodeIndex(withLSP.specs(reg, "build", 0))
	lspProps, _ := lspSpec.Parameters["properties"].(map[string]any)
	lspActionObj, _ := lspProps["action"].(map[string]any)
	lspActions, _ := lspActionObj["enum"].([]string)
	for _, want := range []string{"symbols", "definition", "hover", "implementations", "diagnostics"} {
		if !slices.Contains(lspActions, want) {
			t.Fatalf("expected LSP-enabled hoxi_code_index schema to include %q, got %v", want, lspActions)
		}
	}
	if _, hasCol := lspProps["column"]; !hasCol {
		t.Fatalf("expected LSP-enabled hoxi_code_index schema to include column parameter")
	}

	// End-to-end RunTurn checks both default (false) and enabled (true) wire schemas.
	for _, enableLSP := range []bool{false, true} {
		t.Run(fmt.Sprintf("CodeIndexLSP=%v", enableLSP), func(t *testing.T) {
			var capturedBody map[string]any
			sc := &targetScriptedStreamClient{
				target: llm.StreamTarget{
					ProviderID:   "anthropic",
					ModelID:      "claude-sonnet-4-6",
					BaseURL:      "https://api.anthropic.com/v1",
					Protocol:     llm.ProtocolAnthropic,
					ContextLimit: 200_000,
					OutputLimit:  8_192,
					HasEndpoint:  true,
				},
				handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
					_ = json.Unmarshal(req.Body, &capturedBody)
					sse := strings.Join([]string{
						`event: content_block_delta`,
						`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done."}}`,
						`event: message_delta`,
						`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`,
						`event: message_stop`,
						`data: {"type":"message_stop"}`,
					}, "\n") + "\n\n"
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
				},
			}
			if err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
				SessionID:    fmt.Sprintf("ses_lsp_flag_%v", enableLSP),
				WorktreeDir:  t.TempDir(),
				Mode:         "build",
				ProviderID:   "anthropic",
				ModelID:      "claude-sonnet-4-6",
				CodeIndexLSP: enableLSP,
				UserPrompt:   "Check schema",
			}); err != nil {
				t.Fatalf("RunTurn failed: %v", err)
			}
			tools, _ := capturedBody["tools"].([]any)
			var ciTool map[string]any
			for _, raw := range tools {
				tm, _ := raw.(map[string]any)
				if tm["name"] == "hoxi_code_index" {
					ciTool = tm
					break
				}
			}
			if ciTool == nil {
				t.Fatal("hoxi_code_index missing from Anthropic tools payload")
			}
			schema, _ := ciTool["input_schema"].(map[string]any)
			sProps, _ := schema["properties"].(map[string]any)
			enumRaw, _ := sProps["action"].(map[string]any)["enum"].([]any)
			hasHover := false
			for _, v := range enumRaw {
				if v == "hover" {
					hasHover = true
				}
			}
			if hasHover != enableLSP {
				t.Fatalf("CodeIndexLSP=%v: hasHover=%v, enum=%v", enableLSP, hasHover, enumRaw)
			}
		})
	}
}

func TestWarmCacheStillPrunesStaleScreenshots(t *testing.T) {
	ws := t.TempDir()
	largeText := strings.Repeat("func keptWarmReadBody() int { return 9 }\n", 85) // > minToolLen

	// Build a history that already has 1 large text read (must stay unpruned under warm cache)
	// plus 3 browser screenshots.
	history := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Inspect dashboard"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "rd_1", Name: "read", Input: json.RawMessage(`{"filePath":"app.go"}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "rd_1", Text: largeText}}},
	}
	for i := 1; i <= 3; i++ {
		id := fmt.Sprintf("br_%d", i)
		history = append(history,
			Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "hoxi_browser", Input: json.RawMessage(`{"action":"screenshot"}`)}}},
			Message{Role: RoleUser, Content: []ContentBlock{
				{Type: ContentToolResult, ToolUseID: id, Text: fmt.Sprintf("screenshot %d", i)},
				{Type: ContentMedia, MimeType: "image/jpeg", Filename: fmt.Sprintf("hoxi_browser.s%d.jpg", i), Data: strings.Repeat("A", 128)},
			}},
		)
	}

	countImagesAndOmissions := func(body map[string]any) (images int, omissions int, textPruned bool) {
		raw, _ := json.Marshal(body)
		s := string(raw)
		omissions = strings.Count(s, "[omitted earlier screenshot:")
		textPruned = strings.Contains(s, "[tool output pruned:")
		msgs, _ := body["messages"].([]any)
		for _, m := range msgs {
			mm, _ := m.(map[string]any)
			content, _ := mm["content"].([]any)
			for _, blk := range content {
				bm, _ := blk.(map[string]any)
				if bm["type"] == "image" {
					images++
				}
			}
		}
		return images, omissions, textPruned
	}

	type stepObs struct {
		images     int
		omissions  int
		textPruned bool
	}
	var obs []stepObs
	var mu sync.Mutex

	sc := &targetScriptedStreamClient{
		target: llm.StreamTarget{
			ProviderID:   "anthropic",
			ModelID:      "claude-sonnet-4-6",
			BaseURL:      "https://api.anthropic.com/v1",
			Protocol:     llm.ProtocolAnthropic,
			ContextLimit: 100_000, // trigger=75K, hardCap=90K
			OutputLimit:  4_096,
			HasEndpoint:  true,
		},
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			var body map[string]any
			_ = json.Unmarshal(req.Body, &body)
			imgs, omits, tPruned := countImagesAndOmissions(body)
			mu.Lock()
			obs = append(obs, stepObs{images: imgs, omissions: omits, textPruned: tPruned})
			stepNum := len(obs)
			mu.Unlock()

			switch stepNum {
			case 1:
				// Step 1 reports warm cache (80K > 75K trigger, < 90K hardCap) and takes 4th screenshot.
				sse := strings.Join([]string{
					`event: message_start`,
					`data: {"type":"message_start","message":{"usage":{"input_tokens":5000,"cache_read_input_tokens":75000,"cache_creation_input_tokens":0}}}`,
					`event: content_block_start`,
					`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"br_4","name":"call_host_tool","input":{}}}`,
					`event: content_block_delta`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"name\":\"hoxi_browser\",\"args\":{\"action\":\"screenshot\"}}"}}`,
					`event: content_block_stop`,
					`data: {"type":"content_block_stop","index":0}`,
					`event: message_delta`,
					`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}`,
					`event: message_stop`,
					`data: {"type":"message_stop"}`,
				}, "\n") + "\n\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 2:
				// Step 2 still has 4 screenshots (<= maxLiveToolScreenshots=4), keeps warm cache, takes 5th screenshot.
				sse := strings.Join([]string{
					`event: message_start`,
					`data: {"type":"message_start","message":{"usage":{"input_tokens":2000,"cache_read_input_tokens":79000,"cache_creation_input_tokens":0}}}`,
					`event: content_block_start`,
					`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"br_5","name":"call_host_tool","input":{}}}`,
					`event: content_block_delta`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"name\":\"hoxi_browser\",\"args\":{\"action\":\"screenshot\"}}"}}`,
					`event: content_block_stop`,
					`data: {"type":"content_block_stop","index":0}`,
					`event: message_delta`,
					`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}`,
					`event: message_stop`,
					`data: {"type":"message_stop"}`,
				}, "\n") + "\n\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
			default:
				// Step 3 must have pruned 5 screenshots down to 2 (3 omitted) while keeping large text read unpruned!
				sse := strings.Join([]string{
					`event: message_start`,
					`data: {"type":"message_start","message":{"usage":{"input_tokens":10000,"cache_read_input_tokens":0,"cache_creation_input_tokens":60000}}}`,
					`event: content_block_delta`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Inspected."}}`,
					`event: message_delta`,
					`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}`,
					`event: message_stop`,
					`data: {"type":"message_stop"}`,
				}, "\n") + "\n\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
			}
		},
	}

	shotN := 3
	err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_warm_media_prune",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "anthropic",
		ModelID:     "claude-sonnet-4-6",
		History:     history,
		UserPrompt:  "Keep checking",
		HostInvoke: func(_ context.Context, _ ToolContext, toolName string, _ json.RawMessage) (HostToolResult, error) {
			shotN++
			return HostToolResult{
				Title:  toolName,
				Output: fmt.Sprintf("screenshot %d", shotN),
				Media: []ContentBlock{{
					Type:     ContentMedia,
					MimeType: "image/jpeg",
					Filename: fmt.Sprintf("hoxi_browser.s%d.jpg", shotN),
					Data:     strings.Repeat("B", 128),
				}},
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if len(obs) != 3 {
		t.Fatalf("expected 3 LLM steps, got %d", len(obs))
	}
	// Step 2: 4 live screenshots -> hysteresis preserves warm cache (0 omissions, 4 images, no text prune).
	if obs[1].images != 4 || obs[1].omissions != 0 || obs[1].textPruned {
		t.Fatalf("step 2 expected 4 live screenshots with warm cache intact, got %+v", obs[1])
	}
	// Step 3: 5th screenshot triggered 4->2 hysteresis even under warm-cache deferPrune, without text pruning.
	if obs[2].images != 2 || obs[2].omissions != 3 || obs[2].textPruned {
		t.Fatalf("step 3 expected 2 live screenshots + 3 omissions and no text pruning under warm-cache deferPrune, got %+v", obs[2])
	}
}

func TestAnthropicSplitsStaticSystemCacheFromDynamicTail(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "AGENTS.md"), []byte("# Repo Rules\nAlways preserve static cache prefix.\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	runAnthropicTurn := func(mode, memoryNote string) []map[string]any {
		t.Helper()
		callerSys := strings.Join([]string{
			"<hoxi_identity>\nHoxi Assistant\n</hoxi_identity>",
			"<project_memory>\n" + memoryNote + "\n</project_memory>",
			"<available_skills>\n- demo-skill: Demo\n</available_skills>",
		}, "\n\n")
		var sysBlocks []map[string]any
		sc := &targetScriptedStreamClient{
			target: llm.StreamTarget{
				ProviderID:   "anthropic",
				ModelID:      "claude-sonnet-4-6",
				BaseURL:      "https://api.anthropic.com/v1",
				Protocol:     llm.ProtocolAnthropic,
				ContextLimit: 200_000,
				OutputLimit:  8_192,
				HasEndpoint:  true,
			},
			handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
				var body map[string]any
				_ = json.Unmarshal(req.Body, &body)
				rawSys, _ := body["system"].([]any)
				for _, item := range rawSys {
					if m, ok := item.(map[string]any); ok {
						sysBlocks = append(sysBlocks, m)
					}
				}
				sse := strings.Join([]string{
					`event: content_block_delta`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"OK"}}`,
					`event: message_delta`,
					`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`,
					`event: message_stop`,
					`data: {"type":"message_stop"}`,
				}, "\n") + "\n\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
			},
		}
		if err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
			SessionID:   "ses_anth_sys_split_" + mode,
			WorktreeDir: ws,
			Mode:        mode,
			ProviderID:  "anthropic",
			ModelID:     "claude-sonnet-4-6",
			System:      callerSys,
			UserPrompt:  "Explain layout",
		}); err != nil {
			t.Fatalf("RunTurn(%s) failed: %v", mode, err)
		}
		return sysBlocks
	}

	planSys := runAnthropicTurn("plan", "Memory V1")
	buildSys := runAnthropicTurn("build", "Memory V2 updated")

	if len(planSys) != 2 || len(buildSys) != 2 {
		t.Fatalf("expected 2 Anthropic system blocks (static cached + dynamic tail), got plan=%d build=%d", len(planSys), len(buildSys))
	}
	planStatic, _ := planSys[0]["text"].(string)
	planDyn, _ := planSys[1]["text"].(string)
	buildStatic, _ := buildSys[0]["text"].(string)
	buildDyn, _ := buildSys[1]["text"].(string)

	if planSys[0]["cache_control"] == nil || buildSys[0]["cache_control"] == nil {
		t.Fatalf("expected cache_control on system[0], got plan=%v build=%v", planSys[0]["cache_control"], buildSys[0]["cache_control"])
	}
	if planSys[1]["cache_control"] != nil || buildSys[1]["cache_control"] != nil {
		t.Fatalf("expected system[1] dynamic tail to omit cache_control (staying within 4 breakpoints)")
	}
	if planStatic != buildStatic {
		t.Fatalf("expected system[0] static cached block to be byte-identical across Plan->Build and memory edits;\nPLAN:\n%s\nBUILD:\n%s", planStatic, buildStatic)
	}
	if !strings.Contains(planStatic, "Always preserve static cache prefix.") {
		t.Fatalf("expected AGENTS.md inside cached system[0], got:\n%s", planStatic)
	}
	for _, dynTag := range []string{"<project_memory>", "<available_skills>", "<plan_mode_protocol>"} {
		if strings.Contains(planStatic, dynTag) {
			t.Fatalf("semi-dynamic tag %s leaked into cached system[0]", dynTag)
		}
		if !strings.Contains(planDyn, dynTag) {
			t.Fatalf("expected semi-dynamic tag %s inside plan system[1], got:\n%s", dynTag, planDyn)
		}
	}
	if strings.Contains(buildDyn, "<plan_mode_protocol>") || !strings.Contains(buildDyn, "Memory V2 updated") {
		t.Fatalf("unexpected build system[1] dynamic tail:\n%s", buildDyn)
	}
}

func TestInPlaceCompactionUsesDisableToolsAndFallsBackOnUnsupportedToolChoice(t *testing.T) {
	makeCompactionFixture := func() (*inPlaceCompactionContext, []Message) {
		msgs := []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Audit service"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "t1", Name: "read", Input: json.RawMessage(`{"filePath":"a.go"}`)}}},
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "t1", Text: "package a"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "t2", Name: "read", Input: json.RawMessage(`{"filePath":"b.go"}`)}}},
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "t2", Text: "package b"}}},
		}
		ctx := &inPlaceCompactionContext{
			Driver: newOpenAIDriver(false),
			Target: llm.StreamTarget{
				ProviderID:   "openai",
				ModelID:      "gpt-5.4",
				BaseURL:      "https://api.openai.com/v1",
				Protocol:     llm.ProtocolOpenAI,
				HasEndpoint:  true,
				ContextLimit: 64_000,
				OutputLimit:  4_096,
			},
			SessionID:      "ses_inplace_disable_tools",
			System:         "System instructions",
			Tools:          []ToolSpec{{Name: "read", Description: "Read file", Parameters: map[string]any{"type": "object"}}},
			Messages:       msgs,
			MaxTokens:      2048,
			CacheWarm:      true,
			MeasuredTokens: 50_000,
		}
		return ctx, msgs
	}

	t.Run("sets_tool_choice_none_while_preserving_tools", func(t *testing.T) {
		var captured map[string]any
		sc := &targetScriptedStreamClient{
			target: llm.StreamTarget{HasEndpoint: true, Protocol: llm.ProtocolOpenAI},
			handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
				_ = json.Unmarshal(req.Body, &captured)
				sse := "data: {\"choices\":[{\"delta\":{\"content\":\"## Checkpoint\\nDone\"},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
			},
		}
		eng := NewDefaultEngine(sc)
		inPlace, msgs := makeCompactionFixture()
		summary, ok := eng.tryInPlaceCompaction(context.Background(), inPlace, msgs, msgs[3:], nil)
		if !ok || !strings.Contains(summary, "Checkpoint") {
			t.Fatalf("expected in-place compaction success, got ok=%v summary=%q", ok, summary)
		}
		if captured["tool_choice"] != "none" {
			t.Fatalf("expected tool_choice=none on in-place compaction, got %v", captured["tool_choice"])
		}
		if tools, _ := captured["tools"].([]any); len(tools) != 1 {
			t.Fatalf("expected tools preserved for warm KV cache, got %v", captured["tools"])
		}
	})

	t.Run("retries_with_tools_preserved_when_proxy_rejects_tool_choice", func(t *testing.T) {
		var bodies []map[string]any
		sc := &targetScriptedStreamClient{
			target: llm.StreamTarget{HasEndpoint: true, Protocol: llm.ProtocolOpenAI},
			handler: func(_ context.Context, call int, req llm.StreamHTTPRequest) (*http.Response, error) {
				var body map[string]any
				_ = json.Unmarshal(req.Body, &body)
				bodies = append(bodies, body)
				if call == 0 {
					return nil, &llm.StreamHTTPError{StatusCode: http.StatusBadRequest, Message: "unsupported parameter: tool_choice"}
				}
				sse := "data: {\"choices\":[{\"delta\":{\"content\":\"## Checkpoint\\nFallback ok\"},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
			},
		}
		eng := NewDefaultEngine(sc)
		inPlace, msgs := makeCompactionFixture()
		summary, ok := eng.tryInPlaceCompaction(context.Background(), inPlace, msgs, msgs[3:], nil)
		if !ok || !strings.Contains(summary, "Fallback ok") {
			t.Fatalf("expected fallback in-place compaction success, got ok=%v summary=%q", ok, summary)
		}
		if len(bodies) != 2 {
			t.Fatalf("expected 2 requests (initial tool_choice=none + warm retry), got %d", len(bodies))
		}
		if bodies[0]["tool_choice"] != "none" {
			t.Fatalf("attempt 1 expected tool_choice=none, got %v", bodies[0]["tool_choice"])
		}
		if _, hasTC := bodies[1]["tool_choice"]; hasTC {
			t.Fatalf("attempt 2 should omit tool_choice after 400 rejection, got %v", bodies[1]["tool_choice"])
		}
		if tools, _ := bodies[1]["tools"].([]any); len(tools) != 1 {
			t.Fatalf("attempt 2 must still preserve tools for warm KV cache, got %v", bodies[1]["tools"])
		}
	})
}
