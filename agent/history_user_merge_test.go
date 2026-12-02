package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestAppendCanonicalUserBlocksMergesPlainTrailingUserWithoutMutatingHistory(t *testing.T) {
	// Caller-owned backing slice with spare capacity must never be mutated in place.
	backing := make([]ContentBlock, 2, 8)
	backing[0] = ContentBlock{Type: ContentText, Text: "M0"}
	backing[1] = ContentBlock{Type: ContentText, Text: "M1"}
	history := []Message{{Role: RoleUser, Content: backing}}

	msgs := append([]Message(nil), history...)
	msgs = appendCanonicalUserBlocks(msgs, []ContentBlock{{Type: ContentText, Text: "M2"}})

	if len(msgs) != 1 {
		t.Fatalf("expected consecutive plain user turns to merge into 1 message, got %d: %+v", len(msgs), msgs)
	}
	if len(msgs[0].Content) != 3 || msgs[0].Content[0].Text != "M0" || msgs[0].Content[1].Text != "M1" || msgs[0].Content[2].Text != "M2" {
		t.Fatalf("unexpected merged user blocks: %+v", msgs[0].Content)
	}
	if len(history[0].Content) != 2 {
		t.Fatalf("caller History slice length mutated: %+v", history[0].Content)
	}
	if backing[:3][2].Text != "" {
		t.Fatalf("caller backing array element beyond len was overwritten: %+v", backing[:3][2])
	}
	if got := lastPlainUserMessageIndex(msgs); got != 0 {
		t.Fatalf("lastPlainUserMessageIndex = %d, want 0", got)
	}

	// Trailing tool-result user message must NEVER absorb a new plain user prompt.
	toolHistory := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "run check"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "call_1", Name: "read", Input: json.RawMessage(`{"filePath":"a.go"}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "call_1", Text: "package a"}}},
	}
	withFollowUp := appendCanonicalUserBlocks(append([]Message(nil), toolHistory...), []ContentBlock{{Type: ContentText, Text: "retry now"}})
	if len(withFollowUp) != 4 {
		t.Fatalf("expected plain user prompt after tool_result to stay a separate message, got %d: %+v", len(withFollowUp), withFollowUp)
	}
	if got := lastPlainUserMessageIndex(withFollowUp); got != 3 {
		t.Fatalf("lastPlainUserMessageIndex after tool_result = %d, want 3", got)
	}
	if len(toolHistory[2].Content) != 1 {
		t.Fatalf("tool_result message in caller history mutated: %+v", toolHistory[2].Content)
	}
}

func TestCrossTurnPrefixFingerprintMatchesWhenHistoryEndsWithUnansweredUser(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "demo.go"), []byte("package demo\nfunc Hi() {}\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	// Simulate Hoxi's canonical_history.go appendCanonicalMessage replay across persisted messages.
	replayCanonicalHistory := func(raw []Message) []Message {
		var out []Message
		for _, m := range raw {
			if m.Role == RoleUser && len(out) > 0 && out[len(out)-1].Role == RoleUser &&
				!hasToolResultBlocks(out[len(out)-1]) && !hasToolResultBlocks(m) {
				prev := out[len(out)-1]
				merged := make([]ContentBlock, len(prev.Content)+len(m.Content))
				copy(merged, prev.Content)
				copy(merged[len(prev.Content):], m.Content)
				out[len(out)-1] = Message{Role: RoleUser, Content: merged}
				continue
			}
			blocks := make([]ContentBlock, len(m.Content))
			copy(blocks, m.Content)
			out = append(out, Message{Role: m.Role, Content: blocks})
		}
		return out
	}

	var callNum int
	var capturedBodies []string
	stream := &scriptedResponsesStreamClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-5.4",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAI,
			HasEndpoint:  true,
			ContextLimit: 128_000,
			OutputLimit:  4096,
		},
		handler: func(_ context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
			callNum++
			capturedBodies = append(capturedBodies, string(req.Body))
			switch callNum {
			case 1:
				// Turn N step 1: request tool call.
				sse := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_demo\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"filePath\\\":\\\"demo.go\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":6000,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 2:
				// Turn N step 2: warm cache hit and final assistant reply.
				sse := "data: {\"choices\":[{\"delta\":{\"content\":\"Read demo.go cleanly.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":6200,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":5800}}}\n\ndata: [DONE]\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 3:
				// Turn N+1 step 1: simulate an upstream cache miss to verify local prefix classification.
				sse := "data: {\"choices\":[{\"delta\":{\"content\":\"Follow-up complete.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":6400,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			default:
				return nil, fmt.Errorf("unexpected call %d", callNum)
			}
		},
	}

	now := time.Date(2026, 12, 2, 18, 0, 0, 0, time.UTC)
	eng := NewDefaultEngine(stream)
	eng.nowFn = func() time.Time { return now }
	var diags []DiagnosticEntry
	eng.onDiagnostic = func(d DiagnosticEntry) { diags = append(diags, d) }

	// Prior turns M0 and M1 had no assistant reply; Hoxi replays them merged into one RoleUser message.
	priorHistory := replayCanonicalHistory([]Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M0: aborted first prompt"}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M1: errored second prompt"}}},
	})
	var turnNFinal []Message
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:       "ses_h3_live_merge",
		WorktreeDir:     ws,
		Mode:            "build",
		ProviderID:      "openai",
		ModelID:         "gpt-5.4",
		History:         priorHistory,
		UserPrompt:      "M2: third prompt that succeeds",
		OnFinalMessages: func(m []Message) { turnNFinal = append([]Message(nil), m...) },
	}); err != nil {
		t.Fatalf("Turn N failed: %v", err)
	}

	// Verify Turn N live messages merged M2 into index 0 without creating a second RoleUser message.
	if len(turnNFinal) != 4 {
		t.Fatalf("expected 4 canonical messages [user(M0+M1+M2), asst(tool_use), user(tool_result), asst(final)], got %d: %+v", len(turnNFinal), turnNFinal)
	}
	if turnNFinal[0].Role != RoleUser || len(turnNFinal[0].Content) != 3 {
		t.Fatalf("expected merged leading user turn with 3 blocks, got %+v", turnNFinal[0])
	}
	if len(priorHistory[0].Content) != 2 {
		t.Fatalf("Turn N mutated caller priorHistory slice: %+v", priorHistory[0].Content)
	}

	// Reconstruct Turn N+1 history via canonical replay (merging M0, M1, M2 from persisted turns + assistant steps).
	replayedHistory := replayCanonicalHistory(append([]Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M0: aborted first prompt"}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M1: errored second prompt"}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M2: third prompt that succeeds"}}},
	}, turnNFinal[1:]...))

	// Direct SHA-256 fingerprint check between Turn N live step-2 prefix and Turn N+1 replayed prefix.
	turnNStep2Msgs := turnNFinal[:3]
	turnNPlus1Msgs := appendCanonicalUserBlocks(append([]Message(nil), replayedHistory...), []ContentBlock{{Type: ContentText, Text: "M3: follow up"}})
	fpTurnN := computePrefixFingerprint("ses_h3_live_merge", "sys", nil, turnNStep2Msgs, 5800)
	fpTurnNPlus1 := computePrefixFingerprint("ses_h3_live_merge", "sys", nil, turnNPlus1Msgs, 0)
	cause, shared := classifyPrefixCacheChange(fpTurnN, fpTurnNPlus1)
	if cause != "local_prefix_unchanged" || shared != len(fpTurnN.msgHashes) {
		t.Fatalf("expected byte-identical prefix fingerprint across Turn N -> Turn N+1, got cause=%q shared=%d/%d", cause, shared, len(fpTurnN.msgHashes))
	}

	// Run Turn N+1 against the same Engine within warm TTL and verify NO history_mutated_at cache drop!
	now = now.Add(20 * time.Second)
	var reportedDrop *llm.PromptCacheDrop
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_h3_live_merge",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5.4",
		History:     replayedHistory,
		UserPrompt:  "M3: follow up",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTurnUsage && evt.Usage != nil && evt.Usage.CacheDrop != nil {
				cp := *evt.Usage.CacheDrop
				reportedDrop = &cp
			}
		}),
	}); err != nil {
		t.Fatalf("Turn N+1 failed: %v", err)
	}
	if reportedDrop == nil {
		t.Fatal("expected CacheDrop telemetry for simulated upstream miss on Turn N+1")
	}
	if strings.Contains(reportedDrop.Cause, "history_mutated_at") || reportedDrop.Cause != "local_prefix_unchanged" {
		t.Fatalf("expected local_prefix_unchanged without history_mutated_at, got %+v (diags=%+v)", reportedDrop, diags)
	}

	// Also verify OpenAI wire messages at index 0 are identical between Turn N step 2 and Turn N+1 step 1.
	var wireTurnN, wireTurnNPlus1 struct {
		Messages []map[string]any `json:"messages"`
	}
	if err := json.Unmarshal([]byte(capturedBodies[1]), &wireTurnN); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(capturedBodies[2]), &wireTurnNPlus1); err != nil {
		t.Fatal(err)
	}
	if len(wireTurnN.Messages) < 2 || len(wireTurnNPlus1.Messages) < 2 {
		t.Fatalf("unexpected wire message counts: turnN=%d turnN+1=%d", len(wireTurnN.Messages), len(wireTurnNPlus1.Messages))
	}
	if wireTurnN.Messages[1]["content"] != wireTurnNPlus1.Messages[1]["content"] {
		t.Fatalf("wire user message[0] diverged:\nTurn N:   %q\nTurn N+1: %q", wireTurnN.Messages[1]["content"], wireTurnNPlus1.Messages[1]["content"])
	}
}

func TestCompactionTailAnchorPreservesMergedUnansweredUserTurn(t *testing.T) {
	// Turn 0 completed; Turn 1 aborted (trailing plain RoleUser); Turn 2 merges into index 2.
	history := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M0"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "A0"}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "M1"}}},
	}
	msgs := appendCanonicalUserBlocks(append([]Message(nil), history...), []ContentBlock{{Type: ContentText, Text: "M2"}})
	historyLen := len(msgs) - 1
	if len(msgs) != 3 || historyLen != 2 {
		t.Fatalf("expected len=3 historyLen=2, got len=%d historyLen=%d", len(msgs), historyLen)
	}
	tailStart, keptTool := compactionTailAnchor(msgs, historyLen, 1)
	if tailStart != 2 || keptTool {
		t.Fatalf("expected tailStart=2 keptTool=false, got tailStart=%d keptTool=%v", tailStart, keptTool)
	}
	// Even with a steer message appended at step 1, tailStart still keeps the merged current user turn at index 2.
	msgsWithSteer := append(append([]Message(nil), msgs...), Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "steer"}}})
	tailWithSteer, _ := compactionTailAnchor(msgsWithSteer, historyLen, 1)
	if tailWithSteer != 2 {
		t.Fatalf("expected tailStart=2 with steer, got %d", tailWithSteer)
	}
}

type scriptedResponsesStreamClient struct {
	target  llm.StreamTarget
	handler func(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error)
}

func (c *scriptedResponsesStreamClient) ResolveStreamTarget(providerID, modelID string) llm.StreamTarget {
	t := c.target
	if providerID != "" {
		t.ProviderID = providerID
	}
	if modelID != "" {
		t.ModelID = modelID
	}
	return t
}

func (c *scriptedResponsesStreamClient) OpenStream(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	return c.handler(ctx, req)
}
