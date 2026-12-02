package agent

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestCodexTurnStateCapturedStep1ReplayedStep2AndClearedOnForgetAnd400(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "note.txt"), []byte("hello codex\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	var callNum int
	var seenHeaders []string
	stream := &scriptedResponsesStreamClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-5.4-codex",
			BaseURL:      "https://chatgpt.com/backend-api/codex",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 400_000,
			OutputLimit:  16_384,
		},
		handler: func(_ context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
			mu.Lock()
			callNum++
			n := callNum
			seenHeaders = append(seenHeaders, req.ExtraHeaders[codexTurnStateHeader])
			mu.Unlock()

			switch n {
			case 1:
				// Turn 1 Step 1: return sticky turn-state header + tool call.
				h := make(http.Header)
				h.Set(codexTurnStateHeader, "ts_step_1_token")
				sse := "data: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_note\",\"name\":\"read\"}}\n\n" +
					"data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"delta\":\"{\\\"filePath\\\":\\\"note.txt\\\"}\"}\n\n" +
					"data: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_note\",\"name\":\"read\",\"arguments\":\"{\\\"filePath\\\":\\\"note.txt\\\"}\"}}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":100,\"output_tokens\":20}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: h, Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 2:
				// Turn 1 Step 2: rotate sticky token and finish turn.
				h := make(http.Header)
				h.Set(codexTurnStateHeader, "ts_step_2_token")
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Read note.txt.\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":150,\"output_tokens\":10}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: h, Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 3:
				// Turn 2 Step 1 (same session/model): should receive ts_step_2_token.
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Turn 2 ok.\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":180,\"output_tokens\":10}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 4:
				// Turn 3 Step 1 (after ForgetSession): no header sent; response installs ts_turn_3_token.
				h := make(http.Header)
				h.Set(codexTurnStateHeader, "ts_turn_3_token")
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Turn 3 ok.\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":100,\"output_tokens\":10}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: h, Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 5:
				// Turn 4 Step 1: receives ts_turn_3_token, returns HTTP 400 -> must clear stored state.
				return nil, &llm.StreamHTTPError{StatusCode: http.StatusBadRequest, Message: "invalid turn state"}
			case 6:
				// Turn 5 Step 1 (after 400): must NOT echo cleared ts_turn_3_token.
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Turn 5 ok.\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":100,\"output_tokens\":10}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			default:
				return nil, fmt.Errorf("unexpected call %d", n)
			}
		},
	}

	eng := NewDefaultEngine(stream)
	runTurn := func(prompt string) error {
		return eng.RunTurn(context.Background(), TurnRequest{
			SessionID:   "ses_codex_sticky",
			WorktreeDir: ws,
			Mode:        "build",
			ProviderID:  "openai",
			ModelID:     "gpt-5.4-codex",
			UserPrompt:  prompt,
		})
	}

	if err := runTurn("read note.txt"); err != nil {
		t.Fatalf("Turn 1 failed: %v", err)
	}
	if err := runTurn("turn 2"); err != nil {
		t.Fatalf("Turn 2 failed: %v", err)
	}
	eng.ForgetSession("ses_codex_sticky")
	if err := runTurn("turn 3 after forget"); err != nil {
		t.Fatalf("Turn 3 failed: %v", err)
	}
	if err := runTurn("turn 4 triggers 400"); err == nil {
		t.Fatal("expected Turn 4 to fail with HTTP 400")
	}
	if err := runTurn("turn 5 after 400"); err != nil {
		t.Fatalf("Turn 5 failed: %v", err)
	}

	want := []string{
		"",                // call 1 (Turn 1 Step 1)
		"ts_step_1_token", // call 2 (Turn 1 Step 2)
		"ts_step_2_token", // call 3 (Turn 2 Step 1)
		"",                // call 4 (Turn 3 Step 1 after ForgetSession)
		"ts_turn_3_token", // call 5 (Turn 4 Step 1 -> HTTP 400 clears)
		"",                // call 6 (Turn 5 Step 1 after 400)
	}
	if len(seenHeaders) != len(want) {
		t.Fatalf("captured %d calls (%v), want %d (%v)", len(seenHeaders), seenHeaders, len(want), want)
	}
	for i := range want {
		if seenHeaders[i] != want[i] {
			t.Fatalf("call %d %s = %q, want %q (all=%v)", i+1, codexTurnStateHeader, seenHeaders[i], want[i], seenHeaders)
		}
	}
}

func TestCodexTurnStateClearedOnModelSwitchAndSessionlessInTurnReplay(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "a.txt"), []byte("alpha\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	var seen []struct {
		model  string
		header string
	}
	callNum := 0
	stream := &scriptedResponsesStreamClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			BaseURL:      "https://chatgpt.com/backend-api/codex",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 400_000,
			OutputLimit:  16_384,
		},
		handler: func(_ context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
			callNum++
			seen = append(seen, struct {
				model  string
				header string
			}{model: req.Target.ModelID, header: req.ExtraHeaders[codexTurnStateHeader]})

			switch callNum {
			case 1:
				h := make(http.Header)
				h.Set(codexTurnStateHeader, "ts_model_a")
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"model a ok\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":50,\"output_tokens\":5}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: h, Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 2, 3:
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":50,\"output_tokens\":5}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 4:
				// Sessionless Turn Step 1 -> tool call + sticky token
				h := make(http.Header)
				h.Set(codexTurnStateHeader, "ts_local_only")
				sse := "data: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"fc_s\",\"type\":\"function_call\",\"call_id\":\"call_a\",\"name\":\"read\"}}\n\n" +
					"data: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"fc_s\",\"type\":\"function_call\",\"call_id\":\"call_a\",\"name\":\"read\",\"arguments\":\"{\\\"filePath\\\":\\\"a.txt\\\"}\"}}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":50,\"output_tokens\":5}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: h, Body: io.NopCloser(strings.NewReader(sse))}, nil
			case 5, 6:
				sse := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\n" +
					"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":50,\"output_tokens\":5}}}\n\n"
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(sse))}, nil
			default:
				return nil, fmt.Errorf("unexpected call %d", callNum)
			}
		},
	}

	eng := NewDefaultEngine(stream)
	// Turn 1 on model A captures ts_model_a.
	if err := eng.RunTurn(context.Background(), TurnRequest{SessionID: "ses_switch", WorktreeDir: ws, ProviderID: "openai", ModelID: "gpt-5.3-codex", UserPrompt: "hi"}); err != nil {
		t.Fatal(err)
	}
	// Turn 2 switches to model B -> must NOT send ts_model_a, and must clear model A's cached state.
	if err := eng.RunTurn(context.Background(), TurnRequest{SessionID: "ses_switch", WorktreeDir: ws, ProviderID: "openai", ModelID: "gpt-5.4-codex", UserPrompt: "switch"}); err != nil {
		t.Fatal(err)
	}
	// Turn 3 switches back to model A -> stale ts_model_a must remain cleared!
	if err := eng.RunTurn(context.Background(), TurnRequest{SessionID: "ses_switch", WorktreeDir: ws, ProviderID: "openai", ModelID: "gpt-5.3-codex", UserPrompt: "back"}); err != nil {
		t.Fatal(err)
	}
	// Turn 4 (empty SessionID/CacheKey): step 1 -> step 2 echoes ts_local_only in-turn,
	// while Turn 5 (another sessionless turn) must NOT inherit ts_local_only.
	if err := eng.RunTurn(context.Background(), TurnRequest{WorktreeDir: ws, ProviderID: "openai", ModelID: "gpt-5.4-codex", UserPrompt: "read a.txt"}); err != nil {
		t.Fatal(err)
	}
	if err := eng.RunTurn(context.Background(), TurnRequest{WorktreeDir: ws, ProviderID: "openai", ModelID: "gpt-5.4-codex", UserPrompt: "fresh sessionless"}); err != nil {
		t.Fatal(err)
	}

	wantHeaders := []string{"", "", "", "", "ts_local_only", ""}
	if len(seen) != len(wantHeaders) {
		t.Fatalf("got %d calls %+v, want %d", len(seen), seen, len(wantHeaders))
	}
	for i, w := range wantHeaders {
		if seen[i].header != w {
			t.Fatalf("call %d (model=%s): header=%q, want %q", i+1, seen[i].model, seen[i].header, w)
		}
	}
}

func TestCodexTurnStateBoundsValidationExplicitHeaderAndNonResponsesIsolation(t *testing.T) {
	// 1. Header value bounds and control-character rejection.
	hOK := http.Header{codexTurnStateHeader: []string{strings.Repeat("a", maxCodexTurnStateBytes)}}
	if got := extractCodexTurnStateHeader(hOK); len(got) != maxCodexTurnStateBytes {
		t.Fatalf("expected %d-byte turn state to be accepted, got len=%d", maxCodexTurnStateBytes, len(got))
	}
	hTooLong := http.Header{codexTurnStateHeader: []string{strings.Repeat("a", maxCodexTurnStateBytes+1)}}
	if got := extractCodexTurnStateHeader(hTooLong); got != "" {
		t.Fatalf("expected oversized (%d-byte) turn state to be rejected, got len=%d", maxCodexTurnStateBytes+1, len(got))
	}
	hBadCtrl := http.Header{codexTurnStateHeader: []string{"tok\r\nX-Injected: 1"}}
	if got := extractCodexTurnStateHeader(hBadCtrl); got != "" {
		t.Fatalf("expected control-char header to be rejected, got %q", got)
	}
	hLower := http.Header{"x-codex-turn-state": []string{"  ts_lower  "}}
	if got := extractCodexTurnStateHeader(hLower); got != "ts_lower" {
		t.Fatalf("expected case-insensitive extraction, got %q", got)
	}

	// 2. Explicit ExtraHeaders must not be overwritten, and caller map must not be mutated.
	origHeaders := map[string]string{"x-codex-turn-state": "caller_override", "X-Other": "1"}
	reqExplicit := llm.StreamHTTPRequest{
		Target:       llm.StreamTarget{Protocol: llm.ProtocolOpenAIResponses},
		ExtraHeaders: origHeaders,
	}
	applyCodexTurnStateHeader(&reqExplicit, "captured_token")
	if reqExplicit.ExtraHeaders["x-codex-turn-state"] != "caller_override" {
		t.Fatalf("explicit header was overwritten: %+v", reqExplicit.ExtraHeaders)
	}
	if _, added := reqExplicit.ExtraHeaders[codexTurnStateHeader]; added {
		t.Fatalf("duplicate header key added alongside lowercase explicit header: %+v", reqExplicit.ExtraHeaders)
	}

	// 3. Non-Responses protocols must neither attach nor capture turn state.
	for _, proto := range []llm.StreamProtocol{llm.ProtocolOpenAI, llm.ProtocolAnthropic, llm.ProtocolGoogle} {
		req := llm.StreamHTTPRequest{Target: llm.StreamTarget{Protocol: proto}}
		applyCodexTurnStateHeader(&req, "ts_ignored")
		if len(req.ExtraHeaders) != 0 {
			t.Fatalf("protocol %s unexpectedly attached ExtraHeaders: %+v", proto, req.ExtraHeaders)
		}
	}

	// 4. Bounded cache size eviction (maxCodexTurnStateCacheEntries) and ForgetSession by sessionID with custom CacheKey.
	now := time.Date(2026, 12, 2, 18, 0, 0, 0, time.UTC)
	eng := &Engine{nowFn: func() time.Time { return now }}
	target := llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-5.4-codex", Protocol: llm.ProtocolOpenAIResponses}
	for i := 0; i < maxCodexTurnStateCacheEntries+10; i++ {
		now = now.Add(time.Second)
		eng.saveCodexTurnState(fmt.Sprintf("ck_%03d", i), fmt.Sprintf("ses_%03d", i), target, fmt.Sprintf("tok_%03d", i))
	}
	eng.turnContextMu.Lock()
	cacheLen := len(eng.codexTurnStates)
	eng.turnContextMu.Unlock()
	if cacheLen != maxCodexTurnStateCacheEntries {
		t.Fatalf("expected bounded cache len=%d, got %d", maxCodexTurnStateCacheEntries, cacheLen)
	}
	if got := eng.loadCodexTurnState("ck_000", target); got != "" {
		t.Fatalf("expected oldest entry ck_000 to be evicted, got %q", got)
	}
	latestKey := fmt.Sprintf("ck_%03d", maxCodexTurnStateCacheEntries+9)
	if got := eng.loadCodexTurnState(latestKey, target); got == "" {
		t.Fatalf("expected newest entry %s to remain cached", latestKey)
	}

	// ForgetSession clears custom CacheKey entries sharing the forgotten sessionID.
	eng.saveCodexTurnState("ses_parent::subtask::explore", "ses_parent", target, "tok_sub")
	if got := eng.loadCodexTurnState("ses_parent::subtask::explore", target); got != "tok_sub" {
		t.Fatalf("expected subtask turn state to be stored, got %q", got)
	}
	eng.ForgetSession("ses_parent")
	if got := eng.loadCodexTurnState("ses_parent::subtask::explore", target); got != "" {
		t.Fatalf("expected ForgetSession to clear subtask entry tied to sessionID, got %q", got)
	}
}
