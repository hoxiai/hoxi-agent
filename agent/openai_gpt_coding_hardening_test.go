package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestOpenAIEffortDefaultsClampingAndCodexSummary(t *testing.T) {
	drv := newOpenAIDriver(true)
	baseMsgs := []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Refactor parser"}}}}

	// 1. Empty effort on GPT-5.4 defaults to "medium" instead of server-side "none".
	req, err := drv.BuildRequest(ModelRequest{
		Target:   llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-5.4", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAIResponses},
		Effort:   "",
		Messages: baseMsgs,
	})
	if err != nil {
		t.Fatalf("BuildRequest failed: %v", err)
	}
	var body map[string]any
	_ = json.Unmarshal(req.Body, &body)
	rMap, _ := body["reasoning"].(map[string]any)
	if rMap["effort"] != "medium" {
		t.Fatalf("expected unset effort on gpt-5.4 to default to medium, got %+v", body["reasoning"])
	}

	// 2. Explicit Effort="none" still opts out of reasoning.
	if got := openaiReasoningEffort(ModelRequest{
		Target: llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-5.4", BaseURL: "https://api.openai.com/v1"},
		Effort: "none",
	}); got != "" {
		t.Fatalf("expected explicit Effort=none to omit reasoning, got %q", got)
	}

	// 3. Model-family effort clamping when Variants is empty.
	for _, tc := range []struct {
		model, effort, want string
	}{
		{"o3", "xhigh", "high"},
		{"o4-mini", "max", "high"},
		{"gpt-5-mini", "xhigh", "high"},
		{"gpt-5-codex", "xhigh", "high"},
		{"gpt-5-pro-2025-10-06", "low", "high"},
		{"gpt-6-pro", "low", "high"},
		{"gpt-5.4-pro", "low", "medium"},
		{"gpt-5.4-pro", "max", "xhigh"},
		{"gpt-5.4", "max", "xhigh"},
		{"gpt-6-astra", "max", "max"},
		{"claude-opus-4-6", "xhigh", "xhigh"},
	} {
		got := openaiReasoningEffort(ModelRequest{
			Target: llm.StreamTarget{ProviderID: "openai", ModelID: tc.model, BaseURL: "https://api.openai.com/v1"},
			Effort: tc.effort,
		})
		if got != tc.want {
			t.Fatalf("model=%s effort=%s: got %q, want %q", tc.model, tc.effort, got, tc.want)
		}
	}

	// 4. Codex backend preserves reasoning.summary="auto" even when EffortBakedIn=true.
	codexReq, err := drv.BuildRequest(ModelRequest{
		Target: llm.StreamTarget{
			ProviderID:    "openai-codex",
			ModelID:       "gpt-6-astra",
			BaseURL:       "https://chatgpt.com/backend-api/codex",
			Protocol:      llm.ProtocolOpenAIResponses,
			EffortBakedIn: true,
		},
		Messages: baseMsgs,
	})
	if err != nil {
		t.Fatalf("codex BuildRequest failed: %v", err)
	}
	var codexBody map[string]any
	_ = json.Unmarshal(codexReq.Body, &codexBody)
	cr, _ := codexBody["reasoning"].(map[string]any)
	if cr["summary"] != "auto" {
		t.Fatalf("expected Codex backend with EffortBakedIn to preserve reasoning.summary=auto, got %+v", codexBody["reasoning"])
	}
	// Explicit Effort="none" on Codex backend must not re-attach reasoning.summary.
	codexNoneReq, err := drv.BuildRequest(ModelRequest{
		Target: llm.StreamTarget{
			ProviderID: "openai-codex",
			ModelID:    "gpt-6-astra",
			BaseURL:    "https://chatgpt.com/backend-api/codex",
			Protocol:   llm.ProtocolOpenAIResponses,
		},
		Effort:   "none",
		Messages: baseMsgs,
	})
	if err != nil {
		t.Fatalf("codex none BuildRequest failed: %v", err)
	}
	var codexNoneBody map[string]any
	_ = json.Unmarshal(codexNoneReq.Body, &codexNoneBody)
	if codexNoneBody["reasoning"] != nil {
		t.Fatalf("expected explicit Effort=none on Codex backend to omit reasoning, got %+v", codexNoneBody["reasoning"])
	}

	// 5. Stale persisted Variants with unsupported xhigh/low still get model-family clamped,
	//    and variant-level "none" suppresses Codex reasoning.summary too.
	staleO3Target := llm.StreamTarget{
		ProviderID: "openai",
		ModelID:    "o3",
		BaseURL:    "https://api.openai.com/v1",
		Variants:   map[string]any{"xhigh": map[string]any{"reasoningEffort": "xhigh"}},
	}
	if got := openaiReasoningEffort(ModelRequest{Target: staleO3Target, Effort: "xhigh"}); got != "high" {
		t.Fatalf("expected stale o3 xhigh variant to clamp to high, got %q", got)
	}
	variantNoneReq, err := drv.BuildRequest(ModelRequest{
		Target: llm.StreamTarget{
			ProviderID: "openai-codex",
			ModelID:    "gpt-6-astra",
			BaseURL:    "https://chatgpt.com/backend-api/codex",
			Protocol:   llm.ProtocolOpenAIResponses,
			Variants:   map[string]any{"low": map[string]any{"reasoningEffort": "none"}},
		},
		Effort:   "low",
		Messages: baseMsgs,
	})
	if err != nil {
		t.Fatalf("variant none BuildRequest failed: %v", err)
	}
	var variantNoneBody map[string]any
	_ = json.Unmarshal(variantNoneReq.Body, &variantNoneBody)
	if variantNoneBody["reasoning"] != nil {
		t.Fatalf("expected variant-level reasoningEffort=none on Codex backend to omit reasoning, got %+v", variantNoneBody["reasoning"])
	}
}

func TestOpenAIReasoningOutputLimitAndCommentaryTruncationRecovery(t *testing.T) {
	// 1. RunTurn with OutputLimit==0 defaults max_output_tokens to 32768 (not 8192),
	//    and response.incomplete after commentary-only text recovers automatically.
	client := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-6-astra",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  0,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) {
				return okSSEResponse(strings.Join([]string{
					`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
					`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Updating the implementation now."}`,
					`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
					`data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":100,"output_tokens":32768}}}`,
				}, "\n\n") + "\n\n")
			},
			func(int) (*http.Response, error) {
				return okSSEResponse(strings.Join([]string{
					`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m2","phase":"final_answer"}}`,
					`data: {"type":"response.output_text.delta","item_id":"m2","delta":"Finished after recovery."}`,
					`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m2","phase":"final_answer"}}`,
					`data: {"type":"response.completed","response":{"usage":{"input_tokens":140,"output_tokens":20}}}`,
				}, "\n\n") + "\n\n")
			},
		},
	}
	eng := NewDefaultEngine(client)
	var finish string
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_commentary_trunc",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-6-astra",
		Effort:      "high",
		UserPrompt:  "Apply the fix",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTurnFinish {
				finish = evt.Finish
			}
		}),
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if len(client.bodies) != 2 {
		t.Fatalf("expected commentary-only truncation to trigger recovery (2 requests), got %d", len(client.bodies))
	}
	if finish != "stop" {
		t.Fatalf("expected final finish=stop after recovery, got %q", finish)
	}
	var firstBody map[string]any
	_ = json.Unmarshal(client.bodies[0], &firstBody)
	if got := intFromAny(firstBody["max_output_tokens"]); got != 32768 {
		t.Fatalf("expected default max_output_tokens=32768 for reasoning model with OutputLimit=0, got %d", got)
	}

	// 2. SummarizeWithUsage raises max_output_tokens to 32768 for OpenAI reasoning models.
	sumClient := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-5.4",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) {
				return okSSEResponse("data: {\"type\":\"response.output_text.delta\",\"item_id\":\"ms\",\"delta\":\"checkpoint summary\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":50,\"output_tokens\":20}}}\n\n")
			},
		},
	}
	sumEng := NewDefaultEngine(sumClient)
	if _, err := sumEng.SummarizeWithUsage(context.Background(), "openai", "gpt-5.4", "User: fix bug\nAssistant: done", nil); err != nil {
		t.Fatalf("SummarizeWithUsage failed: %v", err)
	}
	var sumBody map[string]any
	_ = json.Unmarshal(sumClient.bodies[0], &sumBody)
	if got := intFromAny(sumBody["max_output_tokens"]); got != 32768 {
		t.Fatalf("expected summary max_output_tokens=32768 for gpt-5.4, got %d", got)
	}
}

func TestFreeformApplyPatchHistoryStabilityAndParserHardening(t *testing.T) {
	// 1. Historical apply_patch stays custom_tool_call even when req.Tools is empty
	//    (e.g. Plan mode or graceful finalizer) and compacted inputs never replay raw JSON.
	drv := newOpenAIDriver(true)
	req, err := drv.BuildRequest(ModelRequest{
		Target: llm.StreamTarget{
			ProviderID: "openai",
			ModelID:    "gpt-6-astra",
			BaseURL:    "https://api.openai.com/v1",
			Protocol:   llm.ProtocolOpenAIResponses,
		},
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Edit a.go"}}},
			{Role: RoleAssistant, Content: []ContentBlock{
				{Type: ContentToolUse, ID: "ap_1", Name: "apply_patch", Input: json.RawMessage(`{"_prunedInput":"[tool input pruned: 4000 chars]","files":["a.go","b.go"]}`)},
			}},
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "ap_1", Text: "Patched 2 files"}}},
		},
		Tools: nil,
	})
	if err != nil {
		t.Fatalf("BuildRequest failed: %v", err)
	}
	rawBody := string(req.Body)
	if !strings.Contains(rawBody, `"type":"custom_tool_call"`) || !strings.Contains(rawBody, `"type":"custom_tool_call_output"`) {
		t.Fatalf("expected historical apply_patch to remain custom_tool_call with Tools=nil: %s", rawBody)
	}
	if strings.Contains(rawBody, `"_prunedInput"`) {
		t.Fatalf("expected compacted apply_patch input to replay as freeform note instead of raw JSON: %s", rawBody)
	}

	// 2. Patch parser strips markdown fences, tolerates blank line after *** End of File,
	//    rebases indentation on fuzzy whitespace match, and matches smart quotes.
	ws := t.TempDir()
	pyFile := filepath.Join(ws, "app.py")
	origPy := "def greet():\n    msg = \u201chello\u201d\n    return msg\n"
	goFile := filepath.Join(ws, "b.txt")
	if err := os.WriteFile(pyFile, []byte(origPy), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(goFile, []byte("line1\nline2\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	fencedPatch := "```patch\n*** Begin Patch\n*** Update File: app.py\n@@ def greet():\n msg = \"hello\"\n-return msg\n+out = msg.upper()\n+return out\n*** End of File\n\n*** Update File: b.txt\n@@\n line1\n-line2\n+line2_updated\n*** End Patch\n```"
	rawIn, _ := json.Marshal(map[string]string{"patch": fencedPatch})
	if _, err := (&applyPatchTool{}).Execute(context.Background(), ToolContext{WorktreeDir: ws, FileRevisions: NewFileRevisionTracker()}, rawIn); err != nil {
		t.Fatalf("apply_patch with fence + blank after EOF + indent rebase + smart quotes failed: %v", err)
	}
	gotPy, _ := os.ReadFile(pyFile)
	wantPy := "def greet():\n    msg = \u201chello\u201d\n    out = msg.upper()\n    return out\n"
	if string(gotPy) != wantPy {
		t.Fatalf("indentation rebase failed:\n got:\n%q\nwant:\n%q", string(gotPy), wantPy)
	}

	// 3. Nested indentation rebase: patch strips outer 4-space class indent while + line is nested deeper.
	nestedSrc := "class C:\n    def foo(self):\n        if cond:\n            y = 2\n"
	nestedOps, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: c.py\n@@ class C:\n def foo(self):\n     if cond:\n-        y = 2\n+        y = 3\n*** End Patch")
	if err != nil {
		t.Fatalf("parseMultiFilePatch nested failed: %v", err)
	}
	nestedOut, err := applyPatchHunks(nestedSrc, nestedOps[0].hunks)
	if err != nil {
		t.Fatalf("applyPatchHunks nested failed: %v", err)
	}
	wantNested := "class C:\n    def foo(self):\n        if cond:\n            y = 3\n"
	if nestedOut != wantNested {
		t.Fatalf("nested indentation rebase failed:\n got:\n%q\nwant:\n%q", nestedOut, wantNested)
	}

	// 4. Out-of-order hunks (both unanchored and anchored) report an actionable earlier-line hint.
	src := "func first() {\n\treturn 1\n}\nfunc second() {\n\treturn 2\n}\n"
	for _, patchStr := range []string{
		"*** Begin Patch\n*** Update File: f.go\n@@\n-\treturn 2\n+\treturn 20\n@@\n-\treturn 1\n+\treturn 10\n*** End Patch",
		"*** Begin Patch\n*** Update File: f.go\n@@ func second() {\n-\treturn 2\n+\treturn 20\n@@ func first() {\n-\treturn 1\n+\treturn 10\n*** End Patch",
	} {
		ops, err := parseMultiFilePatch(patchStr)
		if err != nil {
			t.Fatalf("parseMultiFilePatch failed: %v", err)
		}
		_, applyErr := applyPatchHunks(src, ops[0].hunks)
		if applyErr == nil || !strings.Contains(applyErr.Error(), "matched earlier at line 2") {
			t.Fatalf("expected actionable out-of-order hunk hint for %q, got: %v", patchStr, applyErr)
		}
	}
}

func TestExtendedRetentionAndChantingEdgeCases(t *testing.T) {
	for _, tc := range []struct {
		model string
		want  bool
	}{
		{"gpt-5.3-codex", true},
		{"gpt-5.4-codex", true},
		{"gpt-5.4-nano", true},
		{"gpt-5-mini", true},
		{"gpt-6-astra", true},
		{"gpt-6.1-sol", true},
		{"gpt-5.6", false},
	} {
		got := supportsResponsesExtendedRetention(llm.StreamTarget{BaseURL: "https://api.openai.com/v1", ModelID: tc.model})
		if got != tc.want {
			t.Fatalf("supportsResponsesExtendedRetention(%q) = %v, want %v", tc.model, got, tc.want)
		}
	}

	// Indented list code fence must exempt repeated lines inside the code block.
	det := newStreamChantingDetector()
	var buf strings.Builder
	buf.WriteString("  - ```go\n")
	for i := 0; i < 15; i++ {
		buf.WriteString("    case TokenIdentifier: return parseRepeatedExpressionNode(ctx, tok)\n")
	}
	buf.WriteString("  - ```\n")
	if hit, snippet := det.Observe(buf.String()); hit {
		t.Fatalf("indented list code fence must not trigger chanting abort, got %q", snippet)
	}

	// Diff lines removing/adding backticks inside a top-level ```diff block must not prematurely close code mode,
	// and bulleted inline ```foo``` spans must not latch code mode.
	diffDet := newStreamChantingDetector()
	var diffBuf strings.Builder
	diffBuf.WriteString("```diff\n- ```go\n+ ```go\n")
	for i := 0; i < 15; i++ {
		diffBuf.WriteString("  case TokenIdentifier: return parseRepeatedExpressionNode(ctx, tok)\n")
	}
	diffBuf.WriteString("```\n")
	if hit, snippet := diffDet.Observe(diffBuf.String()); hit {
		t.Fatalf("diff lines with backticks must not close ```diff fence early, got %q", snippet)
	}
	inlineDet := newStreamChantingDetector()
	inlineDet.Observe("- ```foo``` is a helper function\n")
	if inlineDet.inCodeBlock {
		t.Fatal("inline backtick span inside list item must not latch inCodeBlock=true")
	}

	// Blockquoted ```diff fence must not close on `> - ``` ` diff lines.
	quotedDiffDet := newStreamChantingDetector()
	var qBuf strings.Builder
	qBuf.WriteString("> ```diff\n> - ```\n> + ```\n")
	for i := 0; i < 15; i++ {
		qBuf.WriteString(">   case TokenIdentifier: return parseRepeatedExpressionNode(ctx, tok)\n")
	}
	qBuf.WriteString("> ```\n")
	if hit, snippet := quotedDiffDet.Observe(qBuf.String()); hit {
		t.Fatalf("blockquoted diff lines with backticks must not close > ```diff fence early, got %q", snippet)
	}

	// Thinking chant after commentary-only text is recoverable and preserves emitted commentary in msgs.
	commentaryChant := stepStreamResult{
		asstBlocks:         []ContentBlock{{Type: ContentThinking, Text: "loop"}, {Type: ContentText, Text: "Checking...", Phase: "commentary"}},
		visibleTextLen:     11,
		chantingLoop:       true,
		chantingInThinking: true,
	}
	if !canRecoverThinkingChant(commentaryChant, 0, 1, 10) {
		t.Fatal("expected thinking chant after commentary-only text to be recoverable")
	}
	recovered := appendThinkingChantRecoveryMessages(nil, commentaryChant.asstBlocks)
	if len(recovered) != 2 || len(recovered[0].Content) != 1 || recovered[0].Content[0].Text != "Checking..." || recovered[0].Content[0].Phase != "commentary" {
		t.Fatalf("expected chant recovery to retain emitted commentary and drop thinking, got %+v", recovered)
	}
}
