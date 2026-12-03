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
	"sync/atomic"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

type captureResponsesClient struct {
	target    llm.StreamTarget
	bodies    [][]byte
	responses []func(step int) (*http.Response, error)
	step      atomic.Int32
}

func (c *captureResponsesClient) ResolveStreamTarget(_, _ string) llm.StreamTarget { return c.target }
func (c *captureResponsesClient) OpenStream(_ context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	c.bodies = append(c.bodies, append([]byte(nil), req.Body...))
	idx := int(c.step.Add(1)) - 1
	if idx < len(c.responses) {
		return c.responses[idx](idx + 1)
	}
	sse := "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_end\",\"delta\":\"ok\"}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":2}}}\n\n"
	return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse)), Header: make(http.Header)}, nil
}

func okSSEResponse(sse string) (*http.Response, error) {
	return &http.Response{
		StatusCode: http.StatusOK,
		Body:       io.NopCloser(strings.NewReader(sse)),
		Header:     make(http.Header),
	}, nil
}

func TestOpenAIResponsesPreservesPhaseAndInterleavedOrder(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "a.txt"), []byte("alpha\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws, "b.txt"), []byte("beta\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	step1SSE := strings.Join([]string{
		`data: {"type":"response.output_item.added","item":{"id":"rs_1","type":"reasoning"}}`,
		`data: {"type":"response.reasoning_summary_text.delta","delta":"Need to inspect both files"}`,
		`data: {"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","encrypted_content":"enc_step1_a"}}`,
		`data: {"type":"response.output_item.added","item":{"id":"msg_c1","type":"message","phase":"commentary"}}`,
		`data: {"type":"response.output_text.delta","item_id":"msg_c1","delta":"Reading a.txt first."}`,
		`data: {"type":"response.output_item.done","item":{"id":"msg_c1","type":"message","phase":"commentary"}}`,
		`data: {"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","call_id":"call_a","name":"read"}}`,
		`data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"filePath\":\"a.txt\"}"}`,
		`data: {"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","call_id":"call_a","name":"read","arguments":"{\"filePath\":\"a.txt\"}"}}`,
		`data: {"type":"response.output_item.added","item":{"id":"rs_2","type":"reasoning"}}`,
		`data: {"type":"response.output_item.done","item":{"id":"rs_2","type":"reasoning","encrypted_content":"enc_step1_b"}}`,
		`data: {"type":"response.output_item.added","item":{"id":"fc_2","type":"function_call","call_id":"call_b","name":"read"}}`,
		`data: {"type":"response.function_call_arguments.delta","item_id":"fc_2","delta":"{\"filePath\":\"b.txt\"}"}`,
		`data: {"type":"response.output_item.done","item":{"id":"fc_2","type":"function_call","call_id":"call_b","name":"read","arguments":"{\"filePath\":\"b.txt\"}"}}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":50,"output_tokens":20}}}`,
	}, "\n\n") + "\n\n"

	step2SSE := strings.Join([]string{
		`data: {"type":"response.output_item.added","item":{"id":"msg_c2","type":"message","phase":"commentary"}}`,
		`data: {"type":"response.output_text.delta","item_id":"msg_c2","delta":"Both files read."}`,
		`data: {"type":"response.output_item.done","item":{"id":"msg_c2","type":"message","phase":"commentary"}}`,
		`data: {"type":"response.output_item.added","item":{"id":"msg_f1","type":"message","phase":"final_answer"}}`,
		`data: {"type":"response.output_text.delta","item_id":"msg_f1","delta":"a=alpha, b=beta"}`,
		`data: {"type":"response.output_item.done","item":{"id":"msg_f1","type":"message","phase":"final_answer"}}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":100,"output_tokens":15}}}`,
	}, "\n\n") + "\n\n"

	client := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-6-astra",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) { return okSSEResponse(step1SSE) },
			func(int) (*http.Response, error) { return okSSEResponse(step2SSE) },
		},
	}

	var textEndPhases []string
	var finalMsgs []Message
	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:       "ses_phase_order",
		WorktreeDir:     ws,
		Mode:            "build",
		ProviderID:      "openai",
		ModelID:         "gpt-6-astra",
		Effort:          "high",
		UserPrompt:      "Inspect a.txt and b.txt",
		OnFinalMessages: func(msgs []Message) { finalMsgs = msgs },
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTextEnd {
				phase, _ := evt.Metadata["phase"].(string)
				textEndPhases = append(textEndPhases, phase+":"+evt.Text)
			}
		}),
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}

	if len(client.bodies) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(client.bodies))
	}
	var step2Payload struct {
		Input []map[string]any `json:"input"`
	}
	if err := json.Unmarshal(client.bodies[1], &step2Payload); err != nil {
		t.Fatalf("unmarshal step 2 body: %v", err)
	}
	// Exact interleaved replay order:
	// [user, reasoning(enc_step1_a), message(commentary), function_call(call_a), reasoning(enc_step1_b), function_call(call_b), output(call_a), output(call_b)]
	wantSeq := []string{
		"user",
		"reasoning:enc_step1_a",
		"message:commentary",
		"function_call:call_a",
		"reasoning:enc_step1_b",
		"function_call:call_b",
		"function_call_output:call_a",
		"function_call_output:call_b",
	}
	var gotSeq []string
	for _, item := range step2Payload.Input {
		switch item["type"] {
		case "reasoning":
			gotSeq = append(gotSeq, fmt.Sprintf("reasoning:%v", item["encrypted_content"]))
		case "message":
			gotSeq = append(gotSeq, fmt.Sprintf("message:%v", item["phase"]))
		case "function_call":
			gotSeq = append(gotSeq, fmt.Sprintf("function_call:%v", item["call_id"]))
		case "function_call_output":
			gotSeq = append(gotSeq, fmt.Sprintf("function_call_output:%v", item["call_id"]))
		default:
			gotSeq = append(gotSeq, fmt.Sprintf("%v", item["role"]))
		}
	}
	if strings.Join(gotSeq, ",") != strings.Join(wantSeq, ",") {
		t.Fatalf("step 2 replayed input order mismatch:\n got: %v\nwant: %v", gotSeq, wantSeq)
	}

	wantEndPhases := []string{
		"commentary:Reading a.txt first.",
		"commentary:Both files read.",
		"final_answer:a=alpha, b=beta",
	}
	if strings.Join(textEndPhases, "|") != strings.Join(wantEndPhases, "|") {
		t.Fatalf("EngineTextEnd phases mismatch:\n got: %v\nwant: %v", textEndPhases, wantEndPhases)
	}
	lastAsst := finalMsgs[len(finalMsgs)-1]
	if len(lastAsst.Content) != 2 || lastAsst.Content[0].Phase != "commentary" || lastAsst.Content[1].Phase != "final_answer" {
		t.Fatalf("expected final assistant turn to retain separate commentary and final_answer blocks, got %+v", lastAsst.Content)
	}
}

func TestOpenAIResponsesStrictFalseParallelToolsAndFreeformApplyPatch(t *testing.T) {
	ws := t.TempDir()
	orig := "package demo\n\nconst pattern = `\"hello\"\\n`\n"
	if err := os.WriteFile(filepath.Join(ws, "demo.go"), []byte(orig), 0o644); err != nil {
		t.Fatal(err)
	}

	rawPatch := "*** Begin Patch\n*** Update File: demo.go\n@@\n-const pattern = `\"hello\"\\n`\n+const pattern = `\"world\"\\n`\n*** End Patch"
	patchJSON, _ := json.Marshal(rawPatch)
	step1SSE := strings.Join([]string{
		`data: {"type":"response.output_item.added","item":{"id":"ct_1","type":"custom_tool_call","call_id":"patch_1","name":"apply_patch"}}`,
		fmt.Sprintf(`data: {"type":"response.custom_tool_call_input.delta","item_id":"ct_1","delta":%s}`, patchJSON),
		`data: {"type":"response.output_item.done","item":{"id":"ct_1","type":"custom_tool_call","call_id":"patch_1","name":"apply_patch"}}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":40,"output_tokens":15}}}`,
	}, "\n\n") + "\n\n"
	step2SSE := "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m2\",\"delta\":\"Patched.\"}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":60,\"output_tokens\":5}}}\n\n"

	client := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-6-astra",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) { return okSSEResponse(step1SSE) },
			func(int) (*http.Response, error) { return okSSEResponse(step2SSE) },
		},
	}

	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_freeform_patch",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-6-astra",
		Effort:      "high",
		UserPrompt:  "Update pattern in demo.go",
	}); err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}

	gotBytes, err := os.ReadFile(filepath.Join(ws, "demo.go"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(gotBytes), `const pattern = "\"world\"\\n"`) && !strings.Contains(string(gotBytes), "`\"world\"\\n`") {
		t.Fatalf("expected freeform custom apply_patch to update demo.go, got:\n%s", string(gotBytes))
	}

	var req1 map[string]any
	if err := json.Unmarshal(client.bodies[0], &req1); err != nil {
		t.Fatal(err)
	}
	if req1["parallel_tool_calls"] != true {
		t.Fatalf("expected parallel_tool_calls=true on Responses API, got %v", req1["parallel_tool_calls"])
	}
	tools, _ := req1["tools"].([]any)
	sawCustomPatch := false
	for _, rawTool := range tools {
		tm, _ := rawTool.(map[string]any)
		if tm["name"] == "apply_patch" {
			if tm["type"] != "custom" {
				t.Fatalf("expected official GPT-6 apply_patch to use type=custom, got %+v", tm)
			}
			sawCustomPatch = true
			continue
		}
		if tm["type"] != "function" || tm["strict"] != false {
			t.Fatalf("expected function tool %v to explicitly set strict=false, got %+v", tm["name"], tm)
		}
	}
	if !sawCustomPatch {
		t.Fatal("expected apply_patch custom tool declaration")
	}

	// Step 2 must replay the custom_tool_call + custom_tool_call_output pair cleanly.
	var req2 struct {
		Input []map[string]any `json:"input"`
	}
	if err := json.Unmarshal(client.bodies[1], &req2); err != nil {
		t.Fatal(err)
	}
	sawCustomCall, sawCustomOut := false, false
	for _, item := range req2.Input {
		if item["type"] == "custom_tool_call" && item["call_id"] == "patch_1" && item["input"] == rawPatch {
			sawCustomCall = true
		}
		if item["type"] == "custom_tool_call_output" && item["call_id"] == "patch_1" {
			sawCustomOut = true
		}
	}
	if !sawCustomCall || !sawCustomOut {
		t.Fatalf("expected custom_tool_call + custom_tool_call_output replay, got %+v", req2.Input)
	}

	// Third-party relay & o4-mini must stay on standard function apply_patch (with strict=false).
	drv := newOpenAIDriver(true)
	for _, target := range []llm.StreamTarget{
		{ProviderID: "relay", ModelID: "gpt-6-astra", BaseURL: "https://relay.example.com/v1", Protocol: llm.ProtocolOpenAIResponses},
		{ProviderID: "openai", ModelID: "o4-mini", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAIResponses},
	} {
		built, err := drv.BuildRequest(ModelRequest{
			Target:   target,
			Tools:    []ToolSpec{{Name: "apply_patch", Description: "patch", Parameters: map[string]any{"type": "object"}}},
			Messages: []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var payload map[string]any
		_ = json.Unmarshal(built.Body, &payload)
		firstTool := payload["tools"].([]any)[0].(map[string]any)
		if firstTool["type"] != "function" || firstTool["strict"] != false {
			t.Fatalf("%s (%s): expected function strict=false fallback, got %+v", target.ModelID, target.BaseURL, firstTool)
		}
	}
}

func TestOpenAIChatDeveloperRoleAndBakedEffortSuppression(t *testing.T) {
	chatDrv := newOpenAIDriver(false)
	respDrv := newOpenAIDriver(true)

	// Official OpenAI Chat Completions with GPT-6 reasoning model uses role="developer".
	reqOfficial, err := chatDrv.BuildRequest(ModelRequest{
		Target:   llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-6-astra", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAI},
		System:   "Follow engineering constraints.",
		Effort:   "high",
		Messages: []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "hi"}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var officialBody map[string]any
	_ = json.Unmarshal(reqOfficial.Body, &officialBody)
	firstMsg := officialBody["messages"].([]any)[0].(map[string]any)
	if firstMsg["role"] != "developer" {
		t.Fatalf("expected official OpenAI reasoning chat request to use role=developer, got %+v", firstMsg)
	}

	// Third-party relay & gpt-4o stay on role="system".
	for _, target := range []llm.StreamTarget{
		{ProviderID: "relay", ModelID: "gpt-6-astra", BaseURL: "https://relay.example.com/v1", Protocol: llm.ProtocolOpenAI},
		{ProviderID: "openai", ModelID: "gpt-4o", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAI},
	} {
		req, err := chatDrv.BuildRequest(ModelRequest{
			Target:   target,
			System:   "Follow engineering constraints.",
			Messages: []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var body map[string]any
		_ = json.Unmarshal(req.Body, &body)
		if role := body["messages"].([]any)[0].(map[string]any)["role"]; role != "system" {
			t.Fatalf("%s (%s): expected role=system, got %v", target.ModelID, target.BaseURL, role)
		}
	}

	// Proxy-baked effort suffix with nil Variants suppresses duplicate reasoning.effort.
	bakedTarget := llm.StreamTarget{
		ProviderID: "proxy",
		ModelID:    "gpt-6-xhigh",
		BaseURL:    "https://proxy.example.com/v1",
		Protocol:   llm.ProtocolOpenAIResponses,
	}
	bakedReq, err := respDrv.BuildRequest(ModelRequest{
		Target:   bakedTarget,
		Effort:   "high",
		Messages: []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "hi"}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var bakedBody map[string]any
	_ = json.Unmarshal(bakedReq.Body, &bakedBody)
	if _, hasReasoning := bakedBody["reasoning"]; hasReasoning {
		t.Fatalf("expected proxy-baked model gpt-6-xhigh to omit duplicate reasoning.effort, got %+v", bakedBody["reasoning"])
	}
	if eff := summarizeEffortForTarget(bakedTarget); eff != "" {
		t.Fatalf("expected summarizeEffortForTarget for baked alias to be empty, got %q", eff)
	}
	if eff := summarizeEffortForTarget(llm.StreamTarget{ModelID: "gpt-6-astra", Protocol: llm.ProtocolOpenAIResponses}); eff != "medium" {
		t.Fatalf("expected GPT-6 summarization effort to be medium, got %q", eff)
	}
}

func TestOpenAIResponsesPreservesSignedThinkingOnPruneAndRecovery(t *testing.T) {
	before := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Turn 1"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "c1", Name: "read", Input: json.RawMessage(`{"filePath":"a.go"}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "c1", Text: strings.Repeat("line\n", 500)}}},
		{Role: RoleAssistant, Content: []ContentBlock{
			{Type: ContentThinking, Text: "reasoned", Signature: "enc_valid_sig"},
			{Type: ContentText, Text: "Done turn 1", Phase: "final_answer"},
		}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Turn 2"}}},
	}
	after := append([]Message(nil), before...)
	after[2] = Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "c1", Text: "[tool output pruned]"}}}

	// OpenAI Responses policy preserves signed encrypted_content; Anthropic policy strips it.
	keptOpenAI := stripPrefixInvalidatedHistoricalThinkingWithPolicy(before, after, true)
	if len(keptOpenAI[3].Content) != 2 || keptOpenAI[3].Content[0].Type != ContentThinking || keptOpenAI[3].Content[0].Signature != "enc_valid_sig" {
		t.Fatalf("expected OpenAI Responses prune policy to preserve signed thinking, got %+v", keptOpenAI[3].Content)
	}
	strippedAnthropic := stripPrefixInvalidatedHistoricalThinkingWithPolicy(before, after, false)
	if len(strippedAnthropic[3].Content) != 1 || strippedAnthropic[3].Content[0].Type != ContentText {
		t.Fatalf("expected non-Responses prune policy to strip prefix-invalidated thinking, got %+v", strippedAnthropic[3].Content)
	}

	// End-to-end encrypted_content error recovery must keep reasoning.effort enabled on OpenAI Responses.
	client := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-6-astra",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) {
				return nil, &llm.StreamHTTPError{StatusCode: http.StatusBadRequest, Message: "invalid encrypted_content in reasoning item"}
			},
			func(int) (*http.Response, error) {
				return okSSEResponse("data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"delta\":\"recovered\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":20,\"output_tokens\":5}}}\n\n")
			},
		},
	}
	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_enc_recover",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-6-astra",
		Effort:      "xhigh",
		History: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Previous turn"}}},
			{Role: RoleAssistant, Content: []ContentBlock{
				{Type: ContentThinking, Signature: "enc_corrupt"},
				{Type: ContentToolUse, ID: "t1", Name: "read", Input: json.RawMessage(`{"filePath":"x.go"}`)},
			}},
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "t1", Text: "1: ok"}}},
		},
		UserPrompt: "Continue",
	}); err != nil {
		t.Fatalf("expected encrypted_content recovery to succeed, got %v", err)
	}
	if len(client.bodies) != 2 {
		t.Fatalf("expected 2 requests (initial + recovered), got %d", len(client.bodies))
	}
	var retried map[string]any
	_ = json.Unmarshal(client.bodies[1], &retried)
	rMap, _ := retried["reasoning"].(map[string]any)
	if rMap["effort"] != "xhigh" {
		t.Fatalf("expected OpenAI Responses signature recovery to keep reasoning.effort=xhigh, got %+v", retried["reasoning"])
	}
}

func TestOpenAIReasoningPromptGuidanceAndDistantReadDedup(t *testing.T) {
	eng := NewDefaultEngine(&captureResponsesClient{})
	ws := t.TempDir()

	gptPrompt, _ := eng.assembleSystemPrompt(TurnRequest{WorktreeDir: ws}, "", "", "build", nil, llm.StreamTarget{ModelID: "gpt-6-astra"})
	if !strings.Contains(gptPrompt, "<openai_coding_guidance>") {
		t.Fatalf("expected GPT-6 system prompt to include <openai_coding_guidance>, got:\n%s", gptPrompt)
	}
	for _, nonTarget := range []string{"claude-sonnet-4-6", "gemini-3-pro", "deepseek-v3.2", "gpt-4o", ""} {
		p, _ := eng.assembleSystemPrompt(TurnRequest{WorktreeDir: ws}, "", "", "build", nil, llm.StreamTarget{ModelID: nonTarget})
		if strings.Contains(p, "<openai_coding_guidance>") {
			t.Fatalf("model %q must not receive <openai_coding_guidance>", nonTarget)
		}
	}

	// Distant read beyond unchangedReadRecencyWindowMsgs should return fresh lines on the first try.
	var src strings.Builder
	for i := 1; i <= 40; i++ {
		fmt.Fprintf(&src, "func Item%02d() string { return \"payload-%02d\" }\n", i, i)
	}
	filePath := filepath.Join(ws, "items.go")
	if err := os.WriteFile(filePath, []byte(src.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	rTool := &readTool{}
	readArgs := json.RawMessage(`{"filePath":"items.go"}`)
	initialOut, err := rTool.Execute(context.Background(), ToolContext{WorktreeDir: ws, FileRevisions: NewFileRevisionTracker()}, readArgs)
	if err != nil {
		t.Fatal(err)
	}
	visible := []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "r0", Name: "read", Input: readArgs}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "r0", Text: initialOut.Output}}},
	}
	// Pad with >= unchangedReadRecencyWindowMsgs intervening messages.
	for i := 0; i < unchangedReadRecencyWindowMsgs; i++ {
		role := RoleAssistant
		if i%2 == 1 {
			role = RoleUser
		}
		visible = append(visible, Message{Role: role, Content: []ContentBlock{{Type: ContentText, Text: fmt.Sprintf("step %d", i)}}})
	}
	reRead, err := rTool.Execute(context.Background(), ToolContext{
		WorktreeDir:     ws,
		VisibleMessages: visible,
		FileRevisions:   NewFileRevisionTracker(),
	}, readArgs)
	if err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(reRead.Output, unchangedReadNoticePrefix) || !strings.Contains(reRead.Output, "func Item20()") {
		t.Fatalf("expected distant re-read beyond recency window to deliver fresh lines, got: %q", reRead.Output)
	}
}

func TestOpenAIResponsesEncryptedContentRecoveryPreservesStructuredTools(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "b.go"), []byte("package b\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	client := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-6-astra",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) {
				return nil, &llm.StreamHTTPError{StatusCode: http.StatusBadRequest, Message: "invalid encrypted_content in reasoning item"}
			},
			func(int) (*http.Response, error) {
				// Step 1 retry executes a real tool call so Step 2 must also preserve structured tool items.
				return okSSEResponse(strings.Join([]string{
					`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_2","call_id":"t2","name":"read","arguments":"{\"filePath\":\"b.go\"}"}}`,
					`data: {"type":"response.completed","response":{"usage":{"input_tokens":30,"output_tokens":10}}}`,
				}, "\n\n") + "\n\n")
			},
			func(int) (*http.Response, error) {
				return okSSEResponse("data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m2\",\"delta\":\"all good\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":40,\"output_tokens\":5}}}\n\n")
			},
		},
	}
	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_enc_structured",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-6-astra",
		Effort:      "high",
		History: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Previous turn"}}},
			{Role: RoleAssistant, Content: []ContentBlock{
				{Type: ContentThinking, Signature: "enc_corrupt"},
				{Type: ContentToolUse, ID: "t1", Name: "read", Input: json.RawMessage(`{"filePath":"b.go"}`)},
			}},
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "t1", Text: "1: package b"}}},
		},
		UserPrompt: "Verify b.go",
	}); err != nil {
		t.Fatalf("expected structured recovery turn to succeed, got %v", err)
	}
	if len(client.bodies) != 3 {
		t.Fatalf("expected 3 requests (initial fail + retry step 1 + step 2), got %d", len(client.bodies))
	}
	for idx := 1; idx <= 2; idx++ {
		raw := string(client.bodies[idx])
		if strings.Contains(raw, "<completed_tool_steps>") {
			t.Fatalf("request %d must not fold OpenAI Responses tools into <completed_tool_steps>: %s", idx, raw)
		}
		if !strings.Contains(raw, `"type":"function_call"`) || !strings.Contains(raw, `"type":"function_call_output"`) {
			t.Fatalf("request %d must preserve structured function_call/function_call_output: %s", idx, raw)
		}
	}
}

func TestReviewFixesBlockOrderResource404BakedEffortAndModelSwitch(t *testing.T) {
	// 1. Monotonic blockOrder metadata emitted without duplicate EngineTextEnd,
	//    and unknown EventTextEnd BlockIndex does not hijack activeText.
	sse := strings.Join([]string{
		`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
		`data: {"type":"response.output_text.delta","item_id":"m1","output_index":0,"delta":"first"}`,
		`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
		`data: {"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc1","call_id":"c1","name":"read","arguments":"{\"filePath\":\"a.txt\"}"}}`,
		`data: {"type":"response.output_item.added","output_index":2,"item":{"type":"message","id":"m2","phase":"commentary"}}`,
		`data: {"type":"response.output_text.delta","item_id":"m2","output_index":2,"delta":"second"}`,
		`data: {"type":"response.output_item.done","output_index":2,"item":{"type":"message","id":"m2","phase":"commentary"}}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":5}}}`,
	}, "\n\n") + "\n\n"
	var textOrders []int
	nextID := 0
	res, err := collectStepStream(context.Background(), func() {}, newOpenAIDriver(true), io.NopCloser(strings.NewReader(sse)), llm.StreamTarget{Protocol: llm.ProtocolOpenAIResponses}, 1, func(prefix string) string {
		nextID++
		return fmt.Sprintf("%s_%d", prefix, nextID)
	}, func(evt EngineEvent) {
		if evt.Kind == EngineTextEnd {
			ord, _ := evt.Metadata["blockOrder"].(int)
			textOrders = append(textOrders, ord)
		}
	})
	if err != nil {
		t.Fatalf("collectStepStream failed: %v", err)
	}
	if len(textOrders) != 2 || textOrders[0] != 1 || textOrders[1] != 3 {
		t.Fatalf("expected text blockOrders [1 3] without duplicate EngineTextEnd, got %v", textOrders)
	}
	if len(res.toolCalls) != 1 || res.toolCalls[0].BlockOrder != 2 {
		t.Fatalf("expected tool call blockOrder=2, got %+v", res.toolCalls)
	}

	// 2. Resource-level 404s must not trigger promoted endpoint downgrade.
	if isUnsupportedPromotedProtocolEndpoint(llm.ProtocolOpenAIResponses, &llm.StreamHTTPError{
		StatusCode: http.StatusNotFound,
		Message:    "Item with id 'rs_abc' not found. Items are not persisted when store is false.",
	}) {
		t.Fatal("resource-level item 404 must not mark /v1/responses unsupported")
	}
	if isUnsupportedPromotedProtocolEndpoint(llm.ProtocolOpenAIResponses, &llm.StreamHTTPError{
		StatusCode: http.StatusNotFound,
		Message:    "The model 'gpt-9' does not exist (model_not_found)",
	}) {
		t.Fatal("model_not_found 404 must not mark /v1/responses unsupported")
	}
	if !isUnsupportedPromotedProtocolEndpoint(llm.ProtocolOpenAIResponses, &llm.StreamHTTPError{
		StatusCode: http.StatusNotFound,
		Message:    "404 page not found",
	}) {
		t.Fatal("route-level 404 should mark /v1/responses unsupported")
	}

	// 3. Baked-effort suffix exemptions (real -max models, official hosts) and gpt-5*-chat non-reasoning exclusion.
	for _, tc := range []struct {
		name   string
		target llm.StreamTarget
		want   string
	}{
		{"codex-max on proxy keeps effort", llm.StreamTarget{ModelID: "gpt-5.1-codex-max", BaseURL: "https://proxy.example.com/v1"}, "high"},
		{"qwen-max on proxy keeps effort", llm.StreamTarget{ModelID: "qwen3-max", BaseURL: "https://proxy.example.com/v1"}, "high"},
		{"official OpenAI keeps effort", llm.StreamTarget{ModelID: "gpt-6-max", BaseURL: "https://api.openai.com/v1"}, "high"},
		{"proxy baked alias omits effort", llm.StreamTarget{ModelID: "gpt-6-xhigh", BaseURL: "https://proxy.example.com/v1"}, ""},
		{"gpt-5-chat-latest omits effort", llm.StreamTarget{ModelID: "gpt-5-chat-latest", BaseURL: "https://api.openai.com/v1"}, ""},
	} {
		got := openaiReasoningEffort(ModelRequest{Target: tc.target, Effort: "high"})
		if got != tc.want {
			t.Fatalf("%s: openaiReasoningEffort = %q, want %q", tc.name, got, tc.want)
		}
	}
	if supportsFreeformApplyPatch(llm.StreamTarget{ModelID: "gpt-5-chat-latest", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAIResponses}) {
		t.Fatal("gpt-5-chat-latest must not enable freeform apply_patch")
	}

	// 4. Model switch strips thinking, text phase, and tool thoughtSignature.
	switched := stripThinkingBlocksForModelSwitch([]Message{
		{Role: RoleAssistant, Content: []ContentBlock{
			{Type: ContentThinking, Text: "t", Signature: "enc_1"},
			{Type: ContentText, Text: "hi", Phase: "commentary"},
			{Type: ContentToolUse, ID: "c1", Name: "read", Input: json.RawMessage(`{}`), Signature: "gem_sig"},
		}},
	})
	if len(switched) != 1 || len(switched[0].Content) != 2 {
		t.Fatalf("expected thinking removed and text+tool kept, got %+v", switched)
	}
	if switched[0].Content[0].Phase != "" || switched[0].Content[1].Signature != "" {
		t.Fatalf("expected phase and tool signature cleared on model switch, got %+v", switched[0].Content)
	}
}

func TestReviewBatch2TruncatedCustomToolDeltaWithoutItemIDAndReasoningBackfill(t *testing.T) {
	// 1. Truncated non-empty custom_tool_call on response.incomplete must be dropped as EventTruncatedTool.
	truncSSE := strings.Join([]string{
		`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"custom_tool_call","id":"ct_1","call_id":"call_trunc","name":"apply_patch"}}`,
		`data: {"type":"response.custom_tool_call_input.delta","item_id":"ct_1","delta":"*** Begin Patch\n*** Update File: a.go\n@@\n-old"}`,
		`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","id":"ct_1","call_id":"call_trunc","name":"apply_patch","status":"incomplete","input":"*** Begin Patch\n*** Update File: a.go\n@@\n-old"}}`,
		`data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"custom_tool_call","id":"ct_1","call_id":"call_trunc","name":"apply_patch","status":"incomplete","input":"*** Begin Patch\n*** Update File: a.go\n@@\n-old"}]}}`,
	}, "\n\n") + "\n\n"
	truncRes, err := collectStepStream(context.Background(), func() {}, newOpenAIDriver(true), io.NopCloser(strings.NewReader(truncSSE)), llm.StreamTarget{Protocol: llm.ProtocolOpenAIResponses}, 1, func(p string) string { return p + "_1" }, func(EngineEvent) {})
	if err != nil {
		t.Fatalf("collectStepStream truncated custom tool failed: %v", err)
	}
	if !truncRes.droppedTruncatedTool || len(truncRes.toolCalls) != 0 {
		t.Fatalf("expected truncated custom_tool_call to be dropped without execution, got dropped=%v calls=%+v", truncRes.droppedTruncatedTool, truncRes.toolCalls)
	}

	// 2. output_text.delta omitting item_id still preserves phase per message item, and
	//    response.completed reasoning backfill updates existing block 1 without duplicating summary or order.
	gatewaySSE := strings.Join([]string{
		`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1"}}`,
		`data: {"type":"response.reasoning_summary_text.delta","delta":"Plan step 1"}`,
		`data: {"type":"response.output_item.added","output_index":1,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
		`data: {"type":"response.output_text.delta","delta":"Checking."}`,
		`data: {"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
		`data: {"type":"response.output_item.added","output_index":2,"item":{"type":"message","id":"m2","phase":"final_answer"}}`,
		`data: {"type":"response.output_text.delta","delta":"All done."}`,
		`data: {"type":"response.output_item.done","output_index":2,"item":{"type":"message","id":"m2","phase":"final_answer"}}`,
		`data: {"type":"response.completed","response":{"output":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Plan step 1"}],"encrypted_content":"enc_late_1"},{"type":"message","id":"m1","phase":"commentary","content":[{"type":"output_text","text":"Checking."}]},{"type":"message","id":"m2","phase":"final_answer","content":[{"type":"output_text","text":"All done."}]}],"usage":{"input_tokens":20,"output_tokens":10}}}`,
	}, "\n\n") + "\n\n"
	n := 0
	gwRes, err := collectStepStream(context.Background(), func() {}, newOpenAIDriver(true), io.NopCloser(strings.NewReader(gatewaySSE)), llm.StreamTarget{Protocol: llm.ProtocolOpenAIResponses}, 1, func(p string) string {
		n++
		return fmt.Sprintf("%s_%d", p, n)
	}, func(EngineEvent) {})
	if err != nil {
		t.Fatalf("collectStepStream gateway SSE failed: %v", err)
	}
	if len(gwRes.asstBlocks) != 3 {
		t.Fatalf("expected exactly 3 blocks [thinking, commentary, final_answer] without duplicate reasoning, got %+v", gwRes.asstBlocks)
	}
	if gwRes.asstBlocks[0].Type != ContentThinking || gwRes.asstBlocks[0].Text != "Plan step 1" || gwRes.asstBlocks[0].Signature != "enc_late_1" {
		t.Fatalf("expected reasoning block 0 updated in place with signature and no duplicate summary, got %+v", gwRes.asstBlocks[0])
	}
	if gwRes.asstBlocks[1].Type != ContentText || gwRes.asstBlocks[1].Phase != "commentary" || gwRes.asstBlocks[2].Type != ContentText || gwRes.asstBlocks[2].Phase != "final_answer" {
		t.Fatalf("expected item_id-less deltas to preserve phases [commentary, final_answer], got %+v", gwRes.asstBlocks[1:])
	}

	// 3. emitSteerAbortedTool preserves blockOrder; :thinking alias suppresses effort on proxies.
	var abortedEvt EngineEvent
	out := emitSteerAbortedTool(1, ToolCall{ID: "c1", Name: "bash", Input: json.RawMessage(`{"command":"ls"}`), BlockOrder: 3}, "prt_1", "aborted", true, func(evt EngineEvent) {
		abortedEvt = evt
	})
	if abortedEvt.Metadata["blockOrder"] != 3 || out.Metadata["blockOrder"] != 3 {
		t.Fatalf("expected emitSteerAbortedTool to preserve blockOrder=3, got evt=%+v out=%+v", abortedEvt.Metadata, out.Metadata)
	}
	if got := openaiReasoningEffort(ModelRequest{Target: llm.StreamTarget{ModelID: "claude-opus:thinking", BaseURL: "https://proxy.example.com/v1"}, Effort: "high"}); got != "" {
		t.Fatalf("expected :thinking proxy alias to omit effort, got %q", got)
	}
	if got := openaiReasoningEffort(ModelRequest{Target: llm.StreamTarget{ModelID: "gpt-6-max", BaseURL: "https://us.api.openai.com/v1"}, Effort: "high"}); got != "high" {
		t.Fatalf("expected us.api.openai.com official host to keep effort, got %q", got)
	}
}
