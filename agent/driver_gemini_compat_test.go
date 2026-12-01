package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestOpenAIChatSSEParallelToolCallsWithoutIndexAndThoughtSignature(t *testing.T) {
	drv := newOpenAIDriver(false)

	// 1. Parallel tool calls with repeated index:0 and distinct IDs + Gemini extra_content thought_signature.
	sseRepeatedIdx := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"filePath\":\"a.go\"}"},"extra_content":{"google":{"thought_signature":"sig_gem_1"}}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"read","arguments":"{\"filePath\":\"b.go\"}"}}]}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "\n") + "\n"

	var got []ToolCall
	if err := drv.ParseSSE(context.Background(), strings.NewReader(sseRepeatedIdx), func(se StreamEvent) {
		if se.Kind == EventToolCallReady && se.ToolCall != nil {
			got = append(got, *se.ToolCall)
		}
	}); err != nil {
		t.Fatalf("ParseSSE repeated index failed: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("expected 2 distinct tool calls, got %d: %+v", len(got), got)
	}
	if got[0].ID != "call_1" || got[0].Name != "read" || got[0].Signature != "sig_gem_1" || string(got[0].Input) != `{"filePath":"a.go"}` {
		t.Fatalf("unexpected first call: %+v", got[0])
	}
	if got[1].ID != "call_2" || got[1].Name != "read" || string(got[1].Input) != `{"filePath":"b.go"}` {
		t.Fatalf("unexpected second call: %+v", got[1])
	}

	// 2. Parallel tool calls omitting BOTH index and id across chunks preserve arrival order and synthesize unique IDs.
	sseNoIndexNoID := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"type":"function","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}},{"type":"function","function":{"name":"read","arguments":"{\"filePath\":\"a.go\"}"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"type":"function","function":{"name":"read","arguments":"{\"filePath\":\"b.go\"}"}}]}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "\n") + "\n"

	got = nil
	if err := drv.ParseSSE(context.Background(), strings.NewReader(sseNoIndexNoID), func(se StreamEvent) {
		if se.Kind == EventToolCallReady && se.ToolCall != nil {
			got = append(got, *se.ToolCall)
		}
	}); err != nil {
		t.Fatalf("ParseSSE omitted index/id failed: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("expected 3 tool calls in arrival order, got %d: %+v", len(got), got)
	}
	if got[0].Name != "glob" || got[1].Name != "read" || got[2].Name != "read" {
		t.Fatalf("arrival order was corrupted: %+v", got)
	}
	if got[0].ID == "" || got[1].ID == "" || got[2].ID == "" || got[0].ID == got[1].ID || got[1].ID == got[2].ID {
		t.Fatalf("expected unique synthesized IDs for omitted-id Gemini tool calls, got %+v", got)
	}

	// 3. Rejection: missing tool name or corrupt JSON must still fail with ErrIncompleteStream.
	sseMissingName := strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_bad","function":{"arguments":"{}"}}]}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	}, "\n") + "\n"
	if err := drv.ParseSSE(context.Background(), strings.NewReader(sseMissingName), func(StreamEvent) {}); !IsIncompleteStreamError(err) {
		t.Fatalf("expected ErrIncompleteStream for missing tool name, got: %v", err)
	}
}

func TestOpenAIChatRequestReplaysGeminiThoughtSignatureAndGuardsNonGemini(t *testing.T) {
	drv := newOpenAIDriver(false)
	signedMsgs := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "read files"}}},
		{Role: RoleAssistant, Content: []ContentBlock{
			{Type: ContentToolUse, ID: "c1", Name: "read", Input: json.RawMessage(`{"filePath":"a.go"}`), Signature: "sig_real_1"},
			{Type: ContentToolUse, ID: "c2", Name: "read", Input: json.RawMessage(`{"filePath":"b.go"}`)},
		}},
		{Role: RoleUser, Content: []ContentBlock{
			{Type: ContentToolResult, ToolUseID: "c1", Text: "ok a"},
			{Type: ContentToolResult, ToolUseID: "c2", Text: "ok b"},
		}},
	}

	// 1. Gemini OpenAI-compat replays real thought_signature under extra_content.google.thought_signature.
	reqSigned, err := drv.BuildRequest(ModelRequest{
		SessionID: "ses_oai_gem_sig",
		Target: llm.StreamTarget{
			ProviderID: "subapi",
			ModelID:    "gemini-4-neon-high",
			BaseURL:    "http://127.0.0.1:5431/v1",
			Protocol:   llm.ProtocolOpenAI,
		},
		Messages: signedMsgs,
	})
	if err != nil {
		t.Fatalf("BuildRequest failed: %v", err)
	}
	if !strings.Contains(string(reqSigned.Body), `"extra_content":{"google":{"thought_signature":"sig_real_1"}}`) {
		t.Fatalf("expected extra_content.google.thought_signature replay, got: %s", reqSigned.Body)
	}

	// 2. Unsigned history targeting Gemini thinking model injects synthetic validator sentinel ONLY on first tool call.
	unsignedMsgs := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "read files"}}},
		{Role: RoleAssistant, Content: []ContentBlock{
			{Type: ContentThinking, Text: "checking files"},
			{Type: ContentToolUse, ID: "c1", Name: "read", Input: json.RawMessage(`{"filePath":"a.go"}`)},
			{Type: ContentToolUse, ID: "c2", Name: "read", Input: json.RawMessage(`{"filePath":"b.go"}`)},
		}},
		{Role: RoleUser, Content: []ContentBlock{
			{Type: ContentToolResult, ToolUseID: "c1", Text: "ok a"},
			{Type: ContentToolResult, ToolUseID: "c2", Text: "ok b"},
		}},
	}
	reqUnsigned, err := drv.BuildRequest(ModelRequest{
		SessionID: "ses_oai_gem_unsig",
		Target: llm.StreamTarget{
			ProviderID: "google",
			ModelID:    "gemini-4-neon",
			BaseURL:    "https://generativelanguage.googleapis.com/v1beta/openai",
			Protocol:   llm.ProtocolOpenAI,
		},
		Messages: unsignedMsgs,
	})
	if err != nil {
		t.Fatalf("BuildRequest unsigned failed: %v", err)
	}
	if count := strings.Count(string(reqUnsigned.Body), geminiSyntheticThoughtSignature); count != 1 {
		t.Fatalf("expected synthetic thought_signature once on first tool call, got count=%d body=%s", count, reqUnsigned.Body)
	}
	if strings.Contains(string(reqUnsigned.Body), `"reasoning_content"`) {
		t.Fatalf("official google openai-compat must not inject reasoning_content: %s", reqUnsigned.Body)
	}

	// 3. Rejections: strict OpenAI / Codex / DeepSeek / legacy Gemini 2.0 must never receive extra_content.
	for _, tc := range []struct {
		name   string
		target llm.StreamTarget
		msgs   []Message
	}{
		{
			name:   "openai gpt-5 with prior gemini signature",
			target: llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-5", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAI},
			msgs:   signedMsgs,
		},
		{
			name:   "deepseek official with prior gemini signature",
			target: llm.StreamTarget{ProviderID: "deepseek", ModelID: "deepseek-reasoner", BaseURL: "https://api.deepseek.com/v1", Protocol: llm.ProtocolOpenAI},
			msgs:   signedMsgs,
		},
		{
			name:   "subapi claude unsigned",
			target: llm.StreamTarget{ProviderID: "subapi", ModelID: "claude-opus-4-6", BaseURL: "http://127.0.0.1:5431/v1", Protocol: llm.ProtocolOpenAI},
			msgs:   unsignedMsgs,
		},
		{
			name:   "legacy gemini-2.0-flash unsigned",
			target: llm.StreamTarget{ProviderID: "google", ModelID: "gemini-2.0-flash", BaseURL: "https://generativelanguage.googleapis.com/v1beta/openai", Protocol: llm.ProtocolOpenAI},
			msgs:   unsignedMsgs,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req, err := drv.BuildRequest(ModelRequest{SessionID: "ses_guard", Target: tc.target, Messages: tc.msgs})
			if err != nil {
				t.Fatalf("BuildRequest failed: %v", err)
			}
			if strings.Contains(string(req.Body), `"extra_content"`) {
				t.Fatalf("must not emit extra_content for %s: %s", tc.name, req.Body)
			}
		})
	}
}

func TestGeminiDriverSanitizesToolSchemasAndPreservesNativeFunctionCallIDs(t *testing.T) {
	drv := newGeminiDriver()
	patchTool := &applyPatchTool{}
	compTool := &hoxiComputerTool{}
	todoTool := &todoReadTool{}
	mcpTool := &mcpCallTool{}
	dataTool := &hoxiDataProfileTool{}

	patchParams := patchTool.Parameters()
	req, err := drv.BuildRequest(ModelRequest{
		SessionID: "ses_gem_schemas",
		Target: llm.StreamTarget{
			ProviderID: "google",
			ModelID:    "gemini-4-neon",
			BaseURL:    "https://generativelanguage.googleapis.com/v1beta/models",
			Protocol:   llm.ProtocolGoogle,
		},
		Messages: []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "go"}}}},
		Tools: []ToolSpec{
			{Name: patchTool.Name(), Description: patchTool.Description(), Parameters: patchParams},
			{Name: compTool.Name(), Description: compTool.Description(), Parameters: compTool.Parameters()},
			{Name: todoTool.Name(), Description: todoTool.Description(), Parameters: todoTool.Parameters()},
			{Name: mcpTool.Name(), Description: mcpTool.Description(), Parameters: mcpTool.Parameters()},
			{Name: dataTool.Name(), Description: dataTool.Description(), Parameters: dataTool.Parameters()},
		},
	})
	if err != nil {
		t.Fatalf("BuildRequest failed: %v", err)
	}
	// Caller's original map must not be mutated.
	if _, ok := patchParams["additionalProperties"]; !ok {
		t.Fatal("sanitizeGeminiParametersSchema mutated caller's apply_patch schema map")
	}

	var payload struct {
		Tools []struct {
			Decls []map[string]any `json:"functionDeclarations"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(req.Body, &payload); err != nil {
		t.Fatal(err)
	}
	byName := make(map[string]map[string]any)
	for _, d := range payload.Tools[0].Decls {
		name, _ := d["name"].(string)
		byName[name] = d
	}

	// apply_patch and hoxi_computer use sanitized parameters without additionalProperties.
	for _, name := range []string{"apply_patch", "hoxi_computer"} {
		d := byName[name]
		raw, _ := json.Marshal(d["parameters"])
		if d["parameters"] == nil || strings.Contains(string(raw), `"additionalProperties"`) {
			t.Fatalf("%s should emit sanitized parameters without additionalProperties, got: %s", name, raw)
		}
	}
	// todoread has empty properties and must omit parameters completely.
	if _, hasParams := byName["todoread"]["parameters"]; hasParams {
		t.Fatalf("todoread must omit empty parameters object: %+v", byName["todoread"])
	}
	if _, hasJSON := byName["todoread"]["parametersJsonSchema"]; hasJSON {
		t.Fatalf("todoread must omit parametersJsonSchema: %+v", byName["todoread"])
	}
	// mcp_call_tool and hoxi_data have nested free-form object fields -> parametersJsonSchema.
	for _, name := range []string{"mcp_call_tool", "hoxi_data"} {
		d := byName[name]
		if d["parametersJsonSchema"] == nil || d["parameters"] != nil {
			t.Fatalf("%s should use parametersJsonSchema for nested free-form objects, got: %+v", name, d)
		}
	}

	// ParseSSE preserves upstream functionCall.id when present.
	sseWithID := `data: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"functionCall":{"id":"fc_native_99","name":"read","args":{"filePath":"a.go"}},"thoughtSignature":"sig_99"}]}}]}` + "\n\n"
	var parsed *ToolCall
	if err := drv.ParseSSE(context.Background(), strings.NewReader(sseWithID), func(se StreamEvent) {
		if se.Kind == EventToolCallReady {
			parsed = se.ToolCall
		}
	}); err != nil {
		t.Fatalf("ParseSSE failed: %v", err)
	}
	if parsed == nil || parsed.ID != "fc_native_99" || parsed.Signature != "sig_99" {
		t.Fatalf("expected preserved native id and signature, got %+v", parsed)
	}

	// BuildRequest echoes matching id on v1beta for native IDs, skips synthetic call_gem_* and skips Vertex/v1 endpoints.
	msgsWithIDs := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "read"}}},
		{Role: RoleAssistant, Content: []ContentBlock{
			{Type: ContentToolUse, ID: "fc_native_99", Name: "read", Input: json.RawMessage(`{"filePath":"a.go"}`), Signature: "sig_99"},
			{Type: ContentToolUse, ID: "call_gem_synth1", Name: "read", Input: json.RawMessage(`{"filePath":"b.go"}`)},
		}},
		{Role: RoleUser, Content: []ContentBlock{
			{Type: ContentToolResult, ToolUseID: "fc_native_99", Text: "a"},
			{Type: ContentToolResult, ToolUseID: "call_gem_synth1", Text: "b"},
		}},
	}
	v1betaReq, err := drv.BuildRequest(ModelRequest{
		SessionID: "ses_gem_id",
		Target:    llm.StreamTarget{ProviderID: "google", ModelID: "gemini-4-neon", BaseURL: "https://generativelanguage.googleapis.com/v1beta/models", Protocol: llm.ProtocolGoogle},
		Messages:  msgsWithIDs,
	})
	if err != nil {
		t.Fatal(err)
	}
	if count := strings.Count(string(v1betaReq.Body), `"id":"fc_native_99"`); count != 2 {
		t.Fatalf("expected matching id on both functionCall and functionResponse (count=2), got %d: %s", count, v1betaReq.Body)
	}
	if strings.Contains(string(v1betaReq.Body), `"call_gem_synth1"`) {
		t.Fatalf("synthetic call_gem_* ID must not be echoed on wire: %s", v1betaReq.Body)
	}

	vertexReq, err := drv.BuildRequest(ModelRequest{
		SessionID: "ses_gem_vertex",
		Target:    llm.StreamTarget{ProviderID: "vertex", ModelID: "gemini-2.5-pro", BaseURL: "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google/models", Protocol: llm.ProtocolGoogle},
		Messages:  msgsWithIDs,
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(vertexReq.Body), `"id":"fc_native_99"`) {
		t.Fatalf("Vertex/v1 endpoint must not emit functionCall/functionResponse id: %s", vertexReq.Body)
	}
}

func TestEnvelopePatchAnchorDisambiguationAndSelfInclude(t *testing.T) {
	const src = "function App() {\n" +
		"  createEffect(() => {\n" +
		"    initFirst();\n" +
		"  });\n" +
		"  createEffect(() => {\n" +
		"    const current = props.model;\n" +
		"    setName(current.name);\n" +
		"  });\n" +
		"}\n"

	// 1. Ambiguous anchor disambiguated by unique hunk body.
	ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: app.tsx\n@@   createEffect(() => {\n     const current = props.model;\n-    setName(current.name);\n+    setName(current.name.trim());\n*** End Patch")
	if err != nil {
		t.Fatalf("parseMultiFilePatch: %v", err)
	}
	got, err := applyPatchHunks(src, ops[0].hunks)
	if err != nil {
		t.Fatalf("expected ambiguous anchor with unique body to succeed, got: %v", err)
	}
	if !strings.Contains(got, "setName(current.name.trim());") || !strings.Contains(got, "initFirst();") {
		t.Fatalf("unexpected patched output:\n%s", got)
	}

	// 2. Anchor line repeated / modified as the first line of the hunk body.
	const envSrc = "# Full handler wall-clock deadline.\nHANDLER_TIMEOUT_MS=60000\n"
	ops2, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: .env.example\n@@ # Full handler wall-clock deadline.\n # Full handler wall-clock deadline.\n-HANDLER_TIMEOUT_MS=60000\n+HANDLER_TIMEOUT_MS=90000\n*** End Patch")
	if err != nil {
		t.Fatalf("parseMultiFilePatch anchor self-include: %v", err)
	}
	got2, err := applyPatchHunks(envSrc, ops2[0].hunks)
	if err != nil || got2 != "# Full handler wall-clock deadline.\nHANDLER_TIMEOUT_MS=90000\n" {
		t.Fatalf("expected anchor self-include patch to succeed, got=%q err=%v", got2, err)
	}

	// 3. Unified @@ -L,C +L,C @@ header inside *** Begin Patch envelope.
	ops3, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: .env.example\n@@ -1,2 +1,2 @@\n # Full handler wall-clock deadline.\n-HANDLER_TIMEOUT_MS=60000\n+HANDLER_TIMEOUT_MS=45000\n*** End Patch")
	if err != nil {
		t.Fatalf("parseMultiFilePatch unified header: %v", err)
	}
	got3, err := applyPatchHunks(envSrc, ops3[0].hunks)
	if err != nil || got3 != "# Full handler wall-clock deadline.\nHANDLER_TIMEOUT_MS=45000\n" {
		t.Fatalf("expected unified header in envelope to succeed, got=%q err=%v", got3, err)
	}

	// 4. Rejection: ambiguous anchor AND ambiguous hunk body must still fail loudly.
	const dupSrc = "createEffect(() => {\n  run();\n});\ncreateEffect(() => {\n  run();\n});\n"
	ops4, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: dup.tsx\n@@ createEffect(() => {\n-  run();\n+  runOnce();\n*** End Patch")
	if err != nil {
		t.Fatalf("parseMultiFilePatch dup: %v", err)
	}
	if _, err := applyPatchHunks(dupSrc, ops4[0].hunks); err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("expected genuinely ambiguous anchor+body to fail as ambiguous, got: %v", err)
	}
}
