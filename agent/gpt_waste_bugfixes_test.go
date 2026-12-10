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
	"sync"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

type targetScriptedStreamClient struct {
	target  llm.StreamTarget
	handler func(ctx context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error)
	mu      sync.Mutex
	calls   int
}

func (c *targetScriptedStreamClient) ResolveStreamTarget(providerID, modelID string) llm.StreamTarget {
	t := c.target
	if t.ProviderID == "" {
		t.ProviderID = providerID
	}
	if t.ModelID == "" {
		t.ModelID = modelID
	}
	return t
}

func (c *targetScriptedStreamClient) OpenStream(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	c.mu.Lock()
	idx := c.calls
	c.calls++
	c.mu.Unlock()
	return c.handler(ctx, idx, req)
}

func TestApplyPatchPreCheckErrorReturnsMessageToModel(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte("package main\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	// Direct registry check: preparePatch and permissionTargets early returns under permHook != nil.
	reg := newToolRegistry()
	allowAll := func(context.Context, PermissionRequest) error { return nil }
	outParse, errParse := reg.Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{
		ID:    "p_parse",
		Name:  "apply_patch",
		Input: json.RawMessage(`{"patch":"*** Begin Patch\n*** Update File: main.go\n-package main\n+package app"}`),
	}, allowAll)
	if errParse == nil || !outParse.IsError || !strings.Contains(outParse.Output, "missing final *** End Patch") {
		t.Fatalf("expected non-empty parse error output, got out=%+v err=%v", outParse, errParse)
	}

	// End-to-end Responses API check: malformed freeform custom apply_patch must send
	// the exact error message back in custom_tool_call_output.output and match EngineToolError.ErrorText.
	var mu sync.Mutex
	var capturedBodies [][]byte
	callNum := 0
	sc := &targetScriptedStreamClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-5.4",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
			HasEndpoint:  true,
		},
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			mu.Lock()
			capturedBodies = append(capturedBodies, append([]byte(nil), req.Body...))
			callNum++
			n := callNum
			mu.Unlock()
			if n == 1 {
				body := strings.Join([]string{
					`data: {"type":"response.output_item.added","item":{"type":"custom_tool_call","id":"ct_1","call_id":"call_patch_bad","name":"apply_patch"}}`,
					`data: {"type":"response.output_item.done","item":{"type":"custom_tool_call","id":"ct_1","call_id":"call_patch_bad","name":"apply_patch","status":"completed","input":"*** Begin Patch\n*** Update File: main.go\n-package main\n+package app"}}`,
					`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":20}}}`,
				}, "\n") + "\n\n"
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
			}
			body := strings.Join([]string{
				`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Fixed after seeing the error."}`,
				`data: {"type":"response.output_item.done","item":{"type":"message","id":"m1","phase":"final_answer"}}`,
				`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":150,"output_tokens":10}}}`,
			}, "\n") + "\n\n"
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
		},
	}

	var emittedErr string
	err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
		SessionID:      "ses_patch_precheck",
		WorktreeDir:    dir,
		Mode:           "build",
		ProviderID:     "openai",
		ModelID:        "gpt-5.4",
		PermissionHook: allowAll,
		UserPrompt:     "Update main.go",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineToolError && evt.CallID == "call_patch_bad" {
				emittedErr = evt.ErrorText
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if len(capturedBodies) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(capturedBodies))
	}
	var step2 struct {
		Input []map[string]any `json:"input"`
	}
	if err := json.Unmarshal(capturedBodies[1], &step2); err != nil {
		t.Fatalf("unmarshal step 2 body: %v", err)
	}
	var gotOutput string
	found := false
	for _, item := range step2.Input {
		if item["type"] == "custom_tool_call_output" && item["call_id"] == "call_patch_bad" {
			gotOutput, _ = item["output"].(string)
			found = true
		}
	}
	if !found {
		t.Fatalf("missing custom_tool_call_output in step 2 input: %s", capturedBodies[1])
	}
	if !strings.Contains(gotOutput, "missing final *** End Patch") {
		t.Fatalf("expected error detail in custom_tool_call_output.output, got %q", gotOutput)
	}
	if gotOutput != emittedErr {
		t.Fatalf("live model tool_result (%q) diverged from persisted EngineToolError.ErrorText (%q)", gotOutput, emittedErr)
	}
}

func TestDisableToolsWireFormatAcrossDrivers(t *testing.T) {
	specs := []ToolSpec{{
		Name:        "read",
		Description: "Read a file",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{"filePath": map[string]any{"type": "string"}}},
	}}
	baseMsgs := []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "summarize"}}}}

	t.Run("openai_responses", func(t *testing.T) {
		req, err := (&openaiDriver{responsesAPI: true}).BuildRequest(ModelRequest{
			Target:       llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-5.4", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAIResponses},
			Messages:     baseMsgs,
			Tools:        specs,
			DisableTools: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		var body map[string]any
		if err := json.Unmarshal(req.Body, &body); err != nil {
			t.Fatal(err)
		}
		if body["tool_choice"] != "none" || len(body["tools"].([]any)) != 1 {
			t.Fatalf("unexpected responses payload: tool_choice=%v tools=%v", body["tool_choice"], body["tools"])
		}
	})

	t.Run("openai_chat", func(t *testing.T) {
		req, err := (&openaiDriver{responsesAPI: false}).BuildRequest(ModelRequest{
			Target:       llm.StreamTarget{ProviderID: "openai", ModelID: "gpt-5", BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAI},
			Messages:     baseMsgs,
			Tools:        specs,
			DisableTools: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		var body map[string]any
		if err := json.Unmarshal(req.Body, &body); err != nil {
			t.Fatal(err)
		}
		if body["tool_choice"] != "none" || len(body["tools"].([]any)) != 1 {
			t.Fatalf("unexpected chat payload: tool_choice=%v tools=%v", body["tool_choice"], body["tools"])
		}
	})

	t.Run("anthropic", func(t *testing.T) {
		req, err := newAnthropicDriver().BuildRequest(ModelRequest{
			Target:       llm.StreamTarget{ProviderID: "anthropic", ModelID: "claude-sonnet-4-6", Protocol: llm.ProtocolAnthropic},
			Messages:     baseMsgs,
			Tools:        specs,
			DisableTools: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		var body map[string]any
		if err := json.Unmarshal(req.Body, &body); err != nil {
			t.Fatal(err)
		}
		tc, _ := body["tool_choice"].(map[string]any)
		if tc["type"] != "none" || len(body["tools"].([]any)) != 1 {
			t.Fatalf("unexpected anthropic payload: tool_choice=%v tools=%v", body["tool_choice"], body["tools"])
		}
	})

	t.Run("gemini", func(t *testing.T) {
		req, err := newGeminiDriver().BuildRequest(ModelRequest{
			Target:       llm.StreamTarget{ProviderID: "google", ModelID: "gemini-2.5-pro", Protocol: llm.ProtocolGoogle},
			Messages:     baseMsgs,
			Tools:        specs,
			DisableTools: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		var body map[string]any
		if err := json.Unmarshal(req.Body, &body); err != nil {
			t.Fatal(err)
		}
		tc, _ := body["toolConfig"].(map[string]any)
		fcc, _ := tc["functionCallingConfig"].(map[string]any)
		if fcc["mode"] != "NONE" || len(body["tools"].([]any)) != 1 {
			t.Fatalf("unexpected gemini payload: toolConfig=%v tools=%v", body["toolConfig"], body["tools"])
		}
	})
}

func TestGracefulFinalizePreservesWarmCacheAndFallsBackOnToolChoiceReject(t *testing.T) {
	dir := t.TempDir()
	bigContent := strings.Repeat("func sampleLine() int { return 42 }\n", 180)
	if err := os.WriteFile(filepath.Join(dir, "big.go"), []byte(bigContent), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Run("preserves_tools_and_defers_warm_prune", func(t *testing.T) {
		if err := os.WriteFile(filepath.Join(dir, "small.go"), []byte("package small\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		var mu sync.Mutex
		var bodies [][]byte
		call := 0
		sc := &targetScriptedStreamClient{
			target: llm.StreamTarget{
				ProviderID:   "openai",
				ModelID:      "gpt-5.4",
				BaseURL:      "https://api.openai.com/v1",
				Protocol:     llm.ProtocolOpenAIResponses,
				ContextLimit: 40_000, // trigger=30K, hardCap=36K
				OutputLimit:  4_000,
				HasEndpoint:  true,
			},
			handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
				mu.Lock()
				bodies = append(bodies, append([]byte(nil), req.Body...))
				call++
				n := call
				mu.Unlock()
				switch n {
				case 1:
					body := strings.Join([]string{
						`data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc1","call_id":"r1","name":"read","arguments":"{\"filePath\":\"small.go\"}"}}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":31000,"output_tokens":20,"input_tokens_details":{"cached_tokens":20000}}}}`,
					}, "\n") + "\n\n"
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
				default:
					body := strings.Join([]string{
						`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Graceful warm-cache handoff."}`,
						`data: {"type":"response.output_item.done","item":{"type":"message","id":"m1","phase":"final_answer"}}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":31200,"output_tokens":15,"input_tokens_details":{"cached_tokens":30000}}}}`,
					}, "\n") + "\n\n"
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
				}
			},
		}

		// History is below 30K trigger on Step 1 so Step 1 does not prune; Step 1 usage
		// anchors the warm cache at 31K (between trigger=30K and hardCap=36K).
		var history []Message
		for i := 0; i < 12; i++ {
			cid := fmt.Sprintf("h_%d", i)
			history = append(history,
				Message{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: cid, Name: "bash", Input: json.RawMessage(`{"command":"echo hi"}`)}}},
				Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: cid, Text: bigContent}}},
			)
		}
		err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
			SessionID:   "ses_fin_warm",
			WorktreeDir: dir,
			Mode:        "build",
			ProviderID:  "openai",
			ModelID:     "gpt-5.4",
			MaxSteps:    1,
			History:     history,
			UserPrompt:  "Inspect small.go",
		})
		if err != nil {
			t.Fatalf("RunTurn failed: %v", err)
		}
		if len(bodies) != 2 {
			t.Fatalf("expected 2 requests (step 1 + finalizer), got %d", len(bodies))
		}
		if strings.Contains(string(bodies[0]), "[tool output pruned:") {
			t.Fatalf("test setup error: step 1 should not prune before warm cache is anchored")
		}
		var step1, fin map[string]any
		_ = json.Unmarshal(bodies[0], &step1)
		_ = json.Unmarshal(bodies[1], &fin)
		if fin["tool_choice"] != "none" {
			t.Fatalf("expected finalizer tool_choice=none, got %v", fin["tool_choice"])
		}
		t1, _ := json.Marshal(step1["tools"])
		t2, _ := json.Marshal(fin["tools"])
		if string(t1) != string(t2) || len(t2) == 0 {
			t.Fatalf("expected finalizer to preserve byte-identical tools for KV cache reuse")
		}
		if strings.Contains(string(bodies[1]), "[tool output pruned:") {
			t.Fatalf("expected finalizer to defer in-place pruning while warm cache is under hardCap")
		}
	})

	t.Run("falls_back_to_omitting_tools_when_proxy_rejects_tool_choice", func(t *testing.T) {
		var mu sync.Mutex
		var bodies [][]byte
		call := 0
		sc := &targetScriptedStreamClient{
			target: llm.StreamTarget{
				ProviderID:   "openai",
				ModelID:      "gpt-5",
				BaseURL:      "https://proxy.example/v1",
				Protocol:     llm.ProtocolOpenAI,
				ContextLimit: 128_000,
				OutputLimit:  4_096,
				HasEndpoint:  true,
			},
			handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
				mu.Lock()
				bodies = append(bodies, append([]byte(nil), req.Body...))
				call++
				n := call
				mu.Unlock()
				switch n {
				case 1:
					sse := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"filePath\\\":\\\"big.go\\\"}\"}}]}}]}\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\ndata: [DONE]\n"
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
				case 2:
					return nil, &llm.StreamHTTPError{StatusCode: http.StatusBadRequest, Message: "unsupported parameter: tool_choice"}
				default:
					sse := "data: {\"choices\":[{\"delta\":{\"content\":\"Fallback summary ok.\"}}]}\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n"
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
				}
			},
		}
		var out strings.Builder
		err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
			SessionID:   "ses_fin_fallback",
			WorktreeDir: dir,
			Mode:        "build",
			ProviderID:  "openai",
			ModelID:     "gpt-5",
			MaxSteps:    1,
			UserPrompt:  "Read big.go",
			Sink: EventSinkFunc(func(evt EngineEvent) {
				if evt.Kind == EngineTextDelta {
					out.WriteString(evt.Text)
				}
			}),
		})
		if err != nil {
			t.Fatalf("expected tool_choice fallback to succeed, got: %v", err)
		}
		if out.String() != "Fallback summary ok." {
			t.Fatalf("unexpected fallback summary: %q", out.String())
		}
		if len(bodies) != 3 {
			t.Fatalf("expected 3 calls (step1 + rejected tool_choice + fallback without tools), got %d", len(bodies))
		}
		var fallbackBody map[string]any
		_ = json.Unmarshal(bodies[2], &fallbackBody)
		if fallbackBody["tools"] != nil || fallbackBody["tool_choice"] != nil {
			t.Fatalf("expected fallback request to omit tools and tool_choice, got tools=%v tool_choice=%v", fallbackBody["tools"], fallbackBody["tool_choice"])
		}
	})
}

func TestLoopGuardAndStepBudgetNoticesEmitMetadataWithoutLeakingUI(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cfg.go"), []byte("package cfg\nconst Port = 8080\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	readResp := func(id string) string {
		return fmt.Sprintf(
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":%q,\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"filePath\\\":\\\"cfg.go\\\"}\"}}]}}]}\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\ndata: [DONE]\n",
			id,
		)
	}
	todoResp := func(id string) string {
		return fmt.Sprintf(
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":%q,\"function\":{\"name\":\"todowrite\",\"arguments\":\"{\\\"todos\\\":[{\\\"id\\\":\\\"1\\\",\\\"content\\\":\\\"work\\\",\\\"status\\\":\\\"in_progress\\\"}]}\"}}]}}]}\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\ndata: [DONE]\n",
			id,
		)
	}
	// MaxSteps=8 -> step budget notice fires on step 6 (2 remaining).
	// Steps 1, 2, 3 repeat identical read("cfg.go") -> loop guard notice fires on step 3.
	resps := []string{
		readResp("r1"),
		readResp("r2"),
		readResp("r3"),
		todoResp("t4"),
		todoResp("t5"),
		todoResp("t6"),
		"data: {\"choices\":[{\"delta\":{\"content\":\"All done.\"}}]}\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n",
	}
	var mu sync.Mutex
	var bodies [][]byte
	idx := 0
	sc := &targetScriptedStreamClient{
		target: llm.StreamTarget{
			ProviderID:   "openai",
			ModelID:      "gpt-5",
			BaseURL:      "https://api.openai.com/v1",
			Protocol:     llm.ProtocolOpenAI,
			ContextLimit: 128_000,
			OutputLimit:  4_096,
			HasEndpoint:  true,
		},
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			mu.Lock()
			bodies = append(bodies, append([]byte(nil), req.Body...))
			r := resps[idx]
			idx++
			mu.Unlock()
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(r))}, nil
		},
	}

	uiByCall := map[string]string{}
	metaNoticeByCall := map[string]string{}
	var finalMsgs []Message
	err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
		SessionID:       "ses_notice_sync",
		WorktreeDir:     dir,
		Mode:            "build",
		ProviderID:      "openai",
		ModelID:         "gpt-5",
		MaxSteps:        8,
		UserPrompt:      "Inspect cfg.go",
		OnFinalMessages: func(msgs []Message) { finalMsgs = msgs },
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineToolCompleted {
				uiByCall[evt.CallID] = evt.Text
				if n, _ := evt.Metadata["modelOutputNotice"].(string); n != "" {
					metaNoticeByCall[evt.CallID] = n
				}
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if strings.Contains(uiByCall["r3"], "[loop guard notice:") {
		t.Fatalf("UI text for r3 leaked loop guard notice: %q", uiByCall["r3"])
	}
	if !strings.Contains(metaNoticeByCall["r3"], "[loop guard notice: identical read call executed 3 times") {
		t.Fatalf("expected loop guard notice in r3 metadata, got %q", metaNoticeByCall["r3"])
	}
	if strings.Contains(uiByCall["t6"], "[step budget notice:") {
		t.Fatalf("UI text for t6 leaked step budget notice: %q", uiByCall["t6"])
	}
	if !strings.Contains(metaNoticeByCall["t6"], "[step budget notice: 6/8 steps used (2 remaining).") {
		t.Fatalf("expected step budget notice in t6 metadata, got %q", metaNoticeByCall["t6"])
	}
	// Verify replaying UI text + Metadata["modelOutputNotice"] matches live finalMsgs byte-for-byte.
	liveByCall := map[string]string{}
	for _, m := range finalMsgs {
		for _, b := range m.Content {
			if b.Type == ContentToolResult {
				liveByCall[b.ToolUseID] = b.Text
			}
		}
	}
	for _, cid := range []string{"r3", "t6"} {
		replayed := appendToolOutputNotice(uiByCall[cid], metaNoticeByCall[cid])
		if liveByCall[cid] != replayed {
			t.Fatalf("call %s live tool_result diverged from replayed output:\nlive:     %q\nreplayed: %q", cid, liveByCall[cid], replayed)
		}
	}
}

func TestBuildSystemPromptPlacesDynamicMemoryAndSkillsAfterStaticRules(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte("# Static Project Rules\nAlways run tests."), 0o600); err != nil {
		t.Fatal(err)
	}
	makeCaller := func(memBody, skillName string) string {
		return strings.Join([]string{
			"Static base mode instruction.",
			"",
			"<project_memory>",
			memBody,
			"</project_memory>",
			"",
			nativeSkillCatalogIntro,
			"<available_skills>",
			"  <skill><name>" + skillName + "</name></skill>",
			"</available_skills>",
			nativeOnDemandSkillsCue + " extra-skill.",
		}, "\n")
	}

	p1, _ := buildSystemPromptWithRulesForTarget(dir, makeCaller("memory v1", "skill-a"), "<openai_coding_guidance>\nPatch cleanly.\n</openai_coding_guidance>", "plan", 0, nil, true)
	p2, _ := buildSystemPromptWithRulesForTarget(dir, makeCaller("memory v2 updated", "skill-b"), "<openai_coding_guidance>\nPatch cleanly.\n</openai_coding_guidance>", "plan", 0, nil, true)

	idxStatic := strings.Index(p1, "Static base mode instruction.")
	idxDriver := strings.Index(p1, "<openai_coding_guidance>")
	idxGuide := strings.Index(p1, "<native_agent_guidelines>")
	idxEnv := strings.Index(p1, "<environment>")
	idxRules := strings.Index(p1, "<project_instructions ")
	idxRulesEnd := strings.Index(p1, "</project_instructions>")
	idxMem := strings.Index(p1, "<project_memory>")
	idxSkills := strings.Index(p1, "<available_skills>")
	idxOnDemand := strings.Index(p1, nativeOnDemandSkillsCue)
	idxPlan := strings.Index(p1, "plan_consent")

	if !(idxStatic >= 0 && idxStatic < idxDriver && idxDriver < idxGuide && idxGuide < idxEnv && idxEnv < idxRules && idxRulesEnd < idxMem && idxMem < idxSkills && idxSkills < idxOnDemand && idxOnDemand < idxPlan) {
		t.Fatalf("unexpected prompt section order:\nstatic=%d driver=%d guide=%d env=%d rules=%d rulesEnd=%d mem=%d skills=%d onDemand=%d plan=%d\nprompt:\n%s",
			idxStatic, idxDriver, idxGuide, idxEnv, idxRules, idxRulesEnd, idxMem, idxSkills, idxOnDemand, idxPlan, p1)
	}
	// Static prefix through </project_instructions> must be 100% byte-identical even when memory and skills change.
	prefixEnd := idxRulesEnd + len("</project_instructions>")
	if p1[:prefixEnd] != p2[:prefixEnd] {
		t.Fatalf("static prefix changed when dynamic memory/skills mutated")
	}

	// Subagents with <inherited_parent_constraints> must keep <project_memory> nested intact.
	subCaller := "Subagent intro.\n\n<inherited_parent_constraints>\n<project_memory>\nRule A\n</project_memory>\n</inherited_parent_constraints>"
	subPrompt, _ := buildSystemPromptWithRulesForTarget(dir, subCaller, "", "plan", 1, nil, true)
	if !strings.Contains(subPrompt, "<inherited_parent_constraints>\n<project_memory>\nRule A\n</project_memory>\n</inherited_parent_constraints>") {
		t.Fatalf("subagent inherited_parent_constraints was unexpectedly rewritten:\n%s", subPrompt)
	}
}

func TestGPT54LongContext272KPricingCliffThresholds(t *testing.T) {
	for _, modelID := range []string{"gpt-5.4", "gpt-5.4-pro", "openai/gpt-5.4-2026-03-05", "GPT-5.4-PRO-2026-03-05"} {
		th := resolveTurnContextThresholds(llm.StreamTarget{
			ModelID: modelID, ContextLimit: 1_050_000, OutputLimit: 128_000,
		})
		if th.triggerTokens != cliff272KCompactTriggerTokens || th.hardCapTokens != cliff272KCompactHardCapTokens {
			t.Fatalf("%s thresholds = %+v, want trigger=%d hardCap=%d (<272K cliff)", modelID, th, cliff272KCompactTriggerTokens, cliff272KCompactHardCapTokens)
		}
		if th.hardCapTokens >= 272_000 {
			t.Fatalf("%s hardCap=%d crosses 272K pricing cliff", modelID, th.hardCapTokens)
		}
	}

	// Flat-pricing override (e.g. api.ainode.run / noLongContextCliff) restores generous 1M caps.
	flat := resolveTurnContextThresholds(llm.StreamTarget{
		ModelID: "gpt-5.4", ContextLimit: 1_050_000, OutputLimit: 128_000, NoLongContextCliff: true,
	})
	if flat.triggerTokens != largeWindowCompactTriggerTokens || flat.hardCapTokens != largeWindowCompactHardCapTokens {
		t.Fatalf("flat gpt-5.4 thresholds = %+v, want (%d/%d)", flat, largeWindowCompactTriggerTokens, largeWindowCompactHardCapTokens)
	}

	// 400K flat-pricing variants stay on medium-window caps.
	for _, modelID := range []string{"gpt-5.4-codex", "gpt-5.4-mini", "gpt-5.4-nano"} {
		th := resolveTurnContextThresholds(llm.StreamTarget{
			ModelID: modelID, ContextLimit: 400_000, OutputLimit: 128_000,
		})
		if th.triggerTokens != mediumWindowCompactTriggerTokens || th.hardCapTokens != mediumWindowCompactHardCapTokens {
			t.Fatalf("%s thresholds = %+v, want medium caps (%d/%d)", modelID, th, mediumWindowCompactTriggerTokens, mediumWindowCompactHardCapTokens)
		}
	}
}

func TestSteerEffortOffAndNoneDisableOpenAIReasoning(t *testing.T) {
	for _, steerEffort := range []string{"off", "none"} {
		t.Run(steerEffort, func(t *testing.T) {
			q := newNotifySteerQueue()
			var mu sync.Mutex
			var bodies [][]byte
			call := 0
			sc := &targetScriptedStreamClient{
				target: llm.StreamTarget{
					ProviderID:   "openai",
					ModelID:      "gpt-5.4",
					BaseURL:      "https://api.openai.com/v1",
					Protocol:     llm.ProtocolOpenAIResponses,
					ContextLimit: 1_050_000,
					OutputLimit:  128_000,
					HasEndpoint:  true,
				},
				handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
					mu.Lock()
					bodies = append(bodies, append([]byte(nil), req.Body...))
					call++
					n := call
					mu.Unlock()
					if n == 1 {
						q.PushWithConfig("Answer quickly without deep reasoning", "", "", "", steerEffort)
						body := strings.Join([]string{
							`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Initial reply."}`,
							`data: {"type":"response.output_item.done","item":{"type":"message","id":"m1","phase":"final_answer"}}`,
							`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":50,"output_tokens":10}}}`,
						}, "\n") + "\n\n"
						return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
					}
					body := strings.Join([]string{
						`data: {"type":"response.output_text.delta","item_id":"m2","delta":"Quick reply."}`,
						`data: {"type":"response.output_item.done","item":{"type":"message","id":"m2","phase":"final_answer"}}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":80,"output_tokens":5}}}`,
					}, "\n") + "\n\n"
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
				},
			}

			err := NewDefaultEngine(sc).RunTurn(context.Background(), TurnRequest{
				SessionID:   "ses_steer_effort_" + steerEffort,
				WorktreeDir: t.TempDir(),
				Mode:        "build",
				ProviderID:  "openai",
				ModelID:     "gpt-5.4",
				Effort:      "high",
				Steer:       q,
				UserPrompt:  "Start task",
			})
			if err != nil {
				t.Fatalf("RunTurn failed: %v", err)
			}
			if len(bodies) != 2 {
				t.Fatalf("expected 2 calls, got %d", len(bodies))
			}
			var step1, step2 map[string]any
			_ = json.Unmarshal(bodies[0], &step1)
			_ = json.Unmarshal(bodies[1], &step2)
			r1, _ := step1["reasoning"].(map[string]any)
			if r1["effort"] != "high" {
				t.Fatalf("expected step 1 reasoning.effort=high, got %+v", step1["reasoning"])
			}
			if step2["reasoning"] != nil {
				t.Fatalf("expected step 2 reasoning omitted after steer effort=%q (must not upgrade to medium), got %+v", steerEffort, step2["reasoning"])
			}
		})
	}
}
