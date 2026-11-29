package agent_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/agent"
	"github.com/hoxiai/hoxi-agent/llm"
)

type stubServerOpsTool struct {
	calls int
}

func (t *stubServerOpsTool) Name() string { return "gopanel_docker_ps" }
func (t *stubServerOpsTool) Description() string {
	return "List running Docker containers on the managed server."
}
func (t *stubServerOpsTool) IsReadOnly() bool { return true }
func (t *stubServerOpsTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"all": map[string]any{"type": "boolean"},
		},
	}
}
func (t *stubServerOpsTool) Execute(_ context.Context, _ agent.ToolContext, _ json.RawMessage) (agent.ToolOutput, error) {
	t.calls++
	return agent.ToolOutput{
		Title:  "docker ps",
		Output: "CONTAINER ID\tIMAGE\tSTATUS\nabc123\tnginx:alpine\tUp 2h",
	}, nil
}

type scriptedSDKStream struct {
	requests []map[string]any
	bodies   []string
	step     int
}

func (s *scriptedSDKStream) ResolveStreamTarget(providerID, modelID string) llm.StreamTarget {
	return llm.StreamTarget{
		ProviderID:   providerID,
		ModelID:      modelID,
		BaseURL:      "https://api.example.test/v1",
		Protocol:     llm.ProtocolOpenAI,
		HasEndpoint:  true,
		ContextLimit: 128000,
		OutputLimit:  8192,
	}
}

func (s *scriptedSDKStream) OpenStream(_ context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	var parsed map[string]any
	_ = json.Unmarshal(req.Body, &parsed)
	s.requests = append(s.requests, parsed)
	idx := s.step
	s.step++
	body := "data: [DONE]\n\n"
	if idx < len(s.bodies) {
		body = s.bodies[idx]
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}, nil
}

func TestCustomEngineGoPanelIsolationAndToolExecution(t *testing.T) {
	ws := t.TempDir()
	// Seed invalid hoxi.json and AGENTS.md to verify WithDisableProjectConfig + WithCustomSystemPrompt ignore them.
	if err := os.WriteFile(filepath.Join(ws, "hoxi.json"), []byte(`{"invalid_unknown_field": true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws, "AGENTS.md"), []byte("DO_NOT_INJECT_HOXI_AGENTS_MD"), 0o600); err != nil {
		t.Fatal(err)
	}

	tool := &stubServerOpsTool{}
	reg := agent.NewEmptyRegistry()
	reg.Register(tool)

	stream := &scriptedSDKStream{
		bodies: []string{
			strings.Join([]string{
				`data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"gopanel_docker_ps","arguments":"{\"all\":false}"}}]}}]}`,
				`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":20}}`,
				`data: [DONE]`,
				"",
			}, "\n"),
			strings.Join([]string{
				`data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"nginx:alpine is up."}}]}`,
				`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":160,"completion_tokens":10}}`,
				`data: [DONE]`,
				"",
			}, "\n"),
		},
	}

	eng := agent.NewCustomEngine(
		stream,
		reg,
		agent.WithCustomSystemPrompt(),
		agent.WithDisableProjectConfig(),
	)

	var permTools []string
	var finalText string
	err := eng.RunTurn(context.Background(), agent.TurnRequest{
		SessionID:   "gp_sess_1",
		WorktreeDir: ws,
		ProviderID:  "ainode",
		ModelID:     "gpt-5",
		System:      "You are GoPanel Server Ops Assistant.",
		UserPrompt:  "Check running containers.",
		PermissionHook: func(_ context.Context, req agent.PermissionRequest) error {
			permTools = append(permTools, req.ToolName)
			return nil
		},
		Sink: agent.EventSinkFunc(func(evt agent.EngineEvent) {
			if evt.Kind == agent.EngineTextEnd {
				finalText = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if tool.calls != 1 {
		t.Fatalf("expected custom tool to run once, got %d", tool.calls)
	}
	if len(permTools) != 1 || permTools[0] != "gopanel_docker_ps" {
		t.Fatalf("expected PermissionHook for gopanel_docker_ps, got %v", permTools)
	}
	if finalText != "nginx:alpine is up." {
		t.Fatalf("unexpected final text: %q", finalText)
	}
	if len(stream.requests) != 2 {
		t.Fatalf("expected 2 LLM requests, got %d", len(stream.requests))
	}

	// Verify ONLY gopanel_docker_ps was exposed (zero hoxi_* desktop tools).
	toolsRaw, _ := stream.requests[0]["tools"].([]any)
	if len(toolsRaw) != 1 {
		t.Fatalf("expected exactly 1 exposed tool, got %d: %+v", len(toolsRaw), toolsRaw)
	}
	fnMap, _ := toolsRaw[0].(map[string]any)["function"].(map[string]any)
	if fnMap["name"] != "gopanel_docker_ps" {
		t.Fatalf("unexpected exposed tool: %+v", fnMap)
	}

	// Verify system prompt contains ONLY caller system prompt (zero Hoxi guidelines or AGENTS.md).
	msgsRaw, _ := stream.requests[0]["messages"].([]any)
	sysMsg, _ := msgsRaw[0].(map[string]any)["content"].(string)
	if !strings.Contains(sysMsg, "You are GoPanel Server Ops Assistant.") {
		t.Fatalf("missing caller system prompt in %q", sysMsg)
	}
	for _, forbidden := range []string{"<native_agent_guidelines>", "hoxi_code_index", "hoxi_browser", "hoxi_computer", "load_host_tool", "plan_consent", "DO_NOT_INJECT_HOXI_AGENTS_MD"} {
		if strings.Contains(sysMsg, forbidden) {
			t.Fatalf("custom system prompt leaked %q:\n%s", forbidden, sysMsg)
		}
	}
}

func TestModularToolRegistrarsExcludeHoxiDesktopTools(t *testing.T) {
	ro := agent.NewEmptyRegistry()
	agent.RegisterReadOnlyFileTools(ro)
	if specs := ro.SpecsForMode("build"); len(specs) != 3 {
		t.Fatalf("RegisterReadOnlyFileTools expected 3 tools, got %d: %+v", len(specs), specs)
	}

	coding := agent.NewEmptyRegistry()
	agent.RegisterCodingTools(coding)
	specs := coding.SpecsForMode("build")
	if len(specs) == 0 {
		t.Fatal("expected RegisterCodingTools to register coding tools")
	}
	for _, s := range specs {
		if strings.HasPrefix(s.Name, "hoxi_") || s.Name == "load_host_tool" || s.Name == "call_host_tool" || s.Name == "plan_consent" || s.Name == "goal_report" || s.Name == "skill" {
			t.Fatalf("RegisterCodingTools must not register Hoxi host tool %q", s.Name)
		}
	}
}
