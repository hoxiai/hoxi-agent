package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func hostToolEnum(t *testing.T, specs []ToolSpec, name string) []string {
	t.Helper()
	for _, spec := range specs {
		if spec.Name == name {
			props := spec.Parameters["properties"].(map[string]any)
			return props["name"].(map[string]any)["enum"].([]string)
		}
	}
	t.Fatalf("missing %s", name)
	return nil
}

func TestHostToolAllowlistIsExplicitAndImmutable(t *testing.T) {
	reg := newToolRegistry()
	var req TurnRequest
	input := []string{"hoxi_schedule", "hoxi_image", "hoxi_browser", "hoxi_image"}
	if err := req.SetAllowedHostTools(input); err != nil {
		t.Fatal(err)
	}
	input[0] = "hoxi_tools"
	cat := newHostToolCatalog(nil)
	cat.allowed = req.allowedHostTools
	for _, depth := range []int{0, 1} {
		want := []string{"hoxi_browser", "hoxi_image"}
		if depth == 0 {
			want = append(want, "hoxi_schedule")
		}
		specs := cat.specs(reg, "build", depth)
		for _, name := range []string{"load_host_tool", "call_host_tool"} {
			got := hostToolEnum(t, specs, name)
			if !slices.Equal(got, want) {
				t.Fatalf("%s enum=%v want %v", name, got, want)
			}
			got[0] = "hoxi_tools" // returned slices must not alias each other or the registry
		}
		if !slices.Equal(hostToolEnum(t, cat.specs(reg, "build", depth), "load_host_tool"), want) {
			t.Fatal("schema mutation changed the next step")
		}
	}
	if hasToolSpec(cat.specs(reg, "plan", 0), "load_host_tool") {
		t.Fatal("plan mode exposed optional tools")
	}
	for _, names := range [][]string{nil, {}, {"hoxi_image", "bash"}, {"*"}} {
		err := req.SetAllowedHostTools(names)
		if (err != nil) != (len(names) > 0) {
			t.Fatalf("names=%v: %v", names, err)
		}
		cat.allowed = req.allowedHostTools
		for _, onDemand := range []bool{false, true} {
			cat.onDemand = onDemand
			specs := cat.specs(reg, "build", 0)
			if !hasToolSpec(specs, "read") || hasToolSpec(specs, "load_host_tool") || hasToolSpec(specs, "call_host_tool") || hasToolSpec(specs, "hoxi_image") {
				t.Fatalf("empty or invalid allowlist did not fail closed: %v", names)
			}
		}
	}
}

type unavailableSchemaTool struct{ hoxiToolsGatewayTool }

func (*unavailableSchemaTool) Parameters() map[string]any {
	panic("unexpected schema construction")
}

func TestHostToolScopeSkipsUnavailableSchemaConstruction(t *testing.T) {
	reg := newToolRegistry()
	reg.Register(&unavailableSchemaTool{})
	for _, c := range []hostToolCatalog{{onDemand: true}, {allowed: hostToolScope{"hoxi_image": true}}} {
		if hasToolSpec(c.specs(reg, "build", 0), "hoxi_tools") {
			t.Fatal("hidden tool leaked")
		}
	}
}

func TestHostToolScopeRejectsBeforeApprovalAndPreservesPermittedSafety(t *testing.T) {
	stream := &scriptedConsentStream{}
	inputs := []ToolCall{
		{Name: "load_host_tool", Input: json.RawMessage(`{"name":"hoxi_tools"}`)},
		{Name: "hoxi_tools", Input: json.RawMessage(`{"action":"run"}`)},
		{Name: "call_host_tool", Input: json.RawMessage(`{"name":"hoxi_tools","args":{"action":"run"}}`)},
		{Name: "call_host_tool", Input: json.RawMessage(`{"name":"hoxi_tools","args":null}`)},
		{Name: "load_host_tool", Input: json.RawMessage(`{"name":"hoxi_computer"}`)},
		{Name: "call_host_tool", Input: json.RawMessage(`{"name":"hoxi_computer","args":{"action":"state"}}`)},
	}
	drv := &scriptedConsentDriver{stream: stream, stepFunc: func(step int, req ModelRequest) []StreamEvent {
		if step > len(inputs) {
			return []StreamEvent{{Kind: EventTextDelta, Delta: "done"}, {Kind: EventFinish, Finish: "stop"}}
		}
		call := inputs[step-1]
		call.ID = fmt.Sprintf("id%d", step)
		return []StreamEvent{{Kind: EventToolCallReady, ToolCall: &call}, {Kind: EventFinish, Finish: "tool_calls"}}
	}}
	var approvals []string
	var rejected int
	var schema string
	turn := TurnRequest{
		WorktreeDir: t.TempDir(), Mode: "build", UserPrompt: "test", DisableProjectConfig: true,
		PermissionHook: func(_ context.Context, pr PermissionRequest) error {
			approvals = append(approvals, pr.ToolName)
			if pr.ToolName == "hoxi_computer" {
				return errors.New("declined")
			}
			return nil
		},
		HostInvoke: func(context.Context, ToolContext, string, json.RawMessage) (HostToolResult, error) {
			t.Error("unavailable or denied tool reached host")
			return HostToolResult{}, nil
		},
		Sink: EventSinkFunc(func(ev EngineEvent) {
			if ev.Kind == EngineToolError {
				rejected++
			}
			if ev.Kind == EngineToolCompleted {
				schema = ev.Text
			}
		}),
	}
	if err := turn.SetAllowedHostTools([]string{"hoxi_computer"}); err != nil {
		t.Fatal(err)
	}
	if err := NewEngine(stream, drv, newToolRegistry(), nil).RunTurn(t.Context(), turn); err != nil {
		t.Fatal(err)
	}
	if rejected != 5 || !slices.Equal(approvals, []string{"load_host_tool", "hoxi_computer"}) || !strings.Contains(schema, hoxiComputerSafetyRule) {
		t.Fatalf("rejections=%d approvals=%v safety=%t", rejected, approvals, strings.Contains(schema, hoxiComputerSafetyRule))
	}
}

func TestHostToolScopeSharedEngineIsolation(t *testing.T) {
	client := &fakeStreamClient{target: llm.StreamTarget{Protocol: llm.ProtocolOpenAI, ModelID: "test", ProviderID: "test", HasEndpoint: true}}
	client.openFn = func(_ context.Context, req llm.StreamHTTPRequest) (string, error) {
		body := string(req.Body)
		cloud := strings.Contains(body, "cloud request")
		if strings.Contains(body, "hoxi_tools") != cloud || !strings.Contains(body, "hoxi_image") || strings.Contains(body, "hoxi_browser") {
			t.Errorf("incorrect host scope for cloud=%t", cloud)
		}
		return "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", nil
	}
	engine := NewDefaultEngine(client)
	ws := t.TempDir()
	var wg sync.WaitGroup
	for i := range 12 {
		wg.Go(func() {
			names := []string{"hoxi_image"}
			turn := TurnRequest{SessionID: fmt.Sprintf("host-%d", i), UserPrompt: "local request", WorktreeDir: ws, DisableProjectConfig: true}
			if i%2 != 0 {
				names = append(names, "hoxi_tools")
				turn.UserPrompt = "cloud request"
			}
			if i%4 >= 2 {
				turn.MCPConfig = func() map[string]any { return map[string]any{"hostToolLoading": "eager"} }
			}
			if err := turn.SetAllowedHostTools(names); err != nil {
				t.Error(err)
			}
			if err := engine.RunTurn(t.Context(), turn); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
}

func TestHostToolScopeInheritedOnChildAndResume(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	parent := TurnRequest{SessionID: "scope-child", Mode: "build", WorktreeDir: t.TempDir(), ProviderID: "p", ModelID: "m"}
	t.Cleanup(func() { DeleteSessionSubtasks(parent.SessionID) })
	stream := &scriptedConsentStream{}
	drv := &scriptedConsentDriver{stream: stream, stepFunc: func(step int, req ModelRequest) []StreamEvent {
		want := []string{"hoxi_image"}
		if step == 1 {
			want = append(want, "hoxi_tools")
		}
		if names := hostToolEnum(t, req.Tools, "load_host_tool"); !slices.Equal(names, want) || strings.Contains(req.System, "hoxi_schedule") || strings.Contains(req.System, "hoxi_tools") != (step == 1) {
			t.Errorf("child step=%d tools=%v want %v", step, names, want)
		}
		return []StreamEvent{{Kind: EventTextDelta, Delta: "done"}, {Kind: EventFinish, Finish: "stop"}}
	}}
	eng := NewEngine(stream, drv, newToolRegistry(), nil)
	_, agents := llm.LoadAgents(parent.WorktreeDir, nil)
	child := SubtaskRequest{SubagentType: "general", Prompt: "work"}
	for _, names := range [][]string{{"hoxi_image", "hoxi_schedule", "hoxi_tools"}, {"hoxi_image", "hoxi_schedule"}} {
		if err := parent.SetAllowedHostTools(names); err != nil {
			t.Fatal(err)
		}
		res, err := eng.runSubtask(t.Context(), parent, "build", agents, nil, child, nil)
		if err != nil || res.ReadOnly || res.SubtaskID == "" {
			t.Fatalf("child=%+v, err=%v", res, err)
		}
		child.ResumeID = res.SubtaskID
	}
	if len(stream.stepRequests) != 2 {
		t.Fatalf("child requests=%d", len(stream.stepRequests))
	}
}
