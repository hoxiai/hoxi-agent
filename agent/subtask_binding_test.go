package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestSubtaskDedicatedBindingPrecedesHintsAndResume(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	parent := TurnRequest{SessionID: "ses_role_pin", WorktreeDir: t.TempDir(), ProviderID: "parent", ModelID: "primary"}
	t.Cleanup(func() { DeleteSessionSubtasks(parent.SessionID) })
	base := &orchestratorMockStream{responderFn: func(_ int, _ capturedOrchestratorCall) string { return sseTextChunk("child report") }}
	eng := NewDefaultEngine(&missingExecutorEndpointStream{orchestratorMockStream: base, missingProvider: "disconnected"})
	_, roles := llm.LoadAgents(parent.WorktreeDir, nil)
	setModel := func(ref string) {
		spec := roles["explore"]
		spec.Model = ref
		roles["explore"] = spec
	}
	var resumeID string
	for _, hint := range []string{"", "economy", "fast", "small", "other/provider-model"} {
		setModel("chosen/vendor/selected")
		res, err := eng.runSubtask(context.Background(), parent, "build", roles, nil, SubtaskRequest{SubagentType: "explore", Model: hint, Prompt: "inspect"}, nil)
		if err != nil || res.ProviderID != "chosen" || res.ModelID != "vendor/selected" || res.Routing != "agent_config" || !res.ReadOnly || res.SubtaskID == "" {
			t.Fatalf("hint=%q: %+v, %v", hint, res, err)
		}
		resumeID = res.SubtaskID
	}
	setModel("replacement/new-model")
	res, err := eng.runSubtask(t.Context(), parent, "build", roles, nil, SubtaskRequest{ResumeID: resumeID, Prompt: "continue"}, nil)
	if err != nil || res.ProviderID != "replacement" || res.ModelID != "new-model" || res.Routing != "agent_config" {
		t.Fatalf("resume bypassed current binding: %+v, %v", res, err)
	}
	setModel("disconnected/missing")
	res, err = eng.runSubtask(t.Context(), parent, "build", roles, nil, SubtaskRequest{SubagentType: "explore", Model: "other/legal", Prompt: "inspect"}, nil)
	if err == nil || !strings.Contains(res.Summary, "disconnected/missing") || len(base.calls) != 6 {
		t.Fatalf("unavailable model silently fell back: %+v err=%v, calls=%d", res, err, len(base.calls))
	}
	parent.Orchestrator = &OrchestratorConfig{ExecutorProviderID: "chosen", ExecutorModelID: "executor-model"}
	p, m, route, _, err := eng.resolveSubtaskModel(parent, "executor", llm.AgentSpec{}, false, "other/ignored", nil)
	if err != nil || p != "chosen" || m != "executor-model" || route != "orchestrator_executor" {
		t.Fatalf("executor binding: %s/%s (%s) %v", p, m, route, err)
	}
}

func TestSubtaskDisabledProviderFailsBeforeTransport(t *testing.T) {
	parent := TurnRequest{SessionID: "ses_disabled_role", WorktreeDir: t.TempDir(), ProviderID: "parent", ModelID: "primary"}
	parent.SetSubtaskTransport(func(_, _, _ string) (llm.StreamClient, DriverFactory, error) {
		t.Fatal("disabled model reached host transport")
		return nil, nil, nil
	})
	stream := &orchestratorMockStream{}
	eng := NewDefaultEngine(stream)
	for _, list := range []any{[]any{17, " Other ", " ChOsEn "}, []string{"other", "CHOSEN"}} {
		cfg := map[string]any{"disabled_providers": list}
		for _, binding := range []string{"chosen/model", ""} {
			roles := map[string]llm.AgentSpec{"review": {Model: binding, ReadOnly: true}}
			res, err := eng.runSubtask(t.Context(), parent, "build", roles, cfg, SubtaskRequest{
				SubagentType: "review", Model: "chosen/hint", Prompt: "inspect",
			}, nil)
			if err == nil || !strings.Contains(res.Summary, "provider is disabled") || len(stream.calls) != 0 {
				t.Fatalf("disabled provider %v: %+v, %v", list, res, err)
			}
		}
	}
}
