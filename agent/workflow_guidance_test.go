package agent

import (
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestWorkflowGuidanceScopeAndSafety(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	reg := newToolRegistry()
	eng := &Engine{registry: reg}
	req := TurnRequest{WorktreeDir: t.TempDir()}
	const caller = "<context>local</context>"
	const guidance = "- Use the attached tools. Preserve the literal %s."
	for _, text := range []string{"", guidance, "   "} {
		req.SetWorkflowGuidance(text)
		workflow := text == guidance
		prompt, _ := eng.assembleSystemPrompt(req, caller, "", "build", nil, llm.StreamTarget{ModelID: "gpt-5"})
		if strings.Contains(prompt, guidance) != workflow || strings.Contains(prompt, "Prefer hoxi_code_index") == workflow ||
			strings.Contains(prompt, "<openai_coding_guidance>") == workflow || !strings.Contains(prompt, hoxiUntrustedDataSafetyRule) {
			t.Fatalf("wrong guidance for workflow=%t: %s", workflow, prompt)
		}
		catalog := newHostToolCatalog(nil)
		catalog.configureTurnScope(caller, workflow)
		specs := catalog.specs(reg, "build", 0)
		if hasToolSpec(specs, "hoxi_code_index") == workflow || !hasToolSpec(specs, "question") || !hasToolSpec(specs, "mcp_call_tool") || !hasToolSpec(specs, "mcp_list_tools") {
			t.Fatalf("unexpected workflow=%t tool catalog", workflow)
		}
	}
	req.SetWorkflowGuidance(guidance)
	plan, _ := eng.assembleSystemPrompt(req, caller, "", "plan", map[string]any{"hostToolLoading": "eager"}, llm.StreamTarget{})
	for _, rule := range []string{planModeConsentGuidance, hoxiBrowserSafetyRule, hoxiComputerSafetyRule} {
		if !strings.Contains(plan, rule) {
			t.Fatalf("workflow omitted safety rule: %s", rule)
		}
	}
	req.SubtaskDepth = 1
	readOnly, _ := eng.assembleSystemPrompt(req, caller, "", "plan", nil, llm.StreamTarget{})
	if strings.Contains(readOnly, guidance) || strings.Contains(readOnly, "hoxi_code_index") || !strings.Contains(readOnly, "Do not change files") {
		t.Fatalf("unexpected read-only subtask guidance: %s", readOnly)
	}
}

func TestWorkflowGuidanceChildAndResume(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	parent := TurnRequest{SessionID: "workflow-child", Mode: "build", WorktreeDir: t.TempDir(), ProviderID: "p", ModelID: "m"}
	t.Cleanup(func() { DeleteSessionSubtasks(parent.SessionID) })
	stream := &scriptedConsentStream{}
	const guidance = "- Only process supplied inputs."
	drv := &scriptedConsentDriver{stream: stream, stepFunc: func(step int, req ModelRequest) []StreamEvent {
		if strings.Contains(req.System, guidance) != (step == 1) || hasToolSpec(req.Tools, "hoxi_code_index") != (step == 2) {
			t.Errorf("child request %d did not inherit the current turn's preset", step)
		}
		return []StreamEvent{{Kind: EventTextDelta, Delta: "done"}, {Kind: EventFinish, Finish: "stop"}}
	}}
	eng := NewEngine(stream, drv, newToolRegistry(), nil)
	_, agents := llm.LoadAgents(parent.WorktreeDir, nil)
	child := SubtaskRequest{SubagentType: "general", Prompt: "inspect"}
	for _, text := range []string{guidance, ""} {
		parent.SetWorkflowGuidance(text)
		res, err := eng.runSubtask(t.Context(), parent, "build", agents, nil, child, nil)
		if err != nil || res.SubtaskID == "" {
			t.Fatalf("child=%+v, err=%v", res, err)
		}
		child.ResumeID = res.SubtaskID
	}
	if len(stream.stepRequests) != 2 {
		t.Fatalf("child requests=%d", len(stream.stepRequests))
	}
}

func TestNativeBrowserPriorityGuidanceRespectsAllowedHostTools(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	reg := newToolRegistry()
	eng := &Engine{registry: reg}
	ws := t.TempDir()

	// Default Build mode (on-demand): instructs loading hoxi_browser.
	defaultPrompt, _ := eng.assembleSystemPrompt(TurnRequest{WorktreeDir: ws}, "", "", "build", nil, llm.StreamTarget{})
	if !strings.Contains(defaultPrompt, "prefer hoxi_browser (call load_host_tool('hoxi_browser') first)") {
		t.Fatalf("on-demand build prompt missing hoxi_browser priority hint:\n%s", defaultPrompt)
	}

	// Eager loading: instructs preferring hoxi_browser directly.
	eagerPrompt, _ := eng.assembleSystemPrompt(TurnRequest{WorktreeDir: ws}, "", "", "build", map[string]any{"hostToolLoading": "eager"}, llm.StreamTarget{})
	if !strings.Contains(eagerPrompt, "prefer hoxi_browser over") {
		t.Fatalf("eager build prompt missing hoxi_browser priority hint:\n%s", eagerPrompt)
	}

	// Restricting optional host tools to exclude hoxi_browser omits the hint.
	restricted := TurnRequest{WorktreeDir: ws}
	if err := restricted.SetAllowedHostTools([]string{"hoxi_image"}); err != nil {
		t.Fatal(err)
	}
	noBrowserPrompt, _ := eng.assembleSystemPrompt(restricted, "", "", "build", nil, llm.StreamTarget{})
	if strings.Contains(noBrowserPrompt, "prefer hoxi_browser") {
		t.Fatalf("restricted host tool scope leaked hoxi_browser hint:\n%s", noBrowserPrompt)
	}
}
