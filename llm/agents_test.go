package llm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadAgentsAndTaskPermissions(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()

	// .claude/agents defaults to mode="subagent" and ReadOnly when tools lack write/edit/bash
	claudeAgents := filepath.Join(wsDir, ".claude", "agents")
	if err := os.MkdirAll(claudeAgents, 0o755); err != nil {
		t.Fatal(err)
	}
	secAgent := "---\nname: sec-audit\ndescription: Security auditor\ntools: Read, Grep, Glob\nsteps: 7\n---\nInspect auth boundaries carefully."
	if err := os.WriteFile(filepath.Join(claudeAgents, "sec-audit.md"), []byte(secAgent), 0o644); err != nil {
		t.Fatal(err)
	}

	// .opencode/agents defaults to mode="all" and honors permission.edit: deny
	ocAgents := filepath.Join(wsDir, ".opencode", "agents")
	if err := os.MkdirAll(ocAgents, 0o755); err != nil {
		t.Fatal(err)
	}
	archAgent := "---\ndescription: System architect\nmodel: openrouter/anthropic/claude-opus-4\npermission:\n  edit: deny\n---\nDesign clean modular boundaries."
	if err := os.WriteFile(filepath.Join(ocAgents, "architect.md"), []byte(archAgent), 0o644); err != nil {
		t.Fatal(err)
	}

	cfgDoc := map[string]any{
		"agent": map[string]any{
			"architect": map[string]any{
				"permission": map[string]any{
					"task": map[string]any{
						"*":       "deny",
						"explore": "allow",
						"sec-*":   "allow",
					},
				},
			},
			"scout": map[string]any{
				"disable": true,
			},
		},
	}

	active, byKey := LoadAgents(wsDir, cfgDoc)
	for _, disabled := range active {
		if disabled.Name == "scout" {
			t.Fatal("expected disabled agent 'scout' to be omitted from active list")
		}
	}

	sec, ok := byKey["sec-audit"]
	if !ok || sec.Mode != "subagent" || !sec.ReadOnly || sec.Steps != 7 {
		t.Fatalf("unexpected sec-audit spec: ok=%v spec=%+v", ok, sec)
	}

	arch, ok := byKey["architect"]
	if !ok || arch.Mode != "all" || !arch.ReadOnly {
		t.Fatalf("unexpected architect spec: ok=%v spec=%+v", ok, arch)
	}
	prov, mod := SplitModelRef(arch.Model)
	if prov != "openrouter" || mod != "anthropic/claude-opus-4" {
		t.Fatalf("unexpected SplitModelRef(%q) = (%q, %q)", arch.Model, prov, mod)
	}

	if !IsSubagentAllowed("architect", "explore", byKey, cfgDoc) {
		t.Fatal("expected architect to allow explore")
	}
	if !IsSubagentAllowed("architect", "sec-audit", byKey, cfgDoc) {
		t.Fatal("expected architect wildcard sec-* to allow sec-audit")
	}
	if IsSubagentAllowed("architect", "general", byKey, cfgDoc) {
		t.Fatal("expected architect '*'=deny to block general subagent")
	}
	if IsSubagentAllowed("build", "scout", byKey, cfgDoc) {
		t.Fatal("expected disabled scout subagent to be blocked")
	}
}

func TestRegisterBuiltinAgentIsolatedUntilMounted(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("HOXI_HOME", filepath.Join(home, ".hoxi"))
	wsDir := t.TempDir()

	UnregisterBuiltinAgent("ext-mode-test")
	t.Cleanup(func() { UnregisterBuiltinAgent("ext-mode-test") })

	_, defaultMap := LoadAgents(wsDir, nil)
	if _, exists := defaultMap["ext-mode-test"]; exists {
		t.Fatal("expected extension agent to be absent when no host extension is mounted")
	}

	RegisterBuiltinAgent(AgentSpec{
		Name:        "ext-mode-test",
		Description: "Optional desktop extension mode",
		Mode:        "primary",
		Prompt:      "Follow extension bundle rules strictly.",
	})

	cfgDoc := map[string]any{
		"agent": map[string]any{
			"ext-mode-test": map[string]any{
				"model": "anthropic/claude-sonnet-4-6",
			},
		},
	}
	active, byKey := LoadAgents(wsDir, cfgDoc)
	spec, ok := byKey["ext-mode-test"]
	if !ok || !spec.BuiltIn || !spec.Extension || spec.Mode != "primary" {
		t.Fatalf("expected registered extension mode in LoadAgents, got ok=%v spec=%+v", ok, spec)
	}
	if spec.Model != "anthropic/claude-sonnet-4-6" || spec.Prompt != "Follow extension bundle rules strictly." {
		t.Fatalf("expected user model override to preserve built-in prompt, got %+v", spec)
	}

	foundAfterDebug := false
	for i, item := range active {
		if item.Name == "ext-mode-test" {
			foundAfterDebug = i >= 4
			break
		}
	}
	if !foundAfterDebug {
		t.Fatalf("expected extension primary mode after core primary modes, got %+v", active)
	}

	UnregisterBuiltinAgent("ext-mode-test")
	_, cleanMap := LoadAgents(wsDir, nil)
	if _, exists := cleanMap["ext-mode-test"]; exists {
		t.Fatal("expected UnregisterBuiltinAgent to restore clean open-source agent set")
	}
}

func TestHasAnyAllowedSubagent(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("HOXI_HOME", filepath.Join(home, ".hoxi"))
	wsDir := t.TempDir()

	_, defaultMap := LoadAgents(wsDir, nil)
	if !HasAnyAllowedSubagent("build", defaultMap, nil) {
		t.Fatal("expected default policy to allow subagents")
	}
	if HasAnyAllowedSubagent("build", defaultMap, map[string]any{"permission": map[string]any{"task": "deny"}}) {
		t.Fatal("expected global permission.task=deny to disallow all subagents")
	}
	if !HasAnyAllowedSubagent("build", defaultMap, map[string]any{"permission": map[string]any{"task": "ask"}}) {
		t.Fatal("expected global permission.task=ask to keep task tool available")
	}

	perPrimaryDeny := map[string]any{
		"agent": map[string]any{
			"plan": map[string]any{
				"permission": map[string]any{"task": "deny"},
			},
			"reviewer": map[string]any{
				"mode": "primary",
				"permission": map[string]any{
					"task": map[string]any{
						"*":       "deny",
						"explore": "allow",
					},
				},
			},
			"strict": map[string]any{
				"mode": "primary",
				"permission": map[string]any{
					"task": map[string]any{"*": "deny"},
				},
			},
		},
	}
	_, policyMap := LoadAgents(wsDir, perPrimaryDeny)
	if HasAnyAllowedSubagent("plan", policyMap, perPrimaryDeny) {
		t.Fatal("expected plan with permission.task=deny to report no allowed subagents")
	}
	if !HasAnyAllowedSubagent("build", policyMap, perPrimaryDeny) {
		t.Fatal("expected build to keep subagents allowed when only plan denies task")
	}
	if !HasAnyAllowedSubagent("reviewer", policyMap, perPrimaryDeny) {
		t.Fatal("expected reviewer allowlist including explore to allow task")
	}
	if HasAnyAllowedSubagent("strict", policyMap, perPrimaryDeny) {
		t.Fatal("expected strict map {'*':'deny'} to disallow all subagents")
	}

	allDisabledCfg := map[string]any{
		"agent": map[string]any{
			"general": map[string]any{"disable": true},
			"explore": map[string]any{"disable": true},
			"scout":   map[string]any{"disable": true},
			"review":  map[string]any{"disable": true},
		},
	}
	_, disabledMap := LoadAgents(wsDir, allDisabledCfg)
	if HasAnyAllowedSubagent("build", disabledMap, allDisabledCfg) {
		t.Fatal("expected disabling every subagent to report no allowed subagents")
	}

	// Verify built-in read-only review subagent defaults.
	_, builtinMap := LoadAgents(wsDir, nil)
	rev, ok := builtinMap["review"]
	if !ok {
		t.Fatal("expected built-in 'review' subagent to be registered")
	}
	if rev.Mode != "subagent" || !rev.ReadOnly || !rev.BuiltIn || !rev.Native || rev.Steps != 12 || strings.TrimSpace(rev.Prompt) == "" {
		t.Fatalf("unexpected built-in 'review' subagent spec: %+v", rev)
	}
}
