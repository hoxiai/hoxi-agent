package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestModelFamilyEditToolSurface(t *testing.T) {
	reg := newToolRegistry()
	toolNames := func(specs []ToolSpec) map[string]bool {
		m := make(map[string]bool, len(specs))
		for _, s := range specs {
			m[s.Name] = true
		}
		return m
	}

	// 1. Gemini / Claude / DeepSeek / OSS models get edit + multiedit and omit apply_patch.
	for _, modelID := range []string{
		"gemini-4-neon-xhigh",
		"gemini-2.5-pro",
		"claude-opus-4-6",
		"deepseek-reasoner",
		"openai/gpt-oss-120b",
	} {
		cat := newHostToolCatalog(nil)
		cat.configureModelTools(llm.StreamTarget{ModelID: modelID}, nil, nil)
		names := toolNames(cat.specs(reg, "build", 0))
		if !names["edit"] || !names["multiedit"] || !names["write"] {
			t.Fatalf("%s: expected edit+multiedit+write, got %v", modelID, names)
		}
		if names["apply_patch"] {
			t.Fatalf("%s: expected apply_patch to be omitted from build tool schema", modelID)
		}
		// Plan mode must never leak multiedit.
		planNames := toolNames(cat.specs(reg, "plan", 0))
		if planNames["multiedit"] || planNames["edit"] || planNames["apply_patch"] {
			t.Fatalf("%s: plan mode leaked mutating tools: %v", modelID, planNames)
		}
	}

	// 2. GPT-4.1 / GPT-5 / GPT-6 / Codex / o3 / o4 keep apply_patch and omit multiedit.
	for _, modelID := range []string{
		"gpt-5",
		"gpt-5.4-codex",
		"openai-codex-gpt-6.2-sol",
		"gpt-4.1",
		"o3",
		"o4-mini",
	} {
		cat := newHostToolCatalog(nil)
		cat.configureModelTools(llm.StreamTarget{ModelID: modelID}, nil, nil)
		names := toolNames(cat.specs(reg, "build", 0))
		if !names["apply_patch"] || !names["edit"] || names["multiedit"] {
			t.Fatalf("%s: expected apply_patch+edit without multiedit, got %v", modelID, names)
		}
	}

	// 3. History continuity: if an earlier turn already called apply_patch, keep apply_patch visible.
	histWithPatch := []Message{{
		Role:    RoleAssistant,
		Content: []ContentBlock{{Type: ContentToolUse, ID: "p1", Name: "apply_patch", Input: json.RawMessage(`{"patch":"..."}`)}},
	}}
	catHist := newHostToolCatalog(nil)
	catHist.configureModelTools(llm.StreamTarget{ModelID: "gemini-4-neon-xhigh"}, histWithPatch, nil)
	namesHist := toolNames(catHist.specs(reg, "build", 0))
	if !namesHist["apply_patch"] || !namesHist["multiedit"] {
		t.Fatalf("expected history using apply_patch to keep apply_patch alongside multiedit, got %v", namesHist)
	}

	// 4. Explicit config override works in both directions.
	catForcePatch := newHostToolCatalog(nil)
	catForcePatch.configureModelTools(llm.StreamTarget{ModelID: "gemini-4-neon-xhigh"}, nil, map[string]any{"edit_tool_surface": "apply_patch"})
	if !toolNames(catForcePatch.specs(reg, "build", 0))["apply_patch"] {
		t.Fatal("expected edit_tool_surface=apply_patch override to expose apply_patch")
	}
	catForceMulti := newHostToolCatalog(nil)
	catForceMulti.configureModelTools(llm.StreamTarget{ModelID: "gpt-5"}, nil, map[string]any{"edit_tool_surface": "multiedit"})
	if !toolNames(catForceMulti.specs(reg, "build", 0))["multiedit"] {
		t.Fatal("expected edit_tool_surface=multiedit override to expose multiedit")
	}
}

func TestSystemPromptGuidanceMatchesModelEditSurface(t *testing.T) {
	gemPrompt, _ := buildSystemPromptWithRulesForTarget("", "", "", "build", 0, nil, false)
	if !strings.Contains(gemPrompt, "multiedit") || strings.Contains(gemPrompt, "apply_patch") {
		t.Fatalf("non-patch model prompt should guide edit/multiedit without apply_patch:\n%s", gemPrompt)
	}
	codexPrompt, _ := buildSystemPromptWithRulesForTarget("", "", "", "build", 0, nil, true)
	if !strings.Contains(codexPrompt, "apply_patch") {
		t.Fatalf("patch-trained model prompt should mention apply_patch:\n%s", codexPrompt)
	}
}

func TestEnvelopeAnchorPrefixAndCompactUnifiedHeader(t *testing.T) {
	const src = "export async function otherProvider() {\n  const ok = false;\n  return ok;\n}\n" +
		"export async function connectProviderWithKey(opts: ConnectOptions) {\n  const ok = false;\n  return ok;\n}\n"
	dir := t.TempDir()
	path := filepath.Join(dir, "conn.ts")
	if err := os.WriteFile(path, []byte(src), 0o600); err != nil {
		t.Fatal(err)
	}

	// 1. Compact unified header without space after @@ ("@@-1,3 +1,3 @@") and truncated signature prefix anchor
	// must disambiguate an otherwise ambiguous hunk body ("const ok = false;").
	patch := "*** Begin Patch\n*** Update File: conn.ts\n@@-5,4 +5,4 @@\n@@ export async function connectProviderWithKey(\n-  const ok = false;\n+  const ok = true;\n*** End Patch"
	raw, _ := json.Marshal(map[string]string{"patch": patch})
	if _, err := (&applyPatchTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir}, raw); err != nil {
		t.Fatalf("expected compact unified header + prefix anchor to succeed: %v", err)
	}
	got, _ := os.ReadFile(path)
	want := "export async function otherProvider() {\n  const ok = false;\n  return ok;\n}\n" +
		"export async function connectProviderWithKey(opts: ConnectOptions) {\n  const ok = true;\n  return ok;\n}\n"
	if string(got) != want {
		t.Fatalf("unexpected updated content:\ngot:  %q\nwant: %q", string(got), want)
	}

	// 2. Rejection: short bogus anchor (<12 chars) must NOT prefix-match.
	if hits := findAnchorPositions(strings.Split(want, "\n"), "export", 0, false); len(hits) != 0 {
		t.Fatalf("expected short bogus anchor (<12 chars) not to prefix-match, got hits=%v", hits)
	}
	badPatch := "*** Begin Patch\n*** Update File: conn.ts\n@@ export\n-  return ok;\n+  return false;\n*** End Patch"
	rawBad, _ := json.Marshal(map[string]string{"patch": badPatch})
	if _, err := (&applyPatchTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir}, rawBad); err == nil {
		t.Fatal("expected short bogus anchor with ambiguous body to be rejected")
	}
}
