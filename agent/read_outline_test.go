package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAncestorRulesCappedWhenWorkspaceHasOwnProjectRules(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)

	parent := t.TempDir()
	if err := os.MkdirAll(filepath.Join(parent, ".hq"), 0o755); err != nil {
		t.Fatal(err)
	}
	ancestorBody := "# HQ Handbook\n" + strings.Repeat("Cross-repo operations section line.\n", 450) + "\nANCESTOR_TAIL_SENTINEL\n"
	if err := os.WriteFile(filepath.Join(parent, "AGENTS.md"), []byte(ancestorBody), 0o644); err != nil {
		t.Fatal(err)
	}

	childWithOwn := filepath.Join(parent, "app-a")
	if err := os.MkdirAll(filepath.Join(childWithOwn, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	ownBody := "# App A Rules\nOWN_PROJECT_SENTINEL\n"
	if err := os.WriteFile(filepath.Join(childWithOwn, "AGENTS.md"), []byte(ownBody), 0o644); err != nil {
		t.Fatal(err)
	}

	res := loadProjectRules(childWithOwn, nil)
	if !strings.Contains(res.Rendered, "OWN_PROJECT_SENTINEL") {
		t.Fatal("expected child project AGENTS.md to load in full")
	}
	if strings.Contains(res.Rendered, "ANCESTOR_TAIL_SENTINEL") {
		t.Fatal("expected >6KiB ancestor AGENTS.md to be capped when workspace has its own project AGENTS.md")
	}
	if !strings.Contains(res.Rendered, "ancestor rules capped at") {
		t.Fatalf("expected inline ancestor cap notice, got:\n%s", res.Rendered)
	}
	if res.OverBudget {
		t.Fatal("per-scope ancestor cap must not trigger global OverBudget warning")
	}

	// Override via ancestor_rules_max_bytes lifts the cap explicitly.
	resExpanded := loadProjectRules(childWithOwn, map[string]any{"ancestor_rules_max_bytes": 32 * 1024})
	if !strings.Contains(resExpanded.Rendered, "ANCESTOR_TAIL_SENTINEL") {
		t.Fatal("expected ancestor_rules_max_bytes override to include full ancestor AGENTS.md")
	}

	// Sub-package WITHOUT its own project rules keeps full ancestor rules.
	childWithoutOwn := filepath.Join(parent, "pkg-no-rules")
	if err := os.MkdirAll(childWithoutOwn, 0o755); err != nil {
		t.Fatal(err)
	}
	resFallback := loadProjectRules(childWithoutOwn, nil)
	if !strings.Contains(resFallback.Rendered, "ANCESTOR_TAIL_SENTINEL") {
		t.Fatal("expected workspace without its own AGENTS.md to keep full ancestor AGENTS.md")
	}
}

func TestReadToolDefaultPaginationAndEmbeddedSymbolOutline(t *testing.T) {
	dir := t.TempDir()
	var goSrc strings.Builder
	goSrc.WriteString("package demo\n\n")
	for i := 1; i <= 240; i++ {
		fmt.Fprintf(&goSrc, "// filler comment line %d\n", i)
	}
	goSrc.WriteString("type OrderSummary struct {\n\tID string\n}\n\n")
	goSrc.WriteString("func (o *OrderSummary) ComputeTotal(tax int) int {\n\treturn tax\n}\n")
	if err := os.WriteFile(filepath.Join(dir, "order.go"), []byte(goSrc.String()), 0o600); err != nil {
		t.Fatal(err)
	}

	raw, _ := json.Marshal(map[string]any{"filePath": "order.go"})
	out, err := (&readTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir, FileRevisions: NewFileRevisionTracker()}, raw)
	if err != nil {
		t.Fatalf("read order.go failed: %v", err)
	}
	if !strings.Contains(out.Output, "(showing lines 1-220 of ") {
		t.Fatalf("expected default 220-line pagination, got tail:\n%s", out.Output[max(0, len(out.Output)-400):])
	}
	if !strings.Contains(out.Output, "Remaining symbols (lines 221-") ||
		!strings.Contains(out.Output, "type OrderSummary struct") ||
		!strings.Contains(out.Output, "func (o *OrderSummary) ComputeTotal(tax int) int") {
		t.Fatalf("expected embedded symbol outline for unread tail, got tail:\n%s", out.Output[max(0, len(out.Output)-500):])
	}

	// Non-code plain text files must not emit a bogus symbol outline.
	var txtSrc strings.Builder
	for i := 1; i <= 260; i++ {
		fmt.Fprintf(&txtSrc, "func fakeTextLine%d()\n", i)
	}
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte(txtSrc.String()), 0o600); err != nil {
		t.Fatal(err)
	}
	rawTxt, _ := json.Marshal(map[string]any{"filePath": "notes.txt"})
	outTxt, err := (&readTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir, FileRevisions: NewFileRevisionTracker()}, rawTxt)
	if err != nil {
		t.Fatalf("read notes.txt failed: %v", err)
	}
	if strings.Contains(outTxt.Output, "Remaining symbols") {
		t.Fatalf("plain text file must not emit code symbol outline:\n%s", outTxt.Output[max(0, len(outTxt.Output)-300):])
	}
}
