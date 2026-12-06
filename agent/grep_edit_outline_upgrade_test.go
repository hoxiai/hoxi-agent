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

func TestGrepMultilineAndFixedStrings(t *testing.T) {
	dir := t.TempDir()
	sample := "package demo\r\n\r\ntype Config struct {\r\n\tHost string\r\n\tPort int\r\n}\r\n\r\nfunc call() { _ = fn(arr[0]).$val }\r\n"
	if err := os.WriteFile(filepath.Join(dir, "cfg.go"), []byte(sample), 0o600); err != nil {
		t.Fatal(err)
	}

	reg := newToolRegistry()

	// 1. Multiline regex matches across struct lines (with CRLF)
	rawMulti, _ := json.Marshal(map[string]any{
		"pattern":      `type Config struct \{.*?Port int`,
		"multiline":    true,
		"contextLines": 1,
	})
	outMulti, err := reg.Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{Name: "grep", Input: rawMulti}, nil)
	if err != nil || outMulti.IsError {
		t.Fatalf("multiline grep failed: err=%v out=%s", err, outMulti.Output)
	}
	if !strings.Contains(outMulti.Output, "cfg.go:3: type Config struct {") ||
		!strings.Contains(outMulti.Output, "cfg.go:5: Port int") ||
		!strings.Contains(outMulti.Output, "cfg.go-6- }") {
		t.Fatalf("unexpected multiline output:\n%s", outMulti.Output)
	}

	// 2. fixedStrings matches literal metacharacters without regex escaping
	rawLit, _ := json.Marshal(map[string]any{
		"pattern":      "fn(arr[0]).$val",
		"fixedStrings": true,
	})
	outLit, err := reg.Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{Name: "grep", Input: rawLit}, nil)
	if err != nil || outLit.IsError {
		t.Fatalf("fixedStrings grep failed: err=%v out=%s", err, outLit.Output)
	}
	if !strings.Contains(outLit.Output, "cfg.go:8:") || !strings.Contains(outLit.Output, "fn(arr[0]).$val") {
		t.Fatalf("unexpected fixedStrings output:\n%s", outLit.Output)
	}
}

func TestGrepLargeDirRGPrefilterAndParallelFallbackParity(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, ".gitignore"), []byte("ignored.go\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "ignored.go"), []byte("NEEDLE_TOKEN\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".env"), []byte("API_KEY=NEEDLE_TOKEN\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "oversized.txt"), []byte(strings.Repeat("x", (2<<20)+16)), 0o600); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 80; i++ {
		body := fmt.Sprintf("package p\n// filler %d\n", i)
		if i == 17 || i == 73 {
			body += "const Target = \"NEEDLE_TOKEN\"\n"
		}
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("f_%03d.go", i)), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	run := func(disableRG bool) ToolOutput {
		t.Helper()
		prev := rgBinaryLookup
		if disableRG {
			rgBinaryLookup = func() string { return "" }
		}
		defer func() { rgBinaryLookup = prev }()

		raw, _ := json.Marshal(map[string]any{"pattern": "NEEDLE_TOKEN"})
		out, err := newToolRegistry().Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{Name: "grep", Input: raw}, nil)
		if err != nil || out.IsError {
			t.Fatalf("grep (disableRG=%v) failed: err=%v out=%s", disableRG, err, out.Output)
		}
		return out
	}

	withRG := run(false)
	withoutRG := run(true)

	for name, res := range map[string]ToolOutput{"rg": withRG, "go-parallel": withoutRG} {
		if !strings.Contains(res.Output, "f_017.go:3:") || !strings.Contains(res.Output, "f_073.go:3:") {
			t.Fatalf("[%s] missing expected hits:\n%s", name, res.Output)
		}
		if strings.Contains(res.Output, "ignored.go") || strings.Contains(res.Output, ".env") {
			t.Fatalf("[%s] leaked ignored or secret file:\n%s", name, res.Output)
		}
		if res.Metadata["skippedFiles"] != 1 {
			t.Fatalf("[%s] expected skippedFiles=1 for oversized.txt, got %+v", name, res.Metadata)
		}
	}
	if withRG.Output != withoutRG.Output {
		t.Fatalf("rg prefilter output diverged from Go parallel fallback:\n--- rg ---\n%s\n--- go ---\n%s", withRG.Output, withoutRG.Output)
	}
}

func TestEditUnicodePunctNormalizationAndMismatchHint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "service.go")
	orig := "package svc\n\nfunc Greet(name string) string {\n\t// Say \"hello\" - welcome\n\treturn \"hello \" + name\n}\n"
	if err := os.WriteFile(path, []byte(orig), 0o600); err != nil {
		t.Fatal(err)
	}
	revs := NewFileRevisionTracker()
	readIn, _ := json.Marshal(map[string]any{"filePath": "service.go"})
	if _, err := (&readTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir, FileRevisions: revs}, readIn); err != nil {
		t.Fatal(err)
	}

	// 1. Smart quotes + em-dash in oldString match ASCII equivalents via stage 4 normalization
	editIn, _ := json.Marshal(map[string]any{
		"filePath":  "service.go",
		"oldString": "// Say \u201chello\u201d \u2014 welcome\nreturn \u201chello \u201d + name",
		"newString": "// Say \"hi\" - welcome\nreturn \"hi \" + name",
	})
	out, err := (&editTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir, FileRevisions: revs}, editIn)
	if err != nil || out.IsError {
		t.Fatalf("expected Unicode punct edit to succeed: err=%v out=%s", err, out.Output)
	}
	after, _ := os.ReadFile(path)
	if !strings.Contains(string(after), "\treturn \"hi \" + name") {
		t.Fatalf("expected indentation-rebased replacement, got:\n%s", string(after))
	}

	// 2. Failed edit includes closest region line numbers & actual snippet
	badIn, _ := json.Marshal(map[string]any{
		"filePath":  "service.go",
		"oldString": "func Greet(name string) string {\n\treturn \"nonexistent\"\n}",
		"newString": "func Greet(name string) string {\n\treturn \"updated\"\n}",
	})
	_, err = (&editTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir, FileRevisions: revs}, badIn)
	if err == nil {
		t.Fatal("expected mismatched oldString to error")
	}
	if !strings.Contains(err.Error(), "Closest region in file (lines ") || !strings.Contains(err.Error(), "func Greet(name string) string {") {
		t.Fatalf("expected closest-region mismatch hint, got: %v", err)
	}
}

func TestReadOutlineIncludesIndentedClassAndImplMethods(t *testing.T) {
	t.Run("python", func(t *testing.T) {
		lines := make([]string, 0, 20)
		lines = append(lines,
			"class OrderService:",
			"    def compute_total(self, tax: int) -> int:",
			"        def local_helper():",
			"            return 1",
			"        return tax",
			"    async def submit(self):",
			"        pass",
		)
		out := extractRemainingFileOutline("order.py", lines, 0)
		if !strings.Contains(out, "class OrderService:") ||
			!strings.Contains(out, "def compute_total(self, tax: int) -> int:") ||
			!strings.Contains(out, "async def submit(self):") {
			t.Fatalf("expected python class & methods in outline:\n%s", out)
		}
		if strings.Contains(out, "local_helper") {
			t.Fatalf("expected deeply indented local helper to be excluded:\n%s", out)
		}
	})

	t.Run("typescript", func(t *testing.T) {
		lines := []string{
			"export class PaymentClient {",
			"  async submitOrder(id: string): Promise<void> {",
			"    if (id) {",
			"      return;",
			"    }",
			"  }",
			"  private validate(raw: unknown): boolean {",
			"    return true;",
			"  }",
			"}",
		}
		out := extractRemainingFileOutline("client.ts", lines, 0)
		if !strings.Contains(out, "export class PaymentClient") ||
			!strings.Contains(out, "async submitOrder(id: string): Promise<void>") ||
			!strings.Contains(out, "private validate(raw: unknown): boolean") {
			t.Fatalf("expected TS class methods in outline:\n%s", out)
		}
		if strings.Contains(out, "if (id)") {
			t.Fatalf("expected control-flow statement to be excluded:\n%s", out)
		}
	})

	t.Run("rust", func(t *testing.T) {
		lines := []string{
			"impl Engine {",
			"    pub async fn run(&self) -> Result<()> {",
			"        Ok(())",
			"    }",
			"}",
		}
		out := extractRemainingFileOutline("engine.rs", lines, 0)
		if !strings.Contains(out, "impl Engine") || !strings.Contains(out, "pub async fn run(&self) -> Result<()>") {
			t.Fatalf("expected Rust impl fn in outline:\n%s", out)
		}
	})
}
