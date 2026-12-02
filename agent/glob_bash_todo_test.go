package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestLongFileListingsResumeAfterLastVisibleEntry(t *testing.T) {
	dir := t.TempDir()
	want := make(map[string]bool)
	for i := range 215 {
		name := fmt.Sprintf("%03d-%s.go", i, strings.Repeat("a", 170))
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
		want[name] = true
	}
	for _, tool := range []string{"read", "glob"} {
		t.Run(tool, func(t *testing.T) {
			registry := newToolRegistry()
			offset := 0
			if tool == "read" {
				offset = 1
			}
			seen := make(map[string]bool)
			for {
				args := map[string]any{"offset": offset}
				if tool == "read" {
					args["filePath"] = "."
				} else {
					args["pattern"] = "*.go"
				}
				input, _ := json.Marshal(args)
				out, err := registry.Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{Name: tool, Input: input}, nil)
				if err != nil {
					t.Fatal(err)
				}
				rows, _, _ := strings.Cut(out.Output, "\n(")
				names := strings.Split(rows, "\n")
				for _, name := range names {
					if !want[name] || seen[name] {
						t.Fatalf("partial or repeated entry on page starting at %d: %.55q", offset, name)
					}
					seen[name] = true
				}
				next, more := out.Metadata["nextOffset"].(int)
				if !more {
					break
				}
				if next != offset+len(names) || !strings.Contains(out.Output, fmt.Sprintf("offset=%d", next)) {
					t.Fatalf("cursor %d does not follow %d visible names at %d", next, len(names), offset)
				}
				offset = next
			}
			if len(seen) != len(want) {
				t.Fatalf("received %d of %d filenames", len(seen), len(want))
			}
		})
	}
}

func TestReadDirectoryEntryLimit(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"a", "b", "c"} {
		if err := os.Mkdir(filepath.Join(dir, name), 0700); err != nil {
			t.Fatal(err)
		}
	}
	out, err := (&readTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir}, json.RawMessage(`{"filePath":".","offset":2,"limit":1}`))
	if err != nil || !strings.HasPrefix(out.Output, "b/\n(") || out.Metadata["nextOffset"] != 3 {
		t.Fatalf("unexpected directory page: %q %v %v", out.Output, out.Metadata, err)
	}
}

func TestGlobDoublestarBracesAndGitignore(t *testing.T) {
	if !matchGlob("internal/**/*.ts", "internal/index.ts") {
		t.Fatal("expected internal/**/*.ts to match zero-depth internal/index.ts")
	}
	if !matchGlob("internal/**/*.ts", "internal/a/b/c/deep.ts") {
		t.Fatal("expected internal/**/*.ts to match multi-depth nested file")
	}
	if !matchGlob("**/*.{ts,tsx}", "web/src/App.tsx") || !matchGlob("**/*.{ts,tsx}", "src/util.ts") {
		t.Fatal("expected brace + doublestar pattern to match both .ts and .tsx")
	}
	if matchGlob("internal/**/*.ts", "other/a/b.ts") {
		t.Fatal("expected internal/**/*.ts not to match outside prefix")
	}

	ws := t.TempDir()
	outside := t.TempDir()
	mustWrite := func(rel, body string) {
		full := filepath.Join(ws, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mustWrite(".gitignore", "dist/\n*.log\n!keep.log\nsecret_dir/\n")
	mustWrite("src/nested/.gitignore", "*.gen.ts\n")
	mustWrite("src/app.ts", "export const needle = 1;\n")
	mustWrite("src/nested/view.tsx", "export const needle = 2;\n")
	mustWrite("src/nested/api.gen.ts", "export const needle = 3;\n")
	mustWrite("dist/bundle.ts", "export const needle = 4;\n")
	mustWrite("debug.log", "needle ignored log\n")
	mustWrite("keep.log", "needle negated keep\n")
	mustWrite("secret_dir/inside.ts", "export const needle = 5;\n")
	mustWrite("secret_dir/keep.log", "needle inside excluded dir must stay skipped\n")
	mustWrite(".next/cache.ts", "export const needle = 6;\n")

	if runtime.GOOS != "windows" {
		outsideSecret := filepath.Join(outside, "escape.ts")
		_ = os.WriteFile(outsideSecret, []byte("export const needle = 99;\n"), 0o644)
		_ = os.Symlink(outsideSecret, filepath.Join(ws, "src", "escape_link.ts"))
	}

	reg := newToolRegistry()

	// 1. Glob with doublestar + braces honors .gitignore, nested .gitignore, and skips .next
	globRes, _ := reg.Execute(context.Background(), ToolContext{WorktreeDir: ws}, ToolCall{ID: "c1", Name: "glob", Input: json.RawMessage(`{"pattern":"**/*.{ts,tsx,log}"}`)}, nil)
	if globRes.IsError {
		t.Fatalf("glob failed: %s", globRes.Output)
	}
	for _, want := range []string{"src/app.ts", "src/nested/view.tsx", "keep.log"} {
		if !strings.Contains(globRes.Output, want) {
			t.Fatalf("expected glob output to contain %q, got:\n%s", want, globRes.Output)
		}
	}
	for _, forbidden := range []string{"dist/bundle.ts", "src/nested/api.gen.ts", "debug.log", "secret_dir/inside.ts", "secret_dir/keep.log", ".next/cache.ts", "escape_link.ts"} {
		if strings.Contains(globRes.Output, forbidden) {
			t.Fatalf("expected glob output to exclude %q, got:\n%s", forbidden, globRes.Output)
		}
	}

	// 2. Explicit path into an ignored directory still searches inside that directory
	explicitRes, _ := reg.Execute(context.Background(), ToolContext{WorktreeDir: ws}, ToolCall{ID: "c2", Name: "glob", Input: json.RawMessage(`{"path":"secret_dir","pattern":"*.ts"}`)}, nil)
	if explicitRes.IsError || !strings.Contains(explicitRes.Output, "inside.ts") {
		t.Fatalf("expected explicit path into ignored dir to return inside.ts, got: %s", explicitRes.Output)
	}

	// 3. Grep respects .gitignore + !keep.log negation + brace include filter
	grepRes, _ := reg.Execute(context.Background(), ToolContext{WorktreeDir: ws}, ToolCall{ID: "c3", Name: "grep", Input: json.RawMessage(`{"pattern":"needle","include":"**/*.{ts,tsx,log}"}`)}, nil)
	if grepRes.IsError {
		t.Fatalf("grep failed: %s", grepRes.Output)
	}
	if !strings.Contains(grepRes.Output, "keep.log") || !strings.Contains(grepRes.Output, "src/nested/view.tsx") {
		t.Fatalf("expected grep to find negated keep.log and view.tsx, got:\n%s", grepRes.Output)
	}
	if strings.Contains(grepRes.Output, "debug.log") || strings.Contains(grepRes.Output, "api.gen.ts") || strings.Contains(grepRes.Output, "dist/bundle.ts") {
		t.Fatalf("expected grep to exclude gitignored files, got:\n%s", grepRes.Output)
	}
}

func TestGlobCrossRootStaticPrefixAndGitignore(t *testing.T) {
	parent, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	primary := filepath.Join(parent, "gopanel")
	sibling := filepath.Join(parent, "gopanel-pro")
	outside := filepath.Join(parent, "other-secret")
	for _, dir := range []string{
		primary,
		filepath.Join(sibling, ".git"),
		filepath.Join(sibling, "modules", "alerts", "sub"),
		outside,
	} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite := func(full, body string) {
		t.Helper()
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite(filepath.Join(sibling, ".gitignore"), "*.ignored_test.go\n")
	mustWrite(filepath.Join(sibling, ".env"), "SECRET=1\n")
	mustWrite(filepath.Join(sibling, "modules", "alerts", "rule_test.go"), "package alerts\n")
	mustWrite(filepath.Join(sibling, "modules", "alerts", "skip.ignored_test.go"), "package alerts\n")
	mustWrite(filepath.Join(sibling, "modules", "alerts", "sub", "deep_test.go"), "package sub\n")
	mustWrite(filepath.Join(outside, "escape_test.go"), "package outside\n")
	if runtime.GOOS != "windows" {
		_ = os.Symlink(filepath.Join(outside, "escape_test.go"), filepath.Join(sibling, "modules", "alerts", "link_test.go"))
	}

	reg := newToolRegistry()
	vettedTC := ToolContext{WorktreeDir: primary, PermissionVetted: true}

	// 1. Relative sibling prefix `../gopanel-pro/modules/alerts/**/*_test.go` finds nested tests,
	// preserves prefix in returned paths, honors sibling .gitignore, and skips escaping symlinks.
	res, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g1", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/alerts/**/*_test.go"}`),
	}, nil)
	if res.IsError {
		t.Fatalf("sibling recursive glob failed: %s", res.Output)
	}
	for _, want := range []string{
		"../gopanel-pro/modules/alerts/rule_test.go",
		"../gopanel-pro/modules/alerts/sub/deep_test.go",
	} {
		if !strings.Contains(res.Output, want) {
			t.Fatalf("expected output to contain %q, got:\n%s", want, res.Output)
		}
	}
	for _, forbidden := range []string{"skip.ignored_test.go", "link_test.go", ".env"} {
		if strings.Contains(res.Output, forbidden) {
			t.Fatalf("expected output to exclude %q, got:\n%s", forbidden, res.Output)
		}
	}

	// 2. Non-recursive anchored suffix `*.go` matches direct children only (not sub/deep_test.go).
	anchored, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g2", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/alerts/*.go"}`),
	}, nil)
	if anchored.IsError || !strings.Contains(anchored.Output, "../gopanel-pro/modules/alerts/rule_test.go") || strings.Contains(anchored.Output, "deep_test.go") {
		t.Fatalf("unexpected anchored glob output:\n%s", anchored.Output)
	}

	// 3. Absolute sibling prefix works identically.
	absPat := filepath.ToSlash(filepath.Join(sibling, "modules", "alerts")) + "/**/*_test.go"
	absRes, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g3", Name: "glob", Input: json.RawMessage(fmt.Sprintf(`{"pattern":%q}`, absPat)),
	}, nil)
	if absRes.IsError || !strings.Contains(absRes.Output, filepath.ToSlash(filepath.Join(sibling, "modules", "alerts", "sub", "deep_test.go"))) {
		t.Fatalf("unexpected absolute prefix glob output:\n%s", absRes.Output)
	}

	// 4. Literal file path and trailing slash directory path work.
	litRes, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g4", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/alerts/rule_test.go"}`),
	}, nil)
	if litRes.IsError || strings.TrimSpace(litRes.Output) != "../gopanel-pro/modules/alerts/rule_test.go" {
		t.Fatalf("unexpected literal sibling glob output: %q", litRes.Output)
	}
	dirRes, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g5", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/alerts/"}`),
	}, nil)
	if dirRes.IsError || !strings.Contains(dirRes.Output, "../gopanel-pro/modules/alerts/sub/deep_test.go") {
		t.Fatalf("unexpected trailing-slash sibling glob output:\n%s", dirRes.Output)
	}

	// 5. Without PermissionVetted, cross-root glob stays strictly blocked outside WorktreeDir
	// (including for nonexistent paths outside workspace — no existence oracle).
	unvettedRes, _ := reg.Execute(context.Background(), ToolContext{WorktreeDir: primary, PermissionVetted: false}, ToolCall{
		ID: "g6", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/alerts/**/*_test.go"}`),
	}, nil)
	if !unvettedRes.IsError || !strings.Contains(unvettedRes.Output, "outside workspace") {
		t.Fatalf("expected unvetted cross-root glob to fail outside workspace, got isError=%v out=%q", unvettedRes.IsError, unvettedRes.Output)
	}
	unvettedMissing, _ := reg.Execute(context.Background(), ToolContext{WorktreeDir: primary, PermissionVetted: false}, ToolCall{
		ID: "g6b", Name: "glob", Input: json.RawMessage(`{"pattern":"../nonexistent-outside/dir/**/*.go"}`),
	}, nil)
	if !unvettedMissing.IsError || !strings.Contains(unvettedMissing.Output, "outside workspace") {
		t.Fatalf("expected unvetted nonexistent cross-root glob to fail outside workspace without leaking ENOENT, got isError=%v out=%q", unvettedMissing.IsError, unvettedMissing.Output)
	}

	// 6. Vetted nonexistent cross-root subdirectory returns (no matching files) cleanly instead of ENOENT.
	missingSub, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g6c", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/future/**/*_test.go"}`),
	}, nil)
	if missingSub.IsError || missingSub.Output != "(no matching files)" {
		t.Fatalf("expected vetted nonexistent cross-root subdir to return (no matching files), got isError=%v out=%q", missingSub.IsError, missingSub.Output)
	}

	// 7. Symlinked root directory descends properly, while directory symlinks and .git symlinks are skipped.
	if runtime.GOOS != "windows" {
		_ = os.Symlink(filepath.Join(sibling, "modules", "alerts"), filepath.Join(sibling, "alerts-link"))
		_ = os.Symlink(filepath.Join(sibling, "modules", "alerts", "sub"), filepath.Join(sibling, "modules", "alerts", "sub-dir-link"))
		mustWrite(filepath.Join(sibling, ".git", "config"), "[core]\n")
		_ = os.Symlink(filepath.Join(sibling, ".git", "config"), filepath.Join(sibling, "modules", "alerts", "git_config_test.go"))

		symRootRes, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
			ID: "g7a", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/alerts-link/**/*_test.go"}`),
		}, nil)
		if symRootRes.IsError || !strings.Contains(symRootRes.Output, "../gopanel-pro/alerts-link/sub/deep_test.go") {
			t.Fatalf("expected symlinked root directory to descend, got isError=%v out=%q", symRootRes.IsError, symRootRes.Output)
		}
		if strings.Contains(symRootRes.Output, "git_config_test.go") || strings.Contains(symRootRes.Output, "sub-dir-link") {
			t.Fatalf("expected .git symlink and dir symlink to be skipped, got:\n%s", symRootRes.Output)
		}
	}

	// 8. Mid-path `..` after named segment is not lifted (matches nothing instead of traversing).
	midDotDot, _ := reg.Execute(context.Background(), vettedTC, ToolCall{
		ID: "g8", Name: "glob", Input: json.RawMessage(`{"pattern":"../gopanel-pro/modules/../alerts/**/*_test.go"}`),
	}, nil)
	if midDotDot.IsError || midDotDot.Output != "(no matching files)" {
		t.Fatalf("expected mid-path dotdot glob not to lift, got isError=%v out=%q", midDotDot.IsError, midDotDot.Output)
	}
}

func TestBashOutputCompactionAndStreaming(t *testing.T) {
	noisy := "\x1b[32mDownloading 10%\x1b[0m\r\x1b[32mDownloading 50%\x1b[0m\rDownloading 100%\n\x1b]0;WindowTitle\x07Build ready\n"
	cleaned := stripTerminalControlNoise(noisy)
	if strings.Contains(cleaned, "10%") || strings.Contains(cleaned, "\x1b") || !strings.Contains(cleaned, "Downloading 100%\nBuild ready") {
		t.Fatalf("unexpected cleaned terminal output: %q", cleaned)
	}

	// Passing verbose go test log (> 4 KiB) should condense cleanly
	var passLines []string
	for i := 0; i < 120; i++ {
		passLines = append(passLines, fmt.Sprintf("ok  \tgithub.com/acme/pkg%03d\t0.012s", i))
	}
	condensed := compactBashToolOutput(json.RawMessage(`{"command":"go test ./..."}`), strings.Join(passLines, "\n"), false, maxToolOutputBytes)
	if !strings.Contains(condensed, "lines of passing check output omitted") {
		t.Fatalf("expected passing check output to be condensed, got len=%d:\n%s", len(condensed), condensed)
	}

	// Passing go test output with t.Log lines (file_test.go:42: msg) must still condense when exit code is 0
	var logPassLines []string
	for i := 0; i < 120; i++ {
		logPassLines = append(logPassLines, fmt.Sprintf("    worker_test.go:%d: completed iteration %03d cleanly", i+10, i))
	}
	logPassLines = append(logPassLines, "PASS", "ok  \tgithub.com/acme/worker\t0.120s")
	condensedLogs := compactBashToolOutput(json.RawMessage(`{"command":"go test -v ./..."}`), strings.Join(logPassLines, "\n"), false, maxToolOutputBytes)
	if !strings.Contains(condensedLogs, "lines of passing check output omitted") {
		t.Fatalf("expected passing go test log with t.Log lines to condense, got len=%d", len(condensedLogs))
	}

	// Large (> 32 KiB) output with a compiler error in the middle preserves failure excerpt
	var midLines []string
	for i := 0; i < 450; i++ {
		midLines = append(midLines, fmt.Sprintf("info: compiling module_%04d with standard flags...", i))
	}
	midLines = append(midLines,
		"internal/core/handler.go:88:14: undefined: missingCriticalHelper",
		"FAIL\tgithub.com/acme/internal/core [build failed]",
	)
	for i := 0; i < 450; i++ {
		midLines = append(midLines, fmt.Sprintf("info: post-step cleanup artifact_%04d completed...", i))
	}
	bigOut := strings.Join(midLines, "\n") + "\n\n[exit code: 2]"
	bounded := compactBashToolOutput(json.RawMessage(`{"command":"go test ./..."}`), bigOut, true, maxToolOutputBytes)
	if !strings.Contains(bounded, "missingCriticalHelper") || !strings.Contains(bounded, "[failure excerpt from middle of log]") {
		t.Fatalf("expected middle compiler error to survive compaction + bounding, got:\n%s", bounded)
	}

	// Streaming bash runner forwards cleaned progress via OnToolOutput
	ws := t.TempDir()
	var streamed []string
	reg := newToolRegistry()
	res, _ := reg.Execute(context.Background(), ToolContext{
		WorktreeDir: ws,
		StreamRunCommand: func(_ context.Context, _, _ string, capture io.Writer, onOutput func(string)) (string, int, error) {
			onOutput("step 1\r\x1b[33mstep 2\x1b[0m\n")
			return "done\n", 0, nil
		},
		OnToolOutput: func(live string) {
			streamed = append(streamed, live)
		},
	}, ToolCall{ID: "cb", Name: "bash", Input: json.RawMessage(`{"command":"echo done"}`)}, nil)
	if res.IsError || len(streamed) != 1 || streamed[0] != "step 2\n" {
		t.Fatalf("expected cleaned live streaming callback 'step 2\\n', got err=%v streamed=%+v", res.IsError, streamed)
	}
}

func TestSessionTodoSeedAndDelete(t *testing.T) {
	sid := "ses_todo_lifecycle_test"
	DeleteSessionTodos(sid)
	t.Cleanup(func() { DeleteSessionTodos(sid) })

	SeedSessionTodosIfAbsent(sid, []TodoItem{
		{ID: "1", Content: "Restore after restart", Status: "in_progress"},
	})
	reg := newToolRegistry()
	readRes, _ := reg.Execute(context.Background(), ToolContext{SessionID: sid, WorktreeDir: t.TempDir()}, ToolCall{ID: "t1", Name: "todoread", Input: json.RawMessage(`{}`)}, nil)
	if readRes.IsError || !strings.Contains(readRes.Output, "Restore after restart") {
		t.Fatalf("expected seeded todo from todoread, got: %s", readRes.Output)
	}

	// Seeding again must not overwrite active session state
	_, _ = reg.Execute(context.Background(), ToolContext{SessionID: sid, WorktreeDir: t.TempDir()}, ToolCall{
		ID:    "t2",
		Name:  "todowrite",
		Input: json.RawMessage(`{"todos":[{"id":"1","content":"Updated live","status":"completed"}]}`),
	}, nil)
	SeedSessionTodosIfAbsent(sid, []TodoItem{
		{ID: "1", Content: "Stale disk copy", Status: "pending"},
	})
	readRes2, _ := reg.Execute(context.Background(), ToolContext{SessionID: sid, WorktreeDir: t.TempDir()}, ToolCall{ID: "t3", Name: "todoread", Input: json.RawMessage(`{}`)}, nil)
	if !strings.Contains(readRes2.Output, "Updated live") || strings.Contains(readRes2.Output, "Stale disk copy") {
		t.Fatalf("expected SeedSessionTodosIfAbsent not to clobber active todos, got: %s", readRes2.Output)
	}

	DeleteSessionTodos(sid)
	readRes3, _ := reg.Execute(context.Background(), ToolContext{SessionID: sid, WorktreeDir: t.TempDir()}, ToolCall{ID: "t4", Name: "todoread", Input: json.RawMessage(`{}`)}, nil)
	if strings.TrimSpace(readRes3.Output) != "[]" {
		t.Fatalf("expected DeleteSessionTodos to clear session checklist to [], got: %s", readRes3.Output)
	}
}

func TestBashTimeoutClampsAboveMaxInsteadOfFallingBackToDefault(t *testing.T) {
	for _, tc := range []struct {
		in   int
		want time.Duration
	}{
		{0, defaultBashTimeout},
		{-100, defaultBashTimeout},
		{30_000, 30 * time.Second},
		{600_000, maxBashTimeout},
		{1_800_000, maxBashTimeout},
	} {
		if got := resolveBashTimeout(tc.in); got != tc.want {
			t.Fatalf("resolveBashTimeout(%d) = %v, want %v", tc.in, got, tc.want)
		}
	}

	var observedRemaining time.Duration
	reg := newToolRegistry()
	res, err := reg.Execute(context.Background(), ToolContext{
		WorktreeDir: t.TempDir(),
		RunCommand: func(ctx context.Context, _, _ string) (string, int, error) {
			dl, ok := ctx.Deadline()
			if !ok {
				t.Fatal("expected deadline on foreground bash context")
			}
			observedRemaining = time.Until(dl)
			return "ok\n", 0, nil
		},
	}, ToolCall{ID: "bt1", Name: "bash", Input: json.RawMessage(`{"command":"./verify.sh","timeoutMs":1800000}`)}, nil)
	if err != nil || res.IsError {
		t.Fatalf("bash execution failed: err=%v res=%+v", err, res)
	}
	if observedRemaining < 550*time.Second || observedRemaining > maxBashTimeout+time.Second {
		t.Fatalf("expected timeoutMs=1800000 to clamp to 600s, got remaining deadline %v", observedRemaining)
	}
}
