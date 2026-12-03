package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestPatchPermissionTargetsMatchExecutedOperations(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct {
		patch   string
		files   []string
		removes bool
	}{
		{"*** Begin Patch\n*** Update File: a.txt\n@@\n *** Update File: context.txt\n-old\n+new\n*** End Patch", []string{"a.txt"}, false},
		{"--- a/old.txt\n+++ b/new.txt\n", []string{"old.txt", "new.txt"}, true},
		{"*** Begin Patch\n*** Update File: old.txt\n*** Move to: ./old.txt\n@@\n-old\n+new\n*** End Patch", []string{"old.txt"}, false},
		{"--- a/old.txt\n+++ /dev/null\n", []string{"old.txt"}, true},
		{"--- /dev/null\n+++ b/new.txt\n", []string{"new.txt"}, false},
	} {
		input, _ := json.Marshal(map[string]string{"patch": tc.patch})
		prepared, err := preparePatch(input)
		if err != nil || prepared.body != tc.patch {
			t.Fatalf("incorrect prepared patch: %v", err)
		}
		got, removes, err := prepared.permissionTargets(dir)
		var want []string
		for _, f := range tc.files {
			want = append(want, filepath.Join(dir, f))
		}
		if err != nil || !slices.Equal(got, want) || removes != tc.removes {
			t.Fatalf("targets %v, removes %t, err %v; want %v, %t", got, removes, err, want, tc.removes)
		}
	}
}

func TestPreparedPatchApprovalAndExecutionShareOneInput(t *testing.T) {
	dir := t.TempDir()
	body := "*** Begin Patch\n*** Add File: one.txt\n+reviewed\n*** End Patch"
	input, _ := json.Marshal(map[string]string{"diff": body})
	_, err := newToolRegistry().Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{Name: "apply_patch", Input: input}, func(_ context.Context, req PermissionRequest) error {
		if req.PatchBody != body || !slices.Equal(req.PatchTargets, []string{filepath.Join(dir, "one.txt")}) {
			t.Fatal("review mismatch")
		}
		// Input is an event buffer; the approved operation must not consult it again.
		copy(input, strings.Replace(string(input), "one.txt", "two.txt", 1))
		return nil
	})
	b, readErr := os.ReadFile(filepath.Join(dir, "one.txt"))
	if err != nil || readErr != nil || string(b) != "reviewed\n" {
		t.Fatalf("execution mismatch: %q %v %v", b, err, readErr)
	}
	if _, err := os.Stat(filepath.Join(dir, "two.txt")); !os.IsNotExist(err) {
		t.Fatal("unexpected second file")
	}
}

func TestAmbiguousPatchIsRejectedBeforeApproval(t *testing.T) {
	dir := t.TempDir()
	body, _ := json.Marshal("*** Begin Patch\n*** Add File: file.txt\n+content\n*** End Patch")
	for _, fields := range []string{`"Patch":` + string(body), `"patch":` + string(body) + `,"patch":` + string(body), `"diff":` + string(body) + `,"patch":` + string(body), `"patch":null`, `"patch":" "`} {
		_, err := newToolRegistry().Execute(context.Background(), ToolContext{WorktreeDir: dir}, ToolCall{Name: "apply_patch", Input: json.RawMessage("{" + fields + "}")}, func(context.Context, PermissionRequest) error { t.Fatal("invalid input reached approval"); return nil })
		if err == nil {
			t.Fatal("expected rejection")
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "file.txt")); !os.IsNotExist(err) {
		t.Fatal("invalid input wrote a file")
	}
}

func TestEnvelopeAnchorAndEndOfFile(t *testing.T) {
	const source = "class A\nmethod\n  old\nclass B\nmethod\n  old\n"
	for _, tt := range []struct{ name, body, want string }{
		{"nested anchors", "@@ class B\n@@ method\n-old\n+  new", "class A\nmethod\n  old\nclass B\nmethod\n  new\n"},
		{"end of file", "@@\n-  old\n+new\n*** End of File", "class A\nmethod\n  old\nclass B\nmethod\nnew\n"},
		{"duplicate without context", "@@\n-  old\n+new", ""},
		{"missing anchor", "@@ class C\n-  old\n+new", ""},
		{"not at EOF", "@@\n-class A\n+new\n*** End of File", ""},
		{"dangling anchor", "@@ class A", ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "a.txt")
			if err := os.WriteFile(path, []byte(source), 0600); err != nil {
				t.Fatal(err)
			}
			raw, _ := json.Marshal(map[string]string{"patch": "*** Begin Patch\n*** Update File: a.txt\n" + tt.body + "\n*** End Patch"})
			_, err := (&applyPatchTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir}, raw)
			want := tt.want
			if (err != nil) != (want == "") {
				t.Fatalf("unexpected patch result %v", err)
			}
			if want == "" {
				want = source
			}
			got, err := os.ReadFile(path)
			if err != nil || string(got) != want {
				t.Fatalf("got %q, %v", got, err)
			}
		})
	}
}

func TestEnvelopeFileDirectoryConflictPreflight(t *testing.T) {
	for _, paths := range [][]string{{"asset", "asset/part"}, {"asset/part", "asset"}} {
		dir := t.TempDir()
		raw, _ := json.Marshal(map[string]string{"patch": "*** Begin Patch\n*** Add File: " + paths[0] + "\n+one\n*** Add File: " + paths[1] + "\n+two\n*** End Patch"})
		if _, err := (&applyPatchTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir}, raw); err == nil {
			t.Fatal("expected conflicting paths to fail preflight")
		}
		if _, err := os.Stat(filepath.Join(dir, "asset")); !os.IsNotExist(err) {
			t.Fatalf("partial file or directory exists: %v", err)
		}
	}
}

func TestEnvelopeReportsCompletedWritesOnDiskFailure(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("requires POSIX directory permissions")
	}
	dir := t.TempDir()
	locked := filepath.Join(dir, "locked")
	if err := os.Mkdir(locked, 0500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0700) })
	if err := os.WriteFile(filepath.Join(locked, "probe"), nil, 0600); err == nil {
		t.Skip("filesystem permits writing to a read-only directory")
	}
	raw, _ := json.Marshal(map[string]string{"patch": "*** Begin Patch\n*** Add File: first\n+yes\n*** Add File: locked/no\n+no\n*** Add File: last\n+no\n*** End Patch"})
	out, err := (&applyPatchTool{}).Execute(context.Background(), ToolContext{WorktreeDir: dir}, raw)
	if err == nil || out.Metadata["completedMutation"] != true || out.Metadata["failedPath"] != "locked/no" || !strings.Contains(out.Output, "Already applied:\nA first") || !strings.Contains(out.Output, "Not attempted: last") {
		t.Fatalf("missing partial result: %+v %v", out, err)
	}
	if got, err := os.ReadFile(filepath.Join(dir, "first")); err != nil || string(got) != "yes\n" {
		t.Fatalf("%q %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "last")); !os.IsNotExist(err) {
		t.Fatalf("unexpected final write: %v", err)
	}
}

func TestPartialPatchInvalidatesReadsAndBoundsRetries(t *testing.T) {
	guard := newStepLoopGuard()
	patch := ToolCall{Name: "apply_patch", Input: json.RawMessage(`{"patch":"same"}`)}
	read := ToolCall{Name: "read", Input: json.RawMessage(`{"filePath":"first"}`)}
	for i := 0; i < identicalFailBlockCount; i++ {
		if blocked, _ := guard.CheckBeforeExecute(patch); blocked {
			t.Fatal("premature block")
		}
		guard.CheckBeforeExecute(read)
		guard.ObserveStepCalls([]ToolCall{patch}, []ToolOutput{{IsError: true, Metadata: map[string]any{"completedMutation": true}}}, func(string) bool { return false })
		if len(guard.readsSinceMutation) != 0 {
			t.Fatal("stale read guard after partial write")
		}
	}
	if blocked, _ := guard.CheckBeforeExecute(patch); !blocked {
		t.Fatal("repeated partial writes reset their own retry limit")
	}
}

func TestEnvelopeAnchorFallbackSafeAcceptAndStrictReject(t *testing.T) {
	const src = "" +
		"package demo\n" +
		"\n" +
		"func alpha() int {\n" +
		"	v := computeAlpha()\n" +
		"	return v\n" +
		"}\n" +
		"\n" +
		"func beta() int {\n" +
		"	v := computeBeta()\n" +
		"	return v\n" +
		"}\n" +
		"\n" +
		"func gamma() int {\n" +
		"	shared := 1\n" +
		"	return shared\n" +
		"}\n" +
		"\n" +
		"func delta() int {\n" +
		"	shared := 1\n" +
		"	return shared\n" +
		"}\n"

	t.Run("accepts stale anchor with strictly unique old body", func(t *testing.T) {
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func alpha(ctx context.Context)\n \tv := computeAlpha()\n-\treturn v\n+\treturn v + 1\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(src, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected stale anchor with unique body to succeed, got: %v", err)
		}
		if !strings.Contains(got, "computeAlpha()\n\treturn v + 1\n") || !strings.Contains(got, "computeBeta()\n\treturn v\n") {
			t.Fatalf("unexpected patched output:\n%s", got)
		}
	})

	t.Run("accepts shifted single anchor located after unique old body", func(t *testing.T) {
		// Anchor matches "func beta() int {" (after alpha), while old uniquely matches in lines[cursor:] before beta.
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func beta() int {\n \tv := computeAlpha()\n-\treturn v\n+\treturn v * 2\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(src, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected shifted anchor with unique body in lines[cursor:] to succeed, got: %v", err)
		}
		if !strings.Contains(got, "computeAlpha()\n\treturn v * 2\n") {
			t.Fatalf("unexpected patched output:\n%s", got)
		}
	})

	t.Run("prefers exact unique match before trimmed whitespace match on stale anchor", func(t *testing.T) {
		const wsSrc = "func one() {\n    target()\n}\nfunc two() {\n\ttarget()\n}\n"
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: ws.go\n@@ func staleHeader()\n-    target()\n+    updated()\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(wsSrc, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected exact unique match to win over whitespace-normalized match, got: %v", err)
		}
		want := "func one() {\n    updated()\n}\nfunc two() {\n\ttarget()\n}\n"
		if got != want {
			t.Fatalf("got:\n%q\nwant:\n%q", got, want)
		}
	})

	t.Run("accepts unique trimmed-whitespace match on stale anchor", func(t *testing.T) {
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func staleBeta()\n   v := computeBeta()\n-  return v\n+\treturn v + 10\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(src, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected unique trimmed-whitespace match on stale anchor to succeed, got: %v", err)
		}
		if !strings.Contains(got, "computeBeta()\n\treturn v + 10\n") {
			t.Fatalf("unexpected patched output:\n%s", got)
		}
	})

	t.Run("rejects stale anchor with ambiguous old body", func(t *testing.T) {
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func nonexistent()\n \tshared := 1\n-\treturn shared\n+\treturn shared + 1\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := applyPatchHunks(src, ops[0].hunks); err == nil || !strings.Contains(err.Error(), "ambiguous") {
			t.Fatalf("expected ambiguous error for stale anchor + duplicate body, got: %v", err)
		}
	})

	t.Run("rejects stale anchor with whitespace-ambiguous old body", func(t *testing.T) {
		const wsDup = "func a() {\n  dup()\n}\nfunc b() {\n    dup()\n}\n"
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: ws.go\n@@ func stale()\n-dup()\n+fixed()\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := applyPatchHunks(wsDup, ops[0].hunks); err == nil || !strings.Contains(err.Error(), "ambiguous") {
			t.Fatalf("expected ambiguous error for whitespace-ambiguous fallback, got: %v", err)
		}
	})

	t.Run("rejects shifted single anchor when old body is ambiguous", func(t *testing.T) {
		// Anchor matches "func delta() int {" (after gamma), while old matches in both gamma and delta.
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func delta() int {\n-\treturn v\n+\treturn 0\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := applyPatchHunks(src, ops[0].hunks); err == nil || !strings.Contains(err.Error(), "ambiguous") {
			t.Fatalf("expected ambiguous error for shifted anchor + ambiguous body, got: %v", err)
		}
	})

	t.Run("rejects empty old pure insertion with unmatched anchor", func(t *testing.T) {
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func doesNotExist()\n+// injected line\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := applyPatchHunks(src, ops[0].hunks); err == nil || !strings.Contains(err.Error(), "did not match") {
			t.Fatalf("expected rejection for empty old with bad anchor, got: %v", err)
		}
	})

	t.Run("rejects out-of-order hunks even when second hunk has stale anchor and unique body", func(t *testing.T) {
		// Hunk 1 patches beta (advancing cursor past alpha); Hunk 2 tries to patch alpha (before cursor).
		ops, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func beta() int {\n \tv := computeBeta()\n-\treturn v\n+\treturn v + 2\n@@ func staleAlpha()\n \tv := computeAlpha()\n-\treturn v\n+\treturn v + 1\n*** End Patch")
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := applyPatchHunks(src, ops[0].hunks); err == nil || !strings.Contains(err.Error(), "did not match") {
			t.Fatalf("expected out-of-order hunk before cursor to be rejected, got: %v", err)
		}
	})

	t.Run("honors End of File constraint on stale anchor fallback", func(t *testing.T) {
		opsOK, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func staleDelta()\n \treturn shared\n-}\n+}\n+// eof\n*** End of File\n*** End Patch")
		if err != nil {
			t.Fatalf("parse eof ok: %v", err)
		}
		got, err := applyPatchHunks(src, opsOK[0].hunks)
		if err != nil || !strings.HasSuffix(got, "\n// eof\n") {
			t.Fatalf("expected EOF fallback with stale anchor to succeed, err=%v got=%q", err, got)
		}

		opsBad, err := parseMultiFilePatch("*** Begin Patch\n*** Update File: demo.go\n@@ func staleAlpha()\n \tv := computeAlpha()\n-\treturn v\n+\treturn 0\n*** End of File\n*** End Patch")
		if err != nil {
			t.Fatalf("parse eof bad: %v", err)
		}
		if _, err := applyPatchHunks(src, opsBad[0].hunks); err == nil {
			t.Fatal("expected non-EOF unique hunk with End of File marker to be rejected")
		}
	})
}

func TestEnvelopeContextSeekAndScopedAnchoring(t *testing.T) {
	t.Run("context-only seek hunk anchors closing brace inside function scope", func(t *testing.T) {
		const goSrc = "" +
			"package demo\n\n" +
			"func first() string {\n" +
			"\treturn \"a\"\n" +
			"}\n\n" +
			"func second() string {\n" +
			"\treturn \"b\"\n" +
			"}\n"
		patch := "*** Begin Patch\n*** Update File: demo.go\n" +
			"@@\n func first() string {\n" +
			"@@\n }\n+\n+func between() string {\n+\treturn \"mid\"\n+}\n" +
			"*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(goSrc, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected context-seek closing brace patch to succeed, got: %v", err)
		}
		want := "" +
			"package demo\n\n" +
			"func first() string {\n" +
			"\treturn \"a\"\n" +
			"}\n\n" +
			"func between() string {\n" +
			"\treturn \"mid\"\n" +
			"}\n\n" +
			"func second() string {\n" +
			"\treturn \"b\"\n" +
			"}\n"
		if got != want {
			t.Fatalf("got:\n%s\nwant:\n%s", got, want)
		}
	})

	t.Run("chained context-only seek hunks narrow closing brace inside nested block", func(t *testing.T) {
		const goSrc = "" +
			"package demo\n\n" +
			"func handle() {\n" +
			"\tif avail <= 0 {\n" +
			"\t\treturn\n" +
			"\t}\n" +
			"\tscope := build()\n" +
			"\tif other {\n" +
			"\t\tnoop()\n" +
			"\t}\n" +
			"}\n\n" +
			"func handle2() {\n" +
			"\tscope := build()\n" +
			"}\n"
		patch := "*** Begin Patch\n*** Update File: demo.go\n" +
			"@@\n \tif avail <= 0 {\n" +
			"@@\n \t}\n" +
			"@@\n-\tscope := build()\n+\tscope := buildChecked()\n" +
			"*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(goSrc, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected chained context-seek patch to succeed, got: %v", err)
		}
		if !strings.Contains(got, "\t}\n\tscope := buildChecked()\n") || !strings.Contains(got, "func handle2() {\n\tscope := build()\n}") {
			t.Fatalf("unexpected patched output:\n%s", got)
		}
	})

	t.Run("multiline signature context-seek disambiguates identical bodies across sibling functions", func(t *testing.T) {
		const tsSrc = "" +
			"export function flushEditing(\n" +
			"  sessionID: string,\n" +
			"): string | null {\n" +
			"  const entry = map.get(sessionID);\n" +
			"  if (!entry) return null;\n" +
			"  map.delete(sessionID);\n" +
			"  return entry;\n" +
			"}\n\n" +
			"export function commitEditing(\n" +
			"  sessionID: string,\n" +
			"): string | null {\n" +
			"  const entry = map.get(sessionID);\n" +
			"  if (!entry) return null;\n" +
			"  map.delete(sessionID);\n" +
			"  return entry;\n" +
			"}\n"
		patch := "*** Begin Patch\n*** Update File: queue.ts\n" +
			"@@\n export function flushEditing(\n" +
			"@@\n   const entry = map.get(sessionID);\n   if (!entry) return null;\n-  map.delete(sessionID);\n+  clearEdit(sessionID);\n" +
			"@@\n export function commitEditing(\n" +
			"@@\n   const entry = map.get(sessionID);\n   if (!entry) return null;\n-  map.delete(sessionID);\n+  clearEdit(sessionID);\n" +
			"*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(tsSrc, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected multiline signature context-seek patch to succeed, got: %v", err)
		}
		if strings.Count(got, "clearEdit(sessionID);") != 2 || strings.Contains(got, "map.delete(sessionID);") {
			t.Fatalf("unexpected patched output:\n%s", got)
		}
	})

	t.Run("strictly rejects ambiguity inside the same anchored block and reports line numbers", func(t *testing.T) {
		const dupInBlock = "" +
			"func same() error {\n" +
			"\tif a {\n" +
			"\t\treturn err\n" +
			"\t}\n" +
			"\tif b {\n" +
			"\t\treturn err\n" +
			"\t}\n" +
			"\treturn nil\n" +
			"}\n"
		patch := "*** Begin Patch\n*** Update File: dup.go\n" +
			"@@ func same() error {\n" +
			"-\t\treturn err\n" +
			"+\t\treturn wrap(err)\n" +
			"*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		_, err = applyPatchHunks(dupInBlock, ops[0].hunks)
		if err == nil || !strings.Contains(err.Error(), "ambiguous match") || !strings.Contains(err.Error(), "L3") || !strings.Contains(err.Error(), "L6") {
			t.Fatalf("expected ambiguous error with L3 and L6, got: %v", err)
		}
	})

	t.Run("unanchored duplicate hunk still rejected with line numbers", func(t *testing.T) {
		const dupSrc = "a\nrepeat\nb\nrepeat\nc\n"
		patch := "*** Begin Patch\n*** Update File: dup.txt\n@@\n-repeat\n+fixed\n*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		_, err = applyPatchHunks(dupSrc, ops[0].hunks)
		if err == nil || !strings.Contains(err.Error(), "ambiguous match") || !strings.Contains(err.Error(), "L2") || !strings.Contains(err.Error(), "L4") {
			t.Fatalf("expected ambiguous error citing L2 and L4, got: %v", err)
		}
	})

	t.Run("plain statement anchor spans sibling nested blocks within enclosing function", func(t *testing.T) {
		const goSrc = "" +
			"func first() {\n" +
			"\tinitFirst()\n" +
			"\tif ok {\n" +
			"\t\tnoop()\n" +
			"\t}\n" +
			"\tfinish()\n" +
			"}\n\n" +
			"func second() {\n" +
			"\tfinish()\n" +
			"}\n"
		patch := "*** Begin Patch\n*** Update File: demo.go\n" +
			"@@\n \tinitFirst()\n" +
			"@@\n-\tfinish()\n+\tfinishFirst()\n" +
			"*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		got, err := applyPatchHunks(goSrc, ops[0].hunks)
		if err != nil {
			t.Fatalf("expected plain statement anchor to reach sibling finish() inside first(), got: %v", err)
		}
		if !strings.Contains(got, "\tfinishFirst()\n}\n\nfunc second() {\n\tfinish()\n}") {
			t.Fatalf("unexpected patched output:\n%s", got)
		}
	})

	t.Run("trailing unmatched pure-context hunk is still rejected", func(t *testing.T) {
		const src = "line one\nline two\n"
		patch := "*** Begin Patch\n*** Update File: a.txt\n@@\n-line one\n+line 1\n@@\n missing trailing context\n*** End Patch"
		ops, err := parseMultiFilePatch(patch)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := applyPatchHunks(src, ops[0].hunks); err == nil || !strings.Contains(err.Error(), "did not match") {
			t.Fatalf("expected trailing invalid pure-context hunk to be rejected, got: %v", err)
		}
	})
}

func TestCodeIndexPromptGuidanceBeforeLargeFullFileReads(t *testing.T) {
	for _, preferApplyPatch := range []bool{false, true} {
		prompt := buildNativeGuidanceBlockForTarget("build", 0, nil, false, preferApplyPatch)
		for _, want := range []string{"Prefer hoxi_code_index", "search", "context", "inspect", "full-file reads"} {
			if !strings.Contains(prompt, want) {
				t.Fatalf("preferApplyPatch=%v: expected %q in native guidance:\n%s", preferApplyPatch, want, prompt)
			}
		}
	}
	desc := (&hoxiCodeIndexTool{}).Description()
	for _, want := range []string{"full-file reads", "search", "context", "inspect"} {
		if !strings.Contains(desc, want) {
			t.Fatalf("expected %q in hoxi_code_index description:\n%s", want, desc)
		}
	}
}
