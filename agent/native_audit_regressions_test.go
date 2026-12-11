package agent

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestEditAndWritePreserveInWorkspaceSymlink(t *testing.T) {
	ws := t.TempDir()
	realFile := filepath.Join(ws, "AGENTS.md")
	linkFile := filepath.Join(ws, "CLAUDE.md")
	if err := os.WriteFile(realFile, []byte("line 1\nold value\nline 3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("AGENTS.md", linkFile); err != nil {
		t.Fatal(err)
	}

	rev := NewFileRevisionTracker()
	tc := ToolContext{WorktreeDir: ws, FileRevisions: rev}
	if _, err := (&readTool{}).Execute(context.Background(), tc, json.RawMessage(`{"filePath":"CLAUDE.md"}`)); err != nil {
		t.Fatal(err)
	}
	if _, err := (&editTool{}).Execute(context.Background(), tc, json.RawMessage(`{"filePath":"CLAUDE.md","oldString":"old value","newString":"new value"}`)); err != nil {
		t.Fatalf("edit via symlink failed: %v", err)
	}
	lst, err := os.Lstat(linkFile)
	if err != nil {
		t.Fatal(err)
	}
	if lst.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("expected CLAUDE.md to remain a symlink after edit, got mode %v", lst.Mode())
	}
	got, err := os.ReadFile(realFile)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got), "new value") {
		t.Fatalf("expected symlink target AGENTS.md to receive edit, got %q", string(got))
	}
}

func TestStreamReadLargeTextFileAvoidsFullLoad(t *testing.T) {
	ws := t.TempDir()
	bigPath := filepath.Join(ws, "huge.log")
	f, err := os.Create(bigPath)
	if err != nil {
		t.Fatal(err)
	}
	// Write > 16 MiB so streamReadLargeTextFile path triggers.
	chunk := strings.Repeat("log line payload with steady content 0123456789abcdef\n", 1024)
	for written := 0; written <= maxReadFullTextBytes+64*1024; written += len(chunk) {
		if _, err := f.WriteString(chunk); err != nil {
			f.Close()
			t.Fatal(err)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	tc := ToolContext{WorktreeDir: ws, FileRevisions: NewFileRevisionTracker()}
	out, err := (&readTool{}).Execute(context.Background(), tc, json.RawMessage(`{"filePath":"huge.log","offset":5,"limit":3}`))
	if err != nil {
		t.Fatalf("large read failed: %v", err)
	}
	if !strings.Contains(out.Output, "5: log line payload") || !strings.Contains(out.Output, "7: log line payload") {
		t.Fatalf("unexpected large read slice:\n%s", out.Output)
	}
	if !strings.Contains(out.Output, "large file:") {
		t.Fatalf("expected large file streaming footer, got:\n%s", out.Output)
	}
}

func TestReadRemoteMCPSSEIncrementalAndMultilineData(t *testing.T) {
	// 1. Multi-line data: payload in a single SSE event.
	multiline := strings.Join([]string{
		"event: message",
		`data: {"jsonrpc":"2.0",`,
		`data: "id":1,`,
		`data: "result":{"ok":true}}`,
		"",
		"",
	}, "\n")
	res, err := readRemoteMCPSSE(strings.NewReader(multiline))
	if err != nil {
		t.Fatalf("multiline SSE failed: %v", err)
	}
	if strings.TrimSpace(string(res)) != `{"ok":true}` {
		t.Fatalf("unexpected multiline SSE result: %s", string(res))
	}

	// 2. Open SSE stream that never sends EOF after delivering the JSON-RPC result.
	pr, pw := io.Pipe()
	defer pw.Close()
	go func() {
		_, _ = pw.Write([]byte("event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"streamed\":1}}\n\n"))
		// Keep stream open without closing pw.
	}()
	done := make(chan json.RawMessage, 1)
	errCh := make(chan error, 1)
	go func() {
		r, e := readRemoteMCPSSE(pr)
		if e != nil {
			errCh <- e
			return
		}
		done <- r
	}()
	select {
	case r := <-done:
		if strings.TrimSpace(string(r)) != `{"streamed":1}` {
			t.Fatalf("unexpected streamed SSE result: %s", string(r))
		}
	case e := <-errCh:
		t.Fatalf("streamed SSE returned error: %v", e)
	case <-time.After(2 * time.Second):
		t.Fatal("readRemoteMCPSSE blocked waiting for EOF on open SSE stream")
	}
}

func TestHTMLToReadableDoesNotSwallowBodyAcrossSelfClosingSVGAndScript(t *testing.T) {
	html := `<html><body><header><svg width="16" height="16"/></header><main><p>IMPORTANT_BODY_CONTENT</p></main><script>console.log("x")</script></body></html>`
	out := htmlToReadable(html, true)
	if !strings.Contains(out, "IMPORTANT_BODY_CONTENT") {
		t.Fatalf("htmlToReadable swallowed page body across tags: %q", out)
	}
	if strings.Contains(out, "console.log") {
		t.Fatalf("htmlToReadable did not strip script block: %q", out)
	}
}

func TestApplyPatchCaseOnlyRenameSucceeds(t *testing.T) {
	ws := t.TempDir()
	orig := filepath.Join(ws, "Foo.txt")
	if err := os.WriteFile(orig, []byte("hello\nworld\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rev := NewFileRevisionTracker()
	tc := ToolContext{WorktreeDir: ws, FileRevisions: rev}
	if _, err := (&readTool{}).Execute(context.Background(), tc, json.RawMessage(`{"filePath":"Foo.txt"}`)); err != nil {
		t.Fatal(err)
	}
	patchBody := "*** Begin Patch\n*** Update File: Foo.txt\n*** Move to: foo.txt\n@@\n hello\n-world\n+HOXI\n*** End Patch\n"
	input, _ := json.Marshal(map[string]string{"patch": patchBody})
	out, err := (&applyPatchTool{}).Execute(context.Background(), tc, input)
	if err != nil {
		t.Fatalf("case-only apply_patch rename failed: %v (output=%s)", err, out.Output)
	}
	entries, err := os.ReadDir(ws)
	if err != nil {
		t.Fatal(err)
	}
	foundLower := false
	for _, e := range entries {
		if e.Name() == "foo.txt" {
			foundLower = true
		}
	}
	if !foundLower {
		t.Fatalf("expected directory entry named foo.txt after case-only rename, entries=%v", entries)
	}
	got, err := os.ReadFile(filepath.Join(ws, "foo.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "hello\nHOXI\n" {
		t.Fatalf("unexpected content after rename: %q", string(got))
	}
}
