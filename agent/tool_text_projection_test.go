package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func recordedToolExchange(t *testing.T, tc ToolContext, name string, args map[string]any) []Message {
	t.Helper()
	input, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	call := ToolCall{ID: "call_1", Name: name, Input: input}
	res, err := newToolRegistry().Execute(context.Background(), tc, call, nil)
	if err != nil || res.IsError {
		t.Fatalf("%s: %v, %s", name, err, res.Output)
	}
	return []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: call.ID, Name: name, Input: input}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: call.ID, Text: res.Output}}},
	}
}

func TestSelfReadRuleProjectionKeepsNestedRulesAndReplay(t *testing.T) {
	for _, name := range []string{"AGENTS.md", "CLAUDE.md", ".claude/CLAUDE.md"} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := "pkg/sub/" + name
			abs := filepath.Join(dir, path)
			if err := os.MkdirAll(filepath.Dir(abs), 0700); err != nil {
				t.Fatal(err)
			}
			for file, body := range map[string]string{
				"pkg/AGENTS.md": "outer instruction", path: "# 本目录\r\n\r\n  self rule sentinel\r\n",
				"pkg/sub/main.go": "package sub",
			} {
				if err := os.WriteFile(filepath.Join(dir, file), []byte(body), 0600); err != nil {
					t.Fatal(err)
				}
			}
			tc := ToolContext{WorktreeDir: dir, FileRevisions: NewFileRevisionTracker(), RulesTracker: NewSubdirRuleTracker(nil, 0)}
			if name == ".claude/CLAUDE.md" {
				// Protected paths must still be refused without host approval.
				args, _ := json.Marshal(map[string]any{"filePath": path})
				if _, err := (&readTool{}).Execute(context.Background(), tc, args); err == nil {
					t.Fatal("unvetted protected read unexpectedly succeeded")
				}
				tc.PermissionVetted = true
			}
			msgs := recordedToolExchange(t, tc, "read", map[string]any{"filePath": path})
			original := msgs[1].Content[0].Text
			projected := hardenMessagesForRequest(msgs, false)
			got := projected[1].Content[0].Text
			if strings.Count(got, "self rule sentinel") != 1 || !strings.Contains(got, "3:   self rule sentinel") ||
				!strings.Contains(got, `file="`+path+`"`) || !strings.Contains(got, "outer instruction") ||
				strings.Index(got, "outer instruction") > strings.Index(got, "self rule sentinel") || strings.Count(got, "</subdirectory_instructions>") != 2 {
				t.Fatalf("incomplete or duplicate instructions:\n%s", got)
			}
			if original != msgs[1].Content[0].Text || !strings.HasPrefix(original, "1: ") || tc.FileRevisions.CheckWrite(abs, path) != nil {
				t.Fatal("canonical read or revision state changed")
			}
			for _, proto := range []llm.StreamProtocol{llm.ProtocolOpenAI, llm.ProtocolOpenAIResponses, llm.ProtocolGoogle, llm.ProtocolAnthropic} {
				driver, err := newDriverFactory().Create(proto)
				if err != nil {
					t.Fatal(err)
				}
				req, err := driver.BuildRequest(ModelRequest{Target: llm.StreamTarget{Protocol: proto, ModelID: "fixture"}, Messages: msgs})
				if err != nil || bytes.Count(req.Body, []byte("self rule sentinel")) != 1 {
					t.Fatalf("%s: expected exactly one rule in the request: %v", proto, err)
				}
			}
			tc.RulesTracker = NewSubdirRuleTracker(nil, 0)
			tc.RulesTracker.SeedFromHistory(dir, msgs)
			other := recordedToolExchange(t, tc, "read", map[string]any{"filePath": "pkg/sub/main.go"})
			if strings.Contains(other[1].Content[0].Text, "subdirectory_instructions") {
				t.Fatal("rule injected again on replay")
			}
		})
	}
}

func TestSelfReadRuleNeverDropsPartialOrMismatchedResult(t *testing.T) {
	const path = "pkg/AGENTS.md"
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "pkg"), 0700); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, rule            string
		offset, limit, budget int
	}{
		{"partial", "first\nlast rule", 1, 1, 0},
		{"offset", "first\nlast rule", 2, 2, 0},
		{"long line", strings.Repeat("x", maxReadLineBytes+10) + "last rule", 1, 10, 0},
		{"budget", "first\nlast rule", 1, 10, 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := os.WriteFile(filepath.Join(dir, path), []byte(tc.rule), 0600); err != nil {
				t.Fatal(err)
			}
			msgs := recordedToolExchange(t, ToolContext{WorktreeDir: dir, RulesTracker: NewSubdirRuleTracker(nil, tc.budget)}, "read",
				map[string]any{"filePath": path, "offset": tc.offset, "limit": tc.limit})
			original := msgs[1].Content[0].Text
			if got := projectReadOverlaps(msgs)[1].Content[0].Text; got != original || !strings.Contains(got, "last rule") {
				t.Fatal("lost source or policy text")
			}
		})
	}
	const block = "\n\n<subdirectory_instructions file=\"pkg/AGENTS.md\">\nsame\n</subdirectory_instructions>"
	for _, body := range []string{"1: changed", "2: same", "1: same\n(showing lines 1-1 of 2)"} {
		if _, ok := projectSelfReadRule(path, body+block); ok {
			t.Fatalf("unsafe projection of %q", body)
		}
	}
	if _, ok := projectSelfReadRule("other/AGENTS.md", "1: same"+block); ok {
		t.Fatal("confused two rules with the same basename")
	}
}

func TestGrepPathProjectionRetainsMatchContextAndPaging(t *testing.T) {
	dir := t.TempDir()
	const path = "a-long-module-name-with-hyphens-7.go"
	var src strings.Builder
	for i := 0; i < 160; i++ {
		fmt.Fprintf(&src, "before%d\n  match%d\nafter%d\n", i, i, i)
	}
	if err := os.WriteFile(filepath.Join(dir, path), []byte(src.String()), 0600); err != nil {
		t.Fatal(err)
	}
	msgs := recordedToolExchange(t, ToolContext{WorktreeDir: dir}, "grep", map[string]any{"pattern": "match", "contextLines": 1})
	orig := msgs[1].Content[0].Text
	projected := projectReadOverlaps(msgs)
	got := projected[1].Content[0].Text
	if !strings.HasPrefix(got, "# "+path+"\n1- before0\n2: match0\n3- after0\n") || !strings.Contains(got, "offset=150") || strings.Count(got, path) != 1 {
		t.Fatalf("unexpected grep projection %.180s", got)
	}
	want := "# " + path + "\n" + strings.ReplaceAll(strings.ReplaceAll(orig, path+":", ""), path+"-", "")
	if got != want || msgs[1].Content[0].Text != orig || estimateTokens(msgs, "") != estimateProjectedTokens(projected, "") {
		t.Fatal("projection lost rows or changed canonical history or budget")
	}
	for i := range msgs {
		if estimateDeltaMessagesTokens(msgs, i) != estimateDeltaMessagesTokens(projected, i) {
			t.Fatalf("incremental estimate mismatch: %d", i)
		}
	}
	t.Logf("grep projected bytes: %d -> %d", len(orig), len(got))
	for _, mode := range []string{"count", "files_with_matches", "bad"} {
		msgs[0].Content[0].Input = json.RawMessage(`{"mode":"` + mode + `"}`)
		if projectReadOverlaps(msgs)[1].Content[0].Text != orig {
			t.Fatal("rewrote non-content grep")
		}
	}
}

func TestGrepPathProjectionSkipsAmbiguousPaths(t *testing.T) {
	for _, row := range []string{
		"very-long-module-directory-12- notes.go:37: hit",
		"very-long-module-directory-12- notes.go-38- context",
		"very-long-module-directory:20: notes.go:39: hit",
		"folder with spaces/long-module.go:4: hit",
	} {
		text := strings.Repeat(row+"\n", 20)
		if got, changed := groupGrepPaths(text); changed || got != text {
			t.Fatalf("misidentified path in %q", row)
		}
	}
}

func TestGrepProjectionPreservesBoundariesAndPrefix(t *testing.T) {
	const a, b = "package/first-long-module.go", "package/second-long-module.go"
	const separator = "--\n"
	const tail = "other.go:1: single match\n\n(incomplete scan: 2 oversized, unreadable or changed entries skipped)"
	rows := func(path string) string {
		return path + "-8- context\n" + path + ":9: " + strings.Repeat("命中", 48) + "\n" + path + "-10- after\n"
	}
	orig := rows(a) + separator + rows(b) + tail
	batch := []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: "g", Name: "grep", Input: json.RawMessage(`{"mode":"content"}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "g", Text: orig}}},
	}
	group := "8- context\n9: " + strings.Repeat("命中", 48) + "\n10- after\n"
	want := "# " + a + "\n" + group + separator + "# " + b + "\n" + group + tail
	for _, history := range [][]Message{batch, append(batch, overlapExchange("r", 1, 90)...)} {
		if got := projectReadOverlaps(history)[1].Content[0].Text; got != want {
			t.Fatalf("lost path boundary, context or warning: %q", got)
		}
	}
	batch[1].Content[0].IsError = true
	if projectReadOverlaps(batch)[1].Content[0].Text != orig {
		t.Fatal("changed failed tool output")
	}
	batch[1].Content[0].IsError = false
	batch[1].Content[0].ToolUseID = "other"
	if projectReadOverlaps(batch)[1].Content[0].Text != orig {
		t.Fatal("changed an unpaired tool result")
	}
}

func TestExplicitReadAfterParallelIndexOverlap(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "pkg"), 0700); err != nil {
		t.Fatal(err)
	}
	var src strings.Builder
	for line := range strings.Lines(overlapLines(1, 135)) {
		_, content, _ := strings.Cut(line, ": ")
		src.WriteString(content)
	}
	if err := os.WriteFile(filepath.Join(dir, "pkg/demo.go"), []byte(src.String()), 0600); err != nil {
		t.Fatal(err)
	}
	for _, input := range []string{`{"action":"context","path":"pkg/demo.go"}`, `{"action":"context","symbol":"Example031"}`} {
		batch := overlapExchange("a", 1, 135)
		batch[0].Content = append(batch[0].Content, ContentBlock{Type: ContentToolUse, ID: "idx", Name: "hoxi_code_index", Input: json.RawMessage(input)})
		batch[1].Content = append(batch[1].Content, ContentBlock{Type: ContentToolResult, ToolUseID: "idx", Text: "# pkg/demo.go:31-135 (of 135)\n" + overlapLines(31, 135) + "Callees (0):"})
		if !strings.Contains(projectReadOverlaps(batch)[1].Content[1].Text, readOverlapPrefix) {
			t.Fatal("test requires a projected index body")
		}
		msgs := recordedToolExchange(t, ToolContext{WorktreeDir: dir, VisibleMessages: batch}, "read", map[string]any{"filePath": "pkg/demo.go", "offset": 31, "limit": 105})
		if !strings.HasPrefix(msgs[1].Content[0].Text, overlapLines(31, 135)) {
			t.Fatal("explicit read after an index overlap must be delivered in full")
		}
	}
}

func TestIndexAfterReadKeepsGraphAndRestoresPrunedSource(t *testing.T) {
	prior, current := overlapExchange("a", 1, 90), overlapExchange("b", 31, 135)
	current[0].Content[0].Name = "hoxi_code_index"
	current[0].Content[0].Input = json.RawMessage(`{"action":"context","path":"pkg/demo.go"}`)
	const header = "# pkg/demo.go:31-135 (of 200) [Example031]\n"
	const graph = "Callees (1):\n  lib.go:6-7\nTests (1):\n  demo_test.go:12"
	full := header + current[1].Content[0].Text + graph
	current[1].Content[0].Text = full
	msgs := append(prior, current...)
	got := projectReadOverlaps(msgs)[3].Content[0].Text
	if !strings.HasPrefix(got, header+readOverlapPrefix) || strings.Contains(got, "unique-045") || !strings.HasSuffix(got, overlapLines(88, 135)+graph) {
		t.Fatalf("graph or new source lost: %.150s", got)
	}
	if projectReadOverlaps(append(msgs, current...))[5].Content[0].Text != full {
		t.Fatal("explicit reread did not restore full source")
	}
	for _, text := range []string{"[tool output pruned:]", strings.Replace(prior[1].Content[0].Text, "unique-045", "changed", 1)} {
		msgs[1].Content[0].Text = text
		if projectReadOverlaps(msgs)[3].Content[0].Text != full {
			t.Fatal("folded without intact matching source")
		}
	}
}
