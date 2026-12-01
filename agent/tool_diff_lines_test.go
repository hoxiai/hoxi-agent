package agent

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestCountTextDiffLines(t *testing.T) {
	tests := []struct {
		name        string
		before      string
		after       string
		added, gone int
	}{
		{"unchanged", "x\n\n", "x\n\n", 0, 0},
		{"disjoint edits", "top\na\nkeep\nb\nend\n", "top\nA\nkeep\nB\nend\n", 2, 2},
		{"disjoint insertions", "a\nb\nc\n", "a\nX\nb\nY\nc\n", 2, 0},
		{"reordered duplicate lines", "a\nb\na\nc\n", "b\na\nc\na\n", 1, 1},
		{"add final newline", "x", "x\n", 1, 1},
		{"remove final newline", "x\n", "x", 1, 1},
		{"new file", "", "x\n", 1, 0},
		{"delete blank line", "\n", "", 0, 1},
		{"CRLF edit", "a\r\nkeep\r\n", "A\r\nkeep\r\n", 1, 1},
		{"line ending conversion", "a\r\n", "a\n", 1, 1},
		{"large rewrite without shared lines", strings.Repeat("old\n", 50_000), strings.Repeat("new\n", 50_000), 50_000, 50_000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			adds, dels, ok := countTextDiffLines(tt.before, tt.after)
			if !ok || adds != tt.added || dels != tt.gone {
				t.Fatalf("got +%d/-%d (available: %t), want +%d/-%d", adds, dels, ok, tt.added, tt.gone)
			}
		})
	}
}

func TestSingleFileDiffMetadataOmitsCountsBeyondSearchBudget(t *testing.T) {
	a, b := strings.Repeat("a\n", 1200), strings.Repeat("b\n", 1200)
	root := t.TempDir()
	meta := buildSingleFileDiffMeta(root, filepath.Join(root, "large.txt"), a+b, b+a)
	diff := meta["filediff"].(map[string]any)
	if _, ok := diff["additions"]; ok {
		t.Fatal("diff unexpectedly reported additions after exceeding search budget")
	}
	if _, ok := diff["deletions"]; ok {
		t.Fatal("diff unexpectedly reported deletions after exceeding search budget")
	}
	if diff["before"] != a+b || diff["after"] != b+a {
		t.Fatal("diff did not preserve its original snapshots")
	}
}
