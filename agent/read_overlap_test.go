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

func overlapLines(start, end int) string {
	var out strings.Builder
	for i := start; i <= end; i++ {
		fmt.Fprintf(&out, "%d: func Example%03d() string { return \"unique-%03d-测试\" }\n", i, i, i)
	}
	return out.String()
}

func overlapExchange(id string, start, end int) []Message {
	args := json.RawMessage(fmt.Sprintf(`{"filePath":"pkg/demo.go","offset":%d,"limit":%d}`, start, end-start+1))
	return []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, ID: id, Name: "read", Input: args}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: id, Text: overlapLines(start, end)}}},
	}
}

func TestReadOverlapWireProjection(t *testing.T) {
	msgs := append(overlapExchange("a", 1, 90), overlapExchange("b", 31, 135)...)
	const suffix = "\n(showing lines 31-135 of 200; pass offset=136 to continue)\nRemaining symbols: Example199\n\n<subdirectory_instructions file=\"pkg/AGENTS.md\">\nkeep this rule\n</subdirectory_instructions>"
	msgs[3].Content[0].Text += suffix
	original, _ := json.Marshal(msgs)
	projected := hardenMessagesForRequest(msgs, false)
	got := projected[3].Content[0].Text
	if strings.Contains(got, "unique-045") || !strings.HasSuffix(got, overlapLines(88, 135)+suffix) || !strings.Contains(got, "31-87") {
		t.Fatalf("expected only identical leading lines to be referenced: %.160s", got)
	}
	if projected[1].Content[0].Text != overlapLines(1, 90) {
		t.Fatal("prior source was altered")
	}
	before, after := estimateProjectedTokens(msgs, ""), estimateProjectedTokens(projected, "")
	t.Logf("model input estimate: %d -> %d tokens", before, after)
	if after >= before || estimateTokens(msgs, "") != after || estimateDeltaMessagesTokens(msgs, 2) != estimateDeltaMessagesTokens(projected, 2) {
		t.Fatal("full and incremental context budget must match the projected model input")
	}
	for _, proto := range []llm.StreamProtocol{llm.ProtocolAnthropic, llm.ProtocolGoogle, llm.ProtocolOpenAI, llm.ProtocolOpenAIResponses} {
		drv, err := newDriverFactory().Create(proto)
		if err != nil {
			t.Fatal(err)
		}
		req, err := drv.BuildRequest(ModelRequest{Target: llm.StreamTarget{Protocol: proto, ModelID: "fixture"}, Messages: msgs})
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Count(req.Body, []byte("unique-045")) != 1 || !bytes.Contains(req.Body, []byte("unique-135")) || !bytes.Contains(req.Body, []byte("keep this rule")) {
			t.Fatalf("%s: lost source, duplicated overlap, or dropped rules", proto)
		}
	}
	next := append(msgs, overlapExchange("c", 31, 135)...)
	replay := hardenMessagesForRequest(next, true)
	if replay[3].Content[0].Text != got || replay[5].Content[0].Text != overlapLines(31, 135) {
		t.Fatal("appending a full re-read changed the prefix or suppressed the re-read")
	}
	if after, _ := json.Marshal(msgs); !bytes.Equal(after, original) {
		t.Fatal("projection modified the canonical transcript")
	}
}

func TestReadOverlapKeepsFullResultWithoutExactSource(t *testing.T) {
	for _, scenario := range []string{"different file", "changed", "error", "pruned", "interrupted", "new user turn", "truncated", "short", "orphan"} {
		t.Run(scenario, func(t *testing.T) {
			prior := overlapExchange("a", 1, 90)
			current := overlapExchange("b", 31, 135)
			switch scenario {
			case "different file":
				prior[0].Content[0].Input = json.RawMessage(`{"filePath":"another.go"}`)
			case "changed":
				prior[1].Content[0].Text = strings.Replace(prior[1].Content[0].Text, "unique-080", "old", 1)
			case "error":
				prior[1].Content[0].IsError = true
			case "pruned":
				prior[1].Content[0].Text = "[tool output pruned:]\n" + prior[1].Content[0].Text
			case "interrupted":
				prior = nil
			case "new user turn":
				prior = append(prior, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "look again"}}})
			case "truncated":
				prior[1].Content[0].Text += "\n... [100 bytes truncated] ..."
			case "short":
				prior = overlapExchange("a", 1, 37)
			case "orphan":
				prior[1].Content[0].ToolUseID = "unrelated"
			}
			got := hardenMessagesForRequest(append(prior, current...), false)
			if got[len(got)-1].Content[0].Text != overlapLines(31, 135) {
				t.Fatal("lost the full read without an intact, adjacent, matching source")
			}
		})
	}
}

func TestReadOverlapParallelIndexAndRead(t *testing.T) {
	first, second := overlapExchange("a", 1, 90), overlapExchange("b", 31, 135)
	first[0].Content[0].Name = "hoxi_code_index"
	first[0].Content[0].Input = json.RawMessage(`{"path":"pkg/demo.go","action":"context"}`)
	first[1].Content[0].Text = "# pkg/demo.go:1-90 (of 200)\n" + first[1].Content[0].Text + "Callees (1):\n  lib.go:5-10"
	for i := range first {
		first[i].Content = append(first[i].Content, second[i].Content[0])
	}
	got := projectReadOverlaps(first)
	if got[1].Content[0].Text != first[1].Content[0].Text || !strings.HasPrefix(got[1].Content[1].Text, readOverlapPrefix) ||
		!strings.HasSuffix(got[1].Content[1].Text, overlapLines(88, 135)) {
		t.Fatal("expected intact symbol context plus all newly requested lines")
	}
	withRepeat := append(first, overlapExchange("c", 31, 135)...)
	if repeat := projectReadOverlaps(withRepeat); repeat[3].Content[0].Text != overlapLines(31, 135) {
		t.Fatal("explicit re-read after parallel overlap must restore the entire range")
	}
	first[1].Content[0].Text = strings.Replace(first[1].Content[0].Text, "pkg/demo.go", "pkg/other.go", 1)
	if got := projectReadOverlaps(first); got[1].Content[1].Text != overlapLines(31, 135) {
		t.Fatal("mismatched index path must never stand in for read output")
	}
}

func TestReadOverlapIncrementalProjectionMatchesFull(t *testing.T) {
	var msgs []Message
	for i := 0; i < 8; i++ {
		if i == 3 {
			msgs = append(msgs, Message{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "next turn"}}})
		}
		msgs = append(msgs, overlapExchange(fmt.Sprint(i), 1+10*i, 80+10*i)...)
	}
	projected := projectReadOverlaps(msgs)
	for i := range msgs {
		if got, want := estimateDeltaMessagesTokens(msgs, i), estimateDeltaMessagesTokens(projected, i); got != want {
			t.Fatalf("delta at %d: got %d, want %d", i, got, want)
		}
	}
}

func TestReadOverlapEngineRereadAndEdit(t *testing.T) {
	ws := t.TempDir()
	t.Setenv("HOME", ws)
	file := filepath.Join(ws, "demo.txt")
	var src strings.Builder
	for i := 1; i <= 160; i++ {
		fmt.Fprintf(&src, "fixture-%03d: 记录一段没有重复的文字\n", i)
	}
	if err := os.WriteFile(file, []byte(src.String()), 0600); err != nil {
		t.Fatal(err)
	}
	tracker := NewFileRevisionTracker()
	step := 0
	stream := &fakeStreamClient{
		target: llm.StreamTarget{Protocol: llm.ProtocolOpenAI, HasEndpoint: true, ContextLimit: 128000, OutputLimit: 4096},
		openFn: func(_ context.Context, req llm.StreamHTTPRequest) (string, error) {
			step++
			switch step {
			case 1:
				return sseToolCallChunk("a", "read", map[string]any{"filePath": "demo.txt", "limit": 90}), nil
			case 2, 3:
				if step == 3 && (bytes.Count(req.Body, []byte("fixture-045")) != 1 || !bytes.Contains(req.Body, []byte("fixture-135"))) {
					t.Fatal("overlap was not projected on the wire")
				}
				return sseToolCallChunk(fmt.Sprint(step), "read", map[string]any{"filePath": "demo.txt", "offset": 31, "limit": 105}), nil
			case 4:
				if bytes.Count(req.Body, []byte("fixture-045")) != 2 || tracker.CheckWrite(file, "demo.txt") == nil {
					t.Fatal("explicit re-read was suppressed or unread tail authorized for overwrite")
				}
				return sseToolCallChunk("d", "edit", map[string]any{"filePath": "demo.txt", "oldString": "fixture-045", "newString": "fixed-045"}), nil
			default:
				if !bytes.Contains(req.Body, []byte("diagnostic-after-edit")) {
					t.Fatal("edit diagnostics not delivered")
				}
				return sseTextChunk("done"), nil
			}
		},
	}
	var final []Message
	err := NewDefaultEngine(stream).RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_overlap", WorktreeDir: ws, Mode: "build", UserPrompt: "edit demo.txt", FileRevisions: tracker,
		Diagnostics:     func(context.Context, string, string) string { return "diagnostic-after-edit" },
		OnFinalMessages: func(msgs []Message) { final = msgs },
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(file)
	if err != nil || string(got) != strings.Replace(src.String(), "fixture-045", "fixed-045", 1) {
		t.Fatalf("unexpected edit: %v", err)
	}
	if len(final) < 5 || !strings.Contains(final[4].Content[0].Text, "fixture-045") {
		t.Fatal("durable history must retain the unabridged second read")
	}
}

func TestReadOverlapSymbolOnlyCodeIndex(t *testing.T) {
	first, second := overlapExchange("a", 1, 90), overlapExchange("b", 31, 135)
	first[0].Content[0].Name = "hoxi_code_index"
	first[0].Content[0].Input = json.RawMessage(`{"action":"context","symbol":"Example001"}`)
	first[1].Content[0].Text = "# pkg/demo.go:1-90 (of 200) [Example001]\n" + first[1].Content[0].Text + "Callees (1):\n  lib.go:5-10"

	got := projectReadOverlaps(append(first, second...))
	if !strings.HasPrefix(got[3].Content[0].Text, readOverlapPrefix) ||
		strings.Contains(got[3].Content[0].Text, "unique-045") ||
		!strings.HasSuffix(got[3].Content[0].Text, overlapLines(88, 135)) {
		t.Fatalf("expected symbol-only code index context to fold overlapping read lines, got: %.160s", got[3].Content[0].Text)
	}

	// Truncated header must never fold subsequent read.
	trunc := append(overlapExchange("a", 1, 90), overlapExchange("b", 31, 135)...)
	trunc[0].Content[0].Name = "hoxi_code_index"
	trunc[0].Content[0].Input = json.RawMessage(`{"action":"inspect","symbol":"Example001"}`)
	trunc[1].Content[0].Text = "# pkg/demo.go:1-90 (of 200) [Example001] [truncated]\n" + trunc[1].Content[0].Text
	if gotTrunc := projectReadOverlaps(trunc); gotTrunc[3].Content[0].Text != overlapLines(31, 135) {
		t.Fatal("truncated symbol-only code index output must not fold subsequent read")
	}
}
