package agent

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

// A relay may keep its connection alive indefinitely. Fail deterministically
// if the parser tries another network read after the last supplied frame.
type noFurtherReads struct{ t *testing.T }

func (r noFurtherReads) Read([]byte) (int, error) {
	r.t.Fatal("requested more bytes after an explicit terminal frame")
	return 0, io.EOF
}

func TestCyberPolicyStreamStopsRetries(t *testing.T) {
	for _, frame := range []string{
		`{"type":"error","error":{"code":"cyber_policy","message":"502 Bad Gateway"}}`,
		`{"type":"error","error":{"code":"content_policy_violation","message":"502 Bad Gateway"}}`,
		`{"type":"error","error":{"type":"content_filter","message":"502 Bad Gateway"}}`,
	} {
		sse := "data: " + frame + "\n\n"
		for _, parse := range []func(context.Context, io.Reader, func(StreamEvent)) error{parseOpenAIChatSSE, parseOpenAIResponsesSSE} {
			err := parse(context.Background(), strings.NewReader(sse), func(StreamEvent) {})
			if llm.ClassifyError(err, time.Now()).Kind != llm.FaultKindPolicy {
				t.Fatalf("lost stream policy code for %s: %v", frame, err)
			}
			if retry, _, _ := classifyRetryableStepFailure(err, time.Now()); retry {
				t.Fatalf("policy rejection scheduled for retry for %s: %v", frame, err)
			}
		}
	}
	serverSSE := "data: " + `{"type":"error","error":{"code":"server_error","type":"server_error","message":"502 Bad Gateway"}}` + "\n\n"
	err := parseOpenAIChatSSE(context.Background(), strings.NewReader(serverSSE), func(StreamEvent) {})
	if fault := llm.ClassifyError(err, time.Now()); fault.Kind != llm.FaultKindServer {
		t.Fatalf("non-policy stream error misclassified as %+v: %v", fault, err)
	}
}

func TestOpenAITerminalWithoutTransportEOF(t *testing.T) {
	for _, tc := range []struct {
		name, frames, finish string
		responses            bool
	}{
		{"chat", "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":3}}\n\ndata: [DONE]\n\n", "stop", false},
		{"responses", `data: {"type":"response.completed","response":{"usage":{"output_tokens":3}}}` + "\n\n: heartbeat\n\n", "stop", true},
		{"relay-no-blank-line", `data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"usage":{"output_tokens":3}}}` + "\n", "length", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var finish string
			var output int
			body := io.MultiReader(strings.NewReader(tc.frames), noFurtherReads{t})
			err := newOpenAIDriver(tc.responses).ParseSSE(context.Background(), body, func(e StreamEvent) {
				switch e.Kind {
				case EventFinish:
					finish = e.Finish
				case EventUsage:
					output = e.Usage.Output
				}
			})
			if err != nil || finish != tc.finish || output != 3 {
				t.Fatalf("err=%v finish=%q output=%d", err, finish, output)
			}
		})
	}
}

func TestOpenAIChatReplayedToolCall(t *testing.T) {
	frame := func(index int, id, args string) string {
		return fmt.Sprintf(`data: {"choices":[{"delta":{"tool_calls":[{"index":%d,"id":%q,"function":{"name":"read","arguments":%q}}]}}]}`+"\n\n", index, id, args)
	}
	const args = `{"filePath":"notes.txt"}`
	replay := strings.Replace(frame(1, "second", args), `"index":1,`, `"thought_signature":"late",`, 1)
	sse := frame(0, "first", args) + frame(0, "first", args) + frame(1, "second", args) + replay + "data: [DONE]\n\n"
	var ids []string
	var secondSignature string
	err := parseOpenAIChatSSE(context.Background(), strings.NewReader(sse), func(e StreamEvent) {
		if e.Kind == EventToolCallReady {
			ids = append(ids, e.ToolCall.ID)
			if e.ToolCall.ID == "second" {
				secondSignature = e.ToolCall.Signature
			}
		}
	})
	if err != nil || !slices.Equal(ids, []string{"first", "second"}) || secondSignature != "late" {
		t.Fatalf("err=%v, ready calls=%v, signature=%q", err, ids, secondSignature)
	}
}

func TestOpenAIBufferedErrorAfterTerminal(t *testing.T) {
	for _, responses := range []bool{true, false} {
		sse := `data: [DONE]` + "\n\ndata: " + `{"error":{"message":"stream error: internal_error (provider rejected request)"}}`
		if responses {
			sse = `data: {"type":"response.completed"}` + "\n\ndata: " + `{"type":"error","code":"internal_error","message":"provider rejected request"}`
		}
		for _, suffix := range []string{"\n\n", ""} {
			body := &failAfterBodyReader{payload: []byte(sse + suffix), err: io.ErrUnexpectedEOF}
			err := newOpenAIDriver(responses).ParseSSE(context.Background(), body, func(StreamEvent) {})
			if err == nil || !strings.Contains(err.Error(), "provider rejected") {
				t.Fatalf("responses=%t trailing newline=%t: got %v", responses, suffix != "", err)
			}
		}
	}
}

type chatTrailerClient struct {
	llm.StreamClient
	trailer string
}

func (c chatTrailerClient) OpenStream(ctx context.Context, _ llm.StreamHTTPRequest) (*http.Response, error) {
	r, w := io.Pipe()
	go func() {
		defer w.Close()
		_, _ = io.WriteString(w, `data: {"choices":[{"finish_reason":"stop"}]}`+"\n\n")
		_, _ = io.WriteString(w, ": heartbeat\n\n"+c.trailer)
		<-ctx.Done()
		_ = w.CloseWithError(ctx.Err())
	}()
	return &http.Response{StatusCode: 200, Body: r}, nil
}

func TestOpenAIChatBoundsOptionalUsageTrailer(t *testing.T) {
	for _, tc := range []struct {
		withUsage bool
		timeout   time.Duration
	}{
		{false, time.Minute}, {true, time.Minute}, {false, chatTrailerGrace / 2},
	} {
		synctest.Test(t, func(t *testing.T) {
			c := chatTrailerClient{}
			if tc.withUsage {
				c.trailer = `data: {"usage":{"completion_tokens":3},"choices":[]}` + "\n\ndata: [DONE]\n\n"
			}
			ctx, cancel := context.WithTimeout(context.Background(), tc.timeout)
			defer cancel()
			eng := NewDefaultEngine(c)
			resp, err := eng.openTurnStream(ctx, llm.StreamHTTPRequest{Target: llm.StreamTarget{Protocol: llm.ProtocolOpenAI}}, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			var output int
			var finish string
			err = parseOpenAIChatSSE(ctx, resp.Body, func(e StreamEvent) {
				if e.Kind == EventUsage {
					output = e.Usage.Output
				}
				if e.Kind == EventFinish {
					finish = e.Finish
				}
			})
			if tc.timeout < chatTrailerGrace {
				if !errors.Is(err, context.DeadlineExceeded) || finish != "" {
					t.Fatalf("parent cancellation lost: err=%v finish=%q", err, finish)
				}
				return
			}
			if err != nil || ctx.Err() != nil || finish != "stop" || tc.withUsage != (output == 3) {
				t.Fatalf("withUsage=%t: err=%v ctx=%v finish=%q output=%d", tc.withUsage, err, ctx.Err(), finish, output)
			}
		})
	}
}
