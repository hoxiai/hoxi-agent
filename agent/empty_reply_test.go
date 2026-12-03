package agent_test

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/agent"
	"github.com/hoxiai/hoxi-agent/llm"
)

type drainOnlySteer struct{ pending string }

func (s *drainOnlySteer) Drain() []string {
	if s.pending == "" {
		return nil
	}
	text := s.pending
	s.pending = ""
	return []string{text}
}

func TestEngineEmptyFinalReplyAfterTool(t *testing.T) {
	const toolStep = `data: {"type":"response.completed","response":{"output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"filePath\":\"note.txt\"}"}]}}` + "\n\n"
	const usageOnly = `data: {"type":"response.completed","response":{"output":[],"usage":{"input_tokens":100,"output_tokens":0}}}` + "\n\n"
	const thinkingOnly = `data: {"type":"response.reasoning_summary_text.delta","summary_index":0,"delta":"abandoned thought"}` + "\n\n" + usageOnly
	const whitespaceOnly = `data: {"type":"response.output_text.delta","item_id":"msg_1","delta":" \n\t "}` + "\n\n" + usageOnly
	const withReply = `data: {"type":"response.output_text.delta","item_id":"msg_2","delta":"Here is the requested result."}` + "\n\n" + usageOnly

	for _, tc := range []struct {
		name      string
		first     string
		retry     string
		wantError bool
		wantDrop  bool
		stepLimit bool
	}{
		{name: "usage only then recovery", first: usageOnly, retry: withReply},
		{name: "reasoning only then recovery", first: thinkingOnly, retry: withReply, wantDrop: true},
		{name: "whitespace then empty", first: whitespaceOnly, retry: usageOnly, wantError: true},
		{name: "step-limit finalizer recovers", first: whitespaceOnly, retry: withReply, stepLimit: true},
		{name: "step-limit finalizer exhausts retry", first: usageOnly, retry: usageOnly, stepLimit: true, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ws := t.TempDir()
			if err := os.WriteFile(filepath.Join(ws, "note.txt"), []byte("existing tool result"), 0o600); err != nil {
				t.Fatal(err)
			}
			sc := &stubStreamClient{proto: llm.ProtocolOpenAIResponses, responses: []string{toolStep, tc.first, tc.retry}}
			maxSteps := 2 // The ordinary final response runs on the last allowed step.
			if tc.stepLimit {
				maxSteps = 1 // The tool-free finalizer produces the final response instead.
			}
			var completedTools int
			var dropped bool
			var finish string
			var reply strings.Builder
			err := agent.NewDefaultEngine(sc).RunTurn(context.Background(), agent.TurnRequest{
				SessionID:   "ses_empty_final_reply",
				WorktreeDir: ws,
				ProviderID:  "test",
				ModelID:     "model",
				UserPrompt:  "Read note.txt and summarize it.",
				MaxSteps:    maxSteps,
				Sink: agent.EventSinkFunc(func(evt agent.EngineEvent) {
					switch evt.Kind {
					case agent.EngineToolCompleted:
						completedTools++
					case agent.EngineThinkingEnd:
						dropped = dropped || evt.Metadata["discarded"] == true
					case agent.EngineTextDelta:
						reply.WriteString(evt.Text)
					case agent.EngineTurnFinish:
						finish = evt.Finish
					}
				}),
			})
			if tc.wantError {
				var noReplay interface{ NoTurnReplay() }
				if !errors.As(err, &noReplay) || !strings.Contains(err.Error(), "model returned no reply text or tool calls") || finish != "" {
					t.Fatalf("want explicit error, not a successful finish: error=%v finish=%q", err, finish)
				}
			} else if err != nil || finish != "stop" || strings.TrimSpace(reply.String()) != "Here is the requested result." {
				t.Fatalf("want recovered reply: error=%v finish=%q reply=%q", err, finish, reply.String())
			}
			if sc.callCount.Load() != 3 || completedTools != 1 || dropped != tc.wantDrop {
				t.Fatalf("requests=%d completed tools=%d discarded reasoning=%v", sc.callCount.Load(), completedTools, dropped)
			}
			if !bytes.Contains(sc.bodies[1], []byte("existing tool result")) || !bytes.Equal(sc.bodies[1], sc.bodies[2]) {
				t.Fatal("retry must reuse the request with its completed tool result")
			}
		})
	}
}

func TestEngineEmptyFinalReplyHonorsCancellationAndSteer(t *testing.T) {
	const usageOnly = `data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":30,"completion_tokens":0}}` + "\n\ndata: [DONE]\n\n"
	const final = `data: {"choices":[{"delta":{"content":"New direction completed."},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
	const tool = `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"glob","arguments":"{\"pattern\":\"*.go\"}"}}]},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n"
	for _, tc := range []struct {
		name      string
		cancel    bool
		steerAt   int32
		wantCalls int32
		finalizer bool
	}{
		{name: "cancel before retry", cancel: true, wantCalls: 1},
		{name: "steer before first retry", steerAt: 1, wantCalls: 3},
		{name: "steer at exhausted retry boundary", steerAt: 2, wantCalls: 3},
		{name: "steer before tool-free finalizer retry", steerAt: 2, wantCalls: 3, finalizer: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			sc := &stubStreamClient{proto: llm.ProtocolOpenAI, responses: []string{usageOnly, usageOnly, final}}
			if tc.finalizer {
				sc.responses[0] = tool
			}
			steer := &drainOnlySteer{}
			var finish string
			err := agent.NewDefaultEngine(sc).RunTurn(ctx, agent.TurnRequest{
				SessionID:   "ses_empty_reply_control",
				WorktreeDir: t.TempDir(),
				ProviderID:  "test",
				ModelID:     "model",
				UserPrompt:  "Summarize this task.",
				MaxSteps:    1,
				Steer:       steer,
				Sink: agent.EventSinkFunc(func(evt agent.EngineEvent) {
					if evt.Kind == agent.EngineTurnUsage {
						if tc.cancel {
							cancel()
						} else if sc.callCount.Load() == tc.steerAt {
							steer.pending = "Use the new direction instead."
						}
					}
					if evt.Kind == agent.EngineTurnFinish {
						finish = evt.Finish
					}
				}),
			})
			if got := sc.callCount.Load(); got != tc.wantCalls {
				t.Fatalf("requests=%d, want %d (err=%v, finish=%q)", got, tc.wantCalls, err, finish)
			}
			if tc.cancel {
				if !errors.Is(err, context.Canceled) || finish != "" {
					t.Fatalf("want cancellation, got error=%v finish=%q", err, finish)
				}
			} else if err != nil || finish != "stop" || !bytes.Contains(sc.bodies[tc.steerAt], []byte("Use the new direction instead.")) {
				t.Fatalf("want steer applied, got error=%v finish=%q", err, finish)
			}
		})
	}
}

type recoveryOpenErrorClient struct{ stubStreamClient }

func (s *recoveryOpenErrorClient) OpenStream(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	resp, err := s.stubStreamClient.OpenStream(ctx, req)
	if s.callCount.Load() == 2 {
		_ = resp.Body.Close()
		return nil, &llm.StreamHTTPError{StatusCode: http.StatusUnauthorized, Message: "upstream authentication failure"}
	}
	return resp, err
}

func TestEngineEmptyFinalReplyRecoveryFailureBlocksReplay(t *testing.T) {
	sc := &recoveryOpenErrorClient{stubStreamClient{proto: llm.ProtocolOpenAI, responses: []string{"data: [DONE]\n\n"}}}
	err := agent.NewDefaultEngine(sc).RunTurn(context.Background(), agent.TurnRequest{
		SessionID: "ses_empty_reply_auth", WorktreeDir: t.TempDir(), UserPrompt: "Summarize this task.",
	})
	var noReplay interface{ NoTurnReplay() }
	if !errors.As(err, &noReplay) || !strings.Contains(err.Error(), "upstream authentication failure") || sc.callCount.Load() != 2 {
		t.Fatalf("want a single recovery attempt and a visible non-replayable error, got requests=%d err=%v", sc.callCount.Load(), err)
	}
}
