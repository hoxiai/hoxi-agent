package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

type notifySteerQueue struct {
	mu     sync.Mutex
	items  []string
	mode   string
	prov   string
	model  string
	effort string
	notify chan struct{}
}

func newNotifySteerQueue() *notifySteerQueue {
	return &notifySteerQueue{notify: make(chan struct{})}
}

func (q *notifySteerQueue) Push(text string) {
	q.PushWithConfig(text, "", "", "", "")
}

func (q *notifySteerQueue) PushWithConfig(text, mode, prov, model, effort string) {
	q.mu.Lock()
	q.items = append(q.items, text)
	if mode != "" {
		q.mode = mode
	}
	if prov != "" {
		q.prov = prov
	}
	if model != "" {
		q.model = model
	}
	if effort != "" {
		q.effort = effort
	}
	close(q.notify)
	q.notify = make(chan struct{})
	q.mu.Unlock()
}

func (q *notifySteerQueue) Drain() []string {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.items) == 0 {
		return nil
	}
	out := append([]string(nil), q.items...)
	q.items = nil
	return out
}

func (q *notifySteerQueue) HasPending() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.items) > 0
}

func (q *notifySteerQueue) NotifyCh() <-chan struct{} {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.notify
}

func (q *notifySteerQueue) TakeSteerConfig() (mode, providerID, modelID, effort string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	mode, providerID, modelID, effort = q.mode, q.prov, q.model, q.effort
	q.mode, q.prov, q.model, q.effort = "", "", "", ""
	return mode, providerID, modelID, effort
}

type pacedSSEReader struct {
	ctx          context.Context
	beforeChunks []string
	afterChunks  []string
	holdAfter    time.Duration
	onMidStream  func()
	phase        int
	idx          int
	cancelledMid bool
}

func (r *pacedSSEReader) Read(p []byte) (int, error) {
	for {
		if r.phase == 0 {
			if r.idx < len(r.beforeChunks) {
				n := copy(p, r.beforeChunks[r.idx])
				r.beforeChunks[r.idx] = r.beforeChunks[r.idx][n:]
				if len(r.beforeChunks[r.idx]) == 0 {
					r.idx++
				}
				return n, nil
			}
			if r.onMidStream != nil {
				r.onMidStream()
			}
			if r.holdAfter > 0 {
				timer := time.NewTimer(r.holdAfter)
				select {
				case <-r.ctx.Done():
					timer.Stop()
					r.cancelledMid = true
					return 0, r.ctx.Err()
				case <-timer.C:
				}
			}
			r.phase = 1
			r.idx = 0
		}
		if r.phase == 1 {
			if r.idx < len(r.afterChunks) {
				n := copy(p, r.afterChunks[r.idx])
				r.afterChunks[r.idx] = r.afterChunks[r.idx][n:]
				if len(r.afterChunks[r.idx]) == 0 {
					r.idx++
				}
				return n, nil
			}
			r.phase = 2
		}
		return 0, io.EOF
	}
}

func (r *pacedSSEReader) Close() error { return nil }

type scriptedStreamClient struct {
	mu       sync.Mutex
	calls    int
	requests []llm.StreamHTTPRequest
	handler  func(ctx context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error)
	resolve  func(providerID, modelID string) llm.StreamTarget
}

func (s *scriptedStreamClient) ResolveStreamTarget(providerID, modelID string) llm.StreamTarget {
	if s.resolve != nil {
		return s.resolve(providerID, modelID)
	}
	return llm.StreamTarget{
		ProviderID:   providerID,
		ModelID:      modelID,
		Protocol:     llm.ProtocolOpenAI,
		BaseURL:      "https://mock.local/v1",
		HasEndpoint:  true,
		ContextLimit: 128000,
		OutputLimit:  4096,
	}
}

func (s *scriptedStreamClient) OpenStream(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	s.mu.Lock()
	idx := s.calls
	s.calls++
	s.requests = append(s.requests, req)
	s.mu.Unlock()
	return s.handler(ctx, idx, req)
}

func TestMidStreamSteerCompletesStepCleanlyAndDrainsAtBoundary(t *testing.T) {
	q := newNotifySteerQueue()
	var step1Reader *pacedSSEReader
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				step1Reader = &pacedSSEReader{
					ctx: ctx,
					beforeChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"content\":\"Complete draft \"}}]}\n\n",
					},
					holdAfter: 30 * time.Millisecond,
					onMidStream: func() {
						q.Push("Actually do X instead")
					},
					afterChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"content\":\"finished cleanly.\"}}]}\n\n",
						"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
						"data: [DONE]\n\n",
					},
				}
				return &http.Response{StatusCode: 200, Body: step1Reader}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Done with X."))),
			}, nil
		},
	}

	eng := NewDefaultEngine(sc)
	var finalText string
	var finalMsgs []Message
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:       "ses_mid_stream",
		WorktreeDir:     t.TempDir(),
		Mode:            "build",
		ProviderID:      "openai",
		ModelID:         "gpt-5",
		Steer:           q,
		UserPrompt:      "Start doing A",
		OnFinalMessages: func(msgs []Message) { finalMsgs = msgs },
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTextEnd {
				finalText = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if step1Reader == nil || step1Reader.cancelledMid {
		t.Fatalf("expected active LLM stream to complete cleanly instead of cancelling mid-flight")
	}
	if finalText != "Done with X." {
		t.Fatalf("expected final text 'Done with X.', got %q", finalText)
	}
	if sc.calls != 2 {
		t.Fatalf("expected 2 LLM calls, got %d", sc.calls)
	}
	// Verify second request preserves the complete assistant step and drained steer message.
	secondReqBody := string(sc.requests[1].Body)
	if !strings.Contains(secondReqBody, "Complete draft finished cleanly.") {
		t.Fatalf("expected second request to include completed assistant text, got:\n%s", secondReqBody)
	}
	if !strings.Contains(secondReqBody, "Actually do X instead") {
		t.Fatalf("expected second request to include user steer, got:\n%s", secondReqBody)
	}
	if len(finalMsgs) < 4 {
		t.Fatalf("expected preserved conversation messages, got %d", len(finalMsgs))
	}
}

func TestMidStreamSteerDuringToolStepSkipsUnstartedToolsAtBoundary(t *testing.T) {
	q := newNotifySteerQueue()
	var step1Reader *pacedSSEReader
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				step1Reader = &pacedSSEReader{
					ctx: ctx,
					beforeChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_s1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo should-not-run\\\"}\"}}]}}]}\n\n",
					},
					holdAfter: 25 * time.Millisecond,
					onMidStream: func() {
						q.Push("Pivot before touching disk")
					},
					afterChunks: []string{
						"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
						"data: [DONE]\n\n",
					},
				}
				return &http.Response{StatusCode: 200, Body: step1Reader}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Pivoted cleanly!"))),
			}, nil
		},
	}

	var ranCmds []string
	var skippedEvt *EngineEvent
	eng := NewDefaultEngine(sc)
	var finalText string
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_tool_step_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Run a shell command",
		CommandRunner: func(_ context.Context, _ string, cmd string) (string, int, error) {
			ranCmds = append(ranCmds, cmd)
			return "ran", 0, nil
		},
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineToolError && evt.CallID == "call_s1" {
				cp := evt
				skippedEvt = &cp
			}
			if evt.Kind == EngineTextEnd {
				finalText = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if step1Reader == nil || step1Reader.cancelledMid {
		t.Fatalf("expected active tool-call stream to complete cleanly before skipping tools")
	}
	if len(ranCmds) != 0 {
		t.Fatalf("expected unstarted bash tool to be skipped on pending steer, ran %v", ranCmds)
	}
	if skippedEvt == nil {
		t.Fatalf("expected EngineToolError for skipped call_s1")
	}
	if skipped, _ := skippedEvt.Metadata["skippedBySteer"].(bool); !skipped {
		t.Fatalf("expected skippedBySteer=true, got %+v", skippedEvt.Metadata)
	}
	if finalText != "Pivoted cleanly!" {
		t.Fatalf("expected 'Pivoted cleanly!', got %q", finalText)
	}
	if sc.calls != 2 {
		t.Fatalf("expected 2 LLM calls, got %d", sc.calls)
	}
}

func TestStepRetryBackoffWakesImmediatelyOnSteer(t *testing.T) {
	q := newNotifySteerQueue()
	retryDone := false
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				go func() {
					time.Sleep(30 * time.Millisecond)
					q.Push("Switch immediately while rate limited")
				}()
				return nil, &llm.StreamHTTPError{
					StatusCode: 429,
					RetryAfter: 5 * time.Second,
					Message:    "rate limited",
				}
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Recovered on steer"))),
			}, nil
		},
	}

	eng := NewDefaultEngine(sc)
	start := time.Now()
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_retry_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Try first",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineStepRetryDone {
				retryDone = true
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("expected retry backoff to wake immediately on steer, took %v", elapsed)
	}
	if !retryDone {
		t.Fatalf("expected EngineStepRetryDone event when waking retry backoff")
	}
	if sc.calls != 2 {
		t.Fatalf("expected 2 LLM calls, got %d", sc.calls)
	}
}

func TestToolBatchShortCircuitsRemainingCallsOnSteer(t *testing.T) {
	q := newNotifySteerQueue()
	twoBashCalls := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[" +
		"{\"index\":0,\"id\":\"call_b1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo one\\\"}\"}}," +
		"{\"index\":1,\"id\":\"call_b2\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo two\\\"}\"}}" +
		"]}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n" +
		"data: [DONE]\n\n"

	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				return &http.Response{
					StatusCode: 200,
					Body:       io.NopCloser(strings.NewReader(twoBashCalls)),
				}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Skipped second bash as steered"))),
			}, nil
		},
	}

	var cmds []string
	var skippedEvt *EngineEvent
	eng := NewDefaultEngine(sc)
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_batch_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Run two commands",
		CommandRunner: func(_ context.Context, _ string, cmd string) (string, int, error) {
			cmds = append(cmds, cmd)
			q.Push("Stop before running second command")
			return "one\n", 0, nil
		},
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineToolError && evt.CallID == "call_b2" {
				cp := evt
				skippedEvt = &cp
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if len(cmds) != 1 || cmds[0] != "echo one" {
		t.Fatalf("expected only first bash command to run, got %v", cmds)
	}
	if skippedEvt == nil {
		t.Fatalf("expected EngineToolError for skipped call_b2")
	}
	if skipped, _ := skippedEvt.Metadata["skippedBySteer"].(bool); !skipped {
		t.Fatalf("expected skippedBySteer=true in metadata, got %+v", skippedEvt.Metadata)
	}
	// Verify second LLM request still has paired tool_result for call_b2.
	if !strings.Contains(string(sc.requests[1].Body), "call_b2") {
		t.Fatalf("expected paired tool result for call_b2 in second request")
	}
}

func TestWebfetchCancelsMidFlightOnSteer(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(10 * time.Second):
		}
	}))
	defer srv.Close()

	q := newNotifySteerQueue()
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				go func() {
					time.Sleep(40 * time.Millisecond)
					q.Push("Never mind fetching that page")
				}()
				return &http.Response{
					StatusCode: 200,
					Body: io.NopCloser(strings.NewReader(sseToolCallChunk("call_wf", "webfetch", map[string]any{
						"url": srv.URL,
					}))),
				}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Cancelled fetch"))),
			}, nil
		},
	}

	var cancelledEvt *EngineEvent
	eng := NewDefaultEngine(sc)
	eng.registry.(*BuiltinToolRegistry).Register(&webFetchTool{allowLoopbackForTest: true})
	start := time.Now()
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_webfetch_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Fetch slow page",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineToolError && evt.CallID == "call_wf" {
				cp := evt
				cancelledEvt = &cp
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("expected webfetch to cancel quickly on steer, took %v", elapsed)
	}
	if cancelledEvt == nil {
		t.Fatalf("expected EngineToolError for cancelled webfetch")
	}
	if outcome, _ := cancelledEvt.Metadata["outcome"].(string); outcome != "cancelled" {
		t.Fatalf("expected outcome=cancelled, got %+v", cancelledEvt.Metadata)
	}
}

func TestExploreSubtaskYieldsAtStepBoundaryOnParentSteer(t *testing.T) {
	q := newNotifySteerQueue()
	var childReader *pacedSSEReader
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			switch idx {
			case 0:
				return &http.Response{
					StatusCode: 200,
					Body: io.NopCloser(strings.NewReader(sseToolCallChunk("call_sub", "task", map[string]any{
						"subagent_type": "explore",
						"description":   "Explore codebase",
						"prompt":        "Look around",
					}))),
				}, nil
			case 1:
				// Child explore subagent emits a tool call while parent receives steer;
				// child must finish its active LLM step cleanly, skip the unstarted tool,
				// and yield at the step boundary instead of continuing to step 2.
				childReader = &pacedSSEReader{
					ctx: ctx,
					beforeChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_child_glob\",\"type\":\"function\",\"function\":{\"name\":\"glob\",\"arguments\":\"{\\\"pattern\\\":\\\"*\\\"}\"}}]}}]}\n\n",
					},
					holdAfter: 25 * time.Millisecond,
					onMidStream: func() {
						q.Push("Actually stop exploring and answer directly")
					},
					afterChunks: []string{
						"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
						"data: [DONE]\n\n",
					},
				}
				return &http.Response{StatusCode: 200, Body: childReader}, nil
			default:
				return &http.Response{
					StatusCode: 200,
					Body:       io.NopCloser(strings.NewReader(sseTextChunk("Answered directly!"))),
				}, nil
			}
		},
	}

	var subToolResult string
	eng := NewDefaultEngine(sc)
	start := time.Now()
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_sub_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Explore everything",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.ParentCallID == "" && evt.Kind == EngineToolCompleted && evt.ToolName == "task" {
				subToolResult = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if childReader == nil || childReader.cancelledMid {
		t.Fatalf("expected child subagent active stream to finish cleanly before yielding")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("expected explore subtask to yield promptly at step boundary, took %v", elapsed)
	}
	if !strings.Contains(subToolResult, subtaskYieldNotice) {
		t.Fatalf("expected subtask result to include yield notice, got:\n%s", subToolResult)
	}
	if sc.calls != 3 {
		t.Fatalf("expected 3 LLM calls (parent -> explore step 1 -> parent after steer), got %d", sc.calls)
	}
}

func TestSteerConfigSourceHotSwitchesModeModelAndEffort(t *testing.T) {
	q := newNotifySteerQueue()
	sc := &scriptedStreamClient{
		resolve: func(providerID, modelID string) llm.StreamTarget {
			return llm.StreamTarget{
				ProviderID:   providerID,
				ModelID:      modelID,
				Protocol:     llm.ProtocolOpenAI,
				BaseURL:      "https://mock.local/" + providerID + "/" + modelID,
				HasEndpoint:  true,
				ContextLimit: 128000,
				OutputLimit:  4096,
			}
		},
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				body := &pacedSSEReader{
					ctx: ctx,
					beforeChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"content\":\"Planning...\"}}]}\n\n",
					},
					holdAfter: 20 * time.Millisecond,
					onMidStream: func() {
						q.PushWithConfig("Go ahead and build with model-b", "build", "openai", "model-b", "high")
					},
					afterChunks: []string{
						"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
						"data: [DONE]\n\n",
					},
				}
				return &http.Response{StatusCode: 200, Body: body}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Built with model-b"))),
			}, nil
		},
	}

	var promotedEvt *EngineEvent
	eng := NewDefaultEngine(sc)
	turn := TurnRequest{
		SessionID:   "ses_config_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "plan",
		ProviderID:  "openai",
		ModelID:     "model-a",
		Effort:      "low",
		Steer:       q,
		UserPrompt:  "Plan a change",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineModePromoted {
				cp := evt
				promotedEvt = &cp
			}
		}),
	}
	if err := turn.SetAllowedHostTools([]string{"hoxi_browser"}); err != nil {
		t.Fatal(err)
	}
	err := eng.RunTurn(context.Background(), turn)
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if promotedEvt == nil {
		t.Fatalf("expected EngineModePromoted event on live mode steer")
	}
	if promotedEvt.Text != "build" {
		t.Fatalf("expected promoted mode 'build', got %q", promotedEvt.Text)
	}
	if len(sc.requests) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(sc.requests))
	}
	if sc.requests[1].Target.ModelID != "model-b" || !strings.Contains(sc.requests[1].Target.BaseURL, "/openai/model-b") {
		t.Fatalf("expected second request to switch to model-b, got target %+v", sc.requests[1].Target)
	}
	if body := string(sc.requests[1].Body); strings.Contains(body, "hoxi_tools") || !strings.Contains(body, "hoxi_browser") || !strings.Contains(body, "load_host_tool") {
		t.Fatal("mode and model switch lost host capabilities")
	}
	var payload map[string]any
	if err := json.Unmarshal(sc.requests[1].Body, &payload); err != nil {
		t.Fatalf("unmarshal second request body: %v", err)
	}
	if gotModel, _ := payload["model"].(string); gotModel != "model-b" {
		t.Fatalf("expected payload model=model-b, got %q", gotModel)
	}
	if gotEffort, _ := payload["reasoning_effort"].(string); gotEffort != "high" {
		t.Fatalf("expected payload reasoning_effort=high, got %q", gotEffort)
	}
	// Verify build-only tools (e.g. "write") are now exposed after mode switch from plan -> build.
	if !strings.Contains(string(sc.requests[1].Body), `"name":"write"`) {
		t.Fatalf("expected build-mode write tool to be exposed after live mode switch")
	}
}

func TestBashOutputWaitWakesImmediatelyOnSteer(t *testing.T) {
	wsDir := t.TempDir()
	q := newNotifySteerQueue()
	bgMgr := fallbackBackgroundManagerForSession("ses_bash_out_steer_test")

	st, err := bgMgr.Start(context.Background(), wsDir, "sleep 10")
	if err != nil {
		t.Fatalf("start bg proc: %v", err)
	}
	defer func() { _, _ = bgMgr.Stop(context.Background(), st.ProcID) }()

	tool := &bashTool{}
	go func() {
		time.Sleep(40 * time.Millisecond)
		q.Push("Stop waiting on that process")
	}()

	start := time.Now()
	raw, _ := json.Marshal(map[string]any{
		"action":      "output",
		"procId":      st.ProcID,
		"waitMs":      8000,
		"waitForExit": true,
	})
	out, execErr := tool.Execute(context.Background(), ToolContext{
		SessionID:          "ses_bash_out_steer",
		WorktreeDir:        wsDir,
		BackgroundCommands: bgMgr,
		Steer:              q,
	}, raw)
	elapsed := time.Since(start)
	if execErr != nil {
		t.Fatalf("expected non-error snapshot on steer wakeup, got err: %v", execErr)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("expected bash output wait to wake immediately on steer, took %v", elapsed)
	}
	if !strings.Contains(out.Output, st.ProcID) {
		t.Fatalf("expected output report for %s, got:\n%s", st.ProcID, out.Output)
	}
}

func TestMidStreamSteerDuringThinkingPreservesCompletedReasoningAtStepBoundary(t *testing.T) {
	q := newNotifySteerQueue()
	var step1Reader *pacedSSEReader
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				step1Reader = &pacedSSEReader{
					ctx: ctx,
					beforeChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Let me ponder carefully.\"}}]}\n\n",
					},
					holdAfter: 25 * time.Millisecond,
					onMidStream: func() {
						q.Push("Keep the follow-up concise")
					},
					afterChunks: []string{
						"data: {\"choices\":[{\"delta\":{\"content\":\"Initial conclusion.\"}}]}\n\n",
						"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
						"data: [DONE]\n\n",
					},
				}
				return &http.Response{StatusCode: 200, Body: step1Reader}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Short answer."))),
			}, nil
		},
	}

	var discardedThink bool
	var finalText string
	eng := NewDefaultEngine(sc)
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_think_steer",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Analyze everything",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineThinkingEnd {
				if discarded, _ := evt.Metadata["discarded"].(bool); discarded {
					discardedThink = true
				}
			}
			if evt.Kind == EngineTextEnd {
				finalText = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if step1Reader == nil || step1Reader.cancelledMid {
		t.Fatalf("expected thinking stream to finish cleanly instead of cancelling mid-thought")
	}
	if discardedThink {
		t.Fatalf("expected thinking part NOT to be discarded under step-boundary gentle steer")
	}
	if finalText != "Short answer." {
		t.Fatalf("expected 'Short answer.', got %q", finalText)
	}
	if sc.calls != 2 {
		t.Fatalf("expected 2 LLM calls, got %d", sc.calls)
	}
}
