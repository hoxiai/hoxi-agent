package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"sync"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestWaitContextWithPulseOrSteerRearmsAfterSpuriousRecallWake(t *testing.T) {
	ctx := context.Background()
	var mu sync.Mutex
	pending := false
	spurious := make(chan struct{})
	nextCh := make(chan struct{})
	first := true

	src := &rearmSteerStub{
		hasPending: func() bool {
			mu.Lock()
			defer mu.Unlock()
			return pending
		},
		notifyCh: func() <-chan struct{} {
			mu.Lock()
			defer mu.Unlock()
			if first {
				first = false
				return spurious
			}
			return nextCh
		},
	}

	done := make(chan bool, 1)
	start := time.Now()
	go func() {
		done <- waitContextWithPulseOrSteer(ctx, 2*time.Second, src, nil)
	}()

	time.Sleep(15 * time.Millisecond)
	// Simulate steer pushed and immediately recalled before wake check.
	close(spurious)

	select {
	case <-done:
		t.Fatalf("backoff wait must not exit early when steer was recalled before check (elapsed %v)", time.Since(start))
	case <-time.After(60 * time.Millisecond):
	}

	// Now simulate a real steer arriving; re-armed wait must wake immediately.
	mu.Lock()
	pending = true
	close(nextCh)
	mu.Unlock()

	select {
	case ok := <-done:
		if !ok {
			t.Fatalf("expected waitContextWithPulseOrSteer to return true on real steer")
		}
		if elapsed := time.Since(start); elapsed >= time.Second {
			t.Fatalf("expected re-armed wait to wake promptly on real steer, took %v", elapsed)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("re-armed waitContextWithPulseOrSteer did not wake on subsequent real steer")
	}
}

func TestSteerRecalledDuringStreamingLeavesTurnUntouched(t *testing.T) {
	q := newNotifySteerQueue()
	var step1Reader *pacedSSEReader
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error) {
			step1Reader = &pacedSSEReader{
				ctx: ctx,
				beforeChunks: []string{
					"data: {\"choices\":[{\"delta\":{\"content\":\"Drafting summary \"}}]}\n\n",
				},
				holdAfter: 25 * time.Millisecond,
				onMidStream: func() {
					q.Push("Actually never mind")
					// Recall before the active step completes.
					q.Drain()
				},
				afterChunks: []string{
					"data: {\"choices\":[{\"delta\":{\"content\":\"completely.\"}}]}\n\n",
					"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
					"data: [DONE]\n\n",
				},
			}
			return &http.Response{StatusCode: 200, Body: step1Reader}, nil
		},
	}

	eng := NewDefaultEngine(sc)
	var finalText string
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_recalled_during_stream",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Write a summary",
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
		t.Fatalf("expected recalled mid-stream steer not to cancel the active LLM stream")
	}
	if finalText != "Drafting summary completely." {
		t.Fatalf("expected final text 'Drafting summary completely.', got %q", finalText)
	}
	if sc.calls != 1 {
		t.Fatalf("expected 1 LLM call (zero wasted follow-up after recall), got %d", sc.calls)
	}
}

func TestEnsureValidTrailingRoleAfterSteerInterrupt(t *testing.T) {
	// Trailing assistant message receives a synthetic user continuation notice.
	withAsstTail := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Do work"}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "Partial output"}}},
	}
	got := ensureValidTrailingRoleAfterSteerInterrupt(withAsstTail)
	if len(got) != 3 || got[len(got)-1].Role != RoleUser {
		t.Fatalf("expected synthetic trailing user message, got %+v", got)
	}
	// Trailing user message is left untouched.
	withUserTail := []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "Do work"}}},
	}
	unchanged := ensureValidTrailingRoleAfterSteerInterrupt(withUserTail)
	if len(unchanged) != 1 || unchanged[0].Role != RoleUser {
		t.Fatalf("expected user-tailed messages unchanged, got %+v", unchanged)
	}
}

func TestSubagentAtMaxStepsYieldsWithoutFinalizeOnParentSteer(t *testing.T) {
	parentSteer := newNotifySteerQueue()
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, _ llm.StreamHTTPRequest) (*http.Response, error) {
			reader := &pacedSSEReader{
				ctx: ctx,
				beforeChunks: []string{
					"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_sub_1\",\"type\":\"function\",\"function\":{\"name\":\"glob\",\"arguments\":\"{\\\"pattern\\\":\\\"*\\\"}\"}}]}}]}\n\n",
				},
				holdAfter: 20 * time.Millisecond,
				onMidStream: func() {
					parentSteer.Push("parent pivot")
				},
				afterChunks: []string{
					"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
					"data: [DONE]\n\n",
				},
			}
			return &http.Response{StatusCode: 200, Body: reader}, nil
		},
	}

	var yieldedText string
	eng := NewDefaultEngine(sc)
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:          "ses_sub_maxsteps_yield",
		WorktreeDir:        t.TempDir(),
		Mode:               "plan",
		ProviderID:         "openai",
		ModelID:            "gpt-5",
		MaxSteps:           1,
		SubtaskDepth:       1,
		yieldOnParentSteer: parentSteer,
		UserPrompt:         "Explore files",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineTextEnd {
				yieldedText = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("subagent RunTurn failed: %v", err)
	}
	if sc.calls != 1 {
		t.Fatalf("expected exactly 1 LLM call (no wasted finalize step after parent steer), got %d", sc.calls)
	}
	if yieldedText != subtaskYieldNotice {
		t.Fatalf("expected subtaskYieldNotice, got %q", yieldedText)
	}
}

func TestForegroundBashDoesNotPromoteWhenSteerRecalledDuringGraceWindow(t *testing.T) {
	restore := SetBashSteerPromoteGraceForTest(80 * time.Millisecond)
	defer restore()

	sessID := "ses_bash_recall_grace"
	defer DeleteSessionBackgroundProcs(sessID)

	q := newNotifySteerQueue()
	tool := &bashTool{}
	ws := t.TempDir()

	go func() {
		time.Sleep(20 * time.Millisecond)
		q.Push("accidental steer")
		time.Sleep(15 * time.Millisecond)
		// Recall before the 80ms grace timer elapses.
		q.Drain()
	}()

	raw, _ := json.Marshal(map[string]any{
		"command": "sleep 0.16; printf 'completed-foreground'",
	})
	out, err := tool.Execute(context.Background(), ToolContext{
		SessionID:   sessID,
		WorktreeDir: ws,
		Steer:       q,
	}, raw)
	if err != nil {
		t.Fatalf("bash failed: %v", err)
	}
	if prom, _ := out.Metadata["promoted"].(bool); prom {
		t.Fatalf("expected foreground bash NOT to promote after steer recall during grace window, got %+v", out)
	}
	if out.Output != "completed-foreground" {
		t.Fatalf("expected completed-foreground, got %q", out.Output)
	}
}

func TestWatchSteerCancelRearmsAfterSpuriousRecallWake(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	spurious := make(chan struct{})
	var mu sync.Mutex
	var pending bool
	nextCh := make(chan struct{})
	first := true
	src := &rearmSteerStub{
		hasPending: func() bool { mu.Lock(); defer mu.Unlock(); return pending },
		notifyCh: func() <-chan struct{} {
			mu.Lock()
			defer mu.Unlock()
			if first {
				first = false
				return spurious
			}
			return nextCh
		},
	}

	triggered, stop := watchSteerCancel(ctx, src, cancel)
	defer stop()

	// Wake once with HasPending == false (simulating push + immediate recall).
	close(spurious)
	time.Sleep(25 * time.Millisecond)
	if triggered() || ctx.Err() != nil {
		t.Fatalf("watcher must not cancel when steer was recalled before check")
	}

	// Now push a real steer; re-armed watcher must cancel immediately.
	mu.Lock()
	pending = true
	close(nextCh)
	mu.Unlock()

	select {
	case <-ctx.Done():
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("re-armed watcher did not cancel on subsequent steer")
	}
	if !triggered() {
		t.Fatalf("expected triggered() == true after real steer")
	}
}

type rearmSteerStub struct {
	hasPending func() bool
	notifyCh   func() <-chan struct{}
}

func (r *rearmSteerStub) Drain() []string           { return nil }
func (r *rearmSteerStub) HasPending() bool          { return r.hasPending() }
func (r *rearmSteerStub) NotifyCh() <-chan struct{} { return r.notifyCh() }
