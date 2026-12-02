package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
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

type recallBeforeDrainSteer struct {
	mu       sync.Mutex
	pending  bool
	notify   chan struct{}
	recalled bool
}

func (s *recallBeforeDrainSteer) TriggerThenRecallOnDrain() {
	s.mu.Lock()
	s.pending = true
	close(s.notify)
	s.notify = make(chan struct{})
	s.mu.Unlock()
}

func (s *recallBeforeDrainSteer) HasPending() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.pending
}

func (s *recallBeforeDrainSteer) NotifyCh() <-chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.notify
}

func (s *recallBeforeDrainSteer) Drain() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	// Simulate the user recalling the steer right after it cancelled step 1's
	// stream and right before step 2 drains the queue.
	if s.pending {
		s.pending = false
		s.recalled = true
	}
	return nil
}

func TestMidStreamSteerRecalledBeforeDrainAppendsValidUserContinuation(t *testing.T) {
	steer := &recallBeforeDrainSteer{notify: make(chan struct{})}
	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error) {
			if idx == 0 {
				body := &blockingSSEReader{
					ctx: ctx,
					chunks: []string{
						"data: {\"choices\":[{\"delta\":{\"content\":\"Partial draft before cancel\"}}]}\n\n",
					},
					onChunked: func() {
						time.Sleep(15 * time.Millisecond)
						steer.TriggerThenRecallOnDrain()
					},
				}
				return &http.Response{StatusCode: 200, Body: body}, nil
			}
			return &http.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Continued and finished."))),
			}, nil
		},
	}

	eng := NewDefaultEngine(sc)
	var finalText string
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_recalled_mid_stream",
		WorktreeDir: t.TempDir(),
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       steer,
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
	if finalText != "Continued and finished." {
		t.Fatalf("expected final text 'Continued and finished.', got %q", finalText)
	}
	if sc.calls != 2 {
		t.Fatalf("expected 2 LLM calls, got %d", sc.calls)
	}

	var payload struct {
		Messages []struct {
			Role    string `json:"role"`
			Content any    `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(sc.requests[1].Body, &payload); err != nil {
		t.Fatalf("decode second request: %v", err)
	}
	if len(payload.Messages) == 0 {
		t.Fatalf("expected non-empty messages in second request")
	}
	last := payload.Messages[len(payload.Messages)-1]
	if last.Role != "user" {
		t.Fatalf("second request must end with role=user (never trailing assistant prefill), got role=%q body=%s", last.Role, string(sc.requests[1].Body))
	}
}
