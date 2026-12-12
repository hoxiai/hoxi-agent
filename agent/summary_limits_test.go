package agent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestSummaryLocalTruncationDoesNotShrinkSiblingsOrMerge(t *testing.T) {
	// Three consecutive output truncations at the head of a large transcript.
	// A global halving policy also fragments the two unrelated 100 KB pages
	// and cannot merge even 6 small checkpoints in a single request.
	transcript := strings.Repeat("a", 100000) + strings.Repeat("b", 100000) + strings.Repeat("c", 100000)
	var accepted strings.Builder
	var sizes []int
	merges := 0
	c := &finishSummaryClient{reply: func(n int, input string) (string, string) {
		_, body, _ := strings.Cut(input, "<transcript>\n")
		body = strings.TrimSuffix(body, "\n</transcript>")
		if n <= 3 {
			return "never merge this partial result", "length"
		}
		if strings.Contains(body, "[Checkpoint ") {
			merges++
			if strings.Contains(body, "partial result") {
				t.Fatal("truncated response leaked into the merge")
			}
			return "merged", "stop"
		}
		sizes = append(sizes, len(body))
		accepted.WriteString(body)
		return strings.Repeat("z", 2400), "stop"
	}}
	got, err := NewDefaultEngine(c).Summarize(context.Background(), "selected", "selected-model", transcript)
	t.Logf("requests=%d, accepted source sizes=%v, merges=%d", len(c.inputs), sizes, merges)
	if err != nil || got != "merged" || accepted.String() != transcript || merges != 1 || len(c.inputs) != 10 {
		t.Fatalf("summary=%q err=%v; want 3 truncated + 6 accepted + 1 merge in source order", got, err)
	}
}

func summaryLimitHistory() []Message {
	return []Message{
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "KEEP_GOAL" + strings.Repeat("a", 260000)}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "progress"}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: strings.Repeat("b", 260000)}}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "KEEP_TAIL"}}},
	}
}

func summaryLimitResponse(text, finish string, tokens int) (*http.Response, error) {
	return okSSEResponse(fmt.Sprintf("data: {\"choices\":[{\"delta\":{\"content\":%q},\"finish_reason\":%q}],\"usage\":{\"prompt_tokens\":12000,\"completion_tokens\":%d}}\n\ndata: [DONE]\n\n", text, finish, tokens))
}

func TestAutoSummaryCapsRetriesAcrossProactiveAndReactive(t *testing.T) {
	var calls, mainCalls, billed int
	var bounded bool
	overflow := &llm.StreamHTTPError{StatusCode: 400, Message: "context_length_exceeded"}
	c := &scriptedStreamClient{handler: func(ctx context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
		if !isCompactionRequestBody(req.Body) {
			mainCalls++
			if !strings.Contains(string(req.Body), "KEEP_GOAL") || !strings.Contains(string(req.Body), "KEEP_TAIL") {
				t.Fatal("failed compaction replaced history")
			}
			return nil, overflow
		}
		calls++
		if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) <= 2*time.Minute {
			bounded = true
		}
		return summaryLimitResponse("discard", "length", 8192)
	}}
	err := NewDefaultEngine(c).RunTurn(context.Background(), TurnRequest{
		SessionID: "caps", WorktreeDir: t.TempDir(), ProviderID: "selected", ModelID: "selected-model",
		History: summaryLimitHistory(), UserPrompt: "continue", Sink: EventSinkFunc(func(event EngineEvent) {
			if event.Kind == EngineContextCompacted {
				t.Fatal("installed a truncated checkpoint")
			}
			if event.Kind == EngineSummaryUsage {
				billed += event.Usage.Output + event.Usage.Reasoning
			}
		}),
	})
	if !errors.Is(err, overflow) || !bounded || calls == 0 || calls > 4 || billed != calls*8192 || mainCalls != 1 {
		t.Fatalf("error=%v bounded=%v summary requests=%d billed=%d main=%d", err, bounded, calls, billed, mainCalls)
	}
}

func TestAutoSummarySteerInterruptsPendingRequest(t *testing.T) {
	for _, mode := range []string{"proactive", "http overflow", "SSE overflow"} {
		t.Run(mode, func(t *testing.T) {
			reactive := mode != "proactive"
			q := newNotifySteerQueue()
			var cancelled, delivered, resumed bool
			c := &scriptedStreamClient{handler: func(ctx context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error) {
				if reactive && idx == 0 {
					if mode == "SSE overflow" {
						return okSSEResponse("data: {\"error\":{\"message\":\"context_length_exceeded\"}}\n\n")
					}
					return nil, &llm.StreamHTTPError{StatusCode: 400, Message: "context_length_exceeded"}
				}
				if isCompactionRequestBody(req.Body) {
					if cancelled {
						resumed = true
						return summaryLimitResponse("KEEP_GOAL", "stop", 5)
					}
					q.Push("NEW_DIRECTION")
					select {
					case <-ctx.Done():
						cancelled = true
						return nil, ctx.Err()
					case <-time.After(time.Second):
						return nil, errors.New("steer did not wake summary")
					}
				}
				delivered = strings.Contains(string(req.Body), "NEW_DIRECTION") && strings.Contains(string(req.Body), "KEEP_GOAL")
				return summaryLimitResponse("done", "stop", 2)
			}}
			history := summaryLimitHistory()
			if reactive {
				history = history[:2]
			}
			err := NewDefaultEngine(c).RunTurn(context.Background(), TurnRequest{
				SessionID: "steer", WorktreeDir: t.TempDir(), ProviderID: "selected", ModelID: "selected-model",
				History: history, UserPrompt: "continue", Steer: q,
			})
			if err != nil || !cancelled || !delivered || q.HasPending() || (!reactive && !resumed) {
				t.Fatalf("err=%v cancelled=%v delivered=%v pending=%v resumed=%v", err, cancelled, delivered, q.HasPending(), resumed)
			}
		})
	}
}

func TestAutoSummaryResumeOnlyReusesExactCompletedWork(t *testing.T) {
	for _, change := range []string{"same", "edited", "workspace", "model", "endpoint", "session", "expired", "deleted", "deleted-in-flight"} {
		t.Run(change, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			now := time.Now()
			var first, truncated, charged int
			endpoint := "https://mock.local"
			var e *Engine
			c := &scriptedStreamClient{resolve: func(p, m string) llm.StreamTarget {
				return llm.StreamTarget{ProviderID: p, ModelID: m, BaseURL: endpoint, Protocol: llm.ProtocolOpenAI, HasEndpoint: true, ContextLimit: 128000, OutputLimit: 4096}
			}, handler: func(_ context.Context, idx int, req llm.StreamHTTPRequest) (*http.Response, error) {
				body := string(req.Body)
				if strings.Contains(body, "[Checkpoint ") {
					if strings.Contains(body, "TRUNCATED") || !strings.Contains(body, "FIRST_OK") || !strings.Contains(body, "SECOND_OK") {
						t.Fatal("merged invalid or incomplete checkpoint")
					}
					return summaryLimitResponse("MERGED", "stop", 2)
				}
				if strings.Contains(body, "KEEP_GOAL") {
					if len(req.Body) > 90000 {
						truncated++
						return summaryLimitResponse("TRUNCATED", "length", 4096)
					}
					first++
					return summaryLimitResponse("FIRST_OK", "stop", 2)
				}
				if idx == 2 {
					if change == "deleted-in-flight" {
						e.ForgetSession("sid")
					}
					cancel()
					return nil, ctx.Err()
				}
				return summaryLimitResponse("SECOND_OK", "stop", 2)
			}}
			e = NewDefaultEngine(c)
			e.nowFn = func() time.Time { return now }
			sid, worktree, model := "sid", t.TempDir(), "model"
			history := summaryLimitHistory()[:3]
			history[0].Content[0].Text = "KEEP_GOAL" + strings.Repeat("x", 140000)
			run := func(ctx context.Context) bool {
				a := &turnCompaction{engine: e, session: sid, worktree: worktree, emit: func(event EngineEvent) {
					if event.Kind == EngineSummaryUsage {
						charged++
					}
				}}
				_, cp, ok := a.compact(ctx, "provider", model, history, 2, 1, nil)
				return ok && cp.Summary == "MERGED"
			}
			if run(ctx) || ctx.Err() == nil || charged != 2 {
				t.Fatalf("Stop must not install a checkpoint (charged=%d)", charged)
			}
			switch change {
			case "edited":
				history[0].Content[0].Text = "edited " + history[0].Content[0].Text
			case "workspace":
				worktree = t.TempDir()
			case "model":
				model = "other"
			case "endpoint":
				endpoint += "/other"
			case "session":
				sid = "other"
			case "expired":
				now = now.Add(resumeTTL)
			case "deleted":
				e.ForgetSession(sid)
			}
			want := 2
			if change == "same" {
				want = 1
			}
			if !run(context.Background()) || first != want || truncated != want || charged != c.calls-1 {
				t.Fatalf("first=%d truncated=%d charged=%d requests=%d", first, truncated, charged, c.calls)
			}
			for _, r := range e.summaryResumes {
				if r != nil && r.session == sid {
					t.Fatal("successful compaction retained resume data")
				}
			}
		})
	}
}

func TestAutoSummaryTimeoutAndMissingReceipts(t *testing.T) {
	for _, scenario := range []string{"timeout", "missing usage", "request count", "temporary output cap"} {
		t.Run(scenario, func(t *testing.T) {
			var billed int
			var progress []int
			c := &scriptedStreamClient{handler: func(ctx context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
				switch scenario {
				case "timeout":
					<-ctx.Done()
					return nil, ctx.Err()
				case "missing usage":
					return okSSEResponse("data: {\"choices\":[{\"delta\":{\"content\":\"segment\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				case "temporary output cap":
					return summaryLimitResponse("partial", "length", 1000)
				default:
					return summaryLimitResponse("segment", "stop", 1)
				}
			}}
			a := &turnCompaction{engine: NewDefaultEngine(c), session: "sid", emit: func(event EngineEvent) {
				if event.Kind == EngineSummaryUsage {
					billed += event.Usage.Output
				}
				if event.Kind == EngineCompactionProgress {
					progress = append(progress, event.Metadata["request"].(int))
				}
			}}
			want := maxAutoSummaryCalls
			switch scenario {
			case "timeout":
				a.spent = maxAutoSummaryTime - 200*time.Millisecond
				want = 1
			case "missing usage":
				want = maxAutoSummaryOutput / 4096
			case "temporary output cap":
				a.output = maxAutoSummaryOutput - 1000
				want = 1
			}
			msgs := summaryLimitHistory()[:3]
			msgs[0].Content[0].Text = strings.Repeat("a", 1200000)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			if out, cp, ok := a.compact(ctx, "selected", "selected-model", msgs, 2, 1, nil); ok || out != nil || cp != nil || ctx.Err() != nil {
				t.Fatal("exhaustion must not replace history or cancel the parent turn")
			}
			if c.calls != want || !a.exhausted() || len(progress) != want+1 || progress[0] != 1 || progress[want] != 0 {
				t.Fatalf("calls=%d want=%d output=%d time=%v progress=%v", c.calls, want, a.output, a.spent, progress)
			}
			if scenario == "missing usage" && billed != 0 {
				t.Fatal("retry budget must not fabricate usage")
			}
			if scenario == "temporary output cap" {
				for _, r := range a.engine.summaryResumes {
					if r != nil {
						t.Fatal("temporary cap must not force a split on retry")
					}
				}
			}
		})
	}
}

func TestAutoSummaryResumeConcurrentOwnershipAndEviction(t *testing.T) {
	e := NewDefaultEngine(&scriptedStreamClient{})
	owner := &turnCompaction{engine: e, session: "same"}
	owner.acquireResume()
	if owner.resume == nil {
		t.Fatal("missing resume slot")
	}
	key := summarySegmentKey{provider: "provider"}
	owner.remember(key, "first checkpoint")
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := range maxResumeSessions * 2 {
			other := &turnCompaction{engine: e, session: fmt.Sprint(i)}
			other.acquireResume()
			other.remember(key, "unrelated")
			other.releaseResume(false)
		}
		collision := &turnCompaction{engine: e, session: "same"}
		collision.acquireResume()
		if collision.resume != nil {
			t.Error("concurrent turn borrowed the live writer's segments")
		}
		e.ForgetSession("same")
	}()
	for i := range maxResumeSegments {
		owner.remember(summarySegmentKey{offset: i}, strings.Repeat("x", 2048))
	}
	<-done
	if owner.resume.bytes > maxResumeBytes || len(owner.resume.segments) > maxResumeSegments {
		t.Fatal("resume storage exceeded its bounds")
	}
	owner.releaseResume(false)
	for _, r := range e.summaryResumes {
		if r != nil && r.session == "same" {
			t.Fatal("deleted session was resurrected by a late release")
		}
	}
}
