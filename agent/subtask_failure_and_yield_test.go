package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestSubtaskFailurePreservesErrorAlongsidePartialNarration(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(wsDir, "sample.txt"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	var parentFollowUpBody string
	childStep := 0
	parentStep := 0

	sc := &scriptedStreamClient{
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			body := string(req.Body)
			if strings.Contains(body, "Subagent role: general.") {
				mu.Lock()
				childStep++
				step := childStep
				mu.Unlock()
				if step == 1 {
					// Emit preliminary plan narration alongside a tool call, then fail on step 2.
					sse := strings.Join([]string{
						`data: {"choices":[{"delta":{"content":"我会把区域和版本放在独立列，再补测试。"}}]}`,
						`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_glob","type":"function","function":{"name":"glob","arguments":"{\"pattern\":\"*.txt\"}"}}]}}]}`,
						`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
						`data: [DONE]`,
					}, "\n") + "\n"
					return &http.Response{
						StatusCode: http.StatusOK,
						Body:       io.NopCloser(strings.NewReader(sse)),
						Header:     make(http.Header),
					}, nil
				}
				return nil, &llm.StreamHTTPError{
					StatusCode: http.StatusForbidden,
					Message:    "HTTP 403: subscription quota exceeded",
				}
			}

			mu.Lock()
			parentStep++
			pStep := parentStep
			if pStep == 2 {
				parentFollowUpBody = body
			}
			mu.Unlock()

			if pStep == 1 {
				return &http.Response{
					StatusCode: http.StatusOK,
					Body: io.NopCloser(strings.NewReader(sseToolCallChunk("call_task_fail", "task", map[string]any{
						"subagent_type": "general",
						"description":   "implement storage region",
						"prompt":        "Edit sample.txt and run checks",
					}))),
					Header: make(http.Header),
				}, nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       io.NopCloser(strings.NewReader(sseTextChunk("Observed quota failure on subagent."))),
				Header:     make(http.Header),
			}, nil
		},
	}

	var parentToolErrText string
	var subtaskEndErrText string
	var subtaskEndStatus int

	eng := NewDefaultEngine(sc)
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_subtask_err_surface",
		WorktreeDir: wsDir,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		UserPrompt:  "Delegate storage region work",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.ParentCallID == "" && evt.Kind == EngineToolError && evt.ToolName == "task" {
				parentToolErrText = evt.ErrorText
			}
			if evt.ParentCallID == "call_task_fail" && evt.Kind == EngineSubtaskEnd {
				subtaskEndErrText = evt.ErrorText
				if code, ok := evt.Metadata["statusCode"].(int); ok {
					subtaskEndStatus = code
				}
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if !strings.Contains(parentToolErrText, "Subagent failed:") || !strings.Contains(parentToolErrText, "403") || !strings.Contains(parentToolErrText, "subscription quota exceeded") {
		t.Fatalf("expected parent task error text to preserve HTTP 403 cause, got:\n%s", parentToolErrText)
	}
	if !strings.Contains(parentToolErrText, "我会把区域和版本放在独立列") {
		t.Fatalf("expected parent task error text to keep partial narration below error, got:\n%s", parentToolErrText)
	}
	if !strings.Contains(parentFollowUpBody, "Subagent failed:") || !strings.Contains(parentFollowUpBody, "subscription quota exceeded") {
		t.Fatalf("expected parent follow-up LLM request to receive real subagent error, got:\n%s", parentFollowUpBody)
	}
	if !strings.Contains(subtaskEndErrText, "subscription quota exceeded") || subtaskEndStatus != http.StatusForbidden {
		t.Fatalf("expected EngineSubtaskEnd error+statusCode=403, got err=%q status=%d", subtaskEndErrText, subtaskEndStatus)
	}
}

func TestSteerYieldedSubtaskPersistsResumableSubagentID(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(wsDir, "notes.txt"), []byte("MARKER_LINE_42\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	q := newNotifySteerQueue()
	var mu sync.Mutex
	var resumedChildBody string
	var extractedSubID string
	parentStep := 0
	childStep := 0

	sc := &scriptedStreamClient{
		handler: func(ctx context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			body := string(req.Body)
			if strings.Contains(body, "Subagent role: general.") {
				mu.Lock()
				childStep++
				step := childStep
				if step == 2 {
					resumedChildBody = body
				}
				mu.Unlock()
				if step == 1 {
					// Read notes.txt; steer arrives during the stream so the child completes
					// its tool call (or skips if pending before tool) and yields cleanly.
					r := &pacedSSEReader{
						ctx: ctx,
						beforeChunks: []string{
							`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_read","type":"function","function":{"name":"read","arguments":"{\"filePath\":\"notes.txt\"}"}}]}}]}`,
						},
						onMidStream: func() {
							q.Push("Please resume the subagent with updated priority")
						},
						afterChunks: []string{
							`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
							`data: [DONE]`,
						},
					}
					return &http.Response{
						StatusCode: http.StatusOK,
						Body:       r,
						Header:     make(http.Header),
					}, nil
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(sseTextChunk("Resumed subagent completed."))),
					Header:     make(http.Header),
				}, nil
			}

			mu.Lock()
			parentStep++
			pStep := parentStep
			subID := extractedSubID
			mu.Unlock()

			switch pStep {
			case 1:
				return &http.Response{
					StatusCode: http.StatusOK,
					Body: io.NopCloser(strings.NewReader(sseToolCallChunk("call_sub_1", "task", map[string]any{
						"subagent_type": "general",
						"description":   "inspect notes",
						"prompt":        "Read notes.txt and summarize",
					}))),
					Header: make(http.Header),
				}, nil
			case 2:
				// Parse [subagent_id: sub_...] from the first task tool_result in body.
				if subID == "" {
					if idx := strings.Index(body, "[subagent_id: "); idx >= 0 {
						rest := body[idx+len("[subagent_id: "):]
						if end := strings.IndexByte(rest, ']'); end > 0 {
							subID = rest[:end]
						}
					}
				}
				mu.Lock()
				extractedSubID = subID
				mu.Unlock()
				return &http.Response{
					StatusCode: http.StatusOK,
					Body: io.NopCloser(strings.NewReader(sseToolCallChunk("call_sub_2", "task", map[string]any{
						"subagent_type": "general",
						"description":   "continue notes",
						"resume":        subID,
						"prompt":        "Continue with updated priority",
					}))),
					Header: make(http.Header),
				}, nil
			default:
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(sseTextChunk("All done after resume."))),
					Header:     make(http.Header),
				}, nil
			}
		},
	}

	var firstTaskOut string
	var secondTaskOut string
	var secondTaskFailed bool
	eng := NewDefaultEngine(sc)
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_steer_yield_resume",
		WorktreeDir: wsDir,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		Steer:       q,
		UserPrompt:  "Start subagent work",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.ParentCallID == "" && evt.ToolName == "task" {
				switch evt.CallID {
				case "call_sub_1":
					if evt.Kind == EngineToolCompleted {
						firstTaskOut = evt.Text
					}
				case "call_sub_2":
					if evt.Kind == EngineToolCompleted {
						secondTaskOut = evt.Text
					} else if evt.Kind == EngineToolError {
						secondTaskFailed = true
						secondTaskOut = evt.ErrorText
					}
				}
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if !strings.Contains(firstTaskOut, subtaskYieldNotice) {
		t.Fatalf("expected yield notice in first task output, got:\n%s", firstTaskOut)
	}
	if !strings.Contains(firstTaskOut, "[subagent_id: sub_") {
		t.Fatalf("expected steer-yielded subagent to persist resumable [subagent_id: ...], got:\n%s", firstTaskOut)
	}
	if secondTaskFailed || !strings.Contains(secondTaskOut, "Resumed subagent completed.") {
		t.Fatalf("expected resuming steer-yielded subagent to succeed, failed=%v out=%q", secondTaskFailed, secondTaskOut)
	}
	// Verify the resumed child received a valid alternating history containing its prior turn.
	var payload struct {
		Messages []struct {
			Role string `json:"role"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(resumedChildBody), &payload); err != nil {
		t.Fatalf("unmarshal resumed child request: %v", err)
	}
	if !strings.Contains(resumedChildBody, subtaskYieldNotice) {
		t.Fatalf("expected resumed child history to include closing yield assistant message, got:\n%s", resumedChildBody)
	}
	var roles []string
	for _, m := range payload.Messages {
		roles = append(roles, m.Role)
	}
	if len(roles) < 4 || roles[len(roles)-1] != "user" {
		t.Fatalf("unexpected resumed child message roles: %v", roles)
	}
}
