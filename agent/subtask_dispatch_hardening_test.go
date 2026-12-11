package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func sseOKResp(lines ...string) *http.Response {
	body := strings.Join(append(lines, "data: [DONE]"), "\n") + "\n"
	return &http.Response{
		StatusCode: http.StatusOK,
		Body:       io.NopCloser(strings.NewReader(body)),
		Header:     make(http.Header),
	}
}

func sseToolCallResp(callID, name string, args map[string]any) *http.Response {
	rawArgs, _ := json.Marshal(args)
	argJSON, _ := json.Marshal(string(rawArgs))
	return sseOKResp(
		fmt.Sprintf(`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":%q,"type":"function","function":{"name":%q,"arguments":%s}}]}}]}`, callID, name, string(argJSON)),
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
	)
}

func sseTextResp(text string) *http.Response {
	rawText, _ := json.Marshal(text)
	return sseOKResp(
		fmt.Sprintf(`data: {"choices":[{"delta":{"content":%s},"finish_reason":"stop"}]}`, string(rawText)),
	)
}

func TestGeneralSubtaskEmitsFactualSubtaskReceipt(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()

	var mu sync.Mutex
	parentStep := 0
	childStep := 0

	sc := &scriptedStreamClient{
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			body := string(req.Body)
			if strings.Contains(body, "Subagent role: general.") {
				mu.Lock()
				childStep++
				step := childStep
				mu.Unlock()
				switch step {
				case 1:
					return sseToolCallResp("c1", "write", map[string]any{
						"filePath": "a.txt",
						"content":  "hello\n",
					}), nil
				case 2:
					// Intentionally failing edit on nonexistent file must NOT show up in modified_files.
					return sseToolCallResp("c2", "edit", map[string]any{
						"filePath":  "missing.txt",
						"oldString": "x",
						"newString": "y",
					}), nil
				case 3:
					return sseToolCallResp("c3", "bash", map[string]any{
						"command": "echo ok-run",
					}), nil
				case 4:
					return sseToolCallResp("c4", "bash", map[string]any{
						"command": "echo fail-run && exit 1",
					}), nil
				default:
					return sseTextResp("Finished writing a.txt and checking bash commands."), nil
				}
			}
			mu.Lock()
			parentStep++
			pStep := parentStep
			mu.Unlock()
			if pStep == 1 {
				return sseToolCallResp("t1", "task", map[string]any{
					"subagent_type": "general",
					"description":   "Write and check file",
					"prompt":        "Create a.txt and run checks.",
				}), nil
			}
			return sseTextResp("Parent inspected receipt."), nil
		},
	}

	var taskOutput string
	eng := NewDefaultEngine(sc)
	eng.SetStepRetryDelays(nil)
	sid := "ses_general_receipt"
	t.Cleanup(func() { DeleteSessionSubtasks(sid) })

	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   sid,
		WorktreeDir: wsDir,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		UserPrompt:  "Delegate a general task",
		CommandRunner: func(_ context.Context, _ string, command string) (string, int, error) {
			if strings.Contains(command, "fail-run") {
				return "boom", 1, nil
			}
			return "ok-run", 0, nil
		},
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.ParentCallID == "" && evt.Kind == EngineToolCompleted && evt.ToolName == "task" {
				taskOutput = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if !strings.Contains(taskOutput, "<subtask_receipt>") || !strings.Contains(taskOutput, "</subtask_receipt>") {
		t.Fatalf("expected <subtask_receipt> for general subagent, got:\n%s", taskOutput)
	}
	if strings.Contains(taskOutput, "<executor_receipt>") {
		t.Fatalf("non-orchestrator general subagent must not use <executor_receipt>:\n%s", taskOutput)
	}
	if !strings.Contains(taskOutput, "agent: general") {
		t.Fatalf("expected agent: general in receipt, got:\n%s", taskOutput)
	}
	if !strings.Contains(taskOutput, "modified_files (1): a.txt") {
		t.Fatalf("expected modified_files (1): a.txt in receipt, got:\n%s", taskOutput)
	}
	if strings.Contains(taskOutput, "missing.txt") {
		t.Fatalf("failed edit must not appear in modified_files, got:\n%s", taskOutput)
	}
	if !strings.Contains(taskOutput, "- [ok] echo ok-run") || !strings.Contains(taskOutput, "- [error] echo fail-run && exit 1") {
		t.Fatalf("expected both ok and error bash records in receipt, got:\n%s", taskOutput)
	}
	if !strings.Contains(taskOutput, "[subagent_id: sub_") {
		t.Fatalf("expected resumable [subagent_id: ...] footer, got:\n%s", taskOutput)
	}
}

func TestWriteSubtaskStepLimitSetsReceiptStatusAndMetadata(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()

	var mu sync.Mutex
	parentStep := 0
	childStep := 0

	sc := &scriptedStreamClient{
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			body := string(req.Body)
			if strings.Contains(body, "Subagent role: tinywriter.") {
				mu.Lock()
				childStep++
				step := childStep
				mu.Unlock()
				if step == 1 {
					return sseToolCallResp("cw1", "write", map[string]any{
						"filePath": "partial.go",
						"content":  "package p\n",
					}), nil
				}
				return sseTextResp("Wrote partial.go before hitting step budget."), nil
			}
			mu.Lock()
			parentStep++
			pStep := parentStep
			mu.Unlock()
			if pStep == 1 {
				return sseToolCallResp("t1", "task", map[string]any{
					"subagent_type": "tinywriter",
					"description":   "Tiny write task",
					"prompt":        "Write partial.go.",
				}), nil
			}
			return sseTextResp("Parent noted step limit."), nil
		},
	}

	var taskOutput string
	var endMeta map[string]any
	eng := NewDefaultEngine(sc)
	eng.SetStepRetryDelays(nil)
	sid := "ses_step_limit_receipt"
	t.Cleanup(func() { DeleteSessionSubtasks(sid) })

	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   sid,
		WorktreeDir: wsDir,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		UserPrompt:  "Run tinywriter",
		MCPConfig: func() map[string]any {
			return map[string]any{
				"agent": map[string]any{
					"tinywriter": map[string]any{
						"mode":     "subagent",
						"readOnly": false,
						"steps":    1,
					},
				},
			}
		},
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.Kind == EngineSubtaskEnd {
				endMeta = evt.Metadata
			}
			if evt.ParentCallID == "" && evt.Kind == EngineToolCompleted && evt.ToolName == "task" {
				taskOutput = evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if reached, _ := endMeta["stepLimitReached"].(bool); !reached {
		t.Fatalf("expected EngineSubtaskEnd.Metadata[stepLimitReached]=true, got %#v", endMeta)
	}
	if !strings.Contains(taskOutput, "status: step_limit_reached") {
		t.Fatalf("expected status: step_limit_reached in receipt, got:\n%s", taskOutput)
	}
	if !strings.Contains(taskOutput, "modified_files (1): partial.go") {
		t.Fatalf("expected modified_files (1): partial.go in receipt, got:\n%s", taskOutput)
	}
	if !strings.Contains(taskOutput, "[subagent_id: sub_") {
		t.Fatalf("expected resumable [subagent_id: ...] footer after step limit, got:\n%s", taskOutput)
	}
}

func TestWriteSubtaskRelayGuardWarnsAndBlocksExcessFreshDelegations(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()

	var mu sync.Mutex
	parentStep := 0
	var capturedSubID string
	childInvocations := 0

	sc := &scriptedStreamClient{
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			body := string(req.Body)
			if strings.Contains(body, "Subagent role: ") {
				mu.Lock()
				childInvocations++
				n := childInvocations
				mu.Unlock()
				return sseTextResp(fmt.Sprintf("Subagent run #%d done.", n)), nil
			}
			mu.Lock()
			parentStep++
			pStep := parentStep
			if capturedSubID == "" {
				if idx := strings.Index(body, "[subagent_id: "); idx >= 0 {
					rest := body[idx+len("[subagent_id: "):]
					if end := strings.IndexByte(rest, ']'); end > 0 {
						capturedSubID = strings.TrimSpace(rest[:end])
					}
				}
			}
			subID := capturedSubID
			mu.Unlock()
			switch pStep {
			case 1:
				return sseToolCallResp("t1", "task", map[string]any{
					"subagent_type": "general",
					"description":   "Fresh write #1",
					"prompt":        "Do part 1.",
				}), nil
			case 2:
				return sseToolCallResp("t2", "task", map[string]any{
					"subagent_type": "general",
					"description":   "Fresh write #2",
					"prompt":        "Do part 2.",
				}), nil
			case 3:
				return sseToolCallResp("t3", "task", map[string]any{
					"subagent_type": "general",
					"description":   "Fresh write #3",
					"prompt":        "Do part 3.",
				}), nil
			case 4:
				// Read-only explore must remain allowed after fresh write cap is reached.
				return sseToolCallResp("t4", "task", map[string]any{
					"subagent_type": "explore",
					"description":   "Read-only check",
					"prompt":        "Inspect repository.",
				}), nil
			case 5:
				// Resuming an existing write subagent must remain allowed past cap.
				return sseToolCallResp("t5", "task", map[string]any{
					"subagent_type": "general",
					"description":   "Resume write #1",
					"prompt":        "Continue part 1.",
					"resume":        subID,
				}), nil
			case 6:
				// Fresh write #4 exceeds max_fresh_write_subtasks=3 and must be blocked before spawning.
				return sseToolCallResp("t6", "task", map[string]any{
					"subagent_type": "general",
					"description":   "Fresh write #4 blocked",
					"prompt":        "Do part 4.",
				}), nil
			default:
				return sseTextResp("Parent converged after relay guard."), nil
			}
		},
	}

	outputs := make(map[string]string)
	errorsByCall := make(map[string]string)
	eng := NewDefaultEngine(sc)
	eng.SetStepRetryDelays(nil)
	sid := "ses_relay_guard"
	t.Cleanup(func() { DeleteSessionSubtasks(sid) })

	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   sid,
		WorktreeDir: wsDir,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		UserPrompt:  "Run multiple subtasks",
		MCPConfig: func() map[string]any {
			return map[string]any{
				"max_fresh_write_subtasks": 3,
			}
		},
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.ParentCallID != "" || evt.ToolName != "task" {
				return
			}
			switch evt.Kind {
			case EngineToolCompleted:
				outputs[evt.CallID] = evt.Text
			case EngineToolError:
				errorsByCall[evt.CallID] = evt.ErrorText + "\n" + evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if strings.Contains(outputs["t1"], "Subtask budget notice") {
		t.Fatalf("fresh write #1 should not emit soft budget notice yet:\n%s", outputs["t1"])
	}
	if !strings.Contains(outputs["t2"], "[Subtask budget notice: 2/3") {
		t.Fatalf("fresh write #2 should emit soft budget notice (2/3), got:\n%s", outputs["t2"])
	}
	if !strings.Contains(outputs["t3"], "[Subtask budget notice: 3/3") || !strings.Contains(outputs["t3"], "limit reached") {
		t.Fatalf("fresh write #3 should emit limit-reached notice (3/3), got:\n%s", outputs["t3"])
	}
	if _, ok := outputs["t4"]; !ok {
		t.Fatalf("read-only explore after write cap must succeed; errors=%v", errorsByCall)
	}
	if _, ok := outputs["t5"]; !ok {
		t.Fatalf("resumed general subagent after write cap must succeed; errors=%v", errorsByCall)
	}
	blockedMsg := errorsByCall["t6"]
	if !strings.Contains(blockedMsg, "fresh write-capable subagent limit reached (3/3") {
		t.Fatalf("expected fresh write #4 to be blocked by relay guard, got: %q", blockedMsg)
	}
	if capturedSubID != "" && !strings.Contains(blockedMsg, capturedSubID) {
		t.Fatalf("expected relay guard block message to list reusable subagent_id %q, got: %q", capturedSubID, blockedMsg)
	}
	if childInvocations != 5 {
		t.Fatalf("blocked 4th fresh write subagent must not spawn child model call: childInvocations=%d, want 5", childInvocations)
	}
}

func TestWriteSubtaskRelayGuardDoesNotChargeZeroMutationFailures(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	wsDir := t.TempDir()

	var mu sync.Mutex
	parentStep := 0
	childCalls := 0

	sc := &scriptedStreamClient{
		handler: func(_ context.Context, _ int, req llm.StreamHTTPRequest) (*http.Response, error) {
			body := string(req.Body)
			if strings.Contains(body, "Subagent role: general.") {
				mu.Lock()
				childCalls++
				n := childCalls
				mu.Unlock()
				if n == 1 {
					return nil, &llm.StreamHTTPError{
						StatusCode: http.StatusForbidden,
						Message:    "HTTP 403: subscription quota exceeded",
					}
				}
				return sseTextResp(fmt.Sprintf("Success run #%d.", n)), nil
			}
			mu.Lock()
			parentStep++
			pStep := parentStep
			mu.Unlock()
			switch pStep {
			case 1, 2, 3, 4:
				return sseToolCallResp(fmt.Sprintf("t%d", pStep), "task", map[string]any{
					"subagent_type": "general",
					"description":   fmt.Sprintf("Attempt #%d", pStep),
					"prompt":        "Do work.",
				}), nil
			default:
				return sseTextResp("Done."), nil
			}
		},
	}

	completed := make(map[string]bool)
	errByCall := make(map[string]string)
	eng := NewDefaultEngine(sc)
	eng.SetStepRetryDelays(nil)
	sid := "ses_relay_zero_mutation_fail"
	t.Cleanup(func() { DeleteSessionSubtasks(sid) })

	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   sid,
		WorktreeDir: wsDir,
		Mode:        "build",
		ProviderID:  "openai",
		ModelID:     "gpt-5",
		UserPrompt:  "Test failed subtask refund",
		MCPConfig: func() map[string]any {
			return map[string]any{"max_fresh_write_subtasks": 2}
		},
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if evt.ParentCallID != "" || evt.ToolName != "task" {
				return
			}
			if evt.Kind == EngineToolCompleted {
				completed[evt.CallID] = true
			} else if evt.Kind == EngineToolError {
				errByCall[evt.CallID] = evt.ErrorText + "\n" + evt.Text
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if !strings.Contains(errByCall["t1"], "subscription quota exceeded") {
		t.Fatalf("expected t1 to fail with 403 quota error, got: %q", errByCall["t1"])
	}
	if !completed["t2"] || !completed["t3"] {
		t.Fatalf("t2 and t3 should both succeed because zero-mutation t1 must not burn budget; completed=%v errors=%v", completed, errByCall)
	}
	if !strings.Contains(errByCall["t4"], "fresh write-capable subagent limit reached (2/2") {
		t.Fatalf("expected t4 to be blocked at 2/2, got: %q", errByCall["t4"])
	}
}

func TestSubtaskStateDiskPersistenceAcrossRestart(t *testing.T) {
	hoxiHome := t.TempDir()
	t.Setenv("HOXI_HOME", hoxiHome)

	sid := "ses_disk_persist_01"
	ws := t.TempDir()
	t.Cleanup(func() { DeleteSessionSubtasks(sid) })

	if !saveSessionSubtask(sid, savedSubtaskState{
		ID:           "sub_gen01",
		SubagentType: "general",
		ReadOnly:     false,
		ProviderID:   "openai",
		ModelID:      "gpt-5",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{
				{Type: ContentText, Text: "inspect screenshot"},
				{Type: ContentMedia, MimeType: "image/png", Data: "AAAA_BASE64_PAYLOAD"},
			}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "done general"}}},
		},
	}) {
		t.Fatal("saveSessionSubtask(general) failed")
	}
	if !saveSessionSubtask(sid, savedSubtaskState{
		ID:           "sub_exec01",
		SubagentType: "executor",
		ReadOnly:     false,
		ProviderID:   "openai",
		ModelID:      "gpt-5-mini",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "apply edit"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "done executor"}}},
		},
	}) {
		t.Fatal("saveSessionSubtask(executor) failed")
	}

	stateFile := filepath.Join(hoxiHome, "subtask-state", sid+".json")
	raw, err := os.ReadFile(stateFile)
	if err != nil {
		t.Fatalf("expected persisted subtask state file %s: %v", stateFile, err)
	}
	if strings.Contains(string(raw), "AAAA_BASE64_PAYLOAD") {
		t.Fatalf("persisted subtask state must strip raw media base64 payload")
	}

	// Simulate process restart by dropping only the in-memory cache.
	clearInMemorySubtaskCacheForTest(sid)

	gen, ok := loadSessionSubtask(sid, "sub_gen01", ws)
	if !ok {
		t.Fatal("expected loadSessionSubtask to reload sub_gen01 from disk after restart")
	}
	if gen.FileRevisions == nil {
		t.Fatal("reloaded subtask must initialize fresh FileRevisions tracker")
	}
	if len(gen.Messages) != 2 || len(gen.Messages[0].Content) != 2 || !strings.Contains(gen.Messages[0].Content[1].Text, "[persisted media omitted: image/png]") {
		t.Fatalf("unexpected reloaded media replacement: %#v", gen.Messages)
	}

	execSt, ok := loadLatestSessionExecutor(sid, "openai", "gpt-5-mini", ws)
	if !ok || execSt.ID != "sub_exec01" {
		t.Fatalf("expected sticky executor reload after restart, got ok=%v id=%q", ok, execSt.ID)
	}

	// Clearing sticky executor must persist to disk across another restart.
	clearInMemorySubtaskCacheForTest(sid)
	clearLatestSessionExecutor(sid)
	clearInMemorySubtaskCacheForTest(sid)
	if _, ok := loadLatestSessionExecutor(sid, "openai", "gpt-5-mini", ws); ok {
		t.Fatal("cleared sticky executor must remain cleared after restart")
	}
	if _, ok := loadSessionSubtask(sid, "sub_exec01", ws); !ok {
		t.Fatal("explicit resume by subagent_id must still work after clearing sticky executor")
	}

	// DeleteSessionSubtasks on a cold (not yet loaded in memory) session must still remove disk file.
	clearInMemorySubtaskCacheForTest(sid)
	DeleteSessionSubtasks(sid)
	if _, statErr := os.Stat(stateFile); !os.IsNotExist(statErr) {
		t.Fatalf("expected DeleteSessionSubtasks to remove %s, stat err=%v", stateFile, statErr)
	}
}

func TestSubtaskStateDiskPersistenceRejectsUnsafeIDAndRecoversCorruptFile(t *testing.T) {
	hoxiHome := t.TempDir()
	t.Setenv("HOXI_HOME", hoxiHome)

	for _, unsafeSID := range []string{"../escape", "a/b", "ses with space", ".."} {
		if _, ok := safeSubtaskSessionFile(unsafeSID); ok {
			t.Fatalf("unsafe sessionID %q must be rejected", unsafeSID)
		}
	}

	sid := "ses_corrupt_recovery"
	t.Cleanup(func() { DeleteSessionSubtasks(sid) })
	stateDir := filepath.Join(hoxiHome, "subtask-state")
	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		t.Fatal(err)
	}
	corruptPath := filepath.Join(stateDir, sid+".json")
	if err := os.WriteFile(corruptPath, []byte("{not valid json"), 0o600); err != nil {
		t.Fatal(err)
	}

	clearInMemorySubtaskCacheForTest(sid)
	if _, ok := loadSessionSubtask(sid, "sub_any", ""); ok {
		t.Fatal("corrupt disk file must not load")
	}
	matches, err := filepath.Glob(corruptPath + ".corrupt-*")
	if err != nil || len(matches) != 1 {
		t.Fatalf("expected corrupt file to be backed up aside, glob=%v err=%v", matches, err)
	}

	// Subsequent save should recover cleanly and write a fresh valid file.
	if !saveSessionSubtask(sid, savedSubtaskState{
		ID:           "sub_fresh01",
		SubagentType: "general",
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "hi"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "hello"}}},
		},
	}) {
		t.Fatal("saveSessionSubtask after corrupt recovery failed")
	}
	clearInMemorySubtaskCacheForTest(sid)
	if _, ok := loadSessionSubtask(sid, "sub_fresh01", ""); !ok {
		t.Fatal("expected freshly saved subtask to reload cleanly after corrupt backup")
	}
}

func TestSubtaskStateOversizedUpdateInvalidatesStaleDiskAutoResume(t *testing.T) {
	hoxiHome := t.TempDir()
	t.Setenv("HOXI_HOME", hoxiHome)

	ws := t.TempDir()

	// Case 1: Single executor grows past 2 MiB; disk file must be removed so restart
	// never auto-resumes the stale Turn 1 transcript, while result distinguishes
	// InMemory=true vs Persisted=false.
	sidSingle := "ses_oversized_single"
	t.Cleanup(func() { DeleteSessionSubtasks(sidSingle) })
	res1 := saveSessionSubtaskWithResult(sidSingle, savedSubtaskState{
		ID:           "sub_exec_big",
		SubagentType: "executor",
		ProviderID:   "openai",
		ModelID:      "gpt-5-mini",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "turn 1"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "done turn 1"}}},
		},
	})
	if !res1.InMemory || !res1.Persisted {
		t.Fatalf("initial small save = %+v, want InMemory=true Persisted=true", res1)
	}

	oversizedText := strings.Repeat("x", maxPersistedSubtaskFileBytes+64*1024)
	res2 := saveSessionSubtaskWithResult(sidSingle, savedSubtaskState{
		ID:           "sub_exec_big",
		SubagentType: "executor",
		ProviderID:   "openai",
		ModelID:      "gpt-5-mini",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "turn 2"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: oversizedText}}},
		},
	})
	if !res2.InMemory || res2.Persisted {
		t.Fatalf("oversized save = %+v, want InMemory=true Persisted=false", res2)
	}
	// Still resumable in memory during the current process.
	if st, ok := loadLatestSessionExecutor(sidSingle, "openai", "gpt-5-mini", ws); !ok || len(st.Messages) != 2 || len(st.Messages[1].Content[0].Text) <= maxPersistedSubtaskFileBytes {
		t.Fatalf("expected live in-memory executor to hold updated oversized state, got ok=%v", ok)
	}
	// After restart (cache cleared), stale Turn 1 MUST NOT be resumed from disk.
	clearInMemorySubtaskCacheForTest(sidSingle)
	if st, ok := loadLatestSessionExecutor(sidSingle, "openai", "gpt-5-mini", ws); ok {
		t.Fatalf("restart must not auto-resume stale Turn 1 executor, got %+v", st.ID)
	}
	if st, ok := loadSessionSubtask(sidSingle, "sub_exec_big", ws); ok {
		t.Fatalf("restart must not load stale Turn 1 snapshot for oversized executor, got %+v", st.ID)
	}

	// Case 2: Sibling small general subtask + executor that grows past 2 MiB;
	// stale executor must be evicted and LatestExecutorID cleared on disk while
	// keeping the sibling small subtask intact.
	sidMixed := "ses_oversized_mixed"
	t.Cleanup(func() { DeleteSessionSubtasks(sidMixed) })
	if r := saveSessionSubtaskWithResult(sidMixed, savedSubtaskState{
		ID:           "sub_small_gen",
		SubagentType: "general",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "research"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "findings"}}},
		},
	}); !r.InMemory || !r.Persisted {
		t.Fatalf("small sibling save = %+v", r)
	}
	if r := saveSessionSubtaskWithResult(sidMixed, savedSubtaskState{
		ID:           "sub_exec_mix",
		SubagentType: "executor",
		ProviderID:   "openai",
		ModelID:      "gpt-5-mini",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "exec turn 1"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "exec done 1"}}},
		},
	}); !r.InMemory || !r.Persisted {
		t.Fatalf("small executor save = %+v", r)
	}
	if r := saveSessionSubtaskWithResult(sidMixed, savedSubtaskState{
		ID:           "sub_exec_mix",
		SubagentType: "executor",
		ProviderID:   "openai",
		ModelID:      "gpt-5-mini",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "exec turn 2"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: oversizedText}}},
		},
	}); !r.InMemory || r.Persisted {
		t.Fatalf("oversized mixed executor save = %+v, want InMemory=true Persisted=false", r)
	}
	clearInMemorySubtaskCacheForTest(sidMixed)
	if _, ok := loadLatestSessionExecutor(sidMixed, "openai", "gpt-5-mini", ws); ok {
		t.Fatal("mixed session restart must not auto-resume stale executor")
	}
	if _, ok := loadSessionSubtask(sidMixed, "sub_exec_mix", ws); ok {
		t.Fatal("mixed session restart must not reload stale executor snapshot")
	}
	if _, ok := loadSessionSubtask(sidMixed, "sub_small_gen", ws); !ok {
		t.Fatal("mixed session restart should preserve unaffected small sibling subtask")
	}

	// Case 3: Save small record A, then an oversized (>2 MiB) record, then small record B.
	// Clearing memory to simulate restart MUST recover BOTH A and B (A must not be evicted
	// by the individually oversized record still sitting in memory).
	sidSandwich := "ses_oversized_sandwich"
	t.Cleanup(func() { DeleteSessionSubtasks(sidSandwich) })
	if r := saveSessionSubtaskWithResult(sidSandwich, savedSubtaskState{
		ID:           "sub_small_a",
		SubagentType: "general",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "task A"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "done A"}}},
		},
	}); !r.InMemory || !r.Persisted {
		t.Fatalf("small A save = %+v", r)
	}
	if r := saveSessionSubtaskWithResult(sidSandwich, savedSubtaskState{
		ID:           "sub_oversized_mid",
		SubagentType: "executor",
		ProviderID:   "openai",
		ModelID:      "gpt-5-mini",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "huge task"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: oversizedText}}},
		},
	}); !r.InMemory || r.Persisted {
		t.Fatalf("oversized mid save = %+v, want InMemory=true Persisted=false", r)
	}
	if r := saveSessionSubtaskWithResult(sidSandwich, savedSubtaskState{
		ID:           "sub_small_b",
		SubagentType: "general",
		WorktreeDir:  ws,
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{{Type: ContentText, Text: "task B"}}},
			{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentText, Text: "done B"}}},
		},
	}); !r.InMemory || !r.Persisted {
		t.Fatalf("small B save = %+v, want InMemory=true Persisted=true", r)
	}

	clearInMemorySubtaskCacheForTest(sidSandwich)
	if _, ok := loadSessionSubtask(sidSandwich, "sub_small_a", ws); !ok {
		t.Fatal("restart must preserve earlier small record A after saving B behind an oversized record")
	}
	if _, ok := loadSessionSubtask(sidSandwich, "sub_small_b", ws); !ok {
		t.Fatal("restart must recover small record B")
	}
	if _, ok := loadSessionSubtask(sidSandwich, "sub_oversized_mid", ws); ok {
		t.Fatal("restart must not load individually oversized record")
	}
	if _, ok := loadLatestSessionExecutor(sidSandwich, "openai", "gpt-5-mini", ws); ok {
		t.Fatal("restart must keep LatestExecutorID cleared when oversized executor was excluded")
	}
}

func clearInMemorySubtaskCacheForTest(sid string) {
	subtaskStateMu.Lock()
	delete(subtaskStateSessions, sid)
	for i, k := range subtaskStateOrder {
		if k == sid {
			subtaskStateOrder = append(subtaskStateOrder[:i], subtaskStateOrder[i+1:]...)
			break
		}
	}
	subtaskStateMu.Unlock()
}
