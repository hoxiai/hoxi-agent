package agent

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
)

func TestBashDescriptionIsForDisplayOnly(t *testing.T) {
	engine := NewDefaultEngine(nil)
	tool, _ := engine.registry.Get("bash")
	props := tool.Parameters()["properties"].(map[string]any)
	if field, ok := props["description"].(map[string]any); !ok || field["type"] != "string" {
		t.Fatal("missing description in Bash schema")
	}
	call := ToolCall{ID: "call_1", Name: "bash", Input: json.RawMessage(`{"command":"npm test","description":"验证页面路由"}`)}
	for _, deny := range []bool{false, true} {
		var executed string
		tc := ToolContext{WorktreeDir: t.TempDir(), RunCommand: func(_ context.Context, _, cmd string) (string, int, error) {
			executed = cmd
			return "ok", 0, nil
		}}
		gate := func(_ context.Context, req PermissionRequest) error {
			if string(req.Input) != string(call.Input) {
				t.Fatalf("approval received altered input: %s", req.Input)
			}
			if deny {
				return errors.New("denied")
			}
			return nil
		}
		var running, finished bool
		out := engine.runSingleTool(context.Background(), tc, 1, call, "prt_1", "", nil, gate, func(evt EngineEvent) {
			if evt.Input["description"] != "验证页面路由" || evt.Input["command"] != "npm test" {
				t.Errorf("lost timeline input during %s: %v", evt.Kind, evt.Input)
			}
			running = running || evt.Kind == EngineToolRunning
			finished = finished || evt.Kind == EngineToolCompleted || evt.Kind == EngineToolError
		})
		if !running || !finished || out.IsError != deny || (deny && executed != "") || (!deny && executed != "npm test") {
			t.Fatalf("deny=%v, running=%v, finished=%v, command=%q, output=%+v", deny, running, finished, executed, out)
		}
	}
}

func TestBashDescriptionDoesNotResetFailureGuard(t *testing.T) {
	g := newStepLoopGuard()
	call := ToolCall{Name: "bash", Input: json.RawMessage(`{"command":"npm test"}`)}
	for range identicalFailBlockCount {
		g.ObserveStepCalls([]ToolCall{call}, []ToolOutput{{IsError: true}}, func(string) bool { return false })
	}
	call.Input = json.RawMessage(`{"command":"npm test","description":"Retry"}`)
	if blocked, _ := g.CheckBeforeExecute(call); !blocked {
		t.Fatal("changing the label must not reset the guard")
	}
	call.Input = json.RawMessage(`{"command":"npm run lint","description":"Retry"}`)
	if blocked, _ := g.CheckBeforeExecute(call); blocked {
		t.Fatal("a different command must have its own signature")
	}
}
