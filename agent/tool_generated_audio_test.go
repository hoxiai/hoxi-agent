package agent

import (
	"context"
	"encoding/json"
	"slices"
	"testing"
)

func TestGeneratedAudioToolScope(t *testing.T) {
	reg := newToolRegistry()
	for _, name := range []string{"hoxi_music", "hoxi_sound"} {
		var turn TurnRequest
		if !turn.SupportsHostTool(name) || turn.SetAllowedHostTools([]string{name}) != nil {
			t.Fatal(name)
		}
		catalog := newHostToolCatalog(nil)
		catalog.allowed = turn.allowedHostTools
		if !slices.Equal(hostToolEnum(t, catalog.specs(reg, "build", 0), "call_host_tool"), []string{name}) {
			t.Fatal("wrong discovery scope")
		}
		catalog.onDemand = false
		if hasToolSpec(catalog.specs(reg, "plan", 0), name) || !hasToolSpec(catalog.specs(reg, "build", 0), name) {
			t.Fatal("wrong mode")
		}
		call := ToolCall{Name: name, Input: json.RawMessage(`{"prompt":"original"}`)}
		calls := 0
		tc := ToolContext{Mode: "build", HostInvoke: func(ctx context.Context, tc ToolContext, n string, in json.RawMessage) (HostToolResult, error) {
			calls++
			if !tc.PermissionVetted || n != name {
				t.Fatal("unvetted dispatch")
			}
			return HostToolResult{Output: "ok"}, nil
		}}
		if _, err := reg.Execute(t.Context(), tc, call, nil); err == nil || calls != 0 {
			t.Fatal("no permission hook")
		}
		if _, err := reg.Execute(t.Context(), tc, call, func(context.Context, PermissionRequest) error { return nil }); err != nil || calls != 1 {
			t.Fatal(err)
		}
	}
}
