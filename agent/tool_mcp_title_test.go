package agent

import "testing"

func TestInitialToolEventTitleForMCP(t *testing.T) {
	t.Parallel()

	cases := []struct {
		tool  string
		input map[string]any
		want  string
	}{
		{
			tool:  "mcp_call_tool",
			input: map[string]any{"server": "shopark-mcp", "tool": "shopark_product_save_draft"},
			want:  "shopark-mcp:shopark_product_save_draft",
		},
		{
			tool:  "mcp_list_tools",
			input: map[string]any{"server": "shopark-mcp"},
			want:  "shopark-mcp",
		},
		{
			tool:  "mcp_list_tools",
			input: map[string]any{"server": "shopark-mcp", "tool": "shopark_entity_publish"},
			want:  "shopark-mcp:shopark_entity_publish",
		},
		{
			tool:  "bash",
			input: map[string]any{"command": "echo hi"},
			want:  "",
		},
	}

	for _, tc := range cases {
		if got := initialToolEventTitle(tc.tool, tc.input); got != tc.want {
			t.Fatalf("initialToolEventTitle(%q, %+v) = %q, want %q", tc.tool, tc.input, got, tc.want)
		}
	}
}
