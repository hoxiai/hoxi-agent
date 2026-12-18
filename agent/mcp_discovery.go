package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

type mcpListToolsTool struct{}

func (t *mcpListToolsTool) Name() string     { return "mcp_list_tools" }
func (t *mcpListToolsTool) IsReadOnly() bool { return true }
func (t *mcpListToolsTool) Description() string {
	return "Discover MCP tools. Use server + tool for one exact input schema before calling it; never guess missing arguments. Follow the returned continuation arguments (cursor for upstream pages, offset for local pages)."
}
func (t *mcpListToolsTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"server": map[string]any{"type": "string", "description": "Optional MCP server name filter"},
			"cursor": map[string]any{"type": "string", "description": "Continuation cursor returned for this server"},
			"tool":   map[string]any{"type": "string", "description": "Exact tool name within this server page, or empty to list tools"},
			"offset": map[string]any{"type": "integer", "minimum": 0, "description": "Local continuation offset from the previous result; start at 0"},
		},
	}
}

type mcpDiscoveryQuery struct {
	Server string `json:"server,omitempty"`
	Cursor string `json:"cursor,omitempty"`
	Tool   string `json:"tool,omitempty"`
	Offset int    `json:"offset,omitempty"`
}

type mcpDiscoveryEntry struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
	Annotations *struct {
		Title           string `json:"title,omitempty"`
		ReadOnlyHint    *bool  `json:"readOnlyHint,omitempty"`
		DestructiveHint *bool  `json:"destructiveHint,omitempty"`
		IdempotentHint  *bool  `json:"idempotentHint,omitempty"`
		OpenWorldHint   *bool  `json:"openWorldHint,omitempty"`
	} `json:"annotations,omitempty"`
}

const mcpAnnotationNote = "Note: tool annotations are server-provided hints only; local approval policies remain authoritative.\n"

func (t *mcpListToolsTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args mcpDiscoveryQuery
	if len(input) > 0 {
		if err := json.Unmarshal(input, &args); err != nil {
			return ToolOutput{Title: t.Name()}, err
		}
	}
	filter := strings.TrimSpace(args.Server)
	args.Tool = strings.TrimSpace(args.Tool)
	if args.Offset < 0 || (args.Tool != "" && filter == "") {
		return ToolOutput{Title: t.Name()}, fmt.Errorf("offset must be non-negative and tool requires an MCP server")
	}

	params := map[string]any{}
	if strings.TrimSpace(args.Cursor) != "" {
		if filter == "" {
			return ToolOutput{Title: t.Name()}, fmt.Errorf("an MCP server is required with a pagination cursor")
		}
		params["cursor"] = args.Cursor
	} else {
		args.Cursor = ""
	}
	servers, err := resolveMCPServers(tc)
	if err != nil {
		return ToolOutput{Title: t.Name(), IsError: true}, err
	}
	if len(servers) == 0 {
		return ToolOutput{
			Title:  "0 MCP servers",
			Output: "No enabled MCP servers are configured in Hoxi settings or .mcp.json.",
		}, nil
	}

	if filter == "" && args.Offset > 0 {
		return mcpServerIndex(servers, args.Offset)
	}
	var full, compact strings.Builder
	var guardSnapshots []mcpGuardServerSnapshot
	matched := 0
	for _, srv := range servers {
		if filter != "" && !strings.EqualFold(srv.Name, filter) {
			continue
		}
		matched++
		if srv.OAuthError != "" {
			line := fmt.Sprintf("## Server: %s (%s) — error: %s\n\n", srv.Name, srv.Type, srv.OAuthError)
			full.WriteString(line)
			compact.WriteString(line)
			continue
		}
		callCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
		rawRes, err := invokeMCPMethod(callCtx, tc.WorktreeDir, srv, "tools/list", params)
		cancel()
		if err != nil {
			line := fmt.Sprintf("## Server: %s (%s) — error: %v\n\n", srv.Name, srv.Type, err)
			full.WriteString(line)
			compact.WriteString(line)
			continue
		}
		var listPayload struct {
			NextCursor string              `json:"nextCursor"`
			Tools      []mcpDiscoveryEntry `json:"tools"`
		}
		if err := json.Unmarshal(rawRes, &listPayload); err != nil || listPayload.Tools == nil {
			if filter != "" {
				return ToolOutput{Title: srv.Name}, fmt.Errorf("invalid tools/list response from %s", srv.Name)
			}
			line := fmt.Sprintf("## Server: %s (%s) — invalid tools/list response\n\n", srv.Name, srv.Type)
			full.WriteString(line)
			compact.WriteString(line)
			continue
		}
		next := listPayload.NextCursor
		if strings.TrimSpace(next) == "" {
			next = ""
		} else if next == args.Cursor {
			return ToolOutput{Title: srv.Name}, fmt.Errorf("incomplete MCP tool list from %s: repeated continuation cursor", srv.Name)
		}
		if filter != "" {
			args.Server = srv.Name
			out, err := mcpDiscoveryPage(srv, args, listPayload.Tools, next)
			if err == nil {
				out.Metadata = mcpGuardListMetadata([]mcpGuardServerSnapshot{{
					Server:   srv.Name,
					Complete: args.Cursor == "" && next == "",
					Tools:    listPayload.Tools,
				}})
			}
			return out, err
		}
		guardSnapshots = append(guardSnapshots, mcpGuardServerSnapshot{
			Server:   srv.Name,
			Complete: next == "",
			Tools:    listPayload.Tools,
		})
		header := fmt.Sprintf("## Server: %s (%s) — %d tool(s)\n", srv.Name, srv.Type, len(listPayload.Tools))
		full.WriteString(header)
		compact.WriteString(header)
		if next != "" {
			line := mcpContinue(mcpDiscoveryQuery{Server: srv.Name, Cursor: next})
			full.WriteString(line)
			compact.WriteString(line)
		}
		hasAnnotations := false
		for _, tool := range listPayload.Tools {
			hints := formatMCPToolAnnotationHints(tool.Annotations)
			if hints != "" {
				hasAnnotations = true
			}
			if full.Len() <= maxUnfilteredMCPListBytes {
				full.WriteString(tool.fullEntry())
			}
			fmt.Fprintf(&compact, "- %s%s: %s\n", tool.Name, hints, mcpToolSummaryLine(tool.Description))
			if compact.Len() > maxToolOutputBytes {
				idxOut, idxErr := mcpServerIndex(servers, 0)
				if idxErr == nil {
					idxOut.Metadata = mcpGuardListMetadata(guardSnapshots)
				}
				return idxOut, idxErr
			}
		}
		if hasAnnotations {
			full.WriteString(mcpAnnotationNote)
			compact.WriteString(mcpAnnotationNote)
		}
		full.WriteString("\n")
		compact.WriteString("\n")
	}
	out := full.String()
	if filter == "" && len(out) > maxUnfilteredMCPListBytes {
		// Every server's full schemas would be truncated mid-list (forcing a
		// second, filtered call) and then re-billed on later steps. Return an
		// index instead and let the model fetch schemas for the server it needs.
		out = compact.String() + "Schemas omitted. Call mcp_list_tools with {\"server\": \"<name>\"} or with server + tool for an exact schema before mcp_call_tool.\n"
		if len(out) > maxToolOutputBytes {
			idxOut, idxErr := mcpServerIndex(servers, 0)
			if idxErr == nil {
				idxOut.Metadata = mcpGuardListMetadata(guardSnapshots)
			}
			return idxOut, idxErr
		}
	}
	if matched == 0 {
		names := make([]string, 0, len(servers))
		for _, srv := range servers {
			names = append(names, srv.Name)
		}
		return ToolOutput{Title: filter, IsError: true}, fmt.Errorf("MCP server %q not found (configured: %s)", filter, strings.Join(names, ", "))
	}
	return ToolOutput{
		Title:    fmt.Sprintf("%d MCP server(s)", matched),
		Output:   strings.TrimSpace(out),
		Metadata: mcpGuardListMetadata(guardSnapshots),
	}, nil
}

// maxUnfilteredMCPListBytes keeps an unfiltered listing well inside the 32 KiB
// tool output cap; larger listings fall back to a name + summary index.
const maxUnfilteredMCPListBytes = 12 * 1024

func mcpToolSummaryLine(desc string) string {
	line := strings.TrimSpace(desc)
	if i := strings.IndexAny(line, "\r\n"); i >= 0 {
		line = strings.TrimSpace(line[:i])
	}
	if runes := []rune(line); len(runes) > 160 {
		line = string(runes[:160]) + "…"
	}
	return line
}

func formatMCPToolAnnotationHints(ann *struct {
	Title           string `json:"title,omitempty"`
	ReadOnlyHint    *bool  `json:"readOnlyHint,omitempty"`
	DestructiveHint *bool  `json:"destructiveHint,omitempty"`
	IdempotentHint  *bool  `json:"idempotentHint,omitempty"`
	OpenWorldHint   *bool  `json:"openWorldHint,omitempty"`
}) string {
	if ann == nil {
		return ""
	}
	var tags []string
	if ann.ReadOnlyHint != nil && *ann.ReadOnlyHint {
		tags = append(tags, "readOnly")
	}
	if ann.DestructiveHint != nil && *ann.DestructiveHint {
		tags = append(tags, "destructive")
	}
	if ann.IdempotentHint != nil && *ann.IdempotentHint {
		tags = append(tags, "idempotent")
	}
	if ann.OpenWorldHint != nil && *ann.OpenWorldHint {
		tags = append(tags, "openWorld")
	}
	if len(tags) == 0 {
		return ""
	}
	return " [" + strings.Join(tags, ", ") + "]"
}
