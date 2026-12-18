package agent

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// Local offsets refer only to the current upstream page. Never encode them in
// a server's opaque cursor or retain discovery results across sessions.
func mcpContinue(q mcpDiscoveryQuery) string {
	b, _ := json.Marshal(q)
	return fmt.Sprintf("Continue with mcp_list_tools %s\n", b)
}

func (t mcpDiscoveryEntry) fullEntry() string {
	schema, _ := json.Marshal(t.InputSchema)
	return fmt.Sprintf("- %s%s: %s\n  schema: %s\n", t.Name, formatMCPToolAnnotationHints(t.Annotations), strings.TrimSpace(t.Description), schema)
}

func mcpServerIndex(servers []mcpServerSpec, offset int) (ToolOutput, error) {
	out := ToolOutput{Title: fmt.Sprintf("%d MCP server(s)", len(servers))}
	if offset >= len(servers) {
		return out, fmt.Errorf("invalid server index offset %d", offset)
	}
	var b strings.Builder
	b.WriteString("Large catalog. Use mcp_list_tools with server, optionally tool, to read parameter schemas.\n")
	for i := offset; i < len(servers); i++ {
		line := fmt.Sprintf("- %q\n", servers[i].Name)
		if b.Len()+len(line) > maxToolOutputBytes-128 {
			if i == offset {
				return out, fmt.Errorf("server name exceeds discovery output limit")
			}
			b.WriteString(mcpContinue(mcpDiscoveryQuery{Offset: i}))
			break
		}
		b.WriteString(line)
	}
	out.Output = strings.TrimSpace(b.String())
	return out, nil
}

func mcpDiscoveryPage(srv mcpServerSpec, q mcpDiscoveryQuery, tools []mcpDiscoveryEntry, next string) (ToolOutput, error) {
	out := ToolOutput{Title: srv.Name}
	var footer string
	if next != "" {
		footer = mcpContinue(mcpDiscoveryQuery{Server: srv.Name, Tool: q.Tool, Cursor: next})
	}
	if q.Tool != "" {
		found := false
		for i := range tools {
			if tools[i].Name == q.Tool {
				tools = tools[i : i+1]
				found = true
				break
			}
		}
		if !found {
			if next == "" || q.Offset != 0 {
				return out, fmt.Errorf("tool %q not found on this page of %s", q.Tool, srv.Name)
			}
			out.Output = "Tool not on this server page. " + footer
			if len(out.Output) > maxToolOutputBytes {
				return ToolOutput{Title: srv.Name}, fmt.Errorf("MCP continuation exceeds output limit")
			}
			return out, nil
		}
		footer = ""
	}
	header := fmt.Sprintf("## Server: %s (%s) — %d tool(s)\n", srv.Name, srv.Type, len(tools))
	for _, tool := range tools {
		if formatMCPToolAnnotationHints(tool.Annotations) != "" {
			header += mcpAnnotationNote
			break
		}
	}
	// Reserve both possible continuations before emitting any schema. Only
	// complete entries get the markdown schema marker used by the host guard.
	resume := q
	resume.Offset = maxToolOutputBytes * 1024
	budget := maxToolOutputBytes - len(header) - max(len(footer), len(mcpContinue(resume))) - 128
	if budget < 1024 {
		return out, fmt.Errorf("MCP continuation exceeds output limit")
	}
	if q.Tool != "" && len(tools[0].fullEntry()) > budget {
		return mcpSchemaPage(q, tools[0], header, budget)
	}
	if q.Offset > 0 && q.Offset >= len(tools) {
		return out, fmt.Errorf("invalid tool offset %d; restart this server page at 0", q.Offset)
	}
	var b strings.Builder
	for i := q.Offset; i < len(tools); i++ {
		t := tools[i]
		entry := t.fullEntry()
		if len(entry) > budget {
			lookup, _ := json.Marshal(mcpDiscoveryQuery{Server: srv.Name, Cursor: q.Cursor, Tool: t.Name})
			entry = fmt.Sprintf("Large tool %q: %s. Read schema with mcp_list_tools %s\n", t.Name, mcpToolSummaryLine(t.Description), lookup)
			if len(entry) > budget {
				return out, fmt.Errorf("tool name exceeds discovery output limit")
			}
		}
		if b.Len()+len(entry) > budget {
			resume.Offset = i
			footer = mcpContinue(resume)
			// When possible, also expose names beyond this local page so the
			// caller can skip straight to a tool rather than fetching every page.
			var names strings.Builder
			for _, item := range tools[i:] {
				fmt.Fprintf(&names, " %q", item.Name)
				if b.Len()+names.Len() > budget {
					break
				}
			}
			if b.Len()+names.Len() <= budget {
				fmt.Fprintf(&b, "More names (use server + tool and the same cursor):%s\n", names.String())
			}
			break
		}
		b.WriteString(entry)
	}
	out.Output = strings.TrimSpace(header + b.String() + footer)
	return out, nil
}

// A single schema can exceed the entire tool budget. Emit complete JSON
// values keyed by their original path, not truncated JSON or fake schemas.
func mcpSchemaPage(q mcpDiscoveryQuery, tool mcpDiscoveryEntry, header string, budget int) (ToolOutput, error) {
	out := ToolOutput{Title: q.Server}
	var b strings.Builder
	fmt.Fprintf(&b, "Large schema %q%s: %s\nJSON parts: path is relative to inputSchema. Read all parts before calling.\n", tool.Name, formatMCPToolAnnotationHints(tool.Annotations), mcpToolSummaryLine(tool.Description))
	if b.Len() > budget/2 {
		return out, fmt.Errorf("tool name exceeds discovery output limit")
	}
	limit := budget - b.Len()
	index := 0
	more := false
	var visit func([]any, any) error
	visit = func(path []any, v any) error {
		if len(path) > 64 {
			return fmt.Errorf("oversized MCP schema is too deeply nested")
		}
		line, err := json.Marshal(map[string]any{"path": path, "value": v})
		if err != nil {
			return err
		}
		if len(line)+1 <= limit {
			if index >= q.Offset {
				if b.Len()+len(line)+1 > budget {
					more = true
					return nil
				}
				b.Write(line)
				b.WriteByte('\n')
			}
			index++
			return nil
		}
		switch node := v.(type) {
		case map[string]any:
			keys := make([]string, 0, len(node))
			for key := range node {
				keys = append(keys, key)
			}
			sort.Strings(keys)
			for _, key := range keys {
				if err := visit(append(path, key), node[key]); err != nil || more {
					return err
				}
			}
		case []any:
			for i, item := range node {
				if err := visit(append(path, i), item); err != nil || more {
					return err
				}
			}
		default:
			return fmt.Errorf("individual MCP schema value exceeds output limit")
		}
		return nil
	}
	if err := visit([]any{}, tool.InputSchema); err != nil {
		return out, err
	}
	if index <= q.Offset {
		return out, fmt.Errorf("invalid schema offset %d", q.Offset)
	}
	if more {
		q.Offset = index
		b.WriteString(mcpContinue(q))
	}
	out.Output = strings.TrimSpace(header + b.String())
	return out, nil
}

type mcpGuardServerSnapshot struct {
	Server   string
	Complete bool
	Tools    []mcpDiscoveryEntry
}

// mcpGuardListMetadata attaches full upstream page definitions for host-side
// rug-pull pinning without bloating the model-visible tool output.
func mcpGuardListMetadata(snapshots []mcpGuardServerSnapshot) map[string]any {
	if len(snapshots) == 0 {
		return nil
	}
	servers := make([]any, 0, len(snapshots))
	for _, snap := range snapshots {
		if strings.TrimSpace(snap.Server) == "" || len(snap.Tools) == 0 {
			continue
		}
		tools := make([]any, 0, len(snap.Tools))
		for _, t := range snap.Tools {
			entry := map[string]any{
				"name":        t.Name,
				"description": t.Description,
			}
			if t.InputSchema != nil {
				entry["inputSchema"] = t.InputSchema
			}
			tools = append(tools, entry)
		}
		servers = append(servers, map[string]any{
			"server":   snap.Server,
			"complete": snap.Complete,
			"tools":    tools,
		})
	}
	if len(servers) == 0 {
		return nil
	}
	return map[string]any{
		"mcpGuard": map[string]any{
			"servers": servers,
		},
	}
}
