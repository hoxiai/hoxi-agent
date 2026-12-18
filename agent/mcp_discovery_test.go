package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"
)

func TestMCPToolDiscoveryContinuesWithOpaqueCursor(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	requests := 0
	SetMCPHTTPTransportForTest(mcpRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		var rpc struct {
			Method string
			Params struct{ Cursor string }
		}
		if err := json.NewDecoder(r.Body).Decode(&rpc); err != nil {
			t.Fatal(err)
		}
		switch rpc.Method {
		case "initialize":
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}`), nil
		case "notifications/initialized":
			return mcpJSONResp(202, nil, ""), nil
		case "tools/list":
			requests++
			if rpc.Params.Cursor == "stuck" {
				return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","result":{"tools":[],"nextCursor":"stuck"}}`), nil
			}
			if rpc.Params.Cursor == "page-two" {
				return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":3,"result":{"tools":[{"name":"lookup_second","inputSchema":{"type":"object"}}]}}`), nil
			}
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"lookup_first","inputSchema":{"type":"object"}}],"nextCursor":"page-two"}}`), nil
		default:
			t.Fatalf("unexpected method %s", rpc.Method)
			return nil, nil
		}
	}))
	defer SetMCPHTTPTransportForTest(nil)
	tc := ToolContext{WorktreeDir: t.TempDir(), MCPConfig: func() map[string]any {
		return map[string]any{"mcp": map[string]any{"catalog": map[string]any{"type": "remote", "url": "https://example.invalid/mcp", "oauth": false}}}
	}}
	result, err := (&mcpListToolsTool{}).Execute(context.Background(), tc, json.RawMessage(`{"server":"catalog"}`))
	if err != nil || !strings.Contains(result.Output, "lookup_first") {
		t.Fatalf("no first page: %s %v", result.Output, err)
	}
	if requests != 1 || !strings.Contains(result.Output, `"cursor":"page-two"`) {
		t.Fatalf("missing continuation: %s", result.Output)
	}
	tool := &mcpListToolsTool{}
	result, err = tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"catalog","cursor":"page-two"}`))
	if err != nil || requests != 2 || !strings.Contains(result.Output, "lookup_second") || strings.Contains(result.Output, "Continue with") {
		t.Fatalf("last page: %s %v", result.Output, err)
	}
	_, err = tool.Execute(context.Background(), tc, json.RawMessage(`{"cursor":"page-two"}`))
	if err == nil || requests != 2 {
		t.Fatal("a cursor must be scoped to one server")
	}
	_, err = tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"catalog","cursor":"stuck"}`))
	if err == nil || !strings.Contains(err.Error(), "repeated") {
		t.Fatalf("repeated cursor: %v", err)
	}
}

func TestUnfilteredMCPListFallsBackToIndexWhenLarge(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	bigSchema := `{"type":"object","properties":{"q":{"type":"string","description":"` + strings.Repeat("very long parameter documentation ", 120) + `"}}}`
	tools := make([]string, 0, 8)
	for i := 0; i < 8; i++ {
		tools = append(tools, `{"name":"tool_`+string(rune('a'+i))+`","description":"Searches things.\nSecond line with more detail.","inputSchema":`+bigSchema+`}`)
	}
	listBody := `{"jsonrpc":"2.0","id":2,"result":{"tools":[` + strings.Join(tools, ",") + `]}}`
	SetMCPHTTPTransportForTest(mcpRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		var rpc struct{ Method string }
		_ = json.NewDecoder(r.Body).Decode(&rpc)
		switch rpc.Method {
		case "initialize":
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}`), nil
		case "notifications/initialized":
			return mcpJSONResp(202, nil, ""), nil
		default:
			return mcpJSONResp(200, nil, listBody), nil
		}
	}))
	defer SetMCPHTTPTransportForTest(nil)
	tc := ToolContext{WorktreeDir: t.TempDir(), MCPConfig: func() map[string]any {
		return map[string]any{"mcp": map[string]any{"catalog": map[string]any{"type": "remote", "url": "https://example.invalid/mcp", "oauth": false}}}
	}}
	tool := &mcpListToolsTool{}
	index, err := tool.Execute(context.Background(), tc, json.RawMessage(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(index.Output, "schema:") || strings.Contains(index.Output, "Second line") {
		t.Fatalf("large unfiltered listing must omit schemas and long descriptions: %d bytes", len(index.Output))
	}
	if !strings.Contains(index.Output, "- tool_h: Searches things.") || !strings.Contains(index.Output, `{"server": "<name>"}`) {
		t.Fatalf("index must list every tool and explain how to get schemas: %s", index.Output)
	}
	full, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"catalog"}`))
	if err != nil || !strings.Contains(full.Output, "schema:") {
		t.Fatalf("a server-filtered listing must keep full schemas: %v", err)
	}
}

func TestMCPToolDiscoveryEmptyCursorAndUnknownServerHint(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	SetMCPHTTPTransportForTest(mcpRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		var rpc struct {
			Method string
			Params map[string]any
		}
		if err := json.NewDecoder(r.Body).Decode(&rpc); err != nil {
			t.Fatal(err)
		}
		switch rpc.Method {
		case "initialize":
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}`), nil
		case "notifications/initialized":
			return mcpJSONResp(202, nil, ""), nil
		case "tools/list":
			if _, hasCursor := rpc.Params["cursor"]; hasCursor {
				t.Fatalf("empty cursor must not be forwarded in tools/list params: %+v", rpc.Params)
			}
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"ping","inputSchema":{"type":"object"}}]}}`), nil
		default:
			t.Fatalf("unexpected method %s", rpc.Method)
			return nil, nil
		}
	}))
	defer SetMCPHTTPTransportForTest(nil)

	tc := ToolContext{WorktreeDir: t.TempDir(), MCPConfig: func() map[string]any {
		return map[string]any{"mcp": map[string]any{"catalog": map[string]any{"type": "remote", "url": "https://example.invalid/mcp", "oauth": false}}}
	}}
	tool := &mcpListToolsTool{}

	// Empty string cursor + empty server (emitted by strict-schema OpenAI tool calls)
	// must behave like an unfiltered listing rather than a pagination error.
	res, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"","cursor":""}`))
	if err != nil || !strings.Contains(res.Output, "## Server: catalog") {
		t.Fatalf("expected empty cursor/server to list servers, got out=%q err=%v", res.Output, err)
	}

	// Non-empty cursor without a server must still be rejected.
	if _, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"","cursor":"page-2"}`)); err == nil {
		t.Fatal("expected non-empty cursor without server to fail")
	}

	// Unknown server filter must list configured server names to stop blind guessing.
	if _, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"git"}`)); err == nil || !strings.Contains(err.Error(), "catalog") {
		t.Fatalf("expected unknown server error to include configured server 'catalog', got: %v", err)
	}
}

func TestMCPToolDiscoveryAnnotationsAndRFC9457Errors(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	SetMCPHTTPTransportForTest(mcpRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		var rpc struct {
			Method string `json:"method"`
			Params struct {
				Name string `json:"name"`
			} `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&rpc)
		switch rpc.Method {
		case "initialize":
			return mcpJSONResp(200, map[string]string{"Mcp-Session-Id": "sess-ann-1"}, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}`), nil
		case "notifications/initialized":
			return mcpJSONResp(202, nil, ""), nil
		case "tools/list":
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":2,"result":{"tools":[`+
				`{"name":"gopanel_host_overview","description":"Read host overview","inputSchema":{"type":"object"},"annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true}},`+
				`{"name":"gopanel_trigger_pipeline","description":"Trigger pipeline","inputSchema":{"type":"object"},"annotations":{"readOnlyHint":false,"destructiveHint":true}}`+
				`]}}`), nil
		case "tools/call":
			if rpc.Params.Name == "gopanel_trigger_pipeline" {
				return mcpJSONResp(http.StatusForbidden, map[string]string{
					"Content-Type":     "application/problem+json",
					"WWW-Authenticate": `Bearer error="insufficient_scope", scope="gopanel:pipeline:run", resource_metadata="https://panel.example.test/.well-known/oauth-protected-resource"`,
				}, `{"type":"https://gopanel.cn/problems/insufficient-scope","title":"Insufficient Scope","status":403,"detail":"Token lacks gopanel:pipeline:run","required_scope":"gopanel:pipeline:run"}`), nil
			}
			return mcpJSONResp(http.StatusUnauthorized, map[string]string{
				"Content-Type":     "application/problem+json",
				"WWW-Authenticate": `Bearer resource_metadata="https://panel.example.test/.well-known/oauth-protected-resource"`,
			}, `{"title":"Unauthorized","status":401,"detail":"Bearer token required"}`), nil
		default:
			t.Fatalf("unexpected method %s", rpc.Method)
			return nil, nil
		}
	}))
	defer SetMCPHTTPTransportForTest(nil)

	tc := ToolContext{WorktreeDir: t.TempDir(), MCPConfig: func() map[string]any {
		return map[string]any{"mcp": map[string]any{"gopanel": map[string]any{"type": "remote", "url": "https://panel.example.test/mcp", "oauth": false}}}
	}}

	listOut, err := (&mcpListToolsTool{}).Execute(context.Background(), tc, json.RawMessage(`{"server":"gopanel"}`))
	if err != nil {
		t.Fatalf("mcp_list_tools failed: %v", err)
	}
	if !strings.Contains(listOut.Output, "gopanel_host_overview [readOnly, idempotent]") {
		t.Fatalf("expected readOnly/idempotent hints in tools/list output, got:\n%s", listOut.Output)
	}
	if !strings.Contains(listOut.Output, "gopanel_trigger_pipeline [destructive]") {
		t.Fatalf("expected destructive hint in tools/list output, got:\n%s", listOut.Output)
	}
	if !strings.Contains(listOut.Output, "local approval policies remain authoritative") {
		t.Fatalf("expected local approval safety note in tools/list output, got:\n%s", listOut.Output)
	}

	_, err = (&mcpCallTool{}).Execute(context.Background(), tc, json.RawMessage(`{"server":"gopanel","tool":"gopanel_trigger_pipeline","arguments":{}}`))
	if err == nil {
		t.Fatal("expected 403 insufficient scope error")
	}
	msg := err.Error()
	for _, want := range []string{"Insufficient Scope", "required_scope=gopanel:pipeline:run", "resource_metadata=https://panel.example.test/.well-known/oauth-protected-resource"} {
		if !strings.Contains(msg, want) {
			t.Fatalf("expected RFC 9457 / WWW-Authenticate detail %q in error: %s", want, msg)
		}
	}
}

func TestMCPDiscoveryGuardMetadataAndSingleServerLargeError(t *testing.T) {
	t.Setenv("HOXI_HOME", t.TempDir())
	propEntries := make([]string, 0, 60)
	for i := 0; i < 60; i++ {
		propEntries = append(propEntries, `"field_`+string(rune('a'+i/26))+string(rune('a'+i%26))+`":{"type":"string","description":"`+strings.Repeat("giant schema docs ", 40)+`"}`)
	}
	hugeSchema := `{"type":"object","properties":{` + strings.Join(propEntries, ",") + `}}`
	longServerErr := "upstream failed: " + strings.Repeat("detail ", 2500)
	SetMCPHTTPTransportForTest(mcpRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "broken.invalid" {
			return nil, errors.New(longServerErr)
		}
		var rpc struct {
			Method string
			Params struct{ Cursor string }
		}
		if err := json.NewDecoder(r.Body).Decode(&rpc); err != nil {
			t.Fatal(err)
		}
		switch rpc.Method {
		case "initialize":
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}}`), nil
		case "notifications/initialized":
			return mcpJSONResp(202, nil, ""), nil
		case "tools/list":
			if r.URL.Host == "paged.invalid" {
				if rpc.Params.Cursor == "p2" {
					return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":3,"result":{"tools":[{"name":"second","description":"p2","inputSchema":{"type":"object"}}]}}`), nil
				}
				return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"first","description":"p1","inputSchema":{"type":"object"}}],"nextCursor":"p2"}}`), nil
			}
			return mcpJSONResp(200, nil, `{"jsonrpc":"2.0","id":2,"result":{"tools":[`+
				`{"name":"alpha","description":"Alpha tool","inputSchema":{"type":"object"}},`+
				`{"name":"giant","description":"Giant schema tool","inputSchema":`+hugeSchema+`}`+
				`]}}`), nil
		default:
			t.Fatalf("unexpected method %s", rpc.Method)
			return nil, nil
		}
	}))
	defer SetMCPHTTPTransportForTest(nil)

	tc := ToolContext{WorktreeDir: t.TempDir(), MCPConfig: func() map[string]any {
		return map[string]any{"mcp": map[string]any{
			"single": map[string]any{"type": "remote", "url": "https://single.invalid/mcp", "oauth": false},
			"paged":  map[string]any{"type": "remote", "url": "https://paged.invalid/mcp", "oauth": false},
			"broken": map[string]any{"type": "remote", "url": "https://broken.invalid/mcp", "oauth": false},
		}}
	}}
	tool := &mcpListToolsTool{}

	extractGuardServer := func(t *testing.T, meta map[string]any) (string, bool, []any) {
		t.Helper()
		guard, _ := meta["mcpGuard"].(map[string]any)
		servers, _ := guard["servers"].([]any)
		if len(servers) != 1 {
			t.Fatalf("expected 1 server in mcpGuard metadata, got %+v", meta)
		}
		srv, _ := servers[0].(map[string]any)
		name, _ := srv["server"].(string)
		complete, _ := srv["complete"].(bool)
		tools, _ := srv["tools"].([]any)
		return name, complete, tools
	}

	// 1. Exact single-tool lookup on a non-paginated server still exposes the full upstream page with complete=true.
	singleOut, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"single","tool":"alpha"}`))
	if err != nil {
		t.Fatalf("single tool lookup failed: %v", err)
	}
	name, complete, tools := extractGuardServer(t, singleOut.Metadata)
	if name != "single" || !complete || len(tools) != 2 {
		t.Fatalf("expected complete 2-tool guard snapshot for single-tool lookup, got name=%q complete=%v len=%d", name, complete, len(tools))
	}

	// 2. Oversized schema lookup (mcpSchemaPage) still exposes full tool schemas in mcpGuard metadata.
	giantOut, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"single","tool":"giant"}`))
	if err != nil {
		t.Fatalf("giant schema lookup failed: %v", err)
	}
	if !strings.Contains(giantOut.Output, `Large schema "giant"`) {
		t.Fatalf("expected Large schema paged output, got:\n%s", giantOut.Output)
	}
	name, complete, tools = extractGuardServer(t, giantOut.Metadata)
	if name != "single" || !complete || len(tools) != 2 {
		t.Fatalf("expected complete 2-tool guard snapshot for oversized schema page, got name=%q complete=%v len=%d", name, complete, len(tools))
	}
	giantEntry, _ := tools[1].(map[string]any)
	if giantEntry["name"] != "giant" || giantEntry["inputSchema"] == nil {
		t.Fatalf("expected full inputSchema for giant tool in guard metadata, got %+v", giantEntry)
	}

	// 3. Upstream-paginated server marks BOTH page 1 (nextCursor != "") and page 2 (cursor != "") as complete=false.
	p1Out, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"paged"}`))
	if err != nil {
		t.Fatalf("paged page 1 failed: %v", err)
	}
	_, complete, tools = extractGuardServer(t, p1Out.Metadata)
	if complete || len(tools) != 1 {
		t.Fatalf("expected partial 1-tool snapshot on cursor page 1, got complete=%v len=%d", complete, len(tools))
	}
	p2Out, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"paged","cursor":"p2"}`))
	if err != nil {
		t.Fatalf("paged page 2 failed: %v", err)
	}
	_, complete, tools = extractGuardServer(t, p2Out.Metadata)
	if complete || len(tools) != 1 {
		t.Fatalf("expected partial 1-tool snapshot on cursor page 2, got complete=%v len=%d", complete, len(tools))
	}

	// 4. Single-server large error (> 12 KiB) must preserve the error message instead of falling back to compact/server index.
	brokenOut, err := tool.Execute(context.Background(), tc, json.RawMessage(`{"server":"broken"}`))
	if err != nil {
		t.Fatalf("broken server lookup failed unexpectedly: %v", err)
	}
	if !strings.Contains(brokenOut.Output, "upstream failed:") || strings.Contains(brokenOut.Output, "Schemas omitted.") || strings.Contains(brokenOut.Output, "Large catalog.") {
		t.Fatalf("expected single-server large error to stay intact, got:\n%s", brokenOut.Output[:min(len(brokenOut.Output), 300)])
	}
}
