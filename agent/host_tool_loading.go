package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

var deferredHostTools = []string{
	"hoxi_browser",
	"hoxi_computer",
	"hoxi_data",
	"hoxi_image",
	"hoxi_music",
	"hoxi_schedule",
	"hoxi_sound",
	"hoxi_speech",
	"hoxi_tools",
	"hoxi_video",
}

// SupportsHostTool allows hosts to negotiate optional schemas across SDK versions.
// It reports SDK vocabulary, not host availability or authorization.
func (*TurnRequest) SupportsHostTool(name string) bool {
	return slices.Contains(deferredHostTools, name)
}

// SetAllowedHostTools bounds the optional desktop tools for this turn and all
// its subtasks. Without a call the full SDK preset remains available. Passing
// nil or an empty slice removes every optional tool. Unknown names return an
// error and leave the request restricted to none. The host still owns approval
// and must check live availability when dispatching an authorized call.
func (r *TurnRequest) SetAllowedHostTools(names []string) error {
	allowed := make(hostToolScope, len(names))
	for _, name := range names {
		if !slices.Contains(deferredHostTools, name) {
			r.allowedHostTools = hostToolScope{}
			return fmt.Errorf("unknown optional host tool %q", name)
		}
		allowed[name] = true
	}
	r.allowedHostTools = allowed
	return nil
}

// The scope is immutable once attached. Copying a request or switching modes
// must never mutate the registry shared with other turns on the same engine.
type hostToolScope map[string]bool

func (s hostToolScope) permits(name, mode string, depth int) bool {
	return (s == nil || s[name]) && !strings.EqualFold(strings.TrimSpace(mode), "plan") &&
		(depth == 0 || name != "hoxi_schedule")
}

// The static Plan prefix describes the same Build capabilities as a turn
// promoted by plan_consent. Actual specs and calls remain mode-gated.
func (s hostToolScope) buildNames(reg ToolRegistry, depth int) []string {
	names := make([]string, 0, len(deferredHostTools))
	for _, name := range deferredHostTools {
		if !s.permits(name, "build", depth) {
			continue
		}
		if reg != nil {
			if _, ok := reg.Get(name); !ok {
				continue
			}
		}
		names = append(names, name)
	}
	return names
}

// Proxies have already been expanded into concrete tool calls. Check direct
// calls and discovery before the permission hook, even for a custom registry.
func (tc ToolContext) permitsHostCall(call ToolCall) bool {
	name := call.Name
	if name == "call_host_tool" && tc.allowedHostTools != nil {
		// Valid calls have already been resolved. An unexpanded proxy must
		// not reach a custom registry or reveal the global name list.
		return false
	}
	if name == "load_host_tool" {
		name = requestedHostTool(call.Input)
		if name == "" {
			return false
		}
	} else if !slices.Contains(deferredHostTools, name) {
		return true
	}
	return tc.allowedHostTools.permits(name, tc.Mode, tc.SubtaskDepth)
}

// A resumed turn can contain a previous loader result with an entire schema.
// Replace only that result in the turn's private message slice. Preserve call
// IDs, signatures, actual tool results and user text; content may be shared.
func (s hostToolScope) hideUnavailableSchemas(msgs []Message, depth int) {
	if s == nil && depth == 0 {
		return
	}
	loads := make(map[string]string)
	for i, msg := range msgs {
		copied := false
		for j, b := range msg.Content {
			if msg.Role == RoleAssistant && b.Type == ContentToolUse && b.ID != "" {
				delete(loads, b.ID)
				if b.Name == "load_host_tool" {
					loads[b.ID] = requestedHostTool(b.Input)
				}
			}
			if msg.Role != RoleUser || b.Type != ContentToolResult {
				continue
			}
			name, ok := loads[b.ToolUseID]
			if !ok {
				continue
			}
			// Older image, video and speech loaders also recommended the
			// gateway. Drop stale hints and let the model reload the schema.
			stale := !s.permits("hoxi_tools", "build", depth) && strings.Contains(b.Text, "hoxi_tools")
			if !stale && s.permits(name, "build", depth) {
				continue
			}
			if !copied {
				msgs[i].Content = slices.Clone(msg.Content)
				copied = true
			}
			msgs[i].Content[j].Text = "[Previous tool schema expired. Use only the current tool catalog.]"
		}
	}
}

func isEagerHostToolLoading(cfg map[string]any) bool {
	mode, _ := cfg["hostToolLoading"].(string)
	return strings.TrimSpace(mode) == "eager"
}

type loadHostTool struct{ registry ToolRegistry }

func (*loadHostTool) Name() string     { return "load_host_tool" }
func (*loadHostTool) IsReadOnly() bool { return true }
func (*loadHostTool) Description() string {
	return "Load an available host tool's full parameters and safety instructions. Then use call_host_tool."
}
func (*loadHostTool) Parameters() map[string]any {
	return hostToolParameters(deferredHostTools, false)
}

func hostToolParameters(names []string, call bool) map[string]any {
	properties := map[string]any{"name": map[string]any{"type": "string", "enum": slices.Clone(names)}}
	required := []string{"name"}
	if call {
		properties["args"] = map[string]any{"type": "object"}
		required = append(required, "args")
	}
	return map[string]any{"type": "object", "properties": properties, "required": required}
}

func (t *loadHostTool) Execute(_ context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	name := requestedHostTool(input)
	if name == "" || !tc.allowedHostTools.permits(name, tc.Mode, tc.SubtaskDepth) {
		return ToolOutput{}, fmt.Errorf("choose an available host tool in Build mode")
	}
	tool, ok := t.registry.Get(name)
	if !ok {
		return ToolOutput{}, fmt.Errorf("unavailable host tool %q", name)
	}
	params, err := json.Marshal(tool.Parameters())
	if err != nil {
		return ToolOutput{}, err
	}
	out := tool.Description() + "\ncall_host_tool name=" + name + ", args schema: " + string(params)
	switch name {
	case "hoxi_browser":
		out += "\n\n<hoxi_tool_safety>\n" + hoxiBrowserSafetyRule + "\n</hoxi_tool_safety>"
	case "hoxi_computer":
		out += "\n\n<hoxi_tool_safety>\n" + hoxiComputerSafetyRule + "\n</hoxi_tool_safety>"
	}
	return ToolOutput{Title: name, Output: out, Metadata: map[string]any{"loadedHostTool": name}}, nil
}
func requestedHostTool(input json.RawMessage) string {
	var args struct{ Name string }
	if json.Unmarshal(input, &args) != nil || !slices.Contains(deferredHostTools, args.Name) {
		return ""
	}
	return args.Name
}

type hostToolCatalog struct {
	allowed             hostToolScope
	onDemand            bool
	omitMCP             bool
	omitCodeIndex       bool
	codeIndexLSP        bool
	omitPlanConsent     bool
	omitQuestions       bool
	omitTask            bool
	omitDirectExecution bool
	omitGoal, omitSkill bool
	exposeMultiEdit     bool
	omitApplyPatch      bool
}

func newHostToolCatalog(cfg map[string]any) hostToolCatalog {
	return hostToolCatalog{onDemand: !isEagerHostToolLoading(cfg)}
}

func (c hostToolCatalog) omitsHostTool(name, mode string, depth int) bool {
	return slices.Contains(deferredHostTools, name) && (c.onDemand || !c.allowed.permits(name, mode, depth))
}

func (c hostToolCatalog) specs(reg ToolRegistry, mode string, depth int) []ToolSpec {
	var all []ToolSpec
	if builtin, ok := reg.(*BuiltinToolRegistry); ok {
		all = builtin.specsForTurn(mode, depth, &c)
	} else if scoped, ok := reg.(turnScopedRegistry); ok {
		all = scoped.SpecsForTurn(mode, depth)
	} else {
		all = reg.SpecsForMode(mode)
	}
	out := make([]ToolSpec, 0, len(all))
	for _, spec := range all {
		if spec.Name == "load_host_tool" {
			if !c.onDemand || strings.EqualFold(strings.TrimSpace(mode), "plan") {
				continue
			}
			names := c.allowed.buildNames(reg, depth)
			if len(names) == 0 {
				continue
			}
			spec.Parameters = hostToolParameters(names, false)
			proxy := &callHostProxyTool{}
			out = append(out, spec, ToolSpec{Name: proxy.Name(), Description: proxy.Description(), Parameters: hostToolParameters(names, true)})
			continue
		}
		if spec.Name == "call_host_tool" || c.omitsHostTool(spec.Name, mode, depth) {
			continue
		}
		if c.omitMCP && (spec.Name == "mcp_list_tools" || spec.Name == "mcp_call_tool") {
			continue
		}
		if c.omitCodeIndex && spec.Name == "hoxi_code_index" {
			continue
		}
		if c.omitPlanConsent && spec.Name == "plan_consent" {
			continue
		}
		if c.omitQuestions && spec.Name == "question" {
			continue
		}
		if c.omitTask && spec.Name == "task" {
			continue
		}
		if c.omitDirectExecution && isOrchestratorDirectExecutionTool(spec.Name) {
			continue
		}
		if (spec.Name == "goal_report" && c.omitGoal) || (spec.Name == "skill" && c.omitSkill) {
			continue
		}
		if c.omitApplyPatch && spec.Name == "apply_patch" {
			continue
		}
		if spec.Name == "hoxi_code_index" && !c.codeIndexLSP {
			spec = hoxiCodeIndexToolSpec(false)
		}
		out = append(out, spec)
	}
	if c.exposeMultiEdit && !strings.EqualFold(strings.TrimSpace(mode), "plan") && !c.omitDirectExecution {
		if t, ok := reg.Get("multiedit"); ok {
			hasMultiEdit := false
			for _, spec := range out {
				if spec.Name == "multiedit" {
					hasMultiEdit = true
					break
				}
			}
			if !hasMultiEdit {
				meSpec := ToolSpec{
					Name:        t.Name(),
					Description: t.Description(),
					Parameters:  t.Parameters(),
				}
				insertAt := len(out)
				for i, spec := range out {
					if spec.Name > "multiedit" {
						insertAt = i
						break
					}
				}
				out = slices.Insert(out, insertAt, meSpec)
			}
		}
	}
	return out
}

func (c *hostToolCatalog) configureModelTools(target llm.StreamTarget, history []Message, cfgDoc map[string]any) {
	if prefersApplyPatchModel(target, cfgDoc) {
		c.exposeMultiEdit = false
		c.omitApplyPatch = false
		return
	}
	c.exposeMultiEdit = true
	c.omitApplyPatch = !historyUsesToolName(history, "apply_patch")
}

func (c *hostToolCatalog) configureMCP(worktreeDir string, cfgDoc map[string]any, mcpCfg MCPConfigSource, history []Message) {
	c.omitMCP = !hasConfiguredMCPServers(worktreeDir, cfgDoc, mcpCfg) && !historyUsesMCPTools(history)
}

// preserveWarmTools keeps history-gated tools (apply_patch, MCP) in toolSpecs
// across turns while the prior turn's KV cache is still warm, even if mid-turn
// compaction summarized away the older tool_use blocks that previously kept
// them exposed. Once the warm cache expires, the catalog transitions cleanly.
func (c *hostToolCatalog) preserveWarmTools(snap turnContextSnapshot, now time.Time, cfgDoc map[string]any) {
	if !snap.prefixCacheWarm || snap.lastObservedAt.IsZero() || now.Before(snap.lastObservedAt) || now.Sub(snap.lastObservedAt) > crossTurnCacheWarmTTL {
		return
	}
	if snap.exposedApplyPatch && configuredEditToolSurface(cfgDoc) == "" {
		c.omitApplyPatch = false
	}
	if snap.exposedMCP {
		c.omitMCP = false
	}
}

func toolSpecsContain(specs []ToolSpec, name string) bool {
	for _, s := range specs {
		if s.Name == name {
			return true
		}
	}
	return false
}

func (c *hostToolCatalog) configureTurnScope(callerSystem string, workflow bool) {
	c.omitCodeIndex = workflow
	c.omitPlanConsent = isExternalCollabSession(callerSystem)
	c.omitQuestions = isExternalCollabSession(callerSystem) && !isPMCollabSession(callerSystem)
}

func (c *hostToolCatalog) configureTaskPolicy(primaryMode string, agentMap map[string]llm.AgentSpec, cfgDoc map[string]any) {
	c.omitTask = !llm.HasAnyAllowedSubagent(primaryMode, agentMap, cfgDoc)
}

func (c *hostToolCatalog) configureOrchestrator(active bool, effectiveMode string) {
	if !active {
		return
	}
	c.omitTask = false
	c.omitDirectExecution = !strings.EqualFold(strings.TrimSpace(effectiveMode), "plan")
}

func hasConfiguredMCPServers(worktreeDir string, cfgDoc map[string]any, mcpCfg MCPConfigSource) bool {
	servers, err := resolveMCPServers(ToolContext{
		WorktreeDir:   worktreeDir,
		MCPConfig:     mcpCfg,
		projectConfig: cfgDoc,
	})
	// Fail open if config failed to parse so the user/model can still see the config error via MCP tools.
	return err != nil || len(servers) > 0
}

func historyUsesMCPTools(history []Message) bool {
	for _, m := range history {
		for _, b := range m.Content {
			if b.Type == ContentToolUse && (b.Name == "mcp_list_tools" || b.Name == "mcp_call_tool") {
				return true
			}
		}
	}
	return false
}

// The wire call stays in history. Scheduling, permissions and recovery see the concrete tool.
func resolveHostProxy(call ToolCall) (ToolCall, bool) {
	if call.Name != "call_host_tool" {
		return call, false
	}
	var in struct {
		Name string
		Args json.RawMessage
	}
	if json.Unmarshal(call.Input, &in) != nil || !slices.Contains(deferredHostTools, in.Name) {
		return call, false
	}
	trimmed := bytes.TrimSpace(in.Args)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return call, false
	}
	call.Name, call.Input = in.Name, trimmed
	return call, true
}

// callHostProxyTool handles unexpanded call_host_tool invocations (invalid
// arguments or plan mode) so the model receives actionable validation errors
// rather than an "unknown tool" failure. Its schema is emitted dynamically by
// hostToolCatalog.specs right next to load_host_tool.
type callHostProxyTool struct{}

func (*callHostProxyTool) Name() string     { return "call_host_tool" }
func (*callHostProxyTool) IsReadOnly() bool { return false }
func (*callHostProxyTool) Description() string {
	return "Invoke a host tool using the args documented by load_host_tool."
}
func (*callHostProxyTool) Parameters() map[string]any {
	return hostToolParameters(deferredHostTools, true)
}
func (*callHostProxyTool) Execute(_ context.Context, _ ToolContext, _ json.RawMessage) (ToolOutput, error) {
	return ToolOutput{}, fmt.Errorf("invalid call_host_tool arguments: pass an available host tool name and a JSON object args (call load_host_tool first to inspect parameters)")
}
