package agent

import (
	"strings"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

// DefaultCompactor is the built-in context pruning function used before
// upstream LLM requests to fold superseded file reads and verbose logs.
var DefaultCompactor CompactFunc = pruneOldToolResults

// NewDefaultDriverFactory returns the built-in multi-protocol ModelDriver
// factory supporting Anthropic Messages, OpenAI Chat Completions, OpenAI
// Responses, and Google Gemini.
func NewDefaultDriverFactory() DriverFactory {
	return newDriverFactory()
}

// NewEmptyRegistry returns an empty BuiltinToolRegistry with zero pre-registered
// tools. Hosts such as GoPanel can register only the primitives and custom
// domain tools they want to expose to the model.
func NewEmptyRegistry() *BuiltinToolRegistry {
	return &BuiltinToolRegistry{tools: make(map[string]Tool)}
}

// RegisterReadOnlyFileTools registers read, glob, and grep workspace tools.
func RegisterReadOnlyFileTools(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	r.Register(&readTool{})
	r.Register(&globTool{})
	r.Register(&grepTool{})
}

// RegisterFileTools registers read-only and mutating workspace file tools
// (read, glob, grep, write, edit, multiedit, apply_patch).
func RegisterFileTools(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	RegisterReadOnlyFileTools(r)
	r.Register(&writeTool{})
	r.Register(&editTool{})
	r.Register(&multiEditTool{})
	r.Register(&applyPatchTool{})
}

// RegisterBashTool registers the shell execution tool (with background job
// promotion and bounded output paging).
func RegisterBashTool(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	r.Register(&bashTool{})
}

// RegisterMCPTools registers MCP discovery and invocation tools
// (mcp_list_tools, mcp_call_tool).
func RegisterMCPTools(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	r.Register(&mcpListToolsTool{})
	r.Register(&mcpCallTool{})
}

// RegisterWebTools registers webfetch and websearch tools.
func RegisterWebTools(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	r.Register(&webFetchTool{})
	r.Register(&webSearchTool{})
}

// RegisterPlanningTools registers todoread, todowrite, question, and task
// (in-process subagent delegation).
func RegisterPlanningTools(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	r.Register(&todoReadTool{})
	r.Register(&todoWriteTool{})
	r.Register(&questionTool{})
	r.Register(&subtaskTool{})
}

// RegisterCodingTools registers all generic coding & research tools without
// any Hoxi Desktop host tools (no hoxi_browser, hoxi_computer, hoxi_image,
// hoxi_video, hoxi_speech, hoxi_music, hoxi_sound, hoxi_tools, hoxi_data, hoxi_schedule, hoxi_code_index,
// load_host_tool, call_host_tool, plan_consent, goal_report, or skill).
func RegisterCodingTools(r *BuiltinToolRegistry) {
	if r == nil {
		return
	}
	RegisterFileTools(r)
	RegisterBashTool(r)
	RegisterMCPTools(r)
	RegisterWebTools(r)
	RegisterPlanningTools(r)
}

// EngineOption customizes an Engine constructed via NewCustomEngine.
type EngineOption func(*Engine)

// WithCustomSystemPrompt disables Hoxi's built-in desktop coding guidelines,
// plan-consent protocol, and AGENTS.md/CLAUDE.md filesystem rule scanning.
// Only the caller's TurnRequest.System, the protocol driver patch, and an
// optional environment block (via WithEnvironmentPrompt) are assembled.
func WithCustomSystemPrompt() EngineOption {
	return func(e *Engine) {
		e.customSystemPrompt = true
	}
}

// WithEnvironmentPrompt controls whether an <environment> block (working
// directory, OS, shell) is appended when WithCustomSystemPrompt is active.
func WithEnvironmentPrompt(enabled bool) EngineOption {
	return func(e *Engine) {
		e.includeEnvironment = enabled
	}
}

// WithDisableProjectConfig disables loading hoxi.json / .mcp.json and scanning
// ~/.hoxi, ~/.claude, and .opencode agent definitions during RunTurn.
func WithDisableProjectConfig() EngineOption {
	return func(e *Engine) {
		e.disableProjectConfig = true
	}
}

// WithDriverFactory overrides the protocol ModelDriver factory.
func WithDriverFactory(df DriverFactory) EngineOption {
	return func(e *Engine) {
		if df != nil {
			e.drivers = df
		}
	}
}

// WithCompactor overrides the pre-request context compaction function.
func WithCompactor(fn CompactFunc) EngineOption {
	return func(e *Engine) {
		e.compact = fn
		e.defaultCompact = false
	}
}

// WithDiagnosticRecorder attaches a per-engine metadata-only diagnostic sink
// (for example, prompt cache drop telemetry).
func WithDiagnosticRecorder(fn func(DiagnosticEntry)) EngineOption {
	return func(e *Engine) {
		e.onDiagnostic = fn
	}
}

// WithMaxConcurrentSubtasks sets the parallel subagent concurrency limit.
func WithMaxConcurrentSubtasks(limit int) EngineOption {
	return func(e *Engine) {
		e.SetMaxConcurrentSubtasks(limit)
	}
}

// NewCustomEngine constructs an Engine tailored for custom hosts (such as
// GoPanel or server automation workers). When registry is nil, an empty
// registry is created. Built-in protocol drivers and context compaction are
// enabled by default and can be overridden via EngineOption.
func NewCustomEngine(stream llm.StreamClient, registry ToolRegistry, opts ...EngineOption) *Engine {
	if registry == nil {
		registry = NewEmptyRegistry()
	}
	eng := NewEngine(stream, newDriverFactory(), registry, pruneOldToolResults)
	eng.defaultCompact = true
	for _, opt := range opts {
		if opt != nil {
			opt(eng)
		}
	}
	return eng
}

func buildCustomSystemPrompt(worktreeDir, callerSystem, driverPatch string, includeEnv bool) string {
	var b strings.Builder
	if s := strings.TrimSpace(callerSystem); s != "" {
		b.WriteString(s)
		b.WriteString("\n\n")
	}
	if p := strings.TrimSpace(driverPatch); p != "" {
		b.WriteString(p)
		b.WriteString("\n\n")
	}
	if includeEnv && !strings.Contains(callerSystem, "<environment>") {
		if envBlock := buildEnvironmentPrompt(worktreeDir); envBlock != "" {
			b.WriteString(envBlock)
			b.WriteString("\n\n")
		}
	}
	return strings.TrimSpace(b.String())
}

func (e *Engine) prepareTurnConfigAndAgents(req *TurnRequest) (map[string]any, map[string]llm.AgentSpec, error) {
	if e.disableProjectConfig || req.DisableProjectConfig {
		var base map[string]any
		if req.MCPConfig != nil {
			base = req.MCPConfig()
		}
		if base == nil {
			base = map[string]any{}
		}
		req.projectConfig = map[string]any{}
		req.effectiveConfig = base
		return base, nil, nil
	}
	cfgDoc, err := prepareProjectTurnConfig(req)
	if err != nil {
		return nil, nil, err
	}
	_, agentMap := llm.LoadAgents(req.WorktreeDir, cfgDoc)
	return cfgDoc, agentMap, nil
}

// SetWorkflowGuidance replaces the coding preset's coding tips for this turn
// and its subtasks, and omits the code index from the advertised tools. Use
// trusted host instructions, not user input. This is not an access control:
// permissions, tool registration and project rules are unchanged.
func (r *TurnRequest) SetWorkflowGuidance(guidance string) {
	r.workflowGuidance = strings.TrimSpace(guidance)
}

func (e *Engine) assembleSystemPrompt(req TurnRequest, callerSystem, driverPatch, effectiveMode string, cfgDoc map[string]any, target llm.StreamTarget) (string, RulesLoadResult) {
	staticPart, dynamicTail, rulesRes := e.assembleSystemPromptParts(req, callerSystem, driverPatch, effectiveMode, cfgDoc, target)
	return appendSystemPromptSuffix(staticPart, dynamicTail), rulesRes
}

func (e *Engine) assembleSystemPromptParts(req TurnRequest, callerSystem, driverPatch, effectiveMode string, cfgDoc map[string]any, target llm.StreamTarget) (string, string, RulesLoadResult) {
	if e.customSystemPrompt || req.RawSystemPrompt {
		return buildCustomSystemPrompt(req.WorktreeDir, callerSystem, driverPatch, e.includeEnvironment), "", RulesLoadResult{}
	}
	effectivePatch := strings.TrimSpace(driverPatch)
	if req.workflowGuidance == "" && !(req.SubtaskDepth > 0 && strings.EqualFold(strings.TrimSpace(effectiveMode), "plan")) && isOpenAIResponsesReasoningModel(target.ModelID) {
		effectivePatch = appendSystemPromptSuffix(effectivePatch, openAIReasoningCodingGuidance)
	}
	names := req.allowedHostTools.buildNames(e.registry, req.SubtaskDepth)
	if e.registry != nil && !isEagerHostToolLoading(cfgDoc) {
		if _, ok := e.registry.Get("load_host_tool"); !ok {
			names = nil
		}
	}
	return buildSystemPromptPartsWithRulesForTarget(req.WorktreeDir, callerSystem, effectivePatch, effectiveMode, req.SubtaskDepth, cfgDoc, prefersApplyPatchModel(target, cfgDoc), names, req.workflowGuidance)
}

// ForgetSession removes cross-turn calibration and interrupted checkpoints.
func (e *Engine) ForgetSession(sessionID string) {
	sid := strings.TrimSpace(sessionID)
	if e == nil || sid == "" {
		return
	}
	prefix := sid + "\x00"
	e.turnContextMu.Lock()
	for i, r := range e.summaryResumes {
		if r != nil && r.session == sid {
			e.summaryResumes[i] = nil
		}
	}
	for k, v := range e.turnContextMap {
		if strings.HasPrefix(k, prefix) || v.sessionID == sid {
			delete(e.turnContextMap, k)
		}
	}
	e.turnContextMu.Unlock()
}

func (e *Engine) now() time.Time {
	if e != nil && e.nowFn != nil {
		return e.nowFn()
	}
	return time.Now()
}

func (e *Engine) loadTurnContextSnapshot(key string) (turnContextSnapshot, bool) {
	if e == nil || key == "" {
		return turnContextSnapshot{}, false
	}
	e.turnContextMu.Lock()
	snap, ok := e.turnContextMap[key]
	e.turnContextMu.Unlock()
	return snap, ok
}

func (e *Engine) saveTurnContextSnapshot(key string, snap turnContextSnapshot) {
	if e == nil || key == "" {
		return
	}
	e.turnContextMu.Lock()
	defer e.turnContextMu.Unlock()
	if e.turnContextMap == nil {
		e.turnContextMap = make(map[string]turnContextSnapshot)
	}
	if _, exists := e.turnContextMap[key]; !exists && len(e.turnContextMap) >= maxTurnContextCacheEntries {
		var oldestKey string
		var oldestAt time.Time
		first := true
		for k, v := range e.turnContextMap {
			if first || v.lastObservedAt.Before(oldestAt) {
				oldestKey = k
				oldestAt = v.lastObservedAt
				first = false
			}
		}
		if oldestKey != "" {
			delete(e.turnContextMap, oldestKey)
		}
	}
	e.turnContextMap[key] = snap
}
