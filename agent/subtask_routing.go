package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/hoxiai/hoxi-agent/llm"
)

func subtaskPolicyDecision(
	primaryMode, targetSubagent string,
	byKey map[string]llm.AgentSpec,
	cfgDoc map[string]any,
) string {
	return llm.EvalTaskPolicyDecision(primaryMode, targetSubagent, byKey, cfgDoc)
}

func evalTaskPolicyValue(raw any, targetSubagent string) string {
	return llm.EvalWildcardPolicy(raw, targetSubagent)
}

func subtaskProviderDisabled(cfg map[string]any, provider string) bool {
	switch ids := cfg["disabled_providers"].(type) {
	case []any:
		for _, raw := range ids {
			if id, ok := raw.(string); ok && strings.EqualFold(strings.TrimSpace(id), provider) {
				return true
			}
		}
	case []string:
		for _, id := range ids {
			if strings.EqualFold(strings.TrimSpace(id), provider) {
				return true
			}
		}
	}
	return false
}

// SetSubtaskTransport lets a host supply a model-only transport for a configured
// role. A nil pair selects the usual HTTP client. Never consult this hook for
// model-generated hints: those must not opt into host-side process execution.
func (r *TurnRequest) SetSubtaskTransport(resolve func(role, provider, model string) (llm.StreamClient, DriverFactory, error)) {
	r.subtaskTransport = resolve
}

type subtaskTransportResolver func(role, provider, model string) (llm.StreamClient, DriverFactory, error)

func (e *Engine) forSubtaskTransport(stream llm.StreamClient, drivers DriverFactory) *Engine {
	// Keep all tools, scopes and permission hooks on the native path. Don't copy
	// engine mutexes or share protocol caches between unrelated transports.
	child := NewEngine(stream, drivers, e.registry, e.compact)
	child.defaultCompact, child.customSystemPrompt = e.defaultCompact, e.customSystemPrompt
	child.includeEnvironment, child.disableProjectConfig = e.includeEnvironment, e.disableProjectConfig
	child.onDiagnostic = e.onDiagnostic
	child.SetStepRetryDelays(nil)
	return child
}

func (e *Engine) resolveSubtaskModel(
	parent TurnRequest,
	subType string,
	spec llm.AgentSpec,
	hasSpec bool,
	callModel string,
	cfgDoc map[string]any,
) (providerID, modelID, routing string, engine *Engine, err error) {
	// A configured destination is a binding, not a hint. Neither the parent
	// LLM's task arguments nor a saved thread may redirect it.
	var binding, source string
	if isOrchestratorActive(parent) && strings.EqualFold(subType, "executor") {
		binding = strings.TrimSpace(parent.Orchestrator.ExecutorProviderID) + "/" + strings.TrimSpace(parent.Orchestrator.ExecutorModelID)
		source = "orchestrator_executor"
	} else if hasSpec && strings.TrimSpace(spec.Model) != "" {
		binding, source = strings.TrimSpace(spec.Model), "agent_config"
	}
	if binding != "" {
		p, m := llm.SplitModelRef(binding)
		if p == "" {
			p = parent.ProviderID
		}
		if p == "" || m == "" || strings.HasPrefix(m, "/") || strings.HasSuffix(m, "/") || strings.ContainsAny(p+m, "\r\n\t ") {
			return p, m, source, nil, fmt.Errorf("invalid configured model %q for subagent %q", binding, subType)
		}
		if subtaskProviderDisabled(cfgDoc, p) {
			return p, m, source, nil, fmt.Errorf("subagent %q configured model %s: provider is disabled", subType, binding)
		}
		if source == "agent_config" && parent.subtaskTransport != nil {
			stream, drivers, resolveErr := parent.subtaskTransport(subType, p, m)
			if resolveErr != nil {
				return p, m, source, nil, fmt.Errorf("subagent %q configured model %s: %w", subType, binding, resolveErr)
			}
			if stream != nil || drivers != nil {
				if stream == nil || drivers == nil {
					return p, m, source, nil, fmt.Errorf("incomplete model transport for subagent %q", subType)
				}
				e = e.forSubtaskTransport(stream, drivers)
			}
		}
		if e.stream != nil {
			if t := e.stream.ResolveStreamTarget(p, m); t.HasEndpoint && t.ProviderID != "" && t.ModelID != "" {
				return t.ProviderID, t.ModelID, source, e, nil
			}
		}
		if source == "orchestrator_executor" {
			return p, m, source, nil, fmt.Errorf("orchestrator executor model %s has no configured HTTP endpoint", binding)
		}
		return p, m, source, nil, fmt.Errorf("subagent %q model %s has no configured HTTP endpoint or host transport; check its dedicated model in Settings", subType, binding)
	}
	tryRef := func(raw string, allowAlias bool) (llm.StreamTarget, string, bool) {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || e.stream == nil {
			return llm.StreamTarget{}, "", false
		}
		if allowAlias && (strings.EqualFold(trimmed, "economy") || strings.EqualFold(trimmed, "fast") || strings.EqualFold(trimmed, "small")) {
			if eco, ok := e.stream.(llm.SubagentEconomyResolver); ok {
				if ecoMid, okEco := eco.ResolveEconomyModel(parent.ProviderID, parent.ModelID); okEco && ecoMid != "" {
					if t := e.stream.ResolveStreamTarget(parent.ProviderID, ecoMid); t.HasEndpoint && t.ProviderID != "" && t.ModelID != "" {
						return t, "call_economy", true
					}
				}
			}
			if strings.EqualFold(trimmed, "small") && cfgDoc != nil {
				if sm, ok := cfgDoc["small_model"].(string); ok && strings.TrimSpace(sm) != "" {
					sp, smid := llm.SplitModelRef(sm)
					if sp == "" {
						sp = parent.ProviderID
					}
					if smid != "" {
						if t := e.stream.ResolveStreamTarget(sp, smid); t.HasEndpoint && t.ProviderID != "" && t.ModelID != "" {
							return t, "call_small_role", true
						}
					}
				}
			}
			return llm.StreamTarget{}, "", false
		}
		prov, mod := llm.SplitModelRef(trimmed)
		if mod == "" {
			return llm.StreamTarget{}, "", false
		}
		if prov == "" {
			prov = parent.ProviderID
		}
		t := e.stream.ResolveStreamTarget(prov, mod)
		if !t.HasEndpoint || t.ProviderID == "" || t.ModelID == "" {
			return llm.StreamTarget{}, "", false
		}
		return t, "", true
	}

	if callModel != "" {
		if t, aliasSrc, ok := tryRef(callModel, true); ok {
			if aliasSrc != "" {
				return t.ProviderID, t.ModelID, aliasSrc, e, nil
			}
			return t.ProviderID, t.ModelID, "call_override", e, nil
		}
	}
	if isOrchestratorActive(parent) && (strings.EqualFold(subType, "general") || strings.EqualFold(subType, "explore") || strings.EqualFold(subType, "scout")) {
		execRef := strings.TrimSpace(parent.Orchestrator.ExecutorProviderID) + "/" + strings.TrimSpace(parent.Orchestrator.ExecutorModelID)
		if t, _, ok := tryRef(execRef, false); ok {
			return t.ProviderID, t.ModelID, "orchestrator_executor", e, nil
		}
	}
	if strings.EqualFold(subType, "general") && cfgDoc != nil {
		if legacy, ok := cfgDoc["subagent_model"].(string); ok && strings.TrimSpace(legacy) != "" {
			if t, _, ok := tryRef(legacy, false); ok {
				return t.ProviderID, t.ModelID, "legacy_config", e, nil
			}
		}
	}
	return parent.ProviderID, parent.ModelID, "inherit_parent", e, nil
}

func (e *Engine) runSubtask(
	ctx context.Context,
	parent TurnRequest,
	parentEffectiveMode string,
	agentMap map[string]llm.AgentSpec,
	cfgDoc map[string]any,
	req SubtaskRequest,
	parentEmit func(EngineEvent),
) (SubtaskResult, error) {
	var resumed *savedSubtaskState
	subtaskID := strings.TrimSpace(req.ResumeID)
	if subtaskID != "" {
		saved, ok := loadSessionSubtask(parent.SessionID, subtaskID, parent.WorktreeDir)
		if !ok {
			err := fmt.Errorf("subagent %q is not available in this session; omit resume to start a fresh subagent", subtaskID)
			return SubtaskResult{Summary: err.Error(), SubagentType: strings.TrimSpace(req.SubagentType), ReadOnly: true}, err
		}
		resumed = &saved
	} else {
		subtaskID = nextSubtaskID()
	}

	subType := strings.TrimSpace(req.SubagentType)
	if resumed != nil && strings.TrimSpace(resumed.SubagentType) != "" {
		subType = resumed.SubagentType
	}
	if subType == "" {
		if isOrchestratorActive(parent) {
			subType = "executor"
		} else {
			subType = "explore"
		}
	}
	subLower := strings.ToLower(subType)
	isOrchExecutor := isOrchestratorActive(parent) && subLower == "executor"
	spec, hasSpec := agentMap[subLower]

	primaryMode := strings.TrimSpace(parent.Mode)
	if primaryMode == "" {
		primaryMode = "build"
	}
	decision := subtaskPolicyDecision(primaryMode, subType, agentMap, cfgDoc)
	if isOrchExecutor {
		decision = "allow"
	}
	if decision == "deny" {
		err := fmt.Errorf("subagent %q is disabled or denied by task permission policy", subType)
		return SubtaskResult{Summary: err.Error(), SubagentType: subType, ReadOnly: true}, err
	}

	childReadOnly := true
	if isOrchExecutor {
		childReadOnly = false
	} else if hasSpec {
		childReadOnly = spec.ReadOnly
	} else if strings.EqualFold(subType, "general") {
		childReadOnly = false
	}
	if resumed != nil && resumed.ReadOnly {
		childReadOnly = true
	}
	if strings.EqualFold(parentEffectiveMode, "plan") {
		childReadOnly = true
	}

	trackFreshWrite := !childReadOnly && !isOrchExecutor && resumed == nil && strings.TrimSpace(req.ResumeID) == "" && parent.writeSubtaskGuard != nil
	reservedReleased := false
	if trackFreshWrite {
		if guardErr := parent.writeSubtaskGuard.Reserve(subType); guardErr != nil {
			return SubtaskResult{Summary: guardErr.Error(), SubagentType: subType, ReadOnly: childReadOnly}, guardErr
		}
		defer func() {
			if !reservedReleased {
				parent.writeSubtaskGuard.Finish(false, "")
			}
		}()
	}

	if decision == "ask" && parent.PermissionHook == nil {
		err := fmt.Errorf("subagent %q requires explicit approval by task permission policy", subType)
		return SubtaskResult{Summary: err.Error(), SubagentType: subType, ReadOnly: childReadOnly}, err
	}

	if isOrchExecutor && resumed == nil && !req.Fresh && strings.TrimSpace(req.ResumeID) == "" {
		if sticky, ok := loadLatestSessionExecutor(parent.SessionID, parent.Orchestrator.ExecutorProviderID, parent.Orchestrator.ExecutorModelID, parent.WorktreeDir); ok && sticky.ReadOnly == childReadOnly {
			resumed = &sticky
			subtaskID = sticky.ID
		}
	}
	modelOverride := req.Model
	if strings.TrimSpace(modelOverride) == "" && resumed != nil && resumed.ProviderID != "" && resumed.ModelID != "" {
		modelOverride = resumed.ProviderID + "/" + resumed.ModelID
	}
	childProv, childModel, routeSource, childEngine, routeErr := e.resolveSubtaskModel(parent, subType, spec, hasSpec, modelOverride, cfgDoc)
	if resumed != nil && strings.TrimSpace(req.Model) == "" && routeSource == "call_override" {
		routeSource = "resumed"
	}
	res := SubtaskResult{
		SubagentType: subType,
		ProviderID:   childProv,
		ModelID:      childModel,
		Routing:      routeSource,
		ReadOnly:     childReadOnly,
	}
	if routeErr != nil {
		res.Summary = routeErr.Error()
		return res, routeErr
	}
	// Check the concrete target too (auto selectors, hints and saved threads).
	if subtaskProviderDisabled(cfgDoc, childProv) {
		err := fmt.Errorf("subagent %q model %s/%s: provider is disabled", subType, childProv, childModel)
		res.Summary = err.Error()
		return res, err
	}
	if parent.PermissionHook != nil {
		if err := approveSubtask(ctx, parent, req, res, decision == "ask"); err != nil {
			res.Summary = err.Error()
			return res, err
		}
	}

	// Inherit the parent's lifetime, including Stop and any caller deadline.
	// Tool/request timeouts and the step budget still bound individual work;
	// a wall-clock task timeout would also consume time awaiting user approval.
	subCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	releaseSlot, slotErr := e.acquireSubtaskSlot(subCtx)
	if slotErr != nil {
		res.Summary = slotErr.Error()
		return res, slotErr
	}
	defer releaseSlot()

	childMode := "plan"
	childEffort := resolveSubtaskEffort(parent.Effort, childReadOnly)
	if routeSource == "orchestrator_executor" && parent.Orchestrator != nil {
		if explicitExecEff := strings.TrimSpace(parent.Orchestrator.ExecutorEffort); explicitExecEff != "" {
			childEffort = explicitExecEff
		}
	}
	if !childReadOnly {
		childMode = "build"
	}
	childMaxSteps := subtaskMaxSteps
	if !childReadOnly {
		childMaxSteps = 24
	}
	if isOrchExecutor {
		childMaxSteps = orchestratorExecutorMaxSteps
	}
	if hasSpec && spec.Steps > 0 {
		childMaxSteps = spec.Steps
	}
	childSystem := buildSubtaskSystemPrompt(spec, childReadOnly, parent.System)
	if isOrchExecutor && (!hasSpec || strings.TrimSpace(spec.Prompt) == "") && !childReadOnly {
		childSystem = buildSubtaskSystemPrompt(llm.AgentSpec{Prompt: orchestratorExecutorPrompt}, false, parent.System)
	}
	childPrompt := req.Prompt
	if desc := strings.TrimSpace(req.Description); desc != "" {
		childPrompt = "Subtask: " + desc + "\n\n" + childPrompt
	}
	childCacheKey := buildSubtaskCacheKey(parent, req, subType)
	var receipt *executorReceiptTracker
	if !childReadOnly {
		receipt = newExecutorReceiptTracker(parent.WorktreeDir)
	}
	receiptTag := "subtask_receipt"
	receiptAgent := subType
	if isOrchExecutor {
		receiptTag = "executor_receipt"
		receiptAgent = ""
	}

	startMeta := map[string]any{
		"subagent_type": subType,
		"providerID":    childProv,
		"modelID":       childModel,
		"routing":       routeSource,
		"readOnly":      childReadOnly,
		"mode":          childMode,
	}
	if childEffort != "" {
		startMeta["effort"] = childEffort
	}
	if childProv != "" && childModel != "" {
		startMeta["model"] = childProv + "/" + childModel
	}
	if parentEmit != nil && req.ParentCallID != "" {
		parentEmit(EngineEvent{
			Kind:         EngineSubtaskStart,
			ParentCallID: req.ParentCallID,
			Title:        req.Description,
			Text:         req.Prompt,
			Metadata:     startMeta,
		})
	}

	var latestText string
	var latestTextStep int
	var sawToolSinceText bool
	var childMutated, completedMutation bool
	var childTruncated, childStepLimitReached bool
	var capturedMsgs []Message
	var mu sync.Mutex
	var childHistory []Message
	if resumed != nil {
		childHistory = resumed.Messages
		if resumed.ProviderID != "" && resumed.ModelID != "" &&
			(resumed.ProviderID != childProv || resumed.ModelID != childModel) {
			childHistory = stripThinkingBlocksForModelSwitch(cloneMessagesForSubtask(resumed.Messages))
		}
	}
	var childRevisions *FileRevisionTracker
	if resumed != nil && resumed.FileRevisions != nil {
		childRevisions = resumed.FileRevisions.Clone()
	} else {
		childRevisions = parent.FileRevisions.NewChildTracker()
	}
	childReq := TurnRequest{
		allowedHostTools:     parent.allowedHostTools,
		workflowGuidance:     parent.workflowGuidance,
		SessionID:            parent.SessionID,
		CacheKey:             childCacheKey,
		WorktreeDir:          parent.WorktreeDir,
		Mode:                 childMode,
		ProviderID:           childProv,
		ModelID:              childModel,
		Effort:               childEffort,
		CodeIndexLSP:         parent.CodeIndexLSP,
		System:               childSystem,
		SystemSuffix:         "Subagent role: " + subType + ".",
		RawSystemPrompt:      parent.RawSystemPrompt,
		DisableProjectConfig: parent.DisableProjectConfig,
		History:              childHistory,
		UserPrompt:           childPrompt,
		MaxSteps:             childMaxSteps,
		SubtaskDepth:         parent.SubtaskDepth + 1,
		FileRevisions:        childRevisions,
		PermissionHook:       parent.PermissionHook,
		RepoMap:              parent.RepoMap,
		CodeSearch:           parent.CodeSearch,
		SymbolInspect:        parent.SymbolInspect,
		ImpactInspect:        parent.ImpactInspect,
		MCPConfig:            parent.MCPConfig,
		OnFinalMessages: func(final []Message) {
			mu.Lock()
			capturedMsgs = cloneMessagesForSubtask(final)
			mu.Unlock()
		},
		HostInvoke: parent.HostInvoke,
		Sink: EventSinkFunc(func(evt EngineEvent) {
			if receipt != nil {
				receipt.RecordToolEvent(evt)
			}
			switch evt.Kind {
			case EngineTextEnd:
				mu.Lock()
				if strings.TrimSpace(evt.Text) != "" {
					if isSubtaskYieldNotice(evt.Text) {
						if receipt != nil {
							receipt.MarkYieldedForSteer()
						}
						if latestText == "" {
							latestText = evt.Text
						} else if !strings.Contains(latestText, evt.Text) {
							latestText = latestText + "\n\n" + evt.Text
						}
					} else if latestText == "" || sawToolSinceText || (evt.Step > 0 && latestTextStep > 0 && evt.Step != latestTextStep) {
						latestText = evt.Text
						latestTextStep = evt.Step
						sawToolSinceText = false
					} else {
						latestText = latestText + "\n\n" + evt.Text
					}
				}
				mu.Unlock()
				if parentEmit != nil && req.ParentCallID != "" {
					evt.ParentCallID = req.ParentCallID
					parentEmit(evt)
				}
			case EngineThinkingEnd:
				if parentEmit != nil && req.ParentCallID != "" {
					evt.ParentCallID = req.ParentCallID
					parentEmit(evt)
				}
			case EngineToolRunning, EngineToolCompleted, EngineToolError:
				mu.Lock()
				sawToolSinceText = true
				mu.Unlock()
				if isSubtaskToolMutating(evt.ToolName, evt.Input) {
					mu.Lock()
					childMutated = true
					partial, _ := evt.Metadata["completedMutation"].(bool)
					completedMutation = completedMutation || evt.Kind == EngineToolCompleted || (evt.ToolName == "apply_patch" && partial)
					mu.Unlock()
				}
				if parentEmit != nil && req.ParentCallID != "" {
					evt.ParentCallID = req.ParentCallID
					parentEmit(evt)
				}
			case EngineTurnFinish:
				stepLimit, _ := evt.Metadata["stepLimitReached"].(bool)
				if isTruncatedFinishReason(evt.Finish) || stepLimit {
					mu.Lock()
					if isTruncatedFinishReason(evt.Finish) {
						childTruncated = true
					}
					if stepLimit {
						childStepLimitReached = true
					}
					mu.Unlock()
				}
			case EngineTurnUsage, EngineSummaryUsage:
				if evt.Usage != nil && parentEmit != nil {
					evt.ParentCallID = req.ParentCallID
					parentEmit(evt)
				}
			}
		}),
	}
	if parent.Steer != nil {
		childReq.yieldOnParentSteer = parent.Steer
	} else if parent.yieldOnParentSteer != nil {
		childReq.yieldOnParentSteer = parent.yieldOnParentSteer
	}
	if !childReadOnly {
		childReq.CommandRunner = parent.CommandRunner
		childReq.StreamCommandRunner = parent.StreamCommandRunner
		childReq.BackgroundCommands = parent.BackgroundCommands
		childReq.Diagnostics = parent.Diagnostics
		childReq.CoordinateFileEdit = parent.CoordinateFileEdit
		if receipt != nil {
			parentRecEdit := parent.RecordFileEdit
			childReq.RecordFileEdit = func(paths []string) {
				receipt.RecordEditedPaths(paths)
				if parentRecEdit != nil {
					parentRecEdit(paths)
				}
			}
		} else {
			childReq.RecordFileEdit = parent.RecordFileEdit
		}
	}

	subErr := childEngine.RunTurn(subCtx, childReq)
	if parent.FileRevisions != nil {
		parent.FileRevisions.MergeChildObservations(childRevisions)
	}
	mu.Lock()
	res.Mutated = childMutated
	res.CompletedMutation = completedMutation
	wasTruncated := childTruncated
	stepLimitReached := childStepLimitReached
	summary := strings.TrimSpace(latestText)
	mu.Unlock()
	if parentEmit != nil && req.ParentCallID != "" {
		var errStr string
		if subErr != nil {
			errStr = subErr.Error()
		}
		endMeta := make(map[string]any, len(startMeta)+3)
		for k, v := range startMeta {
			endMeta[k] = v
		}
		endMeta["mutated"] = res.Mutated
		if stepLimitReached {
			endMeta["stepLimitReached"] = true
		}
		var httpErr *llm.StreamHTTPError
		if subErr != nil && errors.As(subErr, &httpErr) && httpErr != nil && httpErr.StatusCode > 0 {
			endMeta["statusCode"] = httpErr.StatusCode
		}
		parentEmit(EngineEvent{
			Kind:         EngineSubtaskEnd,
			ParentCallID: req.ParentCallID,
			ErrorText:    errStr,
			Metadata:     endMeta,
		})
	}

	if subErr != nil {
		if trackFreshWrite {
			reservedReleased = true
			parent.writeSubtaskGuard.Finish(res.Mutated, "")
		}
		if strings.EqualFold(subType, "executor") {
			// The failed run is never saved; resuming the older sticky thread would
			// replay history that lacks this run's work.
			clearLatestSessionExecutor(parent.SessionID)
		}
		errSummary := formatSubtaskFailureSummary(subErr, summary)
		if receipt != nil {
			if block := receipt.FormatReceiptWithTag(receiptTag, receiptAgent, childProv, childModel, resumed != nil); block != "" {
				errSummary = strings.TrimRight(errSummary, "\n") + "\n\n" + block
			}
		}
		res.Summary = errSummary
		return res, subErr
	}
	if summary == "" {
		summary = "(subagent completed with no text output)"
	} else if wasTruncated {
		summary += "\n\n[Note: subagent response reached output token limit and may be truncated]"
	}
	mu.Lock()
	savedCopy := capturedMsgs
	mu.Unlock()
	if saveSessionSubtask(parent.SessionID, savedSubtaskState{
		ID:            subtaskID,
		SubagentType:  subType,
		ReadOnly:      childReadOnly,
		ProviderID:    childProv,
		ModelID:       childModel,
		WorktreeDir:   parent.WorktreeDir,
		Messages:      savedCopy,
		FileRevisions: childRevisions,
	}) {
		res.SubtaskID = subtaskID
	} else if strings.EqualFold(subType, "executor") {
		clearLatestSessionExecutor(parent.SessionID)
	}
	var budgetNotice string
	if trackFreshWrite {
		reservedReleased = true
		budgetNotice = parent.writeSubtaskGuard.Finish(true, res.SubtaskID)
	} else if !childReadOnly && !isOrchExecutor && parent.writeSubtaskGuard != nil && res.SubtaskID != "" {
		parent.writeSubtaskGuard.RecordResumable(res.SubtaskID)
	}
	if receipt != nil {
		if block := receipt.FormatReceiptWithTag(receiptTag, receiptAgent, childProv, childModel, resumed != nil); block != "" {
			summary = strings.TrimRight(summary, "\n") + "\n\n" + block
		}
	}
	if budgetNotice != "" {
		summary = strings.TrimRight(summary, "\n") + "\n\n" + budgetNotice
	}
	res.Summary = summary
	return res, nil
}

func formatSubtaskFailureSummary(subErr error, partialSummary string) string {
	errMsg := ""
	if subErr != nil {
		errMsg = strings.TrimSpace(subErr.Error())
	}
	partial := strings.TrimSpace(partialSummary)
	if errMsg == "" {
		return partial
	}
	if partial == "" {
		return errMsg
	}
	if strings.Contains(partial, errMsg) {
		return partial
	}
	return "Subagent failed: " + errMsg + "\n\nPartial output before failure:\n" + partial
}

func isSubtaskToolMutating(toolName string, input map[string]any) bool {
	lower := strings.ToLower(strings.TrimSpace(toolName))
	switch lower {
	case "", "read", "glob", "grep", "hoxi_code_index", "code_search", "symbol_inspect", "impact_analysis",
		"todoread", "todowrite", "question", "plan_consent", "webfetch", "websearch", "mcp_list_tools", "load_host_tool", "skill", "goal_report", "task":
		return false
	case "bash":
		act, _ := input["action"].(string)
		act = strings.ToLower(strings.TrimSpace(act))
		return act != "output" && act != "list"
	case "hoxi_browser":
		act, _ := input["action"].(string)
		act = strings.ToLower(strings.TrimSpace(act))
		return act != "snapshot" && act != "screenshot" && act != "diagnostics" && act != "wait"
	case "hoxi_computer":
		act, _ := input["action"].(string)
		act = strings.ToLower(strings.TrimSpace(act))
		app, _ := input["app"].(string)
		if act == "status" || act == "apps" {
			return false
		}
		if (act == "state" || act == "screenshot") && strings.TrimSpace(app) == "" {
			return false
		}
		return true
	case "hoxi_tools":
		act, _ := input["action"].(string)
		act = strings.ToLower(strings.TrimSpace(act))
		return act != "discover" && act != "inspect"
	case "hoxi_remote", "hoxi_data":
		act, _ := input["action"].(string)
		switch strings.ToLower(strings.TrimSpace(act)) {
		case "list", "test", "sql_query":
			return false
		case "http_request":
			m, _ := input["method"].(string)
			m = strings.ToUpper(strings.TrimSpace(m))
			return m != "" && m != "GET" && m != "HEAD"
		default:
			return true
		}
	default:
		return true
	}
}

func resolveSubtaskEffort(parentEffort string, readOnly bool) string {
	eff := strings.TrimSpace(parentEffort)
	if !readOnly {
		return eff
	}
	switch strings.ToLower(eff) {
	case "xhigh", "max":
		return "high"
	default:
		return eff
	}
}

// buildSubtaskCacheKey scopes cache/session affinity per (parent session, subagent type)
// so sibling subagents of the same role share the same upstream KV-cache shard and
// relay sticky account (maximizing hit rate on shared tools + static system + AGENTS.md)
// while remaining isolated from the parent conversation and other subagent toolsets.
func buildSubtaskCacheKey(parent TurnRequest, _ SubtaskRequest, subType string) string {
	base := strings.TrimSpace(parent.CacheKey)
	if base == "" {
		base = strings.TrimSpace(parent.SessionID)
	}
	if base == "" {
		return ""
	}
	part := strings.ToLower(strings.TrimSpace(subType))
	if part == "" {
		part = "subagent"
	}
	candidate := base + ":sub:" + part
	if len(candidate) <= 64 {
		return candidate
	}
	sum := sha256.Sum256([]byte(candidate))
	return "hoxi_sub_" + hex.EncodeToString(sum[:24])
}

func buildSubtaskSystemPrompt(spec llm.AgentSpec, readOnly bool, parentSystem string) string {
	base := strings.TrimSpace(spec.Prompt)
	if base == "" {
		if readOnly {
			base = "You are a focused read-only codebase exploration subagent. Use hoxi_code_index, glob, grep, and read in parallel batches, then return a concise factual report citing exact file paths and line numbers."
		} else {
			base = "You are a focused general execution subagent. Complete the delegated subtask accurately, verify your work, and return a concise summary citing modified or inspected file paths."
		}
	}
	out := base
	if inherited := extractInheritedSubtaskConstraints(parentSystem, readOnly); inherited != "" {
		out += "\n\n" + inherited
	}
	return out
}

func (e *Engine) isParallelSafeCall(call ToolCall, parentMode string, agentMap map[string]llm.AgentSpec) bool {
	if call.video != nil {
		return false // serialize approval, decoding and the shared turn budget
	}
	if call.Name != "task" {
		return e.isReadOnlyCall(call.Name)
	}
	if strings.EqualFold(strings.TrimSpace(parentMode), "plan") {
		return true
	}
	var args struct {
		SubagentType string `json:"subagent_type"`
		Agent        string `json:"agent"`
		Resume       string `json:"resume"`
	}
	_ = json.Unmarshal(call.Input, &args)
	// Always serialize resumed subagents to avoid concurrent writes to the same
	// saved transcript or accidental parallel execution of a mutating subagent.
	if strings.TrimSpace(args.Resume) != "" {
		return false
	}
	subType := strings.ToLower(strings.TrimSpace(args.SubagentType))
	if subType == "" {
		subType = strings.ToLower(strings.TrimSpace(args.Agent))
	}
	if subType == "" {
		subType = "explore"
	}
	if spec, ok := agentMap[subType]; ok {
		return spec.ReadOnly
	}
	return subType != "general" && subType != "executor"
}
