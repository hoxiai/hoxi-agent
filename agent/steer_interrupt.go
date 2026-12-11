package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync/atomic"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	subtaskYieldNotice      = "[Subagent yielded early so the main agent can handle new user steering input]"
	steerSkippedToolMessage = "[Skipped: new user steering input received]"
	steerCancelToolMessage  = "[Cancelled: new user steering input received]"
)

func resolveInitialTurnMode(req *TurnRequest, agentMap map[string]llm.AgentSpec) (origMode, effectiveMode, callerSystem string) {
	origMode = strings.TrimSpace(req.Mode)
	if origMode == "" {
		origMode = "build"
	}
	effectiveMode = origMode
	callerSystem = req.System
	if req.SubtaskDepth == 0 {
		if spec, ok := agentMap[strings.ToLower(origMode)]; ok {
			if req.MaxSteps <= 0 && spec.Steps > 0 {
				req.MaxSteps = spec.Steps
			}
			if strings.TrimSpace(req.ModelID) == "" && strings.TrimSpace(spec.Model) != "" {
				if p, m := llm.SplitModelRef(spec.Model); m != "" {
					if p != "" {
						req.ProviderID = p
					}
					req.ModelID = m
				}
			}
			if p := strings.TrimSpace(spec.Prompt); p != "" && !strings.Contains(callerSystem, p) {
				if strings.TrimSpace(callerSystem) == "" {
					callerSystem = p
				} else {
					callerSystem = p + "\n\n" + callerSystem
				}
			}
			if spec.ReadOnly {
				effectiveMode = "plan"
			}
		} else if strings.EqualFold(origMode, "ask") {
			effectiveMode = "plan"
		}
	}
	return origMode, effectiveMode, callerSystem
}

func hasPendingSteer(src SteerSource) bool {
	if src == nil {
		return false
	}
	ws, ok := src.(SteerWaitSource)
	return ok && ws != nil && ws.HasPending()
}

func steerNotifyCh(src SteerSource) <-chan struct{} {
	if src == nil {
		return nil
	}
	ws, ok := src.(SteerWaitSource)
	if !ok || ws == nil {
		return nil
	}
	return ws.NotifyCh()
}

func activeSteerWatchSource(req TurnRequest) SteerSource {
	if req.SubtaskDepth > 0 {
		return req.yieldOnParentSteer
	}
	return req.Steer
}

type readOnlySteerWaitSource struct {
	src SteerSource
}

func (r readOnlySteerWaitSource) Drain() []string { return nil }

func (r readOnlySteerWaitSource) HasPending() bool {
	return hasPendingSteer(r.src)
}

func (r readOnlySteerWaitSource) NotifyCh() <-chan struct{} {
	return steerNotifyCh(r.src)
}

// watchSteerCancel cancels a derived context immediately when user steering
// arrives on src (or is already pending). The returned stop func must always be
// called to guarantee the watcher goroutine exits cleanly.
func watchSteerCancel(ctx context.Context, src SteerSource, cancel context.CancelFunc) (triggered func() bool, stop func()) {
	var fired atomic.Bool
	if cancel == nil || src == nil {
		return func() bool { return false }, func() {}
	}
	if hasPendingSteer(src) {
		fired.Store(true)
		cancel()
		return fired.Load, func() {}
	}
	ch := steerNotifyCh(src)
	if ch == nil {
		return fired.Load, func() {}
	}
	done := make(chan struct{})
	exited := make(chan struct{})
	go func() {
		defer close(exited)
		for {
			select {
			case <-ch:
				if hasPendingSteer(src) {
					fired.Store(true)
					cancel()
					return
				}
				// The pending steer was recalled before cancellation ran;
				// re-arm so a subsequent steer still interrupts immediately.
				ch = steerNotifyCh(src)
				if ch == nil {
					return
				}
			case <-ctx.Done():
				return
			case <-done:
				return
			}
		}
	}()
	return fired.Load, func() {
		close(done)
		<-exited
	}
}

func subtaskYieldText(req TurnRequest) string {
	if strings.Contains(req.System, orchestratorExecutorPrompt) {
		return executorYieldNotice
	}
	return subtaskYieldNotice
}

func isSubtaskYieldNotice(text string) bool {
	return text == executorYieldNotice || text == subtaskYieldNotice
}

// applyMidStreamSteerResult reconciles partial model output after a step stream
// was interrupted mid-flight by new user steering. It drops unexecuted tool_use
// blocks and unsigned/aborted thinking blocks so subsequent API requests stay
// structurally valid across Anthropic, OpenAI, and Gemini.
func applyMidStreamSteerResult(step int, streamed stepStreamResult, msgs []Message, emit func(EngineEvent)) []Message {
	var visibleTextBlocks []ContentBlock
	for _, b := range streamed.asstBlocks {
		if b.Type == ContentText && strings.TrimSpace(b.Text) != "" {
			visibleTextBlocks = append(visibleTextBlocks, b)
		}
	}
	if len(visibleTextBlocks) == 0 {
		discardAbortedThinkingParts(step, streamed.emittedThinkPartIDs, emit)
		return msgs
	}
	return append(msgs, Message{
		Role:    RoleAssistant,
		Content: visibleTextBlocks,
	})
}

// ensureValidTrailingRoleAfterSteerInterrupt prevents sending a conversation
// ending in an assistant prefill message to strict APIs (Anthropic/Gemini) when
// a mid-stream steer cancelled the previous step after partial visible text was
// emitted and the user recalled that steer before the next step drained it.
func ensureValidTrailingRoleAfterSteerInterrupt(msgs []Message) []Message {
	if len(msgs) == 0 || msgs[len(msgs)-1].Role != RoleAssistant {
		return msgs
	}
	return append(msgs, Message{
		Role: RoleUser,
		Content: []ContentBlock{{
			Type: ContentText,
			Text: "[System notice: your previous response was interrupted before completion. Continue your task from where you left off without repeating completed work.]",
		}},
	})
}

func isSteerInterruptibleReadTool(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "webfetch", "websearch":
		return true
	default:
		return false
	}
}

func emitSteerSkippedTool(step int, call ToolCall, partID string, emit func(EngineEvent)) ToolOutput {
	return emitSteerAbortedToolWithNotice(step, call, partID, steerSkippedToolMessage, true, "", emit)
}

func emitSteerSkippedToolWithNotice(step int, call ToolCall, partID, notice string, emit func(EngineEvent)) ToolOutput {
	return emitSteerAbortedToolWithNotice(step, call, partID, steerSkippedToolMessage, true, notice, emit)
}

func emitSteerCancelledTool(step int, call ToolCall, partID string, emit func(EngineEvent)) ToolOutput {
	return emitSteerAbortedToolWithNotice(step, call, partID, steerCancelToolMessage, false, "", emit)
}

func emitSteerCancelledToolWithNotice(step int, call ToolCall, partID, notice string, emit func(EngineEvent)) ToolOutput {
	return emitSteerAbortedToolWithNotice(step, call, partID, steerCancelToolMessage, false, notice, emit)
}

func emitSteerAbortedTool(step int, call ToolCall, partID, msg string, skipped bool, emit func(EngineEvent)) ToolOutput {
	return emitSteerAbortedToolWithNotice(step, call, partID, msg, skipped, "", emit)
}

func emitSteerAbortedToolWithNotice(step int, call ToolCall, partID, msg string, skipped bool, notice string, emit func(EngineEvent)) ToolOutput {
	var inputMap map[string]any
	_ = json.Unmarshal(call.Input, &inputMap)
	meta := map[string]any{
		"outcome":        "cancelled",
		"skippedBySteer": skipped,
	}
	if call.Signature != "" {
		meta["thoughtSignature"] = call.Signature
	}
	if call.BlockOrder > 0 {
		meta["blockOrder"] = call.BlockOrder
	}
	if strings.TrimSpace(notice) != "" {
		meta["modelOutputNotice"] = strings.TrimSpace(notice)
	}
	emit(EngineEvent{
		Kind:      EngineToolError,
		Step:      step,
		PartID:    partID,
		CallID:    call.ID,
		ToolName:  call.Name,
		Title:     call.Name,
		Input:     inputMap,
		ErrorText: msg,
		Metadata:  meta,
	})
	return ToolOutput{
		Title:    call.Name,
		Output:   appendToolOutputNotice(msg, notice),
		IsError:  true,
		Metadata: meta,
	}
}

type steerTurnState struct {
	req                 *TurnRequest
	execReq             *TurnRequest
	origMode            *string
	effectiveMode       *string
	callerSystem        *string
	target              *llm.StreamTarget
	drv                 *ModelDriver
	systemPrompt        *string
	systemSuffix        *string
	toolSpecs           *[]ToolSpec
	compactLimit        *int
	contextThresholds   *turnContextThresholds
	effectiveEffort     *string
	effectiveFast       *bool
	maxSteps            *int
	msgs                *[]Message
	catalog             *hostToolCatalog
	tokenTracker        *contextTokenTracker
	localCodexTurnState *string
	agentMap            map[string]llm.AgentSpec
	cfgDoc              map[string]any
	externalCollab      bool
	step                int
	emit                func(EngineEvent)
}

// applyQueuedClosingSteer checks steering even for drain-only SDK clients when
// the model reaches a no-tools response (including an empty attempt).
func (e *Engine) applyQueuedClosingSteer(st steerTurnState) bool {
	steered := drainSteerMessages(st.req.Steer)
	if len(steered) == 0 {
		return false
	}
	*st.msgs = appendCanonicalMessages(*st.msgs, steered...)
	e.applySteerConfigUpdate(st)
	if st.step == *st.maxSteps {
		*st.maxSteps++
	}
	return true
}

// applySteerConfigUpdate applies live mode, model/provider, and effort updates
// attached to drained user steering without restarting the turn.
func (e *Engine) applySteerConfigUpdate(st steerTurnState) {
	if st.req == nil || st.req.SubtaskDepth > 0 || st.req.Steer == nil {
		return
	}
	if st.execReq != nil && st.execReq.writeSubtaskGuard != nil {
		st.execReq.writeSubtaskGuard.Reset()
	}
	cfgSrc, ok := st.req.Steer.(SteerConfigSource)
	if !ok || cfgSrc == nil {
		return
	}
	newMode, newProvider, newModel, newEffort := cfgSrc.TakeSteerConfig()
	newMode = strings.TrimSpace(newMode)
	newProvider = strings.TrimSpace(newProvider)
	newModel = strings.TrimSpace(newModel)
	newEffort = strings.TrimSpace(newEffort)
	if newMode == "" && newProvider == "" && newModel == "" && newEffort == "" {
		return
	}

	if newEffort != "" {
		if strings.EqualFold(newEffort, "off") || strings.EqualFold(newEffort, "none") {
			*st.effectiveEffort = "none"
		} else {
			*st.effectiveEffort = newEffort
		}
	}

	needRebuildPrompt := false
	needRebuildTools := false

	if !st.externalCollab && newMode != "" && !strings.EqualFold(newMode, *st.origMode) {
		prevOrig := *st.origMode
		prevEff := *st.effectiveMode
		nextEff := newMode
		if spec, ok := st.agentMap[strings.ToLower(prevOrig)]; ok && strings.TrimSpace(spec.Prompt) != "" {
			*st.callerSystem = strings.TrimSpace(strings.Replace(*st.callerSystem, strings.TrimSpace(spec.Prompt), "", 1))
		}
		if spec, ok := st.agentMap[strings.ToLower(newMode)]; ok {
			if p := strings.TrimSpace(spec.Prompt); p != "" && !strings.Contains(*st.callerSystem, p) {
				if strings.TrimSpace(*st.callerSystem) == "" {
					*st.callerSystem = p
				} else {
					*st.callerSystem = p + "\n\n" + *st.callerSystem
				}
			}
			if spec.ReadOnly {
				nextEff = "plan"
			}
		} else if strings.EqualFold(newMode, "ask") {
			nextEff = "plan"
		}
		*st.origMode = newMode
		*st.effectiveMode = nextEff
		st.execReq.Mode = nextEff
		st.catalog.configureTaskPolicy(*st.origMode, st.agentMap, st.cfgDoc)
		if isOrchestratorActive(*st.req) {
			st.catalog.configureOrchestrator(true, *st.effectiveMode)
		}
		if strings.EqualFold(nextEff, "build") && !strings.EqualFold(prevEff, "build") {
			buildMaxSteps, _ := resolveEffectiveMaxSteps(st.req.MaxSteps, "build", st.req.SubtaskDepth, st.cfgDoc)
			if st.step+buildMaxSteps > *st.maxSteps {
				*st.maxSteps = st.step + buildMaxSteps
			}
		}
		needRebuildPrompt = true
		needRebuildTools = true
		st.emit(EngineEvent{
			Kind: EngineModePromoted,
			Step: st.step,
			Text: nextEff,
			Metadata: map[string]any{
				"from": prevEff,
				"to":   nextEff,
			},
		})
	}

	if newModel != "" {
		nextProvider := newProvider
		if nextProvider == "" {
			nextProvider = st.target.ProviderID
		}
		if !strings.EqualFold(nextProvider, st.target.ProviderID) || !strings.EqualFold(newModel, st.target.ModelID) {
			resolved := e.stream.ResolveStreamTarget(nextProvider, newModel)
			if resolved.HasEndpoint {
				if nextDrv, err := e.drivers.Create(resolved.Protocol); err == nil {
					prevTarget := *st.target
					modelChanged := !strings.EqualFold(resolved.ProviderID, prevTarget.ProviderID) ||
						resolved.Protocol != prevTarget.Protocol ||
						!strings.EqualFold(resolved.ModelID, prevTarget.ModelID)
					*st.target = applyConfigContextTargetOptions(resolved, st.cfgDoc)
					if st.tokenTracker != nil {
						st.tokenTracker.preserveSignedThinking = st.target.Protocol == llm.ProtocolOpenAIResponses
					}
					if st.localCodexTurnState != nil {
						*st.localCodexTurnState = ""
					}
					*st.drv = nextDrv
					st.req.ProviderID = nextProvider
					st.req.ModelID = newModel
					st.execReq.ProviderID = nextProvider
					st.execReq.ModelID = newModel
					*st.contextThresholds = resolveTurnContextThresholds(*st.target)
					if *st.effectiveFast {
						if _, blocked := e.noFastMode.Load(fastModeMemoKey(*st.target)); blocked {
							*st.effectiveFast = false
						}
					}
					if modelChanged {
						*st.msgs = stripThinkingBlocksForModelSwitch(*st.msgs)
					}
					st.catalog.configureModelTools(*st.target, *st.msgs, st.cfgDoc)
					needRebuildPrompt = true
					needRebuildTools = true
				}
			}
		}
	}

	if needRebuildPrompt {
		rebuilt, dynamicTail, _ := e.assembleSystemPromptParts(*st.req, *st.callerSystem, (*st.drv).SystemPromptPatch(), *st.effectiveMode, st.cfgDoc, *st.target)
		if isOrchestratorActive(*st.req) {
			rebuilt = appendSystemPromptSuffix(rebuilt, orchestratorProtocolGuidance)
		}
		*st.systemPrompt = rebuilt
		if st.systemSuffix != nil {
			*st.systemSuffix = appendSystemPromptSuffix(dynamicTail, st.req.SystemSuffix)
		}
	}
	if needRebuildTools {
		*st.toolSpecs = st.catalog.specs(e.registry, *st.effectiveMode, st.req.SubtaskDepth)
		*st.compactLimit = effectiveCompactContextLimit(st.target.ContextLimit, *st.toolSpecs)
		st.tokenTracker.InvalidateAnchor(true)
	}
}

func (e *Engine) promoteTurnModeToBuild(st steerTurnState) {
	prevMode := *st.effectiveMode
	*st.effectiveMode = "build"
	*st.origMode = "build"
	st.execReq.Mode = "build"
	if spec, ok := st.agentMap["plan"]; ok && strings.TrimSpace(spec.Prompt) != "" {
		*st.callerSystem = strings.TrimSpace(strings.Replace(*st.callerSystem, strings.TrimSpace(spec.Prompt), "", 1))
	}
	rebuilt, dynamicTail, _ := e.assembleSystemPromptParts(*st.req, *st.callerSystem, (*st.drv).SystemPromptPatch(), *st.effectiveMode, st.cfgDoc, *st.target)
	st.catalog.configureTaskPolicy(*st.origMode, st.agentMap, st.cfgDoc)
	if isOrchestratorActive(*st.req) {
		st.catalog.configureOrchestrator(true, *st.effectiveMode)
		rebuilt = appendSystemPromptSuffix(rebuilt, orchestratorProtocolGuidance)
	}
	*st.systemPrompt = rebuilt
	if st.systemSuffix != nil {
		*st.systemSuffix = appendSystemPromptSuffix(dynamicTail, st.req.SystemSuffix)
	}
	buildMaxSteps, _ := resolveEffectiveMaxSteps(st.req.MaxSteps, "build", st.req.SubtaskDepth, st.cfgDoc)
	if st.step+buildMaxSteps > *st.maxSteps {
		*st.maxSteps = st.step + buildMaxSteps
	}
	st.emit(EngineEvent{
		Kind: EngineModePromoted,
		Step: st.step,
		Text: "build",
		Metadata: map[string]any{
			"from": prevMode,
			"to":   "build",
		},
	})
	*st.toolSpecs = st.catalog.specs(e.registry, *st.effectiveMode, st.req.SubtaskDepth)
	*st.compactLimit = effectiveCompactContextLimit(st.target.ContextLimit, *st.toolSpecs)
	st.tokenTracker.InvalidateAnchor(true)
}

func stripThinkingBlocksForModelSwitch(msgs []Message) []Message {
	changed := false
	for _, m := range msgs {
		if m.Role != RoleAssistant {
			continue
		}
		for _, b := range m.Content {
			if b.Type == ContentThinking || b.Phase != "" || (b.Type == ContentToolUse && b.Signature != "") {
				changed = true
				break
			}
		}
		if changed {
			break
		}
	}
	if !changed {
		return msgs
	}
	out := make([]Message, 0, len(msgs))
	for _, m := range msgs {
		if m.Role != RoleAssistant {
			out = append(out, m)
			continue
		}
		kept := make([]ContentBlock, 0, len(m.Content))
		for _, b := range m.Content {
			if b.Type == ContentThinking {
				continue
			}
			b.Phase = ""
			if b.Type == ContentToolUse {
				b.Signature = ""
			}
			kept = append(kept, b)
		}
		if len(kept) > 0 {
			out = append(out, Message{Role: m.Role, Content: kept})
		}
	}
	return out
}
