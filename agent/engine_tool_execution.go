package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/hoxiai/hoxi-agent/llm"
)

func newPartIDSource() func(string) string {
	var seq atomic.Uint64
	return func(prefix string) string { return fmt.Sprintf("%s_%d", prefix, seq.Add(1)) }
}

// disambiguateToolCallIDs ensures every tool call emitted in the current step
// has a session-unique ID (never colliding with prior history or an earlier
// call in the same parallel batch). Some OpenAI-compatible gateways and open
// models reuse call IDs like "call_0" across steps, which otherwise triggers
// upstream 400s or mis-associates historical tool results on replay.
func disambiguateToolCallIDs(history []Message, asstBlocks []ContentBlock, calls []ToolCall) ([]ContentBlock, []ToolCall) {
	if len(calls) == 0 {
		return asstBlocks, calls
	}
	used := make(map[string]bool, len(calls)+16)
	for _, m := range history {
		for _, b := range m.Content {
			switch b.Type {
			case ContentToolUse:
				if b.ID != "" {
					used[b.ID] = true
				}
			case ContentToolResult:
				if b.ToolUseID != "" {
					used[b.ToolUseID] = true
				}
			}
		}
	}
	var outCalls []ToolCall
	var outBlocks []ContentBlock
	toolBlockPositions := make([]int, 0, len(calls))
	for bi, b := range asstBlocks {
		if b.Type == ContentToolUse {
			toolBlockPositions = append(toolBlockPositions, bi)
		}
	}
	for i, c := range calls {
		id := c.ID
		if !used[id] {
			if id != "" {
				used[id] = true
			}
			continue
		}
		if outCalls == nil {
			outCalls = append([]ToolCall(nil), calls...)
			outBlocks = append([]ContentBlock(nil), asstBlocks...)
		}
		nextID := ""
		for suffix := 2; ; suffix++ {
			cand := fmt.Sprintf("%s__%d", id, suffix)
			if !used[cand] {
				nextID = cand
				break
			}
		}
		used[nextID] = true
		outCalls[i].ID = nextID
		if i < len(toolBlockPositions) {
			outBlocks[toolBlockPositions[i]].ID = nextID
		}
	}
	if outCalls == nil {
		return asstBlocks, calls
	}
	return outBlocks, outCalls
}

func (e *Engine) executeToolCalls(
	ctx context.Context,
	req TurnRequest,
	origMode string,
	agentMap map[string]llm.AgentSpec,
	cfgDoc map[string]any,
	rulesTracker *SubdirRuleTracker,
	visibleMsgs []Message,
	step int,
	calls []ToolCall,
	stepBudgetNotice string,
	loopGuard *stepLoopGuard,
	nextPartID func(string) string,
	emit func(EngineEvent),
) []ToolOutput {
	var wireInput map[string]string
	for i, original := range calls {
		if real, ok := resolveHostProxy(original); ok && !strings.EqualFold(req.Mode, "plan") {
			if wireInput == nil {
				calls = append([]ToolCall(nil), calls...)
				wireInput = make(map[string]string)
			}
			calls[i] = real
			wireInput[real.ID] = string(original.Input)
		}
	}
	if len(wireInput) > 0 {
		sink := emit
		emit = func(evt EngineEvent) {
			if raw, ok := wireInput[evt.CallID]; ok {
				meta := make(map[string]any, len(evt.Metadata)+1)
				for k, v := range evt.Metadata {
					meta[k] = v
				}
				meta["hostProxyInput"] = raw
				evt.Metadata = meta
			}
			sink(evt)
		}
	}
	results := make([]ToolOutput, len(calls))
	partIDs := make([]string, len(calls))
	tc := ToolContext{
		allowedHostTools:        req.allowedHostTools,
		relaxedScreenshotBudget: req.relaxedScreenshotBudget,
		disablePlanConsent:      req.disablePlanConsent,
		commandLogs:             req.commandLogs,
		SessionID:               req.SessionID,
		WorktreeDir:             req.WorktreeDir,
		Mode:                    req.Mode,
		SubtaskDepth:            req.SubtaskDepth,
		OrchestratorOnly:        isOrchestratorActive(req) && !strings.EqualFold(strings.TrimSpace(req.Mode), "plan"),
		VisibleMessages:         visibleMsgs,
		RulesTracker:            rulesTracker,
		FileRevisions:           req.FileRevisions,
		CoordinateFileEdit:      req.CoordinateFileEdit,
		RecordFileEdit:          req.RecordFileEdit,
		RunCommand:              req.CommandRunner,
		StreamRunCommand:        req.StreamCommandRunner,
		BackgroundCommands:      req.BackgroundCommands,
		Diagnostics:             req.Diagnostics,
		RepoMap:                 req.RepoMap,
		CodeSearch:              req.CodeSearch,
		SymbolInspect:           req.SymbolInspect,
		ImpactInspect:           req.ImpactInspect,
		AskQuestion:             req.AskQuestion,
		MCPConfig:               req.MCPConfig,
		projectConfig:           req.projectConfig,
		effectiveConfig:         req.effectiveConfig,
		HostInvoke:              req.HostInvoke,
	}
	watchSrc := activeSteerWatchSource(req)
	if req.SubtaskDepth == 0 {
		tc.Steer = req.Steer
		parentReq := req
		parentReq.Mode = origMode
		_, tc.taskPermissionInRunner = e.registry.(*BuiltinToolRegistry)
		tc.RunSubtask = func(subCtx context.Context, subReq SubtaskRequest) (SubtaskResult, error) {
			return e.runSubtask(subCtx, parentReq, req.Mode, agentMap, cfgDoc, subReq, emit)
		}
	} else if watchSrc != nil {
		tc.Steer = readOnlySteerWaitSource{src: watchSrc}
	}

	for i, c := range calls {
		partIDs[i] = nextPartID("tool")
		var inputMap map[string]any
		_ = json.Unmarshal(c.Input, &inputMap)
		var meta map[string]any
		if c.Signature != "" || c.BlockOrder > 0 {
			meta = map[string]any{}
			if c.Signature != "" {
				meta["thoughtSignature"] = c.Signature
			}
			if c.BlockOrder > 0 {
				meta["blockOrder"] = c.BlockOrder
			}
		}
		emit(EngineEvent{
			Kind:     EngineToolPending,
			Step:     step,
			PartID:   partIDs[i],
			CallID:   c.ID,
			ToolName: c.Name,
			Title:    initialToolEventTitle(c.Name, inputMap),
			Input:    inputMap,
			Metadata: meta,
		})
	}

	trailingNoticeFor := func(idx int) string {
		if idx == len(calls)-1 {
			return stepBudgetNotice
		}
		return ""
	}
	// Partition consecutive parallel-safe calls for concurrent fan-out; run mutating tools/subagents serially.
	i := 0
	for i < len(calls) {
		if ctx.Err() != nil {
			for k := i; k < len(calls); k++ {
				results[k] = ToolOutput{Title: calls[k].Name, Output: appendToolOutputNotice(ctx.Err().Error(), trailingNoticeFor(k)), IsError: true}
			}
			break
		}
		if hasPendingSteer(watchSrc) {
			for k := i; k < len(calls); k++ {
				results[k] = emitSteerSkippedToolWithNotice(step, calls[k], partIDs[k], trailingNoticeFor(k), emit)
			}
			break
		}
		if e.isParallelSafeCall(calls[i], req.Mode, agentMap) {
			j := i
			for j < len(calls) && e.isParallelSafeCall(calls[j], req.Mode, agentMap) {
				j++
			}
			var wg sync.WaitGroup
			for k := i; k < j; k++ {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					results[idx] = e.runSingleTool(ctx, tc, step, calls[idx], partIDs[idx], trailingNoticeFor(idx), loopGuard, req.PermissionHook, emit)
				}(k)
			}
			wg.Wait()
			loopGuard.ObserveStepCalls(calls[i:j], results[i:j], e.isReadOnlyCall)
			i = j
			continue
		}
		results[i] = e.runSingleTool(ctx, tc, step, calls[i], partIDs[i], trailingNoticeFor(i), loopGuard, req.PermissionHook, emit)
		loopGuard.ObserveStepCalls(calls[i:i+1], results[i:i+1], e.isReadOnlyCall)
		i++
	}
	return results
}

func (e *Engine) isReadOnlyCall(name string) bool {
	t, ok := e.registry.Get(name)
	return ok && t.IsReadOnly()
}

func (e *Engine) runSingleTool(
	ctx context.Context,
	tc ToolContext,
	step int,
	call ToolCall,
	partID string,
	trailingNotice string,
	loopGuard *stepLoopGuard,
	permHook PermissionHook,
	emit func(EngineEvent),
) ToolOutput {
	callTC := tc
	callTC.CallID = call.ID
	var inputMap map[string]any
	_ = json.Unmarshal(call.Input, &inputMap)
	var baseMeta map[string]any
	if call.Signature != "" || call.BlockOrder > 0 {
		baseMeta = map[string]any{}
		if call.Signature != "" {
			baseMeta["thoughtSignature"] = call.Signature
		}
		if call.BlockOrder > 0 {
			baseMeta["blockOrder"] = call.BlockOrder
		}
	}
	initialTitle := initialToolEventTitle(call.Name, inputMap)
	callTC.OnToolOutput = func(partial string) {
		if strings.TrimSpace(partial) == "" {
			return
		}
		meta := make(map[string]any, len(baseMeta)+1)
		for k, v := range baseMeta {
			meta[k] = v
		}
		meta["output"] = stripTerminalControlNoise(partial)
		emit(EngineEvent{
			Kind:     EngineToolRunning,
			Step:     step,
			PartID:   partID,
			CallID:   call.ID,
			ToolName: call.Name,
			Title:    initialTitle,
			Input:    inputMap,
			Metadata: meta,
		})
	}
	emit(EngineEvent{
		Kind:     EngineToolRunning,
		Step:     step,
		PartID:   partID,
		CallID:   call.ID,
		ToolName: call.Name,
		Title:    initialTitle,
		Input:    inputMap,
		Metadata: baseMeta,
	})
	blocked, warnNotice, blockMsg := loopGuard.CheckBeforeExecuteWithNotice(call)
	if blocked {
		blockMeta := baseMeta
		if trailingNotice != "" {
			blockMeta = cloneToolMetaWithNotice(baseMeta, trailingNotice)
		}
		emit(EngineEvent{
			Kind:      EngineToolError,
			Step:      step,
			PartID:    partID,
			CallID:    call.ID,
			ToolName:  call.Name,
			Title:     call.Name,
			Input:     inputMap,
			ErrorText: blockMsg,
			Metadata:  blockMeta,
		})
		return ToolOutput{Title: call.Name, Output: appendToolOutputNotice(blockMsg, trailingNotice), IsError: true, Metadata: blockMeta}
	}
	toolCtx := ctx
	var (
		steerFired func() bool
		stopWatch  func()
		cancelTool context.CancelFunc
	)
	if (call.video != nil || isSteerInterruptibleReadTool(call.Name)) && tc.Steer != nil {
		toolCtx, cancelTool = context.WithCancel(ctx)
		steerFired, stopWatch = watchSteerCancel(toolCtx, tc.Steer, cancelTool)
	}
	var out ToolOutput
	var err error
	if call.video != nil {
		out, err = call.video.execute(toolCtx, callTC, call, permHook)
	} else if !callTC.permitsHostCall(call) {
		err = fmt.Errorf("host tool unavailable in this turn")
	} else {
		out, err = e.registry.Execute(toolCtx, callTC, call, permHook)
	}
	if stopWatch != nil {
		stopWatch()
	}
	if cancelTool != nil {
		cancelTool()
	}
	if err != nil && ctx.Err() == nil && steerFired != nil && (steerFired() || hasPendingSteer(tc.Steer)) {
		return emitSteerCancelledToolWithNotice(step, call, partID, trailingNotice, emit)
	}
	if isEphemeralScreenshotTool(call.Name) {
		trigger := maxLiveToolScreenshots
		if tc.relaxedScreenshotBudget {
			trigger = relaxedLiveToolScreenshots
		}
		for i := range out.Media {
			if strings.HasPrefix(out.Media[i].MimeType, "image/") {
				out.Media[i].ScreenshotTrigger = trigger
			}
		}
	}
	mergedMeta := out.Metadata
	if call.Signature != "" || call.BlockOrder > 0 {
		mergedMeta = make(map[string]any, len(out.Metadata)+2)
		for k, v := range out.Metadata {
			mergedMeta[k] = v
		}
		if call.Signature != "" {
			mergedMeta["thoughtSignature"] = call.Signature
		}
		if call.BlockOrder > 0 {
			mergedMeta["blockOrder"] = call.BlockOrder
		}
	}
	if err != nil || out.IsError {
		out.IsError = true
		errText := out.Output
		if errText == "" && err != nil {
			errText = err.Error()
			out.Output = errText
		}
		if trailingNotice != "" {
			mergedMeta = cloneToolMetaWithNotice(mergedMeta, trailingNotice)
			out.Output = appendToolOutputNotice(out.Output, trailingNotice)
		}
		errTitle := out.Title
		if errTitle == "" || strings.EqualFold(errTitle, call.Name) {
			if initialTitle != "" {
				errTitle = initialTitle
			}
		}
		emit(EngineEvent{
			Kind:      EngineToolError,
			Step:      step,
			PartID:    partID,
			CallID:    call.ID,
			ToolName:  call.Name,
			Title:     errTitle,
			Input:     inputMap,
			ErrorText: errText,
			Metadata:  mergedMeta,
			Media:     out.Media,
		})
		return out
	}
	modelNotice := appendToolOutputNotice(warnNotice, trailingNotice)
	if modelNotice != "" {
		mergedMeta = cloneToolMetaWithNotice(mergedMeta, modelNotice)
	}
	doneTitle := out.Title
	if doneTitle == "" || strings.EqualFold(doneTitle, call.Name) {
		if initialTitle != "" {
			doneTitle = initialTitle
		}
	}
	emit(EngineEvent{
		Kind:     EngineToolCompleted,
		Step:     step,
		PartID:   partID,
		CallID:   call.ID,
		ToolName: call.Name,
		Title:    doneTitle,
		Input:    inputMap,
		Text:     out.Output,
		Metadata: mergedMeta,
		Media:    out.Media,
	})
	if modelNotice != "" {
		out.Output = appendToolOutputNotice(out.Output, modelNotice)
	}
	return out
}

func initialToolEventTitle(toolName string, input map[string]any) string {
	if len(input) == 0 {
		return ""
	}
	switch strings.ToLower(strings.TrimSpace(toolName)) {
	case "mcp_call_tool", "mcp_list_tools":
		srv, _ := input["server"].(string)
		tn, _ := input["tool"].(string)
		srv = strings.TrimSpace(srv)
		tn = strings.TrimSpace(tn)
		if srv != "" && tn != "" {
			return srv + ":" + tn
		}
		if tn != "" {
			return tn
		}
		return srv
	default:
		return ""
	}
}
