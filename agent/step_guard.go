package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	defaultBuildMaxSteps    = 128
	defaultPlanMaxSteps     = 64
	compactionStepBonusCap  = 16
	identicalReadWarnCount  = 3
	identicalReadBlockCount = 4
	identicalFailBlockCount = 3
)

func resolveEffectiveMaxSteps(requested int, effectiveMode string, subtaskDepth int, cfgDoc map[string]any) (maxSteps int, autoScaled bool) {
	if requested > 0 {
		return requested, false
	}
	if subtaskDepth == 0 && cfgDoc != nil {
		for _, k := range []string{"maxSteps", "max_steps"} {
			if n := configPositiveInt(cfgDoc[k]); n > 0 {
				return n, false
			}
		}
	}
	if subtaskDepth > 0 {
		return subtaskMaxSteps, false
	}
	if strings.EqualFold(strings.TrimSpace(effectiveMode), "plan") {
		return defaultPlanMaxSteps, true
	}
	return defaultBuildMaxSteps, true
}

func configPositiveInt(v any) int {
	switch n := v.(type) {
	case int:
		return n
	case float64:
		return int(n)
	case string:
		i, _ := strconv.Atoi(strings.TrimSpace(n))
		return i
	default:
		return 0
	}
}

func compactionRecoveryStepBonus(currentStep int) int {
	bonus := currentStep / 2
	if bonus < 8 {
		bonus = 8
	}
	if bonus > compactionStepBonusCap {
		bonus = compactionStepBonusCap
	}
	return bonus
}

// stepLoopGuard detects unproductive read-only thrashing (calling the exact
// same read/search tool with identical arguments repeatedly with no intervening
// workspace mutation) and repeated identical failing tool calls so a confused
// model stops burning steps in place.
type stepLoopGuard struct {
	mu                      sync.Mutex
	readsSinceMutation      map[string]int
	failedCallsSinceSuccess map[string]int
}

func newStepLoopGuard() *stepLoopGuard {
	return &stepLoopGuard{
		readsSinceMutation:      make(map[string]int),
		failedCallsSinceSuccess: make(map[string]int),
	}
}

func isLoopGuardedReadTool(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "read", "grep", "glob", "hoxi_code_index", "code_search", "symbol_inspect", "impact_analysis":
		return true
	default:
		return false
	}
}

func isWorkspaceMutatingTool(call ToolCall) bool {
	name := strings.ToLower(strings.TrimSpace(call.Name))
	switch name {
	case "task", "load_host_tool", "todowrite", "todoread", "question", "plan_consent", "skill", "goal_report":
		return false
	case "bash":
		var args struct {
			Action string `json:"action"`
		}
		_ = json.Unmarshal(call.Input, &args)
		act := strings.ToLower(strings.TrimSpace(args.Action))
		return act != "output" && act != "list"
	case "hoxi_computer":
		var args struct {
			Action   string   `json:"action"`
			App      string   `json:"app"`
			MenuPath []string `json:"menuPath"`
		}
		_ = json.Unmarshal(call.Input, &args)
		act := strings.ToLower(strings.TrimSpace(args.Action))
		if act == "status" || act == "apps" || act == "wait" || act == "locate" {
			return false
		}
		if (act == "state" || act == "screenshot") && strings.TrimSpace(args.App) == "" {
			return false
		}
		if act == "menu" && len(args.MenuPath) == 0 {
			return false
		}
		return true
	case "hoxi_browser":
		var args struct {
			Action string `json:"action"`
		}
		_ = json.Unmarshal(call.Input, &args)
		act := strings.ToLower(strings.TrimSpace(args.Action))
		return act != "snapshot" && act != "screenshot" && act != "diagnostics" && act != "wait"
	default:
		return true
	}
}

func canonicalToolSignature(call ToolCall) string {
	name := strings.ToLower(strings.TrimSpace(call.Name))
	raw := strings.TrimSpace(string(call.Input))
	if raw == "" {
		return name + "\x00{}"
	}
	var normalized any
	if json.Unmarshal(call.Input, &normalized) == nil {
		// The Bash timeline label can change between attempts at the same command.
		if args, ok := normalized.(map[string]any); ok && name == "bash" {
			delete(args, "description")
		}
		if b, err := json.Marshal(normalized); err == nil {
			return name + "\x00" + string(b)
		}
	}
	return name + "\x00" + raw
}

func (g *stepLoopGuard) ResetOnCompaction() {
	if g != nil {
		g.mu.Lock()
		clear(g.readsSinceMutation)
		clear(g.failedCallsSinceSuccess)
		g.mu.Unlock()
	}
}

func (g *stepLoopGuard) CheckBeforeExecute(call ToolCall) (blocked bool, msg string) {
	blocked, _, msg = g.CheckBeforeExecuteWithNotice(call)
	return blocked, msg
}

func (g *stepLoopGuard) CheckBeforeExecuteWithNotice(call ToolCall) (blocked bool, warnNotice, blockMsg string) {
	if g == nil {
		return false, "", ""
	}
	key := canonicalToolSignature(call)
	g.mu.Lock()
	failCount := g.failedCallsSinceSuccess[key]
	if failCount >= identicalFailBlockCount {
		g.mu.Unlock()
		return true, "", fmt.Sprintf(
			"[loop guard] Blocked repeated failing %s call (already failed %d consecutive times with identical arguments and no intervening successful workspace change). Inspect the prior error and adjust your arguments or approach.",
			call.Name, failCount,
		)
	}
	if isLoopGuardedReadTool(call.Name) {
		count := g.readsSinceMutation[key] + 1
		g.readsSinceMutation[key] = count
		g.mu.Unlock()
		if count >= identicalReadBlockCount {
			return true, "", fmt.Sprintf(
				"[loop guard] Blocked repeated %s call (#%d with identical arguments and no workspace edits or commands in between). Use the output already in context, read a different offset/file, or proceed with your edit/summary.",
				call.Name, count,
			)
		}
		if count == identicalReadWarnCount {
			return false, fmt.Sprintf(
				"[loop guard notice: identical %s call executed %d times without intervening workspace changes; avoid repeating this exact call]",
				call.Name, count,
			), ""
		}
		return false, "", ""
	}
	g.mu.Unlock()
	return false, "", ""
}

func (g *stepLoopGuard) ObserveStepCalls(calls []ToolCall, results []ToolOutput, isReadOnly func(string) bool) {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	mutated := false
	failedMutationKey := ""
	for i, c := range calls {
		succeeded := i < len(results) && !results[i].IsError
		mutating := !isReadOnly(c.Name) && isWorkspaceMutatingTool(c)
		if i < len(results) && (c.Name == "apply_patch" || strings.EqualFold(strings.TrimSpace(c.Name), "task")) {
			// A partial patch or child edit invalidates reads. The failed call
			// itself still counts toward the identical-failure retry limit.
			changed, _ := results[i].Metadata["completedMutation"].(bool)
			mutated = mutated || changed
			if changed && !succeeded {
				failedMutationKey = canonicalToolSignature(c)
			}
		}
		if mutating {
			if succeeded {
				mutated = true
				delete(g.failedCallsSinceSuccess, canonicalToolSignature(c))
				continue
			}
			if i < len(results) && results[i].IsError {
				g.failedCallsSinceSuccess[canonicalToolSignature(c)]++
			}
			continue
		}
		if isLoopGuardedReadTool(c.Name) && i < len(results) {
			key := canonicalToolSignature(c)
			if succeeded {
				delete(g.failedCallsSinceSuccess, key)
			} else if !strings.HasPrefix(results[i].Output, "[loop guard] Blocked ") {
				if g.readsSinceMutation[key] > 0 {
					g.readsSinceMutation[key]--
				}
				g.failedCallsSinceSuccess[key]++
			}
		} else if !isLoopGuardedReadTool(c.Name) && i < len(results) {
			key := canonicalToolSignature(c)
			if results[i].IsError {
				g.failedCallsSinceSuccess[key]++
			} else {
				delete(g.failedCallsSinceSuccess, key)
			}
		}
	}
	if mutated {
		failures := g.failedCallsSinceSuccess[failedMutationKey]
		clear(g.readsSinceMutation)
		clear(g.failedCallsSinceSuccess)
		if failures > 0 {
			g.failedCallsSinceSuccess[failedMutationKey] = failures
		}
	}
}

func stepBudgetNoticeLead(maxSteps int) int {
	if maxSteps < 8 {
		return 0
	}
	lead := maxSteps / 5
	if lead < 2 {
		lead = 2
	}
	if lead > 8 {
		lead = 8
	}
	return lead
}

func appendToolOutputNotice(base, notice string) string {
	notice = strings.TrimSpace(notice)
	if notice == "" {
		return base
	}
	trimmed := strings.TrimRight(base, "\n")
	if trimmed == "" {
		return notice
	}
	return trimmed + "\n\n" + notice
}

func cloneToolMetaWithNotice(meta map[string]any, notice string) map[string]any {
	notice = strings.TrimSpace(notice)
	if notice == "" {
		return meta
	}
	out := make(map[string]any, len(meta)+1)
	for k, v := range meta {
		out[k] = v
	}
	out["modelOutputNotice"] = notice
	return out
}

func stepBudgetNoticeText(step, maxSteps int) string {
	lead := stepBudgetNoticeLead(maxSteps)
	if lead <= 0 || step != maxSteps-lead {
		return ""
	}
	remaining := maxSteps - step
	return fmt.Sprintf(
		"[step budget notice: %d/%d steps used (%d remaining). Stop broad exploration now; complete edits, run targeted verification, and prepare your concise final summary.]",
		step, maxSteps, remaining,
	)
}

// maybeAppendStepBudgetNotice injects a one-time wind-down hint into the last
// tool output when a turn approaches its step budget, avoiding mid-task abrupt
// tool cutoff without mutating the cached system prompt prefix.
func maybeAppendStepBudgetNotice(step, maxSteps int, results []ToolOutput) {
	if len(results) == 0 {
		return
	}
	notice := stepBudgetNoticeText(step, maxSteps)
	if notice == "" {
		return
	}
	last := len(results) - 1
	results[last].Output = appendToolOutputNotice(results[last].Output, notice)
}

var errFinalizerSteered = errors.New("tool-free finalizer yielded to steering")

// runGracefulFinalizeStep runs one final tool-free synthesis turn when the agent
// exhausts its step budget while still requesting tools, streaming a clean
// progress & handoff summary instead of aborting the turn with an error.
func (e *Engine) runGracefulFinalizeStep(
	ctx context.Context,
	st steerTurnState,
	maxOut int,
	foldUnsignedToolSteps bool,
	emptyReplyRetried *bool,
	nextPartID func(string) string,
	videos *videoTurn,
) ([]ContentBlock, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if e.applyFinalizerSteering(st) {
		return nil, errFinalizerSteered
	}
	drv, target, req, systemPrompt, msgs := *st.drv, *st.target, st.req, *st.systemPrompt, *st.msgs
	stepBudget, emit := st.step, st.emit
	finalMsgs := make([]Message, 0, len(msgs)+1)
	finalMsgs = append(finalMsgs, msgs...)
	finalMsgs = append(finalMsgs, Message{
		Role: RoleUser,
		Content: []ContentBlock{{
			Type: ContentText,
			Text: fmt.Sprintf(
				"[System notice: step budget (%d steps) reached. Tool calls are disabled for this final response. Do NOT output tool calls or pseudo-tool markup. Summarize clearly for the user: (1) changes completed and verified so far, (2) current status of touched files, and (3) exact remaining steps to continue in the next turn.]",
				stepBudget,
			),
		}},
	})
	if foldUnsignedToolSteps && !tailToolExchangeHasSignedThinking(finalMsgs) {
		finalMsgs, _ = recoverMessagesFromThinkingSignatureError(finalMsgs)
	}
	systemSuffix := strings.TrimSpace(req.SystemSuffix)
	if st.systemSuffix != nil {
		systemSuffix = strings.TrimSpace(*st.systemSuffix)
	}
	fullSystem := appendSystemPromptSuffix(systemPrompt, systemSuffix)
	// Preserve warm KV prompt caches under hardCapTokens instead of pruning mid-prefix
	// on the final synthesis step.
	deferPrune := st.tokenTracker != nil &&
		(st.tokenTracker.IsPrefixCacheWarm() || st.tokenTracker.avoidInPlacePrune || st.tokenTracker.awaitingCacheWarmProbe || st.tokenTracker.probeCrossTurnCache) &&
		st.tokenTracker.EstimateTotalTokens(finalMsgs, fullSystem, *st.toolSpecs) <= st.contextThresholds.hardCapTokens
	if !deferPrune {
		finalMsgs, _ = e.applyCompactWithBudget(finalMsgs, fullSystem, req.WorktreeDir, *st.toolSpecs, *st.compactLimit, *st.contextThresholds, st.tokenTracker)
	}
	// Keep the active tool schemas in the prefix with tool_choice="none" so the
	// final summary hits the warm prompt cache instead of triggering a full cold
	// prefill; fall back to Tools=nil only if an upstream proxy rejects tool_choice.
	preserveTools := len(*st.toolSpecs) > 0
	fastMode := st.effectiveFast != nil && *st.effectiveFast
	buildFinalizeReq := func(keepTools bool) (llm.StreamHTTPRequest, error) {
		var tools []ToolSpec
		if keepTools {
			tools = *st.toolSpecs
		}
		return drv.BuildRequest(ModelRequest{
			videos:       videos.forTarget(target),
			SessionID:    req.SessionID,
			CacheKey:     req.CacheKey,
			Target:       target,
			System:       systemPrompt,
			SystemSuffix: systemSuffix,
			Messages:     finalMsgs,
			Tools:        tools,
			DisableTools: keepTools || videos.forTarget(target) != nil,
			MaxTokens:    maxOut,
			Effort:       *st.effectiveEffort,
			FastMode:     fastMode,
		})
	}
	httpReq, err := buildFinalizeReq(preserveTools)
	if err != nil {
		return nil, nil // Preserve the step-limit error if synthesis could not be started.
	}
	step := stepBudget + 1
	retriedWithoutTools := false
	for attempt := 0; ; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		openStarted := time.Now()
		stepStreamCtx, cancelStepStream := context.WithCancel(ctx)
		resp, openErr := e.openTurnStream(stepStreamCtx, httpReq, st.localCodexTurnState)
		headerLatency := time.Since(openStarted)
		if openErr != nil {
			cancelStepStream()
			if preserveTools && !retriedWithoutTools && isUnsupportedToolChoiceError(openErr) {
				retriedWithoutTools = true
				preserveTools = false
				if fallbackReq, fErr := buildFinalizeReq(false); fErr == nil {
					httpReq = fallbackReq
					attempt--
					continue
				}
			}
			if attempt > 0 {
				return nil, emptyReplyRecoveryFailure(ctx, openErr)
			}
			return nil, ctx.Err()
		}
		streamed, parseErr := collectStepStream(stepStreamCtx, cancelStepStream, drv, resp.Body, target, step, nextPartID, emit)
		_ = resp.Body.Close()
		cancelStepStream()
		if parseErr != nil {
			e.reportStreamOutcome(ctx, target, time.Since(openStarted), parseErr)
			if attempt > 0 {
				return nil, emptyReplyRecoveryFailure(ctx, parseErr)
			}
			return nil, ctx.Err()
		}
		if streamed.emptyFinalReply() {
			e.noteEmptyReply(ctx, target, headerLatency, step, streamed, emit)
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if e.applyFinalizerSteering(st) {
				return nil, errFinalizerSteered
			}
			if !*emptyReplyRetried {
				*emptyReplyRetried = true
				continue
			}
			return nil, emptyReplyRecoveryFailure(ctx, nil)
		}
		e.reportStreamOutcome(ctx, target, headerLatency, nil)
		if !streamed.hasReplyText() {
			if attempt > 0 {
				return nil, emptyReplyRecoveryFailure(ctx, fmt.Errorf("model returned no text for the tool-free summary"))
			}
			return nil, ctx.Err()
		}
		return finishGracefulFinalizeStep(streamed, step, emit), nil
	}
}

func (e *Engine) applyFinalizerSteering(st steerTurnState) bool {
	if st.req.SubtaskDepth > 0 && hasPendingSteer(st.req.yieldOnParentSteer) {
		*st.maxSteps = max(*st.maxSteps, st.step+1)
		return true
	}
	return e.applyQueuedClosingSteer(st)
}

func finishGracefulFinalizeStep(streamed stepStreamResult, step int, emit func(EngineEvent)) []ContentBlock {
	outFinish := "stop"
	if isTruncatedFinishReason(streamed.stepFinish) {
		outFinish = "length"
	} else if strings.EqualFold(streamed.stepFinish, "content_filter") {
		outFinish = "content_filter"
	}
	emit(EngineEvent{
		Kind:     EngineTurnFinish,
		Step:     step,
		Finish:   outFinish,
		Metadata: map[string]any{"stepLimitReached": true},
	})
	var finalBlocks []ContentBlock
	for _, b := range streamed.asstBlocks {
		if b.Type == ContentToolUse {
			continue
		}
		finalBlocks = append(finalBlocks, b)
	}
	return finalBlocks
}

func isUnsupportedToolChoiceError(err error) bool {
	if err == nil || isContextOverflowError(err) {
		return false
	}
	var httpErr *llm.StreamHTTPError
	if errors.As(err, &httpErr) && httpErr != nil {
		if httpErr.StatusCode != http.StatusBadRequest && httpErr.StatusCode != http.StatusUnprocessableEntity {
			return false
		}
	}
	lower := strings.ToLower(err.Error())
	return strings.Contains(lower, "tool_choice") || strings.Contains(lower, "toolconfig") || strings.Contains(lower, "tool_config")
}

func appendAssistantBlocks(msgs []Message, blocks []ContentBlock) []Message {
	if len(blocks) == 0 {
		return msgs
	}
	return append(msgs, Message{Role: RoleAssistant, Content: blocks})
}
