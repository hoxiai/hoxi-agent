package agent

import (
	"context"

	"github.com/hoxiai/hoxi-agent/llm"
)

const maxProactiveCompactions = 6

type stepContextState struct {
	msgs                        []Message
	historyLen                  int
	proactiveCompactions        int
	proactiveCompactionFailures int
	maxSteps                    int
}

type stepContextBudgetInput struct {
	drv             ModelDriver
	target          llm.StreamTarget
	req             TurnRequest
	systemPrompt    string
	systemSuffix    string
	fullSystem      string
	toolSpecs       []ToolSpec
	maxOut          int
	compactLimit    int
	thresholds      turnContextThresholds
	tokenTracker    *contextTokenTracker
	loopGuard       *stepLoopGuard
	step            int
	autoScaledSteps bool
	effectiveEffort string
	effectiveFast   bool
	emit            func(EngineEvent)
}

func applyConfigContextTargetOptions(target llm.StreamTarget, cfgDoc map[string]any) llm.StreamTarget {
	if cfgDoc == nil || target.NoLongContextCliff {
		return target
	}
	if v, ok := cfgDoc["no_long_context_cliff"].(bool); ok && v {
		target.NoLongContextCliff = true
		return target
	}
	if exp, ok := cfgDoc["experimental"].(map[string]any); ok {
		if v, ok := exp["no_long_context_cliff"].(bool); ok && v {
			target.NoLongContextCliff = true
		}
	}
	return target
}

// shouldDeferPruneForWarmCache preserves strict append-only history prefixes on
// warm prompt caches (or sessions where prior history mutation collapsed the
// upstream cache). Instead of mutating older tool outputs at triggerTokens and
// repeatedly busting implicit KV caches (such as Gemini/Antigravity), the turn
// stays append-only until hardCapTokens triggers a single cache-reusing
// in-place compaction.
func (e *Engine) shouldDeferPruneForWarmCache(
	msgs []Message,
	fullSystem string,
	toolSpecs []ToolSpec,
	thresholds turnContextThresholds,
	tracker *contextTokenTracker,
	rawContextLimit, historyLen, currentStep, proactiveCompactions, proactiveCompactionFailures int,
) bool {
	if e == nil || !e.defaultCompact || tracker == nil {
		return false
	}
	if rawContextLimit < minProactiveCompactContextLimit ||
		proactiveCompactions >= maxProactiveCompactions ||
		proactiveCompactionFailures >= maxProactiveCompactionFailures {
		return false
	}
	if !tracker.IsPrefixCacheWarm() && !tracker.avoidInPlacePrune {
		return false
	}
	if tracker.EstimateTotalTokens(msgs, fullSystem, toolSpecs) <= thresholds.hardCapTokens {
		return true
	}
	return shouldProactivelyCompactWithBudget(
		msgs,
		fullSystem,
		toolSpecs,
		thresholds,
		tracker,
		rawContextLimit,
		historyLen,
		currentStep,
	)
}

func (e *Engine) manageStepContextBudget(ctx context.Context, in stepContextBudgetInput, state stepContextState) stepContextState {
	prePruneMsgs := state.msgs
	wasCacheWarm := in.tokenTracker.IsPrefixCacheWarm()
	prePruneTokens := in.tokenTracker.EstimateTotalTokens(state.msgs, in.fullSystem, in.toolSpecs)
	deferPrune := e.shouldDeferPruneForWarmCache(
		state.msgs,
		in.fullSystem,
		in.toolSpecs,
		in.thresholds,
		in.tokenTracker,
		in.target.ContextLimit,
		state.historyLen,
		in.step,
		state.proactiveCompactions,
		state.proactiveCompactionFailures,
	)
	var prunedChanged bool
	if !deferPrune {
		state.msgs, prunedChanged = e.applyCompactWithBudget(
			state.msgs,
			in.fullSystem,
			in.req.WorktreeDir,
			in.toolSpecs,
			in.compactLimit,
			in.thresholds,
			in.tokenTracker,
		)
		if prunedChanged {
			in.tokenTracker.RebaseAfterPrune(prePruneMsgs, state.msgs, in.fullSystem, in.toolSpecs)
		}
	}

	if state.proactiveCompactions < maxProactiveCompactions &&
		state.proactiveCompactionFailures < maxProactiveCompactionFailures &&
		shouldProactivelyCompactWithBudget(
			state.msgs,
			in.fullSystem,
			in.toolSpecs,
			in.thresholds,
			in.tokenTracker,
			in.target.ContextLimit,
			state.historyLen,
			in.step,
		) {
		inPlaceMsgs := state.msgs
		inPlaceCacheWarm := in.tokenTracker.IsPrefixCacheWarm()
		inPlaceTokens := in.tokenTracker.EstimateTotalTokens(state.msgs, in.fullSystem, in.toolSpecs)
		// If an emergency prune mutated the prefix but failed to stay under hardCap,
		// prefer the unmodified warm prefix so the summary call still hits cache.
		if prunedChanged && wasCacheWarm && prePruneTokens+minInPlaceCompactionHeadroom < in.target.ContextLimit {
			inPlaceMsgs = prePruneMsgs
			inPlaceCacheWarm = true
			inPlaceTokens = prePruneTokens
		}
		inPlace := &inPlaceCompactionContext{
			Driver:         in.drv,
			Target:         in.target,
			SessionID:      in.req.SessionID,
			CacheKey:       in.req.CacheKey,
			System:         in.systemPrompt,
			SystemSuffix:   in.systemSuffix,
			Tools:          in.toolSpecs,
			Messages:       inPlaceMsgs,
			MaxTokens:      in.maxOut,
			Effort:         in.effectiveEffort,
			FastMode:       in.effectiveFast,
			CacheWarm:      inPlaceCacheWarm,
			MeasuredTokens: inPlaceTokens,
		}
		if compacted, cpInfo, ok := e.compactContextOverflowWithInPlace(
			ctx,
			in.target.ProviderID,
			in.target.ModelID,
			state.msgs,
			state.historyLen,
			in.step,
			inPlace,
			in.emit,
			in.req.WorktreeDir,
		); ok {
			state.proactiveCompactions++
			state.historyLen = 0
			in.tokenTracker.ResetAfterCompaction()
			in.loopGuard.ResetOnCompaction()
			if in.autoScaledSteps {
				state.maxSteps += compactionRecoveryStepBonus(in.step)
			}
			cpInfo.report(in.step, in.req.SubtaskDepth, true, in.emit)
			state.msgs = compacted
			return state
		}
		if ctx.Err() == nil {
			state.proactiveCompactionFailures++
			// If pruning was deferred expecting compaction to reclaim space and
			// compaction failed, fall back to emergency pruning before sending.
			if deferPrune {
				fallbackMsgs, fallbackChanged := e.applyCompactWithBudget(
					state.msgs,
					in.fullSystem,
					in.req.WorktreeDir,
					in.toolSpecs,
					in.compactLimit,
					in.thresholds,
					in.tokenTracker,
				)
				if fallbackChanged {
					in.tokenTracker.RebaseAfterPrune(prePruneMsgs, fallbackMsgs, in.fullSystem, in.toolSpecs)
					state.msgs = fallbackMsgs
				}
			}
		}
	}
	return state
}
