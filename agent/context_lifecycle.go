package agent

import (
	"context"
	"regexp"
	"strings"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

var (
	openAI272KCliffModelRe = regexp.MustCompile(`(?i)(?:^|[/:_-])gpt-5\.4(?:-pro)?(?:$|-\d{4}-\d\d-\d\d$)`)
	geminiCliffVersionRe   = regexp.MustCompile(`(?i)gemini-(?:2\.5|(?:[3-9]|[1-9]\d+)(?:$|[._:-]))`)
)

// hasLongContextPricingCliff reports whether modelID belongs to a model family
// that typically applies a 2x long-context pricing cliff above 200K tokens.
func hasLongContextPricingCliff(modelID string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelID))
	if lower == "" {
		return false
	}
	return strings.Contains(lower, "claude") || geminiCliffVersionRe.MatchString(lower)
}

// hasOpenAI272KPricingCliff reports whether modelID is a 1M-window GPT-5.4 tier
// subject to OpenAI's 2x input / 1.5x output pricing cliff above 272K tokens
// (excluding 400K flat-pricing codex/mini/nano variants).
func hasOpenAI272KPricingCliff(modelID string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelID))
	if lower == "" {
		return false
	}
	return openAI272KCliffModelRe.MatchString(lower)
}

const maxProactiveCompactions = 6

type stepContextState struct {
	msgs                        []Message
	historyLen                  int
	proactiveCompactions        int
	proactiveCompactionFailures int
	maxSteps                    int
}

type stepContextBudgetInput struct {
	compaction      *turnCompaction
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
	turnState       *string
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

// observeCacheWarmth updates warm-cache state and tracks a one-step probe after
// a cold step (CacheRead=0, CacheWrite=0) on large prefixes. Implicit-caching
// providers (Gemini, OpenAI, DeepSeek) always return CacheRead=0 on a cold
// Step 1 while populating their KV cache; deferring in-place pruning for one
// probe step lets Step 2 hit the freshly warmed prefix, while a second
// consecutive zero-cache step confirms the endpoint is uncached and enables
// normal pruning from Step 3 onward.
func (t *contextTokenTracker) observeCacheWarmth(u TokenUsage, promptTokens int) {
	if t == nil {
		return
	}
	if u.CacheRead > 0 || u.CacheWrite > 0 {
		t.prefixCacheWarm = true
		t.awaitingCacheWarmProbe = false
		t.confirmedColdRelay = false
		return
	}
	t.prefixCacheWarm = false
	if t.awaitingCacheWarmProbe {
		t.awaitingCacheWarmProbe = false
		t.confirmedColdRelay = true
		return
	}
	if !t.confirmedColdRelay && promptTokens >= minCacheDropBaselineTokens {
		t.awaitingCacheWarmProbe = true
	}
}

func prefixHashesMatch(prev, cur [][32]byte) bool {
	if len(prev) == 0 || len(cur) < len(prev) {
		return false
	}
	for i := range prev {
		if prev[i] != cur[i] {
			return false
		}
	}
	return true
}

// shouldProbeCrossTurnCache reports whether a follow-up turn's Step 1 should
// defer in-place pruning (while within hardCapTokens) so it can probe whether
// an extended upstream KV cache (e.g. >5m OpenAI prompt cache) or a shared
// leading prefix (when only tail messages changed) still hits cache.
func shouldProbeCrossTurnCache(snap turnContextSnapshot, prev, cur prefixFingerprint) bool {
	if snap.confirmedColdRelay || snap.prunedInTurn {
		return false
	}
	if !snap.prefixCacheWarm && snap.lastUsage.CacheRead <= 0 && snap.lastUsage.CacheWrite <= 0 {
		return false
	}
	if cur.cacheKeyHash != prev.cacheKeyHash || cur.systemHash != prev.systemHash || cur.toolsHash != prev.toolsHash {
		return false
	}
	return len(prev.msgHashes) > 0 && len(cur.msgHashes) > 0 && prev.msgHashes[0] == cur.msgHashes[0]
}

func (t *contextTokenTracker) seedTurnContext(
	hasPriorSnap bool,
	priorSnap turnContextSnapshot,
	now time.Time,
	cacheKey, fullSystem, worktreeDir string,
	toolSpecs []ToolSpec,
	thresholds turnContextThresholds,
	msgs []Message,
	hasHistory bool,
) []Message {
	if hasPriorSnap {
		return t.SeedFromPriorTurnWithPrune(priorSnap, now, cacheKey, fullSystem, worktreeDir, toolSpecs, thresholds, msgs)
	}
	// After a process restart or when resuming an existing long session from
	// disk, the in-memory snapshot cache is empty even though an upstream
	// extended prompt cache may still be warm. Defer in-place pruning for Step 1
	// while within hardCapTokens so the first request can probe that cache.
	if hasHistory && t != nil {
		t.probeCrossTurnCache = true
	}
	return msgs
}

// shouldDeferPruneForWarmCache preserves strict append-only history prefixes on
// warm prompt caches (or sessions where prior history mutation collapsed the
// upstream cache, or a single Step 1 / cold-start probe step while waiting to
// confirm upstream KV-cache hits). Instead of mutating older tool outputs at
// triggerTokens and repeatedly busting implicit KV caches (such as
// Gemini/Antigravity or >5m OpenAI extended caches), the turn stays append-only
// until hardCapTokens triggers a single cache-reusing in-place compaction.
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
	withinHardCap := tracker.EstimateTotalTokens(msgs, fullSystem, toolSpecs) <= thresholds.hardCapTokens
	if !tracker.IsPrefixCacheWarm() && !tracker.avoidInPlacePrune {
		return (tracker.awaitingCacheWarmProbe || tracker.probeCrossTurnCache) && withinHardCap
	}
	if withinHardCap {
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
	} else if e.defaultCompact {
		// Warm-cache deferral skips text tool-result pruning, but must still
		// enforce ephemeral screenshot / generated-image hysteresis (4->2 / 6->2)
		// so long browser/desktop loops do not pile up unbounded base64 images
		// and diverge from cross-turn history replay pruning.
		mediaPruned := pruneStaleToolScreenshots(sanitizeMessagesUTF8(state.msgs))
		if messagesSliceMutated(state.msgs, mediaPruned) {
			preserve := in.tokenTracker != nil && in.tokenTracker.preserveSignedThinking
			state.msgs = stripPrefixInvalidatedHistoricalThinkingWithPolicy(state.msgs, mediaPruned, preserve)
			prunedChanged = true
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
			TurnState:      in.turnState,
		}
		if compacted, cpInfo, ok := in.compaction.compact(
			ctx,
			in.target.ProviderID,
			in.target.ModelID,
			state.msgs,
			state.historyLen,
			in.step,
			inPlace,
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
		// Steering is a control boundary, not a failed provider. Let the loop
		// drain it before attempting compaction against the updated request.
		if ctx.Err() == nil && !hasPendingSteer(in.compaction.steer) {
			state.proactiveCompactionFailures++
			// If pruning was deferred expecting compaction to reclaim space and
			// compaction failed, fall back to emergency pruning before sending.
			if deferPrune {
				beforeFallback := state.msgs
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
					in.tokenTracker.RebaseAfterPrune(beforeFallback, fallbackMsgs, in.fullSystem, in.toolSpecs)
					state.msgs = fallbackMsgs
				}
			}
		}
	}
	return state
}
