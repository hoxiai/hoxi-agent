package agent

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	subtaskMaxSteps                = 12
	defaultMaxConcurrentSubtasks   = 6
	maxStepTransientRetries        = 2
	maxReactiveOverflowCompactions = 2
	// A failed proactive attempt already paid for an in-place summary and a
	// chunked fallback; later steps rely on reactive overflow compaction.
	maxProactiveCompactionFailures = 1
)

var defaultStepRetryDelays = []time.Duration{
	250 * time.Millisecond,
	750 * time.Millisecond,
}

// TurnRequest configures a single agentic turn (potentially multi-step tool loop).
type TurnRequest struct {
	allowedHostTools        hostToolScope
	workflowGuidance        string
	relaxedScreenshotBudget bool
	commandLogs             *turnCommandLogs
	writeSubtaskGuard       *writeSubtaskRelayGuard
	subtaskTransport        subtaskTransportResolver
	SessionID               string
	CacheKey                string
	WorktreeDir             string
	Mode                    string
	ProviderID              string
	ModelID                 string
	Effort                  string
	GoalActive              bool
	FastMode                bool
	CodeIndexLSP            bool
	Orchestrator            *OrchestratorConfig
	yieldOnParentSteer      SteerSource
	System                  string
	SystemSuffix            string
	RawSystemPrompt         bool
	DisableProjectConfig    bool
	History                 []Message
	UserPrompt              string
	UserBlocks              []ContentBlock
	MaxSteps                int
	SubtaskDepth            int
	FileRevisions           *FileRevisionTracker
	CoordinateFileEdit      FileEditCoordinatorHook
	RecordFileEdit          FileEditRecordedHook
	Steer                   SteerSource
	PermissionHook          PermissionHook
	CommandRunner           CommandRunner
	StreamCommandRunner     StreamingCommandRunner
	BackgroundCommands      BackgroundCommandManager
	Diagnostics             DiagnosticHook
	RepoMap                 RepoMapHook
	CodeSearch              CodeSearchHook
	SymbolInspect           SymbolInspectHook
	ImpactInspect           ImpactInspectHook
	AskQuestion             QuestionAsker
	disablePlanConsent      bool
	MCPConfig               MCPConfigSource
	projectConfig           map[string]any
	effectiveConfig         map[string]any
	// OnFinalMessages receives the canonical history for a subsequent turn.
	OnFinalMessages func([]Message)
	HostInvoke      HostInvokeHook
	Sink            EventSink
}

// Engine runs an in-process agentic loop using injected factories and hooks.
type Engine struct {
	stream               llm.StreamClient
	drivers              DriverFactory
	registry             ToolRegistry
	compact              CompactFunc
	defaultCompact       bool
	customSystemPrompt   bool
	includeEnvironment   bool
	disableProjectConfig bool
	onDiagnostic         func(DiagnosticEntry)
	retryDelay           []time.Duration
	retryBudget          time.Duration
	customRetry          bool
	nowFn                func() time.Time
	noFastMode           sync.Map
	compat               targetCompatMemo
	turnContextMu        sync.Mutex
	turnContextMap       map[string]turnContextSnapshot
	summaryResumes       [maxResumeSessions]*summaryResume
	subtaskMu            sync.RWMutex
	subtaskSem           chan struct{}
}

// NewEngine constructs an Engine with explicit dependencies.
func NewEngine(stream llm.StreamClient, drivers DriverFactory, registry ToolRegistry, compact CompactFunc) *Engine {
	return &Engine{
		stream:      stream,
		drivers:     drivers,
		registry:    registry,
		compact:     compact,
		retryDelay:  defaultStepRetryDelays,
		retryBudget: defaultMaxTurnRetryBudget,
		subtaskSem:  make(chan struct{}, defaultMaxConcurrentSubtasks),
	}
}

// SetStepRetryDelays overrides step-level retry backoff durations (used by tests).
func (e *Engine) SetStepRetryDelays(delays []time.Duration) {
	if e != nil {
		e.retryDelay = delays
		e.customRetry = true
	}
}

// SetMaxTurnRetryBudget overrides the cumulative retry wait ceiling for a turn.
func (e *Engine) SetMaxTurnRetryBudget(budget time.Duration) {
	if e != nil && budget > 0 {
		e.retryBudget = budget
	}
}

// SetMaxConcurrentSubtasks configures the maximum number of parallel in-process subagents.
func (e *Engine) SetMaxConcurrentSubtasks(limit int) {
	if e == nil || limit <= 0 {
		return
	}
	e.subtaskMu.Lock()
	e.subtaskSem = make(chan struct{}, limit)
	e.subtaskMu.Unlock()
}

func (e *Engine) acquireSubtaskSlot(ctx context.Context) (func(), error) {
	if e == nil {
		return func() {}, nil
	}
	e.subtaskMu.RLock()
	sem := e.subtaskSem
	e.subtaskMu.RUnlock()
	if sem == nil {
		return func() {}, nil
	}
	select {
	case sem <- struct{}{}:
		return func() { <-sem }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// RunTurn executes the multi-step LLM + parallel-read tool loop until completion or cancellation.
func (e *Engine) RunTurn(ctx context.Context, req TurnRequest) error {
	if e.stream == nil {
		return fmt.Errorf("native stream client is not configured")
	}
	cfgDoc, agentMap, err := e.prepareTurnConfigAndAgents(&req)
	if err != nil {
		return err
	}
	origMode, effectiveMode, callerSystem := resolveInitialTurnMode(&req, agentMap)
	target := e.stream.ResolveStreamTarget(req.ProviderID, req.ModelID)
	if !target.HasEndpoint {
		return fmt.Errorf("no HTTP endpoint configured for %s/%s", req.ProviderID, req.ModelID)
	}
	drv, err := e.drivers.Create(target.Protocol)
	if err != nil {
		return err
	}
	execReq := req
	execReq.Mode = effectiveMode
	externalCollab := isExternalCollabSession(callerSystem)
	if externalCollab {
		execReq.disablePlanConsent = true
		if !isPMCollabSession(callerSystem) {
			execReq.AskQuestion = nil
		}
	}
	if execReq.FileRevisions == nil {
		execReq.FileRevisions = NewFileRevisionTracker()
	}
	if execReq.commandLogs == nil {
		execReq.commandLogs = &turnCommandLogs{}
	}
	if req.SubtaskDepth == 0 {
		execReq.writeSubtaskGuard = newWriteSubtaskRelayGuard(cfgDoc)
	}

	maxSteps, autoScaledSteps := resolveEffectiveMaxSteps(req.MaxSteps, effectiveMode, req.SubtaskDepth, cfgDoc)
	systemPrompt, dynamicSystemTail, rulesLoad := e.assembleSystemPromptParts(req, callerSystem, drv.SystemPromptPatch(), effectiveMode, cfgDoc, target)
	systemSuffix := appendSystemPromptSuffix(dynamicSystemTail, req.SystemSuffix)
	var rulesTracker *SubdirRuleTracker
	if !e.customSystemPrompt && !req.RawSystemPrompt {
		rulesTracker = NewSubdirRuleTracker(rulesLoad.LoadedFiles, DefaultSubdirRuleBudgetBytes)
		rulesTracker.SeedFromHistory(req.WorktreeDir, req.History)
	}
	effectiveCacheKey := strings.TrimSpace(req.CacheKey)
	if effectiveCacheKey == "" {
		effectiveCacheKey = strings.TrimSpace(req.SessionID)
	}
	localCodexTurnState := ""
	var priorSnap turnContextSnapshot
	var hasPriorSnap bool
	if req.SubtaskDepth == 0 && effectiveCacheKey != "" {
		priorSnap, hasPriorSnap = e.loadTurnContextSnapshot(makeTurnContextCacheKey(effectiveCacheKey, target))
	}
	catalog := newHostToolCatalog(cfgDoc)
	catalog.allowed = req.allowedHostTools
	catalog.configureMCP(req.WorktreeDir, cfgDoc, req.MCPConfig, req.History)
	catalog.configureTurnScope(callerSystem, req.workflowGuidance != "")
	catalog.configureModelTools(target, req.History, cfgDoc)
	if hasPriorSnap {
		catalog.preserveWarmTools(priorSnap, e.now(), cfgDoc)
	}
	catalog.omitGoal = !req.GoalActive
	catalog.codeIndexLSP = req.CodeIndexLSP
	catalog.omitSkill = !strings.Contains(callerSystem, "<available_skills>") && !strings.Contains(callerSystem, nativeOnDemandSkillsCue)
	catalog.configureTaskPolicy(origMode, agentMap, cfgDoc)
	if isOrchestratorActive(req) {
		catalog.configureOrchestrator(true, effectiveMode)
		systemPrompt = appendSystemPromptSuffix(systemPrompt, orchestratorProtocolGuidance)
	}
	toolSpecs := catalog.specs(e.registry, effectiveMode, req.SubtaskDepth)
	target = applyConfigContextTargetOptions(target, cfgDoc)
	compactLimit := effectiveCompactContextLimit(target.ContextLimit, toolSpecs)
	contextThresholds := resolveTurnContextThresholds(target)
	tokenTracker := newContextTokenTracker()
	tokenTracker.preserveSignedThinking = target.Protocol == llm.ProtocolOpenAIResponses
	tokenTracker.nowFn = e.nowFn
	tokenTracker.onDiagnostic = e.onDiagnostic
	loopGuard := newStepLoopGuard()

	msgs := make([]Message, 0, len(req.History)+2)
	msgs = withoutClientVideos(append(msgs, req.History...))
	req.allowedHostTools.hideUnavailableSchemas(msgs, req.SubtaskDepth)
	userContent := req.UserBlocks
	if len(userContent) == 0 {
		userContent = []ContentBlock{{Type: ContentText, Text: req.UserPrompt}}
	}
	msgs = appendCanonicalUserBlocks(msgs, userContent)
	var videos videoTurn
	videos.prepare(msgs, target, req.SubtaskDepth)
	historyLen := len(msgs) - 1
	if req.OnFinalMessages != nil {
		defer func() { req.OnFinalMessages(withoutClientVideos(msgs)) }()
	}
	if req.SubtaskDepth == 0 && effectiveCacheKey != "" {
		msgs = tokenTracker.seedTurnContext(hasPriorSnap, priorSnap, e.now(), effectiveCacheKey, appendSystemPromptSuffix(systemPrompt, systemSuffix), req.WorktreeDir, toolSpecs, contextThresholds, msgs, len(req.History) > 0)
		defer func() {
			if snap, ok := tokenTracker.Snapshot(); ok {
				snap.sessionID = strings.TrimSpace(req.SessionID)
				snap.exposedApplyPatch = toolSpecsContain(toolSpecs, "apply_patch")
				snap.exposedMCP = toolSpecsContain(toolSpecs, "mcp_call_tool")
				e.saveTurnContextSnapshot(makeTurnContextCacheKey(effectiveCacheKey, target), snap)
			}
		}()
	}

	var emitMu sync.Mutex
	emit := func(evt EngineEvent) {
		if req.Sink != nil {
			emitMu.Lock()
			req.Sink.Emit(evt)
			emitMu.Unlock()
		}
	}

	nextPartID := newPartIDSource()

	if req.SubtaskDepth == 0 && rulesLoad.OverBudget {
		emit(EngineEvent{
			Kind: EngineRulesBudget,
			Step: 1,
			Text: fmt.Sprintf("Project rules exceeded context budget (%d / %d bytes); truncated: %s", rulesLoad.TotalBytes, rulesLoad.BudgetBytes, strings.Join(rulesLoad.TruncatedFiles, ", ")),
			Metadata: map[string]any{
				"budgetBytes":    rulesLoad.BudgetBytes,
				"totalBytes":     rulesLoad.TotalBytes,
				"truncatedFiles": rulesLoad.TruncatedFiles,
			},
		})
	}
	overflowCompactions := 0
	proactiveCompactions := 0
	proactiveCompactionFailures := 0
	truncationRecoveries := 0
	chantingRecoveries := 0
	prematureStopRecoveries := 0
	emptyReplyRetried := false
	foldUnsignedToolSteps := false
	effectiveEffort := req.Effort
	effectiveFast := req.FastMode && req.SubtaskDepth == 0
	e.applyMemoizedTargetCompat(&target, &effectiveEffort, &effectiveFast)
	var totalRetryWait time.Duration
	pendingSteerResume := false
	watchSteer := activeSteerWatchSource(req)
	compaction := &turnCompaction{engine: e, worktree: req.WorktreeDir, steer: watchSteer, emit: emit}
	if req.SubtaskDepth == 0 {
		compaction.session, compaction.cacheKey = strings.TrimSpace(req.SessionID), effectiveCacheKey
	}
	steerState := steerTurnState{
		req: &req, execReq: &execReq, origMode: &origMode, effectiveMode: &effectiveMode,
		callerSystem: &callerSystem, target: &target, drv: &drv, systemPrompt: &systemPrompt,
		systemSuffix: &systemSuffix, toolSpecs: &toolSpecs, compactLimit: &compactLimit, contextThresholds: &contextThresholds,
		effectiveEffort: &effectiveEffort, effectiveFast: &effectiveFast, maxSteps: &maxSteps,
		msgs: &msgs, catalog: &catalog, tokenTracker: tokenTracker,
		localCodexTurnState: &localCodexTurnState,
		agentMap:            agentMap, cfgDoc: cfgDoc, externalCollab: externalCollab, emit: emit,
	}
stepLoop:
	for step := 1; step <= maxSteps; step++ {
		steerState.step = step
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if req.SubtaskDepth > 0 && hasPendingSteer(req.yieldOnParentSteer) {
			yieldText := subtaskYieldText(req)
			msgs = appendAssistantBlocks(msgs, []ContentBlock{{Type: ContentText, Text: yieldText}})
			emit(EngineEvent{Kind: EngineTextEnd, Step: step, Text: yieldText})
			emit(EngineEvent{Kind: EngineTurnFinish, Step: step, Finish: "stop"})
			return nil
		}
		if steered := drainSteerMessages(req.Steer); len(steered) > 0 {
			pendingSteerResume = false
			msgs = appendCanonicalMessages(msgs, steered...)
			e.applySteerConfigUpdate(steerState)
		} else if pendingSteerResume {
			pendingSteerResume = false
			msgs = ensureValidTrailingRoleAfterSteerInterrupt(msgs)
		}
		if target.Protocol != llm.ProtocolOpenAIResponses && foldUnsignedToolSteps && !tailToolExchangeHasSignedThinking(msgs) {
			var recovered bool
			if msgs, recovered = recoverMessagesFromThinkingSignatureError(msgs); recovered {
				tokenTracker.InvalidateAnchor(true)
			}
		}
		videos.prepare(msgs, target, req.SubtaskDepth)
		maxOut := target.OutputLimit
		if maxOut <= 0 {
			if isOpenAIResponsesReasoningModel(target.ModelID) {
				maxOut = 32768
				if target.ContextLimit > 0 && maxOut > target.ContextLimit/4 {
					maxOut = max(8192, target.ContextLimit/4)
				}
			} else {
				maxOut = 8192
			}
		}
		fullSystem := appendSystemPromptSuffix(systemPrompt, systemSuffix)
		budgetState := e.manageStepContextBudget(ctx, stepContextBudgetInput{
			compaction:      compaction,
			drv:             drv,
			target:          target,
			req:             req,
			systemPrompt:    systemPrompt,
			systemSuffix:    systemSuffix,
			fullSystem:      fullSystem,
			toolSpecs:       toolSpecs,
			maxOut:          maxOut,
			compactLimit:    compactLimit,
			thresholds:      contextThresholds,
			tokenTracker:    tokenTracker,
			loopGuard:       loopGuard,
			step:            step,
			autoScaledSteps: autoScaledSteps,
			effectiveEffort: effectiveEffort,
			effectiveFast:   effectiveFast,
			turnState:       &localCodexTurnState,
			emit:            emit,
		}, stepContextState{
			msgs:                        msgs,
			historyLen:                  historyLen,
			proactiveCompactions:        proactiveCompactions,
			proactiveCompactionFailures: proactiveCompactionFailures,
			maxSteps:                    maxSteps,
		})
		msgs = budgetState.msgs
		historyLen = budgetState.historyLen
		proactiveCompactions = budgetState.proactiveCompactions
		proactiveCompactionFailures = budgetState.proactiveCompactionFailures
		maxSteps = budgetState.maxSteps

		buildStepReq := func() (llm.StreamHTTPRequest, error) {
			built, buildErr := drv.BuildRequest(ModelRequest{
				videos:       videos.forTarget(target),
				SessionID:    req.SessionID,
				CacheKey:     req.CacheKey,
				Target:       target,
				System:       systemPrompt,
				SystemSuffix: systemSuffix,
				Messages:     msgs,
				Tools:        toolSpecs,
				MaxTokens:    maxOut,
				Effort:       effectiveEffort,
				FastMode:     effectiveFast,
			})
			if buildErr == nil && target.Protocol == llm.ProtocolOpenAI && e.compat.usesLegacyMaxTokens(target) {
				if updated, ok := rewriteMaxCompletionTokensToLegacy(built.Body); ok {
					built.Body = updated
				}
			}
			return built, buildErr
		}
		httpReq, err := buildStepReq()
		if err != nil {
			return err
		}

		// Both the HTTP response and an SSE error can signal the same overflow.
		// Rebuild only after a complete checkpoint; otherwise preserve the
		// original provider error unless the user cancelled or steered.
		recoverOverflow := func() (bool, error) {
			compacted, cpInfo, ok := compaction.compact(ctx, target.ProviderID, target.ModelID, msgs, historyLen, step, nil)
			if !ok {
				return false, ctx.Err()
			}
			overflowCompactions++
			historyLen = 0
			tokenTracker.ResetAfterCompaction()
			loopGuard.ResetOnCompaction()
			if autoScaledSteps {
				maxSteps += compactionRecoveryStepBonus(step)
			}
			cpInfo.report(step, req.SubtaskDepth, false, emit)
			msgs = compacted
			rebuilt, err := buildStepReq()
			httpReq = rebuilt
			return true, err
		}

		var streamed stepStreamResult
		stepThinkingRecovered, stepReasoningDropped, stepLegacyMaxTokens := false, false, false

		tryRecoverThinkingSignature := func(cause error) bool {
			if stepThinkingRecovered || ctx.Err() != nil || !isRecoverableThinkingSignatureError(cause) {
				return false
			}
			var recovered []Message
			var changed, needDisable bool
			if target.Protocol == llm.ProtocolOpenAIResponses {
				// Responses encrypted_content is stateless: drop stale reasoning
				// items without folding tool exchanges or disabling future effort.
				recovered, changed = stripThinkingBlocksOnly(msgs)
			} else {
				recovered, changed = recoverMessagesFromThinkingSignatureError(msgs)
				needDisable = messagesRequireThinkingDisabled(recovered)
			}
			if !changed && (!needDisable || effectiveEffort == "") {
				return false
			}
			stepThinkingRecovered = true
			if target.Protocol != llm.ProtocolOpenAIResponses {
				foldUnsignedToolSteps = true
			}
			msgs = recovered
			tokenTracker.InvalidateAnchor(true)
			if needDisable {
				effectiveEffort = ""
			}
			emit(EngineEvent{
				Kind:      EngineThinkingSignatureReset,
				Step:      step,
				ErrorText: summarizeRetryReason(cause),
			})
			return true
		}

		postThinkingRetries := 0
		interruptedBySteer := false
		recoveringEmptyReply := false
		for attempt := 0; ; attempt++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if hasPendingSteer(watchSteer) {
				interruptedBySteer = true
				break
			}
			openStarted := time.Now()
			stepStreamCtx, cancelStepStream := context.WithCancel(ctx)
			resp, openErr := e.openTurnStream(stepStreamCtx, httpReq, &localCodexTurnState)
			headerLatency := time.Since(openStarted)
			if openErr != nil {
				cancelStepStream()
				if recoveringEmptyReply {
					return emptyReplyRecoveryFailure(ctx, openErr)
				}
				if target.FallbackOpenAI && ctx.Err() == nil && isUnsupportedPromotedProtocolEndpoint(target.Protocol, openErr) {
					localCodexTurnState = ""
					target.Protocol = llm.ProtocolOpenAI
					target.FallbackOpenAI = false
					tokenTracker.preserveSignedThinking = false
					tokenTracker.InvalidateAnchor(true)
					drv, err = e.drivers.Create(target.Protocol)
					if err != nil {
						return err
					}
					httpReq, err = buildStepReq()
					if err != nil {
						return err
					}
					attempt = -1
					continue
				}
				if ctx.Err() == nil && e.tryOpenCompatDowngrade(openErr, httpReq.Body, &target, &effectiveEffort, &effectiveFast, &stepReasoningDropped, &stepLegacyMaxTokens) {
					httpReq, err = buildStepReq()
					if err != nil {
						return err
					}
					attempt = -1
					continue
				}
				if tryRecoverThinkingSignature(openErr) {
					httpReq, err = buildStepReq()
					if err != nil {
						return err
					}
					attempt = -1
					continue
				}
				if overflowCompactions < maxReactiveOverflowCompactions && ctx.Err() == nil && isContextOverflowError(openErr) {
					if recovered, err := recoverOverflow(); err != nil {
						return err
					} else if recovered {
						attempt = -1
						continue
					}
					if hasPendingSteer(watchSteer) {
						interruptedBySteer = true
						break
					}
				}
				if ctx.Err() == nil {
					if dec := e.planStepRetry(openErr, attempt+1, totalRetryWait, time.Now()); dec.shouldRetry {
						if llm.IsHTTP2ProtocolError(openErr) {
							httpReq.ForceHTTP1 = true
						}
						if !e.waitForStepRetry(ctx, step, req.SubtaskDepth, attempt+1, dec, watchSteer, emit) {
							return ctx.Err()
						}
						if ctx.Err() == nil && hasPendingSteer(watchSteer) {
							interruptedBySteer = true
							break
						}
						totalRetryWait += dec.delay
						continue
					}
				}
				return openErr
			}

			var parseErr error
			streamed, parseErr = collectStepStream(stepStreamCtx, cancelStepStream, drv, resp.Body, target, step, nextPartID, func(evt EngineEvent) {
				if evt.Kind == EngineTurnUsage && evt.Usage != nil {
					evt.Usage.CacheDrop = tokenTracker.ObservePrefixCacheStability(req.SessionID, target, effectiveCacheKey, fullSystem, toolSpecs, msgs, *evt.Usage)
				}
				emit(evt)
			})
			_ = resp.Body.Close()
			cancelStepStream()
			if parseErr == nil && streamed.emptyFinalReply() {
				e.noteEmptyReply(ctx, target, headerLatency, step, streamed, emit)
				streamed = stepStreamResult{}
				if err := ctx.Err(); err != nil {
					return err
				}
				if hasPendingSteer(watchSteer) {
					interruptedBySteer = true
					break
				}
				if e.applyQueuedClosingSteer(steerState) {
					continue stepLoop
				}
				if emptyReplyRetried {
					return emptyReplyRecoveryFailure(ctx, nil)
				}
				emptyReplyRetried, recoveringEmptyReply = true, true
				// Retry only this model request, retaining the completed tool results in its input.
				continue
			}
			if parseErr == nil {
				e.reportStreamOutcome(ctx, target, headerLatency, nil)
				break
			}
			if recoveringEmptyReply {
				e.reportStreamOutcome(ctx, target, time.Since(openStarted), parseErr)
				return emptyReplyRecoveryFailure(ctx, parseErr)
			}
			if streamed.chantingLoop && ctx.Err() == nil {
				if canRecoverThinkingChant(streamed, chantingRecoveries, step, maxSteps) {
					chantingRecoveries++
					discardAbortedThinkingParts(step, streamed.emittedThinkPartIDs, emit)
					msgs = appendThinkingChantRecoveryMessages(msgs, streamed.asstBlocks)
					break
				}
				return parseErr
			}
			e.reportStreamOutcome(ctx, target, time.Since(openStarted), parseErr)
			if !streamed.emittedVisible && effectiveFast && ctx.Err() == nil && isUnsupportedFastModeError(parseErr) {
				effectiveFast = false
				e.noFastMode.Store(fastModeMemoKey(target), struct{}{})
				httpReq, err = buildStepReq()
				if err != nil {
					return err
				}
				attempt = -1
				continue
			}
			if !streamed.emittedVisible && tryRecoverThinkingSignature(parseErr) {
				httpReq, err = buildStepReq()
				if err != nil {
					return err
				}
				attempt = -1
				continue
			}
			if !streamed.emittedVisible && overflowCompactions < maxReactiveOverflowCompactions && ctx.Err() == nil && isContextOverflowError(parseErr) {
				if recovered, err := recoverOverflow(); err != nil {
					return err
				} else if recovered {
					attempt = -1
					continue
				}
				if hasPendingSteer(watchSteer) {
					interruptedBySteer = true
					break
				}
			}
			// Safe automatic retry boundary: retry before any visible text is
			// streamed to consumers (including bounded retries after thinking-only
			// or tool-argument stream drops, discarding aborted reasoning parts);
			// once visible text has streamed, seal the draft and surface the error.
			hasEmittedThinking := streamed.emittedVisible || len(streamed.emittedThinkPartIDs) > 0
			canRetryParseErr := !hasEmittedThinking ||
				(streamed.visibleTextLen == 0 && postThinkingRetries < defaultMaxPostThinkingRetries)
			if canRetryParseErr && ctx.Err() == nil {
				if dec := e.planStepRetry(parseErr, attempt+1, totalRetryWait, time.Now()); dec.shouldRetry {
					if hasEmittedThinking {
						postThinkingRetries++
					}
					discardAbortedThinkingParts(step, streamed.emittedThinkPartIDs, emit)
					streamed.emittedThinkPartIDs = nil
					if llm.IsHTTP2ProtocolError(parseErr) {
						httpReq.ForceHTTP1 = true
					}
					if !e.waitForStepRetry(ctx, step, req.SubtaskDepth, attempt+1, dec, watchSteer, emit) {
						return ctx.Err()
					}
					if ctx.Err() == nil && hasPendingSteer(watchSteer) {
						interruptedBySteer = true
						break
					}
					totalRetryWait += dec.delay
					continue
				}
			}
			return parseErr
		}
		if interruptedBySteer {
			if req.SubtaskDepth > 0 && hasPendingSteer(req.yieldOnParentSteer) {
				if streamed.visibleTextLen == 0 {
					discardAbortedThinkingParts(step, streamed.emittedThinkPartIDs, emit)
				}
				yieldText := subtaskYieldText(req)
				msgs = appendAssistantBlocks(msgs, []ContentBlock{{Type: ContentText, Text: yieldText}})
				emit(EngineEvent{Kind: EngineTextEnd, Step: step, Text: yieldText})
				emit(EngineEvent{Kind: EngineTurnFinish, Step: step, Finish: "stop"})
				return nil
			}
			msgs = applyMidStreamSteerResult(step, streamed, msgs, emit)
			pendingSteerResume = true
			if step == maxSteps {
				maxSteps++
			}
			continue
		}
		if streamed.chantingLoop {
			continue
		}

		if streamed.usage != nil {
			tokenTracker.ObserveStep(msgs, fullSystem, toolSpecs, *streamed.usage)
		}

		if len(streamed.toolCalls) > 0 {
			streamed.asstBlocks, streamed.toolCalls = disambiguateToolCallIDs(msgs, streamed.asstBlocks, streamed.toolCalls)
			if err := videos.bind(streamed.toolCalls, target, streamed.stepFinish); err != nil {
				return err
			}
		}
		msgs = appendAssistantBlocks(msgs, streamed.asstBlocks)

		if len(streamed.toolCalls) == 0 {
			if isTruncatedFinishReason(streamed.stepFinish) {
				if (streamed.visibleTextLen == 0 || streamed.onlyCommentaryText() || streamed.droppedTruncatedTool) && truncationRecoveries < 2 && step < maxSteps {
					truncationRecoveries++
					if len(streamed.asstBlocks) == 0 {
						msgs = append(msgs, Message{
							Role:    RoleAssistant,
							Content: []ContentBlock{{Type: ContentText, Text: "[response truncated at output token limit before completion]"}},
						})
					}
					msgs = append(msgs, Message{
						Role: RoleUser,
						Content: []ContentBlock{{
							Type: ContentText,
							Text: "[System notice: your previous response hit the output token limit before completing a tool call or visible output. Break large file writes or patches into smaller incremental steps or write a concise reply, then continue.]",
						}},
					})
					continue
				}
				if req.SubtaskDepth > 0 && streamed.visibleTextLen == 0 {
					return fmt.Errorf("subagent output truncated at token limit (%s)", streamed.stepFinish)
				}
				emit(EngineEvent{Kind: EngineTurnFinish, Step: step, Finish: "length"})
				return nil
			}
			if strings.EqualFold(streamed.stepFinish, "content_filter") {
				if streamed.visibleTextLen == 0 {
					return fmt.Errorf("model output blocked by content filter")
				}
				emit(EngineEvent{Kind: EngineTurnFinish, Step: step, Finish: "content_filter"})
				return nil
			}
			if e.applyQueuedClosingSteer(steerState) {
				continue
			}
			if reason := classifyPrematureToolFreeStop(streamed, target, effectiveMode, toolSpecs, tokenTracker, step, maxSteps, prematureStopRecoveries); reason != "" {
				prematureStopRecoveries++
				e.recordPrematureStopDiagnostic(req.SessionID, target, step, reason, streamed)
				msgs = appendPrematureStopRecoveryNotice(msgs, reason)
				continue
			}
			emit(EngineEvent{Kind: EngineTurnFinish, Step: step, Finish: "stop"})
			return nil
		}
		for _, wire := range streamed.toolCalls {
			call, _ := resolveHostProxy(wire)
			if isEphemeralScreenshotTool(call.Name) {
				execReq.relaxedScreenshotBudget = tokenTracker.EstimateTotalTokens(msgs, fullSystem, toolSpecs) < min(contextThresholds.contextLimit/2, contextThresholds.triggerTokens)
				break
			}
		}
		results := e.executeToolCalls(ctx, execReq, origMode, agentMap, cfgDoc, rulesTracker, msgs, step, streamed.toolCalls, stepBudgetNoticeText(step, maxSteps), loopGuard, nextPartID, emit)
		resultBlocks := make([]ContentBlock, 0, len(results))
		promoteToBuild := false
		for i, res := range results {
			resultBlocks = append(resultBlocks, ContentBlock{
				Type:      ContentToolResult,
				ToolUseID: streamed.toolCalls[i].ID,
				Text:      res.Output,
				IsError:   res.IsError,
			})
			if !externalCollab && !res.IsError && req.SubtaskDepth == 0 && strings.EqualFold(effectiveMode, "plan") {
				if pm, _ := res.Metadata["promoteMode"].(string); strings.EqualFold(strings.TrimSpace(pm), "build") {
					promoteToBuild = true
				}
			}
		}
		for _, res := range results {
			for _, mb := range res.Media {
				if mb.Type == ContentMedia && mb.Data != "" && mb.MimeType != "" {
					resultBlocks = append(resultBlocks, mb)
				}
			}
		}
		msgs = append(msgs, Message{Role: RoleUser, Content: resultBlocks})
		if req.SubtaskDepth > 0 && hasPendingSteer(req.yieldOnParentSteer) {
			yieldText := subtaskYieldText(req)
			msgs = appendAssistantBlocks(msgs, []ContentBlock{{Type: ContentText, Text: yieldText}})
			emit(EngineEvent{Kind: EngineTextEnd, Step: step, Text: yieldText})
			emit(EngineEvent{Kind: EngineTurnFinish, Step: step, Finish: "stop"})
			return nil
		}
		if promoteToBuild {
			e.promoteTurnModeToBuild(steerState)
		}
		if step == maxSteps {
			finalBlocks, err := e.runGracefulFinalizeStep(ctx, steerState, maxOut, foldUnsignedToolSteps, &emptyReplyRetried, nextPartID, &videos)
			if err == errFinalizerSteered {
				continue
			}
			if len(finalBlocks) > 0 || err != nil {
				msgs = appendAssistantBlocks(msgs, finalBlocks)
				return err
			}
		}
	}
	return fmt.Errorf("reached maximum step limit (%d)", maxSteps)
}
