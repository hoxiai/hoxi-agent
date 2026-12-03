package agent

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

var errEmptyModelReply = errors.New("model returned no reply text or tool calls")

type exhaustedEmptyReplyError struct{ cause error }

func (e exhaustedEmptyReplyError) Error() string {
	if e.cause != nil {
		return fmt.Sprintf("retry after empty model reply failed: %v", e.cause)
	}
	return errEmptyModelReply.Error() + " after retry"
}

// NoTurnReplay lets hosts surface this error without resending the whole turn.
func (exhaustedEmptyReplyError) NoTurnReplay() {}

func emptyReplyRecoveryFailure(ctx context.Context, cause error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return exhaustedEmptyReplyError{cause}
}

type stepStreamResult struct {
	asstBlocks           []ContentBlock
	toolCalls            []ToolCall
	visibleTextLen       int
	stepFinish           string
	emittedVisible       bool
	emittedThinkPartIDs  []string
	droppedTruncatedTool bool
	chantingLoop         bool
	chantingInThinking   bool
	chantingSnippet      string
	usage                *TokenUsage
}

// An explicit finish frame can contain just usage or reasoning. Neither is a
// final answer. Keep truncation and filtering on their dedicated recovery paths.
func (r stepStreamResult) emptyFinalReply() bool {
	if len(r.toolCalls) > 0 || isTruncatedFinishReason(r.stepFinish) || strings.EqualFold(r.stepFinish, "content_filter") {
		return false
	}
	return !r.hasReplyText()
}

func (r stepStreamResult) hasReplyText() bool {
	for _, block := range r.asstBlocks {
		if block.Type == ContentText && strings.TrimSpace(block.Text) != "" {
			return true
		}
	}
	return false
}

// onlyCommentaryText reports whether the step emitted only intermediate OpenAI
// Responses `commentary` text (no final_answer or unphased reply text).
func (r stepStreamResult) onlyCommentaryText() bool {
	sawCommentary := false
	for _, block := range r.asstBlocks {
		if block.Type != ContentText || strings.TrimSpace(block.Text) == "" {
			continue
		}
		if block.Phase != "commentary" {
			return false
		}
		sawCommentary = true
	}
	return sawCommentary
}

func (e *Engine) noteEmptyReply(ctx context.Context, target llm.StreamTarget, latency time.Duration, step int, r stepStreamResult, emit func(EngineEvent)) {
	e.reportStreamOutcome(ctx, target, latency, errEmptyModelReply)
	discardAbortedThinkingParts(step, r.emittedThinkPartIDs, emit)
}

type thinkSegment struct {
	id              string
	blockIdx        int
	order           int
	text            strings.Builder
	sig             strings.Builder
	redacted        string
	started         bool
	sealed          bool
	emittedSig      string
	emittedRedacted string
}

type textSegment struct {
	id           string
	blockIdx     int
	order        int
	text         strings.Builder
	phase        string
	emittedPhase string
	started      bool
	sealed       bool
}

type orderedSegKind uint8

const (
	orderedSegThink orderedSegKind = iota
	orderedSegText
	orderedSegTool
)

type orderedSegRef struct {
	kind orderedSegKind
	idx  int
}

func (e *Engine) reportStreamOutcome(ctx context.Context, target llm.StreamTarget, latency time.Duration, streamErr error) {
	if e == nil || e.stream == nil || ctx.Err() != nil {
		return
	}
	reporter, ok := e.stream.(llm.StreamOutcomeReporter)
	if !ok {
		return
	}
	reporter.RecordStreamOutcome(target.ProviderID, target.ModelID, latency.Milliseconds(), streamErr)
}

// collectStepStream parses one model SSE stream while preserving per-block
// thinking/redacted_thinking/signature/text boundaries and updating sealed
// thinking parts in place by PartID instead of duplicating `think_sig` parts.
func collectStepStream(
	ctx context.Context,
	cancelStream context.CancelFunc,
	drv ModelDriver,
	body io.Reader,
	target llm.StreamTarget,
	step int,
	nextPartID func(string) string,
	emit func(EngineEvent),
) (stepStreamResult, error) {
	var res stepStreamResult
	var thinkSegs []*thinkSegment
	var textSegs []*textSegment
	var ordered []orderedSegRef
	var activeThink *thinkSegment
	var activeText *textSegment
	thinkChant := newStreamChantingDetector()
	textChant := newStreamChantingDetector()
	abortChant := func(inThinking bool, snippet string) {
		if res.chantingLoop {
			return
		}
		res.chantingLoop = true
		res.chantingInThinking = inThinking
		res.chantingSnippet = snippet
		if cancelStream != nil {
			cancelStream()
		}
	}

	emitThinkEnd := func(seg *thinkSegment) {
		if seg == nil || (!seg.started && seg.sig.Len() == 0 && seg.redacted == "") {
			return
		}
		if seg.id == "" {
			seg.id = nextPartID("think")
		}
		var meta map[string]any
		if seg.redacted != "" {
			meta = map[string]any{"redactedData": seg.redacted}
		}
		if seg.order > 0 {
			if meta == nil {
				meta = map[string]any{}
			}
			meta["blockOrder"] = seg.order
		}
		sigStr := seg.sig.String()
		emit(EngineEvent{
			Kind:      EngineThinkingEnd,
			Step:      step,
			PartID:    seg.id,
			Text:      seg.text.String(),
			Signature: sigStr,
			Metadata:  meta,
		})
		seg.emittedSig = sigStr
		seg.emittedRedacted = seg.redacted
	}

	sealActiveThink := func() {
		if activeThink == nil {
			return
		}
		if !activeThink.sealed {
			activeThink.sealed = true
			emitThinkEnd(activeThink)
		}
		activeThink = nil
	}

	emitTextEnd := func(seg *textSegment) {
		if seg == nil || !seg.started {
			return
		}
		var meta map[string]any
		if seg.phase != "" {
			meta = map[string]any{"phase": seg.phase}
		}
		if seg.order > 0 {
			if meta == nil {
				meta = map[string]any{}
			}
			meta["blockOrder"] = seg.order
		}
		emit(EngineEvent{
			Kind:     EngineTextEnd,
			Step:     step,
			PartID:   seg.id,
			Text:     seg.text.String(),
			Metadata: meta,
		})
		seg.emittedPhase = seg.phase
	}

	sealActiveText := func() {
		if activeText == nil {
			return
		}
		if !activeText.sealed {
			activeText.sealed = true
			emitTextEnd(activeText)
		}
		activeText = nil
	}

	findOrCreateThinkSeg := func(blockIdx int) *thinkSegment {
		if blockIdx > 0 {
			for _, seg := range thinkSegs {
				if seg.blockIdx == blockIdx {
					return seg
				}
			}
		}
		seg := &thinkSegment{
			id:       nextPartID("think"),
			blockIdx: blockIdx,
		}
		idx := len(thinkSegs)
		thinkSegs = append(thinkSegs, seg)
		ordered = append(ordered, orderedSegRef{kind: orderedSegThink, idx: idx})
		seg.order = len(ordered)
		return seg
	}

	findTextSeg := func(blockIdx int) *textSegment {
		if blockIdx > 0 {
			for _, seg := range textSegs {
				if seg.blockIdx == blockIdx {
					return seg
				}
			}
			return nil
		}
		return activeText
	}

	findOrCreateTextSeg := func(blockIdx int) *textSegment {
		if blockIdx > 0 {
			for _, seg := range textSegs {
				if seg.blockIdx == blockIdx {
					return seg
				}
			}
		}
		seg := &textSegment{
			id:       nextPartID("text"),
			blockIdx: blockIdx,
		}
		idx := len(textSegs)
		textSegs = append(textSegs, seg)
		ordered = append(ordered, orderedSegRef{kind: orderedSegText, idx: idx})
		seg.order = len(ordered)
		return seg
	}

	parseErr := drv.ParseSSE(ctx, body, func(se StreamEvent) {
		switch se.Kind {
		case EventThinkingDelta:
			if se.Delta == "" || res.chantingLoop {
				return
			}
			res.emittedVisible = true
			sealActiveText()
			if activeThink != nil && se.BlockIndex > 0 && activeThink.blockIdx != se.BlockIndex {
				sealActiveThink()
			}
			if activeThink == nil {
				activeThink = findOrCreateThinkSeg(se.BlockIndex)
				activeThink.sealed = false
			}
			if !activeThink.started {
				activeThink.started = true
				emit(EngineEvent{Kind: EngineThinkingStart, Step: step, PartID: activeThink.id})
			}
			activeThink.text.WriteString(se.Delta)
			emit(EngineEvent{Kind: EngineThinkingDelta, Step: step, PartID: activeThink.id, Text: se.Delta})
			if hit, snippet := thinkChant.Observe(se.Delta); hit {
				abortChant(true, snippet)
			}

		case EventSignatureDelta:
			if se.Delta == "" {
				return
			}
			var targetSeg *thinkSegment
			if se.BlockIndex > 0 {
				if activeThink != nil && activeThink.blockIdx != se.BlockIndex {
					sealActiveThink()
				}
				targetSeg = findOrCreateThinkSeg(se.BlockIndex)
				if !targetSeg.sealed {
					activeThink = targetSeg
				}
			} else if activeThink != nil {
				targetSeg = activeThink
			} else if len(thinkSegs) > 0 {
				targetSeg = thinkSegs[len(thinkSegs)-1]
			} else {
				targetSeg = findOrCreateThinkSeg(0)
				activeThink = targetSeg
			}
			targetSeg.sig.WriteString(se.Delta)

		case EventRedactedThinking:
			if se.Delta == "" {
				return
			}
			sealActiveText()
			sealActiveThink()
			seg := findOrCreateThinkSeg(se.BlockIndex)
			seg.redacted = se.Delta
			seg.sealed = true
			emitThinkEnd(seg)

		case EventThinkingEnd:
			if activeThink != nil && (se.BlockIndex == 0 || activeThink.blockIdx == se.BlockIndex) {
				sealActiveThink()
			}

		case EventTextDelta:
			if se.Delta == "" || res.chantingLoop {
				return
			}
			res.emittedVisible = true
			sealActiveThink()
			if activeText != nil && se.BlockIndex > 0 && activeText.blockIdx != se.BlockIndex {
				sealActiveText()
			}
			if activeText == nil {
				activeText = findOrCreateTextSeg(se.BlockIndex)
				activeText.sealed = false
			}
			if se.Phase != "" {
				activeText.phase = se.Phase
			}
			if !activeText.started {
				activeText.started = true
				emit(EngineEvent{Kind: EngineTextStart, Step: step, PartID: activeText.id})
			}
			activeText.text.WriteString(se.Delta)
			res.visibleTextLen += len(se.Delta)
			emit(EngineEvent{Kind: EngineTextDelta, Step: step, PartID: activeText.id, Text: se.Delta})
			if hit, snippet := textChant.Observe(se.Delta); hit {
				abortChant(false, snippet)
			}

		case EventTextEnd:
			seg := findTextSeg(se.BlockIndex)
			if seg != nil {
				if se.Phase != "" {
					seg.phase = se.Phase
				}
				if activeText == seg {
					sealActiveText()
				} else if seg.sealed && seg.started && seg.phase != seg.emittedPhase {
					emitTextEnd(seg)
				}
			}

		case EventToolCallReady:
			thinkChant.Reset()
			textChant.Reset()
			if se.ToolCall != nil {
				sealActiveThink()
				sealActiveText()
				idx := len(res.toolCalls)
				tc := *se.ToolCall
				ordered = append(ordered, orderedSegRef{kind: orderedSegTool, idx: idx})
				tc.BlockOrder = len(ordered)
				res.toolCalls = append(res.toolCalls, tc)
			}

		case EventTruncatedTool:
			res.droppedTruncatedTool = true

		case EventUsage:
			if se.Usage != nil {
				u := pricedUsage(target, *se.Usage)
				uCopy := u
				res.usage = &uCopy
				emit(EngineEvent{Kind: EngineTurnUsage, Step: step, Usage: &u})
			}

		case EventFinish:
			if se.Finish != "" {
				res.stepFinish = se.Finish
			}
		}
	})

	sealActiveThink()
	sealActiveText()
	for _, seg := range thinkSegs {
		if seg.sealed && (seg.sig.String() != seg.emittedSig || seg.redacted != seg.emittedRedacted) {
			emitThinkEnd(seg)
		}
		if seg.id != "" && (seg.started || seg.emittedSig != "" || seg.emittedRedacted != "") {
			res.emittedThinkPartIDs = append(res.emittedThinkPartIDs, seg.id)
		}
	}

	for _, seg := range textSegs {
		if seg.sealed && seg.started && seg.phase != seg.emittedPhase {
			emitTextEnd(seg)
		}
	}

	for _, ref := range ordered {
		switch ref.kind {
		case orderedSegThink:
			seg := thinkSegs[ref.idx]
			txt := seg.text.String()
			sig := seg.sig.String()
			if txt != "" || sig != "" || seg.redacted != "" {
				res.asstBlocks = append(res.asstBlocks, ContentBlock{
					Type:      ContentThinking,
					Text:      txt,
					Signature: sig,
					Data:      seg.redacted,
				})
			}
		case orderedSegText:
			seg := textSegs[ref.idx]
			if txt := seg.text.String(); txt != "" {
				res.asstBlocks = append(res.asstBlocks, ContentBlock{
					Type:  ContentText,
					Text:  txt,
					Phase: seg.phase,
				})
			}
		case orderedSegTool:
			tc := res.toolCalls[ref.idx]
			res.asstBlocks = append(res.asstBlocks, ContentBlock{
				Type:      ContentToolUse,
				ID:        tc.ID,
				Name:      tc.Name,
				Input:     tc.Input,
				Signature: tc.Signature,
			})
		}
	}
	if res.chantingLoop {
		return res, fmt.Errorf("%w: %q", errStreamChantingLoop, res.chantingSnippet)
	}
	return res, parseErr
}

func isUnsupportedPromotedProtocolEndpoint(proto llm.StreamProtocol, err error) bool {
	var httpErr *llm.StreamHTTPError
	if !errors.As(err, &httpErr) || httpErr == nil {
		return false
	}
	if httpErr.StatusCode == http.StatusMethodNotAllowed ||
		httpErr.StatusCode == http.StatusNotImplemented {
		return true
	}
	lower := strings.ToLower(strings.TrimSpace(httpErr.Message))
	if httpErr.StatusCode == http.StatusNotFound {
		// Resource-level 404s prove the promoted endpoint exists (missing item ID
		// or unknown model); never downgrade an active /v1/responses turn on them.
		if strings.Contains(lower, "item with id ") ||
			strings.Contains(lower, "items are not persisted") ||
			strings.Contains(lower, "model_not_found") ||
			strings.Contains(lower, "model not found") ||
			(strings.Contains(lower, "the model ") && strings.Contains(lower, "does not exist")) {
			return false
		}
		return true
	}
	if proto != llm.ProtocolOpenAIResponses ||
		(httpErr.StatusCode != http.StatusBadRequest && httpErr.StatusCode != http.StatusUnprocessableEntity) {
		return false
	}
	if !strings.Contains(lower, "responses") && !strings.Contains(lower, "endpoint") && !strings.Contains(lower, "path") && !strings.Contains(lower, "route") {
		return false
	}
	return strings.Contains(lower, "unsupported") ||
		strings.Contains(lower, "not supported") ||
		strings.Contains(lower, "not implemented") ||
		strings.Contains(lower, "not found") ||
		strings.Contains(lower, "invalid url") ||
		strings.Contains(lower, "unknown path")
}

func (e *Engine) applyCompactWithBudget(
	msgs []Message,
	fullSystem, worktreeDir string,
	toolSpecs []ToolSpec,
	compactLimit int,
	thresholds turnContextThresholds,
	tracker *contextTokenTracker,
) ([]Message, bool) {
	if e == nil {
		return msgs, false
	}
	var compacted []Message
	if e.defaultCompact {
		return pruneOldToolResultsWithBudget(msgs, fullSystem, worktreeDir, toolSpecs, thresholds, tracker)
	}
	if e.compact != nil {
		compacted = e.compact(msgs, fullSystem, compactLimit)
		preserveSigned := tracker != nil && tracker.preserveSignedThinking
		out := stripPrefixInvalidatedHistoricalThinkingWithPolicy(msgs, compacted, preserveSigned)
		return out, messagesSliceMutated(msgs, out)
	}
	return msgs, false
}

// applyCompact runs workspace tool-result pruning and strips any historical
// thinking signatures prior to the latest plain user prompt whose preceding
// message prefix was mutated by compaction, preventing avoidable signature 400s
// on stateful relays while keeping active-turn extended thinking enabled.
func (e *Engine) applyCompact(msgs []Message, system, worktreeDir string, contextLimit int) []Message {
	if e == nil {
		return msgs
	}
	var compacted []Message
	if e.defaultCompact {
		compacted = pruneOldToolResultsInWorkspace(msgs, system, worktreeDir, contextLimit)
	} else if e.compact != nil {
		compacted = e.compact(msgs, system, contextLimit)
	} else {
		return msgs
	}
	return stripPrefixInvalidatedHistoricalThinking(msgs, compacted)
}

func lastPlainUserMessageIndex(msgs []Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role != RoleUser {
			continue
		}
		hasToolResult := false
		for _, b := range msgs[i].Content {
			if b.Type == ContentToolResult {
				hasToolResult = true
				break
			}
		}
		if !hasToolResult {
			return i
		}
	}
	return -1
}

func messageBlocksIdentical(a, b Message) bool {
	if a.Role != b.Role || len(a.Content) != len(b.Content) {
		return false
	}
	for i := range a.Content {
		ca, cb := a.Content[i], b.Content[i]
		if ca.Type != cb.Type || ca.Text != cb.Text || ca.Phase != cb.Phase ||
			ca.Signature != cb.Signature || ca.Data != cb.Data || ca.ID != cb.ID ||
			ca.Name != cb.Name || ca.ToolUseID != cb.ToolUseID || ca.IsError != cb.IsError ||
			string(ca.Input) != string(cb.Input) {
			return false
		}
	}
	return true
}

func stripPrefixInvalidatedHistoricalThinking(before, after []Message) []Message {
	return stripPrefixInvalidatedHistoricalThinkingWithPolicy(before, after, false)
}

func stripPrefixInvalidatedHistoricalThinkingWithPolicy(before, after []Message, preserveSigned bool) []Message {
	if len(before) != len(after) || len(after) == 0 {
		return after
	}
	lastPlainUser := lastPlainUserMessageIndex(after)
	if lastPlainUser <= 0 {
		return after
	}
	firstMutated := -1
	for i := 0; i < lastPlainUser; i++ {
		if !messageBlocksIdentical(before[i], after[i]) {
			firstMutated = i
			break
		}
	}
	if firstMutated < 0 {
		return after
	}
	var copied []Message
	for idx := firstMutated + 1; idx < lastPlainUser; idx++ {
		if after[idx].Role != RoleAssistant {
			continue
		}
		hasStrippableThinking := false
		for _, b := range after[idx].Content {
			if b.Type == ContentThinking && (!preserveSigned || b.Signature == "") {
				hasStrippableThinking = true
				break
			}
		}
		if !hasStrippableThinking {
			continue
		}
		if copied == nil {
			copied = append([]Message(nil), after...)
		}
		kept := make([]ContentBlock, 0, len(after[idx].Content))
		for _, b := range after[idx].Content {
			if b.Type == ContentThinking && (!preserveSigned || b.Signature == "") {
				continue
			}
			kept = append(kept, b)
		}
		if len(kept) == 0 {
			kept = append(kept, ContentBlock{Type: ContentText, Text: "[reasoning omitted]"})
		}
		copied[idx] = Message{Role: RoleAssistant, Content: kept}
	}
	if copied != nil {
		return copied
	}
	return after
}
