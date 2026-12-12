package agent

import (
	"context"
	"strings"
	"time"
	"unicode"

	"github.com/hoxiai/hoxi-agent/llm"
)

func buildInPlaceCompactionPrompt(tail []Message) string {
	var scope string
	if role, quote := retainedTailAnchor(tail); quote != "" {
		scope = "Messages from the " + role + " message beginning \"" + quote + "\" onward will be retained verbatim after this checkpoint; summarize only earlier history and do not repeat those retained messages.\n\n"
	} else if len(tail) > 0 {
		scope = "The most recent message/tool exchange will be retained verbatim after this checkpoint; summarize only earlier history and do not repeat its raw payloads.\n\n"
	}
	return `<context_compaction_request>
This conversation is approaching the context budget and is being compacted into a technical checkpoint so work can continue seamlessly without older raw messages.

` + scope + `Do NOT call any tools. Respond with plain Markdown only.

Produce a concise technical checkpoint (aim for under 1200 tokens). Group related files and checks; do not repeat code or logs. Preserve exact identifiers and constraints:
1. Core user goal, active requirements, and explicit constraints/preferences.
2. Exact file paths read, created, or modified, plus key function/type symbols and architectural invariants.
3. Completed milestones, verified test/build results, and any errors encountered + how they were resolved.
4. Remaining TODO items and the exact next technical step.

Later explicit user corrections supersede earlier instructions. Output only the checkpoint content.
</context_compaction_request>`
}

func retainedTailAnchor(tail []Message) (role, quote string) {
	for _, m := range tail {
		if m.Role != RoleUser && m.Role != RoleAssistant {
			continue
		}
		for _, b := range m.Content {
			if b.Type != ContentText {
				continue
			}
			line := strings.Join(strings.FieldsFunc(b.Text, unicode.IsSpace), " ")
			line = strings.ReplaceAll(line, "\"", "'")
			if line == "" {
				continue
			}
			if runes := []rune(line); len(runes) > 120 {
				line = string(runes[:120]) + "…"
			}
			return string(m.Role), line
		}
		return "", ""
	}
	return "", ""
}

// inPlaceCompactionContext carries the active main-turn prefix parameters so
// proactive compaction can request a handoff summary in-place, reusing the
// provider's warm KV-cache prefix instead of re-sending an uncached transcript.
type inPlaceCompactionContext struct {
	budget         *turnCompaction
	Driver         ModelDriver
	Target         llm.StreamTarget
	SessionID      string
	CacheKey       string
	System         string
	SystemSuffix   string
	Tools          []ToolSpec
	Messages       []Message
	MaxTokens      int
	Effort         string
	FastMode       bool
	CacheWarm      bool
	MeasuredTokens int
	TurnState      *string
}

const minInPlaceCompactionHeadroom = 2048

func (c *inPlaceCompactionContext) eligible() bool {
	if c == nil || c.Driver == nil || !c.Target.HasEndpoint || !c.CacheWarm {
		return false
	}
	if c.Target.ContextLimit <= 0 {
		return false
	}
	// Require enough room in the window for the compaction instruction + output
	// so the in-place call will not immediately trip a 400 context overflow.
	return c.MeasuredTokens+minInPlaceCompactionHeadroom < c.Target.ContextLimit
}

// buildInPlaceCompactionMessages clones msgs and appends the compaction prompt
// while keeping messages[0 : len(msgs)-1] byte-identical (preserving upstream
// prompt-cache checkpoints) and maintaining strict user/assistant alternation.
func buildInPlaceCompactionMessages(msgs, tail []Message) []Message {
	out := make([]Message, len(msgs), len(msgs)+1)
	copy(out, msgs)
	promptBlock := ContentBlock{
		Type: ContentText,
		Text: buildInPlaceCompactionPrompt(tail),
	}
	if len(out) > 0 && out[len(out)-1].Role == RoleUser {
		last := out[len(out)-1]
		blocks := make([]ContentBlock, len(last.Content)+1)
		copy(blocks, last.Content)
		blocks[len(last.Content)] = promptBlock
		last.Content = blocks
		out[len(out)-1] = last
		return out
	}
	return append(out, Message{
		Role:    RoleUser,
		Content: []ContentBlock{promptBlock},
	})
}

// tryInPlaceCompaction requests a checkpoint summary using the exact same
// system prompt, tools, effort, and message prefix as the active turn so the
// provider hits its warm prompt cache. Any tool call, truncation, empty reply,
// or non-cancellation stream error returns ("", false) so the caller falls back
// transparently to chunked transcript summarization.
func (e *Engine) tryInPlaceCompaction(
	ctx context.Context,
	inPlace *inPlaceCompactionContext,
	msgs, tail []Message,
	record func(TokenUsage),
) (string, bool) {
	if e == nil || e.stream == nil || !inPlace.eligible() || ctx.Err() != nil {
		return "", false
	}
	sourceMsgs := msgs
	if len(inPlace.Messages) > 0 {
		sourceMsgs = inPlace.Messages
	}
	if len(sourceMsgs) == 0 {
		return "", false
	}
	compactionMsgs := buildInPlaceCompactionMessages(sourceMsgs, tail)
	maxTokens := inPlace.MaxTokens
	if inPlace.budget != nil {
		maxTokens = min(maxTokens, inPlace.budget.remainingOutput())
	}
	buildReq := func(disableTools bool) (llm.StreamHTTPRequest, error) {
		return inPlace.Driver.BuildRequest(ModelRequest{
			SessionID:    inPlace.SessionID,
			CacheKey:     inPlace.CacheKey,
			Target:       inPlace.Target,
			System:       inPlace.System,
			SystemSuffix: inPlace.SystemSuffix,
			Messages:     compactionMsgs,
			Tools:        inPlace.Tools,
			DisableTools: disableTools,
			MaxTokens:    maxTokens,
			Effort:       inPlace.Effort,
			FastMode:     inPlace.FastMode,
		})
	}
	disableTools := len(inPlace.Tools) > 0
	httpReq, err := buildReq(disableTools)
	if err != nil || inPlace.budget.beforeRequest(ctx) != nil {
		return "", false
	}
	openStarted := time.Now()
	resp, err := e.openTurnStream(ctx, httpReq, inPlace.TurnState)
	if err != nil && disableTools && isUnsupportedToolChoiceError(err) {
		// Some third-party relays reject tool_choice="none"; retry once with the
		// exact same Tools prefix and prompt-only tool prohibition to keep warm cache.
		if fallbackReq, fErr := buildReq(false); fErr == nil && inPlace.budget.beforeRequest(ctx) == nil {
			openStarted = time.Now()
			resp, err = e.openTurnStream(ctx, fallbackReq, inPlace.TurnState)
		}
	}
	headerLatency := time.Since(openStarted)
	if err != nil {
		return "", false
	}
	defer resp.Body.Close()
	defer inPlace.budget.reserveOutput(inPlace.Target, maxTokens)()

	var out strings.Builder
	var finishReason string
	var sawToolCall bool
	if err := inPlace.Driver.ParseSSE(ctx, resp.Body, func(se StreamEvent) {
		switch se.Kind {
		case EventUsage:
			if se.Usage != nil && record != nil {
				record(pricedUsage(inPlace.Target, *se.Usage))
			}
		case EventTextDelta:
			if se.Delta != "" {
				out.WriteString(se.Delta)
			}
		case EventToolCallReady, EventTruncatedTool:
			sawToolCall = true
		case EventFinish:
			if se.Finish != "" {
				finishReason = se.Finish
			}
		}
	}); err != nil {
		e.reportStreamOutcome(ctx, inPlace.Target, time.Since(openStarted), err)
		return "", false
	}
	e.reportStreamOutcome(ctx, inPlace.Target, headerLatency, nil)
	if sawToolCall || isTruncatedFinishReason(finishReason) {
		return "", false
	}
	summary := strings.TrimSpace(out.String())
	if summary == "" {
		return "", false
	}
	return summary, true
}
