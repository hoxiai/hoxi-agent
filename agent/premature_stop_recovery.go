package agent

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	maxPrematureStopRecoveries   = 1
	maxTransitionalPreambleRunes = 400
	maxMissingUsageStopRunes     = 600

	prematureStopReasonCommentaryOnly       = "commentary_only"
	prematureStopReasonTransitionalPreamble = "transitional_preamble"
	prematureStopReasonMissingUsageStop     = "missing_usage_stop"
)

var nativeTransitionalSentencePrefixes = []string{
	"let me ",
	"let's ",
	"now let me ",
	"first, let me ",
	"first let me ",
	"next, let me ",
	"next let me ",
	"so let me ",
	"then let me ",
	"i will now ",
	"i'll now ",
	"i will first ",
	"i'll first ",
	"i am going to ",
	"i'm going to ",
	"now i will ",
	"now i'll ",
	"next, i will ",
	"next, i'll ",
	"next i will ",
	"next i'll ",
	"now verify ",
	"now check ",
	"now inspect ",
	"now run ",
	"now start ",
	"now test ",
	"now fix ",
	"让我",
	"先让我",
	"接下来让我",
	"下面让我",
	"我现在",
	"接下来我",
	"下面我",
	"我先",
	"我会先",
	"我来",
	"我接着",
	"我继续",
	"先看看",
	"先检查",
	"先查看",
	"先复核",
	"先核对",
	"先验证",
	"先确认",
	"先排查",
	"先测试",
	"先执行",
	"先运行",
	"接着检查",
	"继续检查",
	"接下来检查",
	"接下来验证",
	"现在检查",
	"现在验证",
	"现在复跑",
	"现在开始",
	"现在启动",
	"现在执行",
	"现在运行",
	"正在检查",
	"正在查看",
	"正在复核",
	"正在核对",
	"正在验证",
	"正在排查",
}

var nativeTransitionalClausePrefixes = []string{
	"let me ",
	"now let me ",
	"then let me ",
	"so let me ",
	"i will now ",
	"i'll now ",
	"i will first ",
	"i'll first ",
	"让我",
	"先让我",
	"接下来让我",
	"我现在",
	"接下来我",
	"我先",
	"我会先",
	"我来",
}

var nativeLeadInActionPrefixes = []string{
	"let me first ",
	"first, let me ",
	"first let me ",
	"i'll first ",
	"i will first ",
	"i'll now ",
	"i will now ",
	"我先",
	"我会先",
	"我现在先",
	"先让我",
	"让我先",
	"我来先",
}

var prematureStopCompletionPrefixes = []string{
	"done",
	"fixed",
	"completed",
	"all done",
	"resolved",
	"yes,",
	"yes.",
	"no,",
	"no.",
	"ok,",
	"ok.",
	"sure,",
	"sure.",
	"已修好",
	"已修复",
	"已改好",
	"已完成",
	"已提交",
	"已上线",
	"已部署",
	"已处理",
	"已解决",
	"已验证",
	"好了",
	"是的",
	"对，",
	"对。",
	"好的",
	"没问题",
	"确认",
}

func (t *contextTokenTracker) hasObservedUsage() bool {
	return t != nil && (t.hasObservation || t.scale > 0)
}

func (r stepStreamResult) hasReasoning() bool {
	for _, block := range r.asstBlocks {
		if block.Type == ContentThinking && (strings.TrimSpace(block.Text) != "" || block.Signature != "" || block.Data != "") {
			return true
		}
	}
	return false
}

func (r stepStreamResult) hasFinalAnswerPhase() bool {
	for _, block := range r.asstBlocks {
		if block.Type == ContentText && strings.TrimSpace(block.Text) != "" && block.Phase == "final_answer" {
			return true
		}
	}
	return false
}

func (r stepStreamResult) joinedReplyText() string {
	var b strings.Builder
	for _, block := range r.asstBlocks {
		if block.Type != ContentText {
			continue
		}
		trimmed := strings.TrimSpace(block.Text)
		if trimmed == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(trimmed)
	}
	return b.String()
}

// classifyPrematureToolFreeStop detects a tool-free "stop" step that ended
// mid-task after emitting only an intermediate commentary/progress note
// (or an anomalous usage-less Responses completion from an upstream that
// normally reports usage) instead of issuing its announced tool calls.
func classifyPrematureToolFreeStop(
	streamed stepStreamResult,
	target llm.StreamTarget,
	effectiveMode string,
	toolSpecs []ToolSpec,
	tokenTracker *contextTokenTracker,
	step, maxSteps, priorRecoveries int,
) string {
	if priorRecoveries >= maxPrematureStopRecoveries || len(toolSpecs) == 0 || step >= maxSteps {
		return ""
	}
	if len(streamed.toolCalls) > 0 || streamed.hasFinalAnswerPhase() {
		return ""
	}
	if streamed.onlyCommentaryText() {
		return prematureStopReasonCommentaryOnly
	}
	text := streamed.joinedReplyText()
	if text == "" {
		return ""
	}
	if isNativeTransitionalActionPreamble(text) {
		return prematureStopReasonTransitionalPreamble
	}
	if target.Protocol == llm.ProtocolOpenAIResponses &&
		streamed.usage == nil &&
		tokenTracker.hasObservedUsage() &&
		!strings.EqualFold(strings.TrimSpace(effectiveMode), "ask") &&
		isCompactUnstructuredIncompleteReply(text, maxMissingUsageStopRunes) &&
		!hasAnyTextPrefix(strings.ToLower(strings.TrimSpace(text)), prematureStopCompletionPrefixes) {
		return prematureStopReasonMissingUsageStop
	}
	return ""
}

func appendPrematureStopRecoveryNotice(msgs []Message, reason string) []Message {
	notice := "[System notice: your previous message ended with an intermediate progress note without issuing any tool call. If you still need to inspect, edit, or run commands, call the appropriate tool(s) now; otherwise provide the complete final answer directly without repeating your previous note.]"
	if reason == prematureStopReasonMissingUsageStop {
		notice = "[System notice: your previous response ended unexpectedly without usage telemetry or tool calls before completing the task. Continue from where you stopped: call the appropriate tool(s) now if work remains, or provide your complete final answer directly without repeating the previous note.]"
	}
	return append(msgs, Message{
		Role:    RoleUser,
		Content: []ContentBlock{{Type: ContentText, Text: notice}},
	})
}

func (e *Engine) recordPrematureStopDiagnostic(sessionID string, target llm.StreamTarget, step int, reason string, streamed stepStreamResult) {
	entry := DiagnosticEntry{
		Kind:       "system",
		Level:      "warn",
		Source:     "agent",
		SessionID:  sessionID,
		ProviderID: target.ProviderID,
		ModelID:    target.ModelID,
		Message: fmt.Sprintf(
			"premature tool-free stop recovery: %s (step %d, textRunes %d, hasUsage %v, hasReasoning %v)",
			reason,
			step,
			utf8.RuneCountInString(streamed.joinedReplyText()),
			streamed.usage != nil,
			streamed.hasReasoning(),
		),
	}
	if e != nil && e.onDiagnostic != nil {
		e.onDiagnostic(entry)
		return
	}
	emitDiagnostic(entry)
}

func isCompactUnstructuredIncompleteReply(text string, maxRunes int) bool {
	s := strings.TrimSpace(text)
	if s == "" || utf8.RuneCountInString(s) > maxRunes {
		return false
	}
	if strings.Contains(s, "[[goal:") || strings.Contains(s, "```") {
		return false
	}
	norm := strings.ReplaceAll(s, "\r\n", "\n")
	lines := strings.Split(norm, "\n")
	nonEmpty := 0
	sawBlankAfterContent := false
	lastLine := ""
	for _, rawLine := range lines {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			if nonEmpty > 0 {
				sawBlankAfterContent = true
			}
			continue
		}
		if sawBlankAfterContent {
			return false
		}
		nonEmpty++
		if nonEmpty > 3 || isStructuredMarkdownLine(line) {
			return false
		}
		lastLine = line
	}
	if nonEmpty == 0 {
		return false
	}
	trimmedTail := strings.TrimRight(lastLine, "\"'`”’*_)）")
	for _, suffix := range []string{"?", "？", ":", "："} {
		if strings.HasSuffix(lastLine, suffix) || strings.HasSuffix(trimmedTail, suffix) {
			return false
		}
	}
	return true
}

func isConversationalLetMeKnow(lower string) bool {
	return strings.HasPrefix(lower, "let me know") ||
		strings.HasPrefix(lower, "让我知道") ||
		strings.HasPrefix(lower, "请让我知道")
}

func isNativeTransitionalActionPreamble(text string) bool {
	if !isCompactUnstructuredIncompleteReply(text, maxTransitionalPreambleRunes) {
		return false
	}
	sents := splitCompactSentences(text)
	if len(sents) == 0 || len(sents) > 3 {
		return false
	}
	last := strings.TrimLeft(strings.ToLower(sents[len(sents)-1]), " \t—-–,;，")
	if last != "" && !isConversationalLetMeKnow(last) {
		if hasAnyTextPrefix(last, nativeTransitionalSentencePrefixes) {
			return true
		}
		if clause := trailingClause(last); clause != "" && clause != last && !isConversationalLetMeKnow(clause) && hasAnyTextPrefix(clause, nativeTransitionalClausePrefixes) {
			return true
		}
	}
	if len(sents) <= 2 {
		first := strings.TrimLeft(strings.ToLower(sents[0]), " \t—-–,;，")
		if hasAnyTextPrefix(first, nativeLeadInActionPrefixes) && !isConversationalLetMeKnow(first) {
			for _, sent := range sents {
				if hasAnyTextPrefix(strings.TrimLeft(strings.ToLower(sent), " \t—-–,;，"), prematureStopCompletionPrefixes) {
					return false
				}
			}
			return true
		}
	}
	return false
}

func isStructuredMarkdownLine(line string) bool {
	if strings.HasPrefix(line, "#") || strings.HasPrefix(line, "- ") ||
		strings.HasPrefix(line, "* ") || strings.HasPrefix(line, "+ ") ||
		strings.HasPrefix(line, "> ") {
		return true
	}
	digits := 0
	for digits < len(line) && line[digits] >= '0' && line[digits] <= '9' {
		digits++
	}
	return digits > 0 && digits+1 < len(line) && (line[digits] == '.' || line[digits] == ')') && line[digits+1] == ' '
}

func splitCompactSentences(s string) []string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "\r\n", "\n"))
	if s == "" {
		return nil
	}
	var out []string
	start := 0
	flush := func(end int) {
		part := strings.TrimSpace(strings.TrimRight(s[start:end], ".!。！\"'`)）"))
		if part != "" {
			out = append(out, part)
		}
	}
	for i := 0; i < len(s); {
		r, width := utf8.DecodeRuneInString(s[i:])
		switch r {
		case '。', '！', '？', '；', '\n':
			flush(i)
			start = i + width
		case '.', '!', '?', ';':
			if i+width == len(s) || s[i+width] == ' ' || s[i+width] == '\t' || s[i+width] == '\n' {
				flush(i)
				start = i + width
			}
		}
		i += width
	}
	flush(len(s))
	return out
}

func trailingClause(s string) string {
	lastCut := -1
	for i := 0; i < len(s); {
		r, width := utf8.DecodeRuneInString(s[i:])
		if r == '，' || (r == ',' && i+width < len(s) && (s[i+width] == ' ' || s[i+width] == '\t')) {
			if rest := strings.TrimSpace(s[i+width:]); rest != "" {
				lastCut = i + width
			}
		}
		i += width
	}
	if lastCut < 0 {
		return s
	}
	return strings.TrimLeft(s[lastCut:], " \t—-–,;，")
}

func hasAnyTextPrefix(s string, prefixes []string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}
