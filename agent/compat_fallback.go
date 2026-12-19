package agent

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"sync"

	"github.com/hoxiai/hoxi-agent/llm"
)

const maxCompatMemoEntries = 256

type targetCompatMemo struct {
	mu              sync.Mutex
	noReasoning     map[string]struct{}
	legacyMaxTokens map[string]struct{}
}

func (m *targetCompatMemo) reasoningDisabled(target llm.StreamTarget) bool {
	if m == nil {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	_, ok := m.noReasoning[fastModeMemoKey(target)]
	return ok
}

func (m *targetCompatMemo) markNoReasoning(target llm.StreamTarget) {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.noReasoning == nil || len(m.noReasoning) >= maxCompatMemoEntries {
		m.noReasoning = make(map[string]struct{})
	}
	m.noReasoning[fastModeMemoKey(target)] = struct{}{}
}

func (m *targetCompatMemo) usesLegacyMaxTokens(target llm.StreamTarget) bool {
	if m == nil {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	_, ok := m.legacyMaxTokens[fastModeMemoKey(target)]
	return ok
}

func (m *targetCompatMemo) markLegacyMaxTokens(target llm.StreamTarget) {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.legacyMaxTokens == nil || len(m.legacyMaxTokens) >= maxCompatMemoEntries {
		m.legacyMaxTokens = make(map[string]struct{})
	}
	m.legacyMaxTokens[fastModeMemoKey(target)] = struct{}{}
}

func isCompatParamRejection(lower string) bool {
	if strings.Contains(lower, "must be less than") ||
		strings.Contains(lower, "must be greater than") ||
		strings.Contains(lower, "must be at least") {
		return false
	}
	return strings.Contains(lower, "unknown") ||
		strings.Contains(lower, "unsupported") ||
		strings.Contains(lower, "unrecognized") ||
		strings.Contains(lower, "not supported") ||
		strings.Contains(lower, "does not support") ||
		strings.Contains(lower, "not allowed") ||
		strings.Contains(lower, "not permitted") ||
		strings.Contains(lower, "extra inputs") ||
		strings.Contains(lower, "unexpected") ||
		strings.Contains(lower, "invalid") ||
		strings.Contains(lower, "cannot be set")
}

func requestBodyContainsReasoningParam(body []byte) bool {
	if len(body) == 0 {
		return false
	}
	var payload map[string]any
	if json.Unmarshal(body, &payload) != nil || payload == nil {
		return false
	}
	for _, key := range []string{"reasoning_effort", "reasoning", "output_config", "thinking"} {
		if _, ok := payload[key]; ok {
			return true
		}
	}
	if genCfg, ok := payload["generationConfig"].(map[string]any); ok {
		if _, hasTC := genCfg["thinkingConfig"]; hasTC {
			return true
		}
	}
	return false
}

func isCompatStatus(err error) bool {
	var httpErr *llm.StreamHTTPError
	if !errors.As(err, &httpErr) || httpErr == nil {
		return false
	}
	return httpErr.StatusCode == http.StatusBadRequest || httpErr.StatusCode == http.StatusUnprocessableEntity
}

func isUnsupportedReasoningParamError(err error) bool {
	if err == nil || isContextOverflowError(err) || isRecoverableThinkingSignatureError(err) || !isCompatStatus(err) {
		return false
	}
	lower := strings.ToLower(err.Error())
	if !isCompatParamRejection(lower) {
		return false
	}
	for _, field := range []string{
		"reasoning_effort", "reasoning effort",
		"output_config", "thinking_level", "thinkinglevel",
		"thinking_config", "thinkingconfig", "budget_tokens",
	} {
		if strings.Contains(lower, field) {
			return true
		}
	}
	return strings.Contains(lower, "\"reasoning\"") || strings.Contains(lower, "'reasoning'") ||
		strings.Contains(lower, "parameter reasoning") || strings.Contains(lower, "field reasoning") ||
		strings.Contains(lower, "reasoning is not supported")
}

func isUnsupportedMaxCompletionTokensError(err error) bool {
	if err == nil || isContextOverflowError(err) || !isCompatStatus(err) {
		return false
	}
	lower := strings.ToLower(err.Error())
	return strings.Contains(lower, "max_completion_tokens") && isCompatParamRejection(lower)
}

// A rejected tier can be retried without reasoning for this turn, but is not
// evidence that other turns (or sessions) cannot use the field at all. Only
// cache explicit field rejections; ambiguous validation errors stay local.
func rejectsReasoningField(err error) bool {
	msg := strings.ToLower(err.Error())
	if strings.Contains(msg, "value") || strings.Contains(msg, "must be one of") {
		return false
	}
	for _, phrase := range []string{
		"unknown parameter", "unsupported parameter", "unrecognized parameter", "does not support parameter",
		"unknown field", "unsupported field", "unrecognized field", "extra inputs are not permitted",
		"reasoning is not supported", "reasoning_effort is not supported",
	} {
		if strings.Contains(msg, phrase) {
			return true
		}
	}
	return false
}

func rewriteMaxCompletionTokensToLegacy(body []byte) ([]byte, bool) {
	if len(body) == 0 {
		return body, false
	}
	var payload map[string]any
	if json.Unmarshal(body, &payload) != nil || payload == nil {
		return body, false
	}
	val, ok := payload["max_completion_tokens"]
	if !ok {
		return body, false
	}
	if _, hasLegacy := payload["max_tokens"]; !hasLegacy {
		payload["max_tokens"] = val
	}
	delete(payload, "max_completion_tokens")
	updated, err := json.Marshal(payload)
	if err != nil {
		return body, false
	}
	return updated, true
}

func (e *Engine) applyMemoizedTargetCompat(target *llm.StreamTarget, effectiveEffort *string, effectiveFast *bool) {
	if e == nil || target == nil {
		return
	}
	if effectiveFast != nil && *effectiveFast {
		if _, blocked := e.noFastMode.Load(fastModeMemoKey(*target)); blocked {
			*effectiveFast = false
		}
	}
	if e.compat.reasoningDisabled(*target) {
		if effectiveEffort != nil {
			*effectiveEffort = ""
		}
		target.EffortBakedIn = true
	}
}

func (e *Engine) tryOpenCompatDowngrade(
	openErr error,
	reqBody []byte,
	target *llm.StreamTarget,
	effectiveEffort *string,
	effectiveFast *bool,
	stepReasoningDropped *bool,
	stepLegacyMaxTokens *bool,
) bool {
	if e == nil || target == nil || openErr == nil {
		return false
	}
	if effectiveFast != nil && *effectiveFast && isUnsupportedFastModeError(openErr) {
		*effectiveFast = false
		e.noFastMode.Store(fastModeMemoKey(*target), struct{}{})
		return true
	}
	if stepReasoningDropped != nil && !*stepReasoningDropped &&
		requestBodyContainsReasoningParam(reqBody) &&
		isUnsupportedReasoningParamError(openErr) {
		*stepReasoningDropped = true
		if effectiveEffort != nil {
			*effectiveEffort = ""
		}
		target.EffortBakedIn = true
		if rejectsReasoningField(openErr) {
			e.compat.markNoReasoning(*target)
		}
		return true
	}
	if stepLegacyMaxTokens != nil && !*stepLegacyMaxTokens &&
		target.Protocol == llm.ProtocolOpenAI &&
		isUnsupportedMaxCompletionTokensError(openErr) {
		*stepLegacyMaxTokens = true
		e.compat.markLegacyMaxTokens(*target)
		return true
	}
	return false
}
