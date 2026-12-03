package agent

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

var (
	openAIResponsesReasoningModelRe = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:codex|gpt-(?:5|6|7)(?:$|[._:-])|o[134](?:$|[._:-]))`)
	nonReasoningOpenAIModelRe       = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:chatgpt-4o|gpt-4o|gpt-4\.1|gpt-4\.5|gpt-4(?:$|-turbo|-0\d{3}|-1\d{3}|-32k|-vision)|gpt-3\.5|gpt-[567](?:\.\d+)?-chat)(?:$|[._:-])`)
	proxyBakedEffortSuffixRe        = regexp.MustCompile(`(?i)(?:-(?:low|medium|high|xhigh|max)|:thinking)$`)
)

func hasProxyBakedEffortSuffixForTarget(target llm.StreamTarget) bool {
	if isOfficialOpenAIResponsesHost(target) || isStrictOpenAIChatHost(target) || isCodexBackendTarget(target) {
		return false
	}
	lower := strings.ToLower(strings.TrimSpace(target.ModelID))
	if !proxyBakedEffortSuffixRe.MatchString(lower) {
		return false
	}
	// Real upstream models whose names end in "-max" (not a proxy effort tier).
	if strings.HasSuffix(lower, "-codex-max") || (strings.Contains(lower, "qwen") && strings.HasSuffix(lower, "-max")) {
		return false
	}
	return true
}

// isKnownNonReasoningOpenAIModel reports whether modelID belongs to an OpenAI
// chat family (e.g. gpt-4o, gpt-4.1-mini, gpt-4.1-nano) that rejects
// reasoning_effort / reasoning.effort with HTTP 400.
func isKnownNonReasoningOpenAIModel(modelID string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelID))
	if lower == "" {
		return false
	}
	return nonReasoningOpenAIModelRe.MatchString(lower)
}

// openaiReasoningEffort resolves the effective effort string for OpenAI Chat
// and Responses payloads. Known non-reasoning models omit the field entirely;
// when Target.Variants is populated, effort is clamped to configured variants.
func openaiReasoningEffort(req ModelRequest) string {
	eff := llm.NormalizeEffortName(req.Effort)
	if eff == "" || req.Target.EffortBakedIn || isKnownNonReasoningOpenAIModel(req.Target.ModelID) {
		return ""
	}
	if len(req.Target.Variants) == 0 {
		if hasProxyBakedEffortSuffixForTarget(req.Target) {
			return ""
		}
		return eff
	}
	clamped, variant := reasoningVariantWithKey(req)
	if variant == nil {
		return ""
	}
	for _, key := range []string{"reasoningEffort", "reasoning_effort", "effort"} {
		if v, _ := variant[key].(string); strings.TrimSpace(v) != "" {
			v = strings.TrimSpace(v)
			if strings.EqualFold(v, "none") {
				return ""
			}
			return v
		}
	}
	return clamped
}

// isOpenAIResponsesReasoningModel reports whether modelID supports encrypted
// reasoning persistence on stateless (store=false) OpenAI Responses requests.
func isOpenAIResponsesReasoningModel(modelID string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelID))
	if lower == "" || strings.Contains(lower, "gpt-oss") || strings.Contains(lower, "oss-") || isKnownNonReasoningOpenAIModel(lower) {
		return false
	}
	return openAIResponsesReasoningModelRe.MatchString(lower)
}

// reasoningVariant selects the same model-specific tier used by OpenCode.
// Empty variants explicitly mean that this model has no configured reasoning
// options; never add unsupported parameters just because the UI has an effort.
func reasoningVariant(req ModelRequest) map[string]any {
	_, variant := reasoningVariantWithKey(req)
	return variant
}

func reasoningVariantWithKey(req ModelRequest) (string, map[string]any) {
	effort := llm.NormalizeEffortName(req.Effort)
	if effort == "" || len(req.Target.Variants) == 0 {
		return "", nil
	}
	var supported []string
	for key, raw := range req.Target.Variants {
		if variant, ok := raw.(map[string]any); ok {
			if disabled, _ := variant["disabled"].(bool); !disabled {
				supported = append(supported, key)
			}
		}
	}
	if len(supported) == 0 {
		return "", nil
	}
	effort = llm.ClampEffortToSupported(effort, supported, "")
	variant, _ := req.Target.Variants[effort].(map[string]any)
	return effort, variant
}

func anthropicThinking(req ModelRequest, maxTokens int) (map[string]any, string, error) {
	variant := reasoningVariant(req)
	thinking, _ := variant["thinking"].(map[string]any)
	kind, _ := thinking["type"].(string)
	switch kind {
	case "adaptive":
		effort, _ := variant["effort"].(string)
		return map[string]any{"type": "adaptive"}, strings.TrimSpace(effort), nil
	case "enabled":
		budget := intFromAny(thinking["budgetTokens"])
		if budget <= 0 {
			budget = intFromAny(thinking["budget_tokens"])
		}
		if budget <= 0 {
			return nil, "", fmt.Errorf("enabled thinking requires a positive token budget")
		}
		budget = min(budget, maxTokens-1)
		if budget < 1024 {
			return nil, "", fmt.Errorf("output limit %d cannot fit the minimum thinking budget of 1024 tokens", maxTokens)
		}
		return map[string]any{"type": "enabled", "budget_tokens": budget}, "", nil
	case "disabled", "":
		return nil, "", nil
	default:
		return nil, "", fmt.Errorf("unsupported thinking mode %q", kind)
	}
}
