package agent

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

var (
	openAIResponsesReasoningModelRe = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:codex|gpt-(?:[5-9]|[1-9]\d+)(?:$|[._:-])|o(?:[13-9]|[1-9]\d+)(?:$|[._:-]))`)
	openAIOSeriesModelRe            = regexp.MustCompile(`(?i)(?:^|[/:_-])o(?:[13-9]|[1-9]\d+)(?:$|[._:-])`)
	openAIXHighModelRe              = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:gpt-(?:5\.(?:[2-9]|[1-9]\d+)|[6-9]|[1-9]\d+)(?:$|[._:-])|.*-codex-max(?:$|[._:-]))`)
	openAIMaxEffortModelRe          = regexp.MustCompile(`(?i)(?:^|[/:_-])gpt-(?:[6-9]|[1-9]\d+)(?:$|[._:-])`)
	openAIProHighOnlyRe             = regexp.MustCompile(`(?i)(?:^|[/:_-])gpt-[56]-pro(?:$|-\d{4}-\d\d-\d\d$|[._:-])`)
	openAIGPT5MinorProRe            = regexp.MustCompile(`(?i)(?:^|[/:_-])gpt-5\.(?:[2-9]|[1-9]\d+)-pro(?:$|-\d{4}-\d\d-\d\d$|[._:-])`)
	openAIMiniHighCapRe             = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:gpt-5(?:\.1)?-(?:mini|nano|codex-mini)|codex-mini)(?:$|[._:-])`)
	nonReasoningOpenAIModelRe       = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:chatgpt-4o|gpt-4o|gpt-4\.1|gpt-4\.5|gpt-4(?:$|-turbo|-0\d{3}|-1\d{3}|-32k|-vision)|gpt-3\.5|gpt-(?:[5-9]|[1-9]\d+)(?:\.\d+)?-chat)(?:$|[._:-])`)
	proxyBakedEffortSuffixRe        = regexp.MustCompile(`(?i)(?:-(?:low|medium|high|xhigh|max)|:thinking)$`)
	proxyBakedMaxEffortFamilyRe     = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:claude|gpt|gemini|codex|o(?:[13-9]|[1-9]\d+))(?:$|[._:-])`)
)

func clampOpenAIReasoningEffort(target llm.StreamTarget, effort string) string {
	eff := llm.NormalizeEffortName(effort)
	if eff == "" || !isOpenAIResponsesReasoningModel(target.ModelID) {
		return eff
	}
	lower := strings.ToLower(strings.TrimSpace(target.ModelID))
	if openAIProHighOnlyRe.MatchString(lower) {
		return "high"
	}
	if openAIGPT5MinorProRe.MatchString(lower) {
		switch eff {
		case "low":
			return "medium"
		case "max":
			return "xhigh"
		default:
			return eff
		}
	}
	if openAIOSeriesModelRe.MatchString(lower) || openAIMiniHighCapRe.MatchString(lower) {
		if eff == "xhigh" || eff == "max" {
			return "high"
		}
		return eff
	}
	officialHost := isOfficialOpenAIResponsesHost(target) || isStrictOpenAIChatHost(target) || isCodexBackendTarget(target)
	if officialHost && !openAIXHighModelRe.MatchString(lower) && (eff == "xhigh" || eff == "max") {
		return "high"
	}
	if eff == "max" && !openAIMaxEffortModelRe.MatchString(lower) {
		if openAIXHighModelRe.MatchString(lower) {
			return "xhigh"
		}
		return "high"
	}
	return eff
}

func hasProxyBakedEffortSuffixForTarget(target llm.StreamTarget) bool {
	if isOfficialOpenAIResponsesHost(target) || isStrictOpenAIChatHost(target) || isCodexBackendTarget(target) {
		return false
	}
	lower := strings.ToLower(strings.TrimSpace(target.ModelID))
	if !proxyBakedEffortSuffixRe.MatchString(lower) {
		return false
	}
	// Real upstream models whose names end in "-max" (e.g. qwen-max, glm-5-max,
	// minimax-m2-max, mistral-max, *-codex-max) are not proxy effort suffixes;
	// only treat "-max" as baked for families whose proxies append effort tiers.
	if strings.HasSuffix(lower, "-max") {
		if strings.HasSuffix(lower, "-codex-max") || !proxyBakedMaxEffortFamilyRe.MatchString(lower) {
			return false
		}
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
	eff, _ := resolveOpenAIReasoningEffort(req)
	return eff
}

func resolveOpenAIReasoningEffort(req ModelRequest) (effort string, disabled bool) {
	if req.Target.EffortBakedIn || isKnownNonReasoningOpenAIModel(req.Target.ModelID) {
		return "", false
	}
	if strings.EqualFold(strings.TrimSpace(req.Effort), "none") {
		return "", true
	}
	eff := llm.NormalizeEffortName(req.Effort)
	if eff == "" {
		// GPT-5.1/5.2/5.4 default server-side to effort="none" when `reasoning` is
		// omitted; default unset effort to "medium" for OpenAI reasoning models so
		// CLI/SDK/subagent/default-effort turns keep chain-of-thought active.
		if !isOpenAIResponsesReasoningModel(req.Target.ModelID) || hasProxyBakedEffortSuffixForTarget(req.Target) {
			return "", false
		}
		eff = "medium"
	}
	if len(req.Target.Variants) == 0 {
		if hasProxyBakedEffortSuffixForTarget(req.Target) {
			return "", false
		}
		return clampOpenAIReasoningEffort(req.Target, eff), false
	}
	clamped, variant := reasoningVariantWithKeyForEffort(req.Target.Variants, eff)
	if variant == nil {
		return "", false
	}
	for _, key := range []string{"reasoningEffort", "reasoning_effort", "effort"} {
		if v, _ := variant[key].(string); strings.TrimSpace(v) != "" {
			v = strings.TrimSpace(v)
			if strings.EqualFold(v, "none") {
				return "", true
			}
			if llm.NormalizeEffortName(v) != "" {
				return clampOpenAIReasoningEffort(req.Target, v), false
			}
			return v, false
		}
	}
	return clampOpenAIReasoningEffort(req.Target, clamped), false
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
	return reasoningVariantWithKeyForEffort(req.Target.Variants, req.Effort)
}

func reasoningVariantWithKeyForEffort(variants map[string]any, rawEffort string) (string, map[string]any) {
	effort := llm.NormalizeEffortName(rawEffort)
	if effort == "" || len(variants) == 0 {
		return "", nil
	}
	var supported []string
	for key, raw := range variants {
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
	variant, _ := variants[effort].(map[string]any)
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
