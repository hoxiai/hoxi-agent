package agent

import (
	"regexp"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

// openAIApplyPatchModelRe matches OpenAI/Codex model families post-trained on
// the count-free "*** Begin Patch" apply_patch envelope format. Other families
// (Gemini, Claude, DeepSeek, Qwen, Grok, etc.) achieve markedly higher
// first-try accuracy with edit + multiedit.
var openAIApplyPatchModelRe = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:codex|gpt-(?:4\.1|[5-9]|[1-9]\d+)(?:$|[._:-])|o(?:[3-9]|[1-9]\d+)(?:$|[._:-]))`)

func configuredEditToolSurface(cfgDoc map[string]any) string {
	if cfgDoc == nil {
		return ""
	}
	if v, ok := cfgDoc["edit_tool_surface"].(string); ok {
		if s := strings.ToLower(strings.TrimSpace(v)); s != "" {
			return s
		}
	}
	if exp, ok := cfgDoc["experimental"].(map[string]any); ok {
		if v, ok := exp["edit_tool_surface"].(string); ok {
			return strings.ToLower(strings.TrimSpace(v))
		}
	}
	return ""
}

// prefersApplyPatchModel reports whether target should use apply_patch as its
// primary multi-edit tool instead of edit + multiedit. Empty model IDs keep
// apply_patch enabled for backwards-compatible unit callers.
func prefersApplyPatchModel(target llm.StreamTarget, cfgDoc map[string]any) bool {
	switch configuredEditToolSurface(cfgDoc) {
	case "apply_patch", "patch":
		return true
	case "multiedit", "edit":
		return false
	}
	lower := strings.ToLower(strings.TrimSpace(target.ModelID))
	if lower == "" {
		return true
	}
	if strings.Contains(lower, "gpt-oss") || strings.Contains(lower, "oss-") {
		return false
	}
	return openAIApplyPatchModelRe.MatchString(lower)
}

func historyUsesToolName(history []Message, name string) bool {
	for _, m := range history {
		for _, b := range m.Content {
			if b.Type == ContentToolUse && b.Name == name {
				return true
			}
		}
	}
	return false
}
