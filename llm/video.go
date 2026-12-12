package llm

import (
	"net/url"
	"strings"
)

// SupportsClientVideoRead is a wire capability, not an output modality. Don't
// infer it on Codex OAuth, Chat Completions, or gateways sharing the model ID.
func (t StreamTarget) SupportsClientVideoRead() bool {
	if t.Protocol != ProtocolOpenAIResponses || t.ModelID != "gpt-6.3-astra" || t.FallbackOpenAI {
		return false
	}
	u, err := url.Parse(t.BaseURL)
	if err != nil || u.Scheme != "https" || !strings.EqualFold(u.Host, "api.openai.com") || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return false
	}
	p := strings.TrimRight(u.EscapedPath(), "/")
	return p == "/v1" || p == "/v1/responses"
}
