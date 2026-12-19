package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	codexTurnStateHeader   = "X-Codex-Turn-State"
	maxCodexTurnStateBytes = 4096
)

func isValidCodexTurnState(val string) bool {
	if val == "" || len(val) > maxCodexTurnStateBytes {
		return false
	}
	for i := 0; i < len(val); i++ {
		b := val[i]
		if (b < 0x20 && b != '\t') || b == 0x7f {
			return false
		}
	}
	return true
}

func extractCodexTurnStateHeader(h http.Header) string {
	if h == nil {
		return ""
	}
	val := strings.TrimSpace(h.Get(codexTurnStateHeader))
	if val == "" {
		for k, vs := range h {
			if strings.EqualFold(k, codexTurnStateHeader) && len(vs) > 0 {
				val = strings.TrimSpace(vs[0])
				break
			}
		}
	}
	if !isValidCodexTurnState(val) {
		return ""
	}
	return val
}

func applyCodexTurnStateHeader(req *llm.StreamHTTPRequest, turnState string) {
	if req == nil || req.Target.Protocol != llm.ProtocolOpenAIResponses {
		return
	}
	state := strings.TrimSpace(turnState)
	if !isValidCodexTurnState(state) {
		return
	}
	for k := range req.ExtraHeaders {
		if strings.EqualFold(k, codexTurnStateHeader) {
			return
		}
	}
	headers := make(map[string]string, len(req.ExtraHeaders)+1)
	for k, v := range req.ExtraHeaders {
		headers[k] = v
	}
	headers[codexTurnStateHeader] = state
	req.ExtraHeaders = headers
}

// openTurnStream echoes the first valid routing token only within the current
// RunTurn and target. Attach to a per-attempt copy so retries see a token from
// response headers even when the stream body failed to finish.
func (e *Engine) openTurnStream(ctx context.Context, req llm.StreamHTTPRequest, state *string) (*http.Response, error) {
	if req.Target.Protocol == llm.ProtocolOpenAI {
		return e.openChatStream(ctx, req)
	}
	if state == nil || req.Target.Protocol != llm.ProtocolOpenAIResponses {
		return e.stream.OpenStream(ctx, req)
	}
	applyCodexTurnStateHeader(&req, *state)
	resp, err := e.stream.OpenStream(ctx, req)
	if *state == "" && err == nil && resp != nil {
		*state = extractCodexTurnStateHeader(resp.Header)
	}
	return resp, err
}

func isCodexBackendTarget(target llm.StreamTarget) bool {
	return llm.IsCodexBackendURL(target.BaseURL)
}

var freeformApplyPatchModelRe = regexp.MustCompile(`(?i)(?:^|[/:_-])(?:codex|gpt-(?:[5-9]|[1-9]\d+)(?:$|[._:-]))`)

func isOfficialOpenAIResponsesHost(target llm.StreamTarget) bool {
	raw := strings.TrimSpace(target.BaseURL)
	if raw == "" {
		return false
	}
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	return host == "api.openai.com" || strings.HasSuffix(host, ".openai.com")
}

// supportsFreeformApplyPatch enables OpenAI Responses native freeform custom
// apply_patch on official OpenAI and ChatGPT Codex endpoints for GPT-5/6/Codex
// models, avoiding fragile JSON string escaping of multi-file diffs while
// keeping third-party Responses-compatible relays on standard function tools.
func supportsFreeformApplyPatch(target llm.StreamTarget) bool {
	if target.Protocol != llm.ProtocolOpenAIResponses {
		return false
	}
	if !isCodexBackendTarget(target) && !isOfficialOpenAIResponsesHost(target) {
		return false
	}
	lower := strings.ToLower(strings.TrimSpace(target.ModelID))
	if lower == "" || strings.Contains(lower, "gpt-oss") || strings.Contains(lower, "oss-") || isKnownNonReasoningOpenAIModel(lower) {
		return false
	}
	return freeformApplyPatchModelRe.MatchString(lower)
}

func freeformApplyPatchDescription(base string) string {
	const spec = "\nEmit raw patch text directly (no JSON wrapper and no markdown code fences) using:\n*** Begin Patch\n*** Update File: <path>\n*** Move to: <new_path> (optional)\n@@ <unique anchor>\n context line\n-old line\n+new line\n*** End of File (optional, only at file end)\n*** Add File: <new_path>\n+file line\n*** Delete File: <path>\n*** End Patch"
	return strings.TrimSpace(base) + spec
}

func extractFreeformApplyPatchInput(raw json.RawMessage) string {
	var obj map[string]any
	if json.Unmarshal(raw, &obj) == nil {
		if len(obj) == 1 {
			for _, key := range []string{"patch", "diff"} {
				if s, ok := obj[key].(string); ok {
					return s
				}
			}
		}
		// Never replay compacted JSON metadata as freeform custom_tool_call input.
		if prunedMsg, ok := obj["_prunedInput"].(string); ok && prunedMsg != "" {
			var files []string
			if rawFiles, ok := obj["files"].([]any); ok {
				for _, f := range rawFiles {
					if s, ok := f.(string); ok && s != "" {
						files = append(files, s)
					}
				}
			}
			if len(files) > 0 {
				return fmt.Sprintf("*** Begin Patch\n*** Note: %s (%s)\n*** End Patch", prunedMsg, strings.Join(files, ", "))
			}
			return fmt.Sprintf("*** Begin Patch\n*** Note: %s\n*** End Patch", prunedMsg)
		}
	}
	return strings.TrimSpace(string(raw))
}

func wrapCustomToolCallInput(name, rawInput string) (json.RawMessage, error) {
	trimmed := strings.TrimSpace(rawInput)
	if name == "apply_patch" {
		if strings.HasPrefix(trimmed, "{") && json.Valid([]byte(trimmed)) {
			var obj map[string]any
			if json.Unmarshal([]byte(trimmed), &obj) == nil {
				if _, ok := obj["patch"].(string); ok {
					return json.RawMessage(trimmed), nil
				}
				if _, ok := obj["diff"].(string); ok {
					return json.RawMessage(trimmed), nil
				}
			}
		}
		encoded, err := json.Marshal(map[string]string{"patch": rawInput})
		if err != nil {
			return nil, err
		}
		return json.RawMessage(encoded), nil
	}
	if strings.HasPrefix(trimmed, "{") && json.Valid([]byte(trimmed)) {
		return json.RawMessage(trimmed), nil
	}
	encoded, err := json.Marshal(map[string]string{"input": rawInput})
	if err != nil {
		return nil, err
	}
	return json.RawMessage(encoded), nil
}

func extractResponsesReasoningSummary(item map[string]any) string {
	summaries, ok := item["summary"].([]any)
	if !ok {
		return ""
	}
	var parts []string
	for _, s := range summaries {
		if sm, _ := s.(map[string]any); sm != nil {
			if txt, _ := sm["text"].(string); txt != "" {
				parts = append(parts, txt)
			}
		}
	}
	return strings.Join(parts, "\n\n")
}
