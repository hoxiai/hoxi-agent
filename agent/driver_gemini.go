package agent

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

func isVertexOrLegacyV1GeminiURL(rawURL string) bool {
	raw := strings.TrimSpace(rawURL)
	if raw == "" {
		return false
	}
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	if host == "aiplatform.googleapis.com" || strings.HasSuffix(host, "-aiplatform.googleapis.com") {
		return true
	}
	p := strings.TrimRight(strings.ToLower(u.Path), "/")
	return p == "/v1" || strings.HasSuffix(p, "/v1") || strings.Contains(p, "/v1/models")
}

func shouldEchoGeminiCallID(callID string) bool {
	id := strings.TrimSpace(callID)
	if id == "" {
		return false
	}
	return !strings.HasPrefix(id, "call_gem_") &&
		!strings.HasPrefix(id, "call_oai_") &&
		!strings.HasPrefix(id, "toolu_")
}

func isEmptyGeminiObjectSchema(schema map[string]any) bool {
	if len(schema) == 0 {
		return true
	}
	typ, _ := schema["type"].(string)
	if !strings.EqualFold(strings.TrimSpace(typ), "object") {
		return false
	}
	props, _ := schema["properties"].(map[string]any)
	return len(props) == 0
}

// Gemini's typed Schema has only one type plus a nullable bit. More complex
// unions need parametersJsonSchema so no alternative or constraint is lost.
func geminiSimpleType(raw any) (primary string, nullable, ok bool) {
	var types []string
	switch v := raw.(type) {
	case nil:
		return "", false, true
	case string:
		return v, false, true
	case []string:
		types = v
	case []any:
		for _, item := range v {
			s, valid := item.(string)
			if !valid {
				return "", false, false
			}
			types = append(types, s)
		}
	default:
		return "", false, false
	}
	for _, typ := range types {
		if strings.EqualFold(strings.TrimSpace(typ), "null") {
			nullable = true
		} else if primary == "" {
			primary = typ
		} else if typ != primary {
			return "", false, false
		}
	}
	return primary, nullable, primary != ""
}

func needsGeminiJSONSchema(node any, isRoot bool) bool {
	m, ok := node.(map[string]any)
	if !ok || len(m) == 0 {
		return false
	}
	typ, _, simple := geminiSimpleType(m["type"])
	if !simple {
		return true
	}
	if !isRoot && strings.EqualFold(strings.TrimSpace(typ), "object") {
		props, _ := m["properties"].(map[string]any)
		if len(props) == 0 {
			return true
		}
	}
	if props, ok := m["properties"].(map[string]any); ok {
		for _, v := range props {
			if needsGeminiJSONSchema(v, false) {
				return true
			}
		}
	}
	if items, ok := m["items"]; ok && needsGeminiJSONSchema(items, false) {
		return true
	}
	for _, comb := range []string{"anyOf", "oneOf", "allOf"} {
		if arr, ok := m[comb].([]any); ok {
			for _, v := range arr {
				if needsGeminiJSONSchema(v, false) {
					return true
				}
			}
		}
	}
	return false
}

func sanitizeGeminiParametersSchema(node any) any {
	switch v := node.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for k, val := range v {
			switch k {
			case "additionalProperties", "$schema", "$id", "default":
				continue
			case "const":
				if _, hasEnum := v["enum"]; !hasEnum {
					out["enum"] = []any{val}
				}
				continue
			case "type":
				if primary, nullable, ok := geminiSimpleType(val); ok && primary != "" {
					out["type"] = primary
					if nullable {
						out["nullable"] = true
					}
					continue
				}
			case "properties":
				if props, ok := val.(map[string]any); ok {
					cleanProps := make(map[string]any, len(props))
					for pk, pv := range props {
						cleanProps[pk] = sanitizeGeminiParametersSchema(pv)
					}
					out[k] = cleanProps
					continue
				}
			}
			out[k] = sanitizeGeminiParametersSchema(val)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = sanitizeGeminiParametersSchema(item)
		}
		return out
	default:
		return node
	}
}

func buildGeminiFunctionDeclaration(t ToolSpec) map[string]any {
	decl := map[string]any{
		"name":        t.Name,
		"description": t.Description,
	}
	if isEmptyGeminiObjectSchema(t.Parameters) {
		return decl
	}
	if t.Name == "call_host_tool" || needsGeminiJSONSchema(t.Parameters, true) {
		decl["parametersJsonSchema"] = t.Parameters
		return decl
	}
	decl["parameters"] = sanitizeGeminiParametersSchema(t.Parameters)
	return decl
}

type geminiDriver struct{}

func newGeminiDriver() ModelDriver { return &geminiDriver{} }

func (d *geminiDriver) Protocol() llm.StreamProtocol { return llm.ProtocolGoogle }

func (d *geminiDriver) SystemPromptPatch() string {
	return ""
}

func (d *geminiDriver) BuildRequest(req ModelRequest) (llm.StreamHTTPRequest, error) {
	thinking, hasThinkingConfig := reasoningVariant(req)["thinkingConfig"].(map[string]any)
	useSyntheticSig := geminiNeedsThoughtSignatureFallback(req.Target, hasThinkingConfig)
	allowCallIDs := !isVertexOrLegacyV1GeminiURL(req.Target.BaseURL)
	hardened := hardenMessagesForRequest(req.Messages, true)

	toolNames := make(map[string]string)
	echoedCallIDs := make(map[string]bool)
	contents := make([]map[string]any, 0, len(hardened))
	for _, m := range hardened {
		if m.Role == RoleSystem {
			continue
		}
		role := "user"
		if m.Role == RoleAssistant {
			role = "model"
		}
		parts := make([]map[string]any, 0, len(m.Content))
		sawFunctionCall := false
		for _, b := range m.Content {
			switch b.Type {
			case ContentThinking:
				if b.Signature != "" {
					parts = append(parts, map[string]any{
						"text":             b.Text,
						"thought":          true,
						"thoughtSignature": b.Signature,
					})
				}
			case ContentText:
				if b.Text != "" {
					parts = append(parts, map[string]any{"text": b.Text})
				}
			case ContentMedia:
				if b.Data != "" && b.MimeType != "" {
					parts = append(parts, map[string]any{
						"inlineData": map[string]any{
							"mimeType": b.MimeType,
							"data":     b.Data,
						},
					})
				}
			case ContentToolUse:
				toolNames[b.ID] = b.Name
				var args any = map[string]any{}
				if len(b.Input) > 0 {
					_ = json.Unmarshal(b.Input, &args)
				}
				fcObj := map[string]any{"name": b.Name, "args": args}
				if allowCallIDs && shouldEchoGeminiCallID(b.ID) {
					fcObj["id"] = b.ID
					echoedCallIDs[b.ID] = true
				}
				fcPart := map[string]any{
					"functionCall": fcObj,
				}
				if b.Signature != "" {
					fcPart["thoughtSignature"] = b.Signature
				} else if !sawFunctionCall && useSyntheticSig {
					fcPart["thoughtSignature"] = geminiSyntheticThoughtSignature
				}
				sawFunctionCall = true
				parts = append(parts, fcPart)
			case ContentToolResult:
				name := toolNames[b.ToolUseID]
				if name == "" {
					name = "tool"
				}
				frObj := map[string]any{
					"name":     name,
					"response": map[string]any{"output": b.Text, "isError": b.IsError},
				}
				if echoedCallIDs[b.ToolUseID] {
					frObj["id"] = b.ToolUseID
				}
				parts = append(parts, map[string]any{
					"functionResponse": frObj,
				})
			}
		}
		if len(parts) > 0 {
			if len(contents) > 0 && contents[len(contents)-1]["role"] == role {
				prevParts, _ := contents[len(contents)-1]["parts"].([]map[string]any)
				contents[len(contents)-1]["parts"] = append(prevParts, parts...)
			} else {
				contents = append(contents, map[string]any{"role": role, "parts": parts})
			}
		}
	}

	payload := map[string]any{"contents": contents}
	if fullSystem := appendSystemPromptSuffix(req.System, req.SystemSuffix); strings.TrimSpace(fullSystem) != "" {
		payload["systemInstruction"] = map[string]any{"parts": []map[string]string{{"text": fullSystem}}}
	}
	generation := map[string]any{}
	if req.MaxTokens > 0 {
		generation["maxOutputTokens"] = req.MaxTokens
	}
	if hasThinkingConfig {
		generation["thinkingConfig"] = thinking
	}
	if len(generation) > 0 {
		payload["generationConfig"] = generation
	}
	if len(req.Tools) > 0 {
		decls := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			decls = append(decls, buildGeminiFunctionDeclaration(t))
		}
		payload["tools"] = []map[string]any{{"functionDeclarations": decls}}
		if req.DisableTools {
			payload["toolConfig"] = map[string]any{
				"functionCallingConfig": map[string]any{"mode": "NONE"},
			}
		}
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return llm.StreamHTTPRequest{}, err
	}
	return llm.StreamHTTPRequest{Target: req.Target, Body: raw, SessionID: effectiveModelCacheKey(req)}, nil
}

func (d *geminiDriver) ParseSSE(ctx context.Context, body io.Reader, emit func(StreamEvent)) error {
	thoughtBlockIdx := 1
	thoughtOpen := false
	var usage TokenUsage
	var finishReason string
	var sawTerminal bool

	err := readSSEFrames(ctx, body, func(frame sseRawFrame) error {
		data := strings.TrimSpace(frame.Data)
		if data == "" {
			return nil
		}
		if data == "[DONE]" {
			sawTerminal = true
			return nil
		}
		var chunk map[string]any
		if json.Unmarshal([]byte(data), &chunk) != nil {
			return nil
		}
		if errObj, ok := chunk["error"].(map[string]any); ok {
			msg, _ := errObj["message"].(string)
			if msg == "" {
				msg = data
			}
			return fmt.Errorf("gemini stream error: %s", msg)
		}
		if um, ok := chunk["usageMetadata"].(map[string]any); ok {
			input := max(0, intFromAny(um["promptTokenCount"])) + max(0, intFromAny(um["toolUsePromptTokenCount"]))
			usage.CacheRead = min(input, max(0, intFromAny(um["cachedContentTokenCount"])))
			usage.Input = input - usage.CacheRead
			usage.ReportedCacheInput = 0
			recordCacheCoverage(&usage, um["cachedContentTokenCount"])
			usage.Output = max(0, intFromAny(um["candidatesTokenCount"]))
			usage.Reasoning = max(0, intFromAny(um["thoughtsTokenCount"]))
		}
		cands, _ := chunk["candidates"].([]any)
		for _, rawCand := range cands {
			cand, _ := rawCand.(map[string]any)
			if cand == nil {
				continue
			}
			if fr, _ := cand["finishReason"].(string); fr != "" {
				finishReason = fr
				sawTerminal = true
			}
			content, _ := cand["content"].(map[string]any)
			parts, _ := content["parts"].([]any)
			for _, rawPart := range parts {
				part, _ := rawPart.(map[string]any)
				if part == nil {
					continue
				}
				sig, _ := part["thoughtSignature"].(string)
				if fc, ok := part["functionCall"].(map[string]any); ok {
					name, _ := fc["name"].(string)
					if strings.TrimSpace(name) == "" {
						continue
					}
					argsRaw, _ := json.Marshal(fc["args"])
					if len(argsRaw) == 0 || string(argsRaw) == "null" {
						argsRaw = []byte("{}")
					}
					callID, _ := fc["id"].(string)
					callID = strings.TrimSpace(callID)
					if callID == "" {
						callID = "call_gem_" + rand.Text()
					}
					emit(StreamEvent{
						Kind: EventToolCallReady,
						ToolCall: &ToolCall{
							ID:        callID,
							Name:      name,
							Input:     argsRaw,
							Signature: sig,
						},
					})
					continue
				}
				txt, _ := part["text"].(string)
				if thought, _ := part["thought"].(bool); thought {
					thoughtOpen = true
					if txt != "" {
						emit(StreamEvent{Kind: EventThinkingDelta, BlockIndex: thoughtBlockIdx, Delta: txt})
					}
					if sig != "" {
						emit(StreamEvent{Kind: EventSignatureDelta, BlockIndex: thoughtBlockIdx, Delta: sig})
						emit(StreamEvent{Kind: EventThinkingEnd, BlockIndex: thoughtBlockIdx})
						thoughtBlockIdx++
						thoughtOpen = false
					}
				} else {
					if sig != "" {
						emit(StreamEvent{Kind: EventSignatureDelta, BlockIndex: thoughtBlockIdx, Delta: sig})
						emit(StreamEvent{Kind: EventThinkingEnd, BlockIndex: thoughtBlockIdx})
						thoughtBlockIdx++
						thoughtOpen = false
					} else if thoughtOpen && txt != "" {
						emit(StreamEvent{Kind: EventThinkingEnd, BlockIndex: thoughtBlockIdx})
						thoughtBlockIdx++
						thoughtOpen = false
					}
					if txt != "" {
						emit(StreamEvent{Kind: EventTextDelta, Delta: txt})
					}
				}
			}
		}
		return nil
	})
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		// Once Gemini has already delivered a terminal finishReason or [DONE],
		// a trailing transport reset before clean EOF must not discard the
		// completed candidate or re-run the step.
		if !sawTerminal || !isPostTerminalDisconnectError(err) {
			return err
		}
	}
	if !sawTerminal {
		return ErrIncompleteStream
	}
	if usage.Input > 0 || usage.Output > 0 || usage.CacheRead > 0 || usage.CacheWrite > 0 || usage.Reasoning > 0 {
		emit(StreamEvent{Kind: EventUsage, Usage: &usage})
	}
	outFinish := "stop"
	switch strings.ToUpper(strings.TrimSpace(finishReason)) {
	case "MAX_TOKENS":
		outFinish = "length"
	case "SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY":
		outFinish = "content_filter"
	}
	emit(StreamEvent{Kind: EventFinish, Finish: outFinish})
	return nil
}
