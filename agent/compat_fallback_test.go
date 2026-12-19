package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

type mockCompatStreamClient struct {
	target   llm.StreamTarget
	calls    []llm.StreamHTTPRequest
	handlers []func(req llm.StreamHTTPRequest) (*http.Response, error)
}

func (m *mockCompatStreamClient) ResolveStreamTarget(_, _ string) llm.StreamTarget { return m.target }

func (m *mockCompatStreamClient) OpenStream(_ context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	idx := len(m.calls)
	m.calls = append(m.calls, req)
	if idx < len(m.handlers) {
		return m.handlers[idx](req)
	}
	return m.handlers[len(m.handlers)-1](req)
}

func okChatSSEResponse(text string) *http.Response {
	body := `data: {"choices":[{"delta":{"content":"` + text + `"},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
	return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}

func TestEngineDowngradesUnsupportedReasoningParamAndMemoizes(t *testing.T) {
	target := llm.StreamTarget{
		ProviderID:  "xai",
		ModelID:     "grok-4",
		BaseURL:     "https://api.x.ai/v1",
		Protocol:    llm.ProtocolOpenAI,
		HasEndpoint: true,
		Variants:    map[string]any{"high": map[string]any{"reasoningEffort": "high"}},
	}
	client := &mockCompatStreamClient{
		target: target,
		handlers: []func(llm.StreamHTTPRequest) (*http.Response, error){
			func(req llm.StreamHTTPRequest) (*http.Response, error) {
				if !strings.Contains(string(req.Body), `"reasoning_effort":"high"`) {
					t.Fatalf("first call expected reasoning_effort=high: %s", req.Body)
				}
				return nil, &llm.StreamHTTPError{
					StatusCode: http.StatusBadRequest,
					Message:    "Model grok-4 does not support parameter reasoning_effort",
				}
			},
			func(req llm.StreamHTTPRequest) (*http.Response, error) {
				if strings.Contains(string(req.Body), `"reasoning_effort"`) {
					t.Fatalf("fallback retry must omit reasoning_effort: %s", req.Body)
				}
				return okChatSSEResponse("ok-1"), nil
			},
			func(req llm.StreamHTTPRequest) (*http.Response, error) {
				if strings.Contains(string(req.Body), `"reasoning_effort"`) {
					t.Fatalf("second turn must remember disabled reasoning_effort: %s", req.Body)
				}
				return okChatSSEResponse("ok-2"), nil
			},
		},
	}

	eng := NewDefaultEngine(client)
	ws := t.TempDir()
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_grok", WorktreeDir: ws, ProviderID: "xai", ModelID: "grok-4", Effort: "high", UserPrompt: "hi",
	}); err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	if len(client.calls) != 2 {
		t.Fatalf("turn 1 calls = %d, want 2 (400 then stripped retry)", len(client.calls))
	}
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_grok", WorktreeDir: ws, ProviderID: "xai", ModelID: "grok-4", Effort: "high", UserPrompt: "again",
	}); err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	if len(client.calls) != 3 {
		t.Fatalf("turn 2 should skip 400 via memoization, total calls = %d, want 3", len(client.calls))
	}
}

func TestRejectedEffortValueDoesNotDisableOtherEfforts(t *testing.T) {
	target := llm.StreamTarget{
		ProviderID: "compat", ModelID: "custom-reasoner", Protocol: llm.ProtocolOpenAI,
		BaseURL: "https://compat.example/v1", HasEndpoint: true,
		Variants: map[string]any{
			"medium": map[string]any{"reasoningEffort": "medium"},
			"high":   map[string]any{"reasoningEffort": "high"},
		},
	}
	for _, message := range []string{
		"Invalid value for reasoning_effort: high. Supported values are low and medium",
		"Unsupported value: reasoning_effort does not support high",
		"reasoning_effort 'high' is not supported",
	} {
		t.Run(message, func(t *testing.T) {
			var seen []string
			open := func(req llm.StreamHTTPRequest) (*http.Response, error) {
				var body struct {
					Effort string `json:"reasoning_effort"`
				}
				if err := json.Unmarshal(req.Body, &body); err != nil {
					t.Fatal(err)
				}
				seen = append(seen, body.Effort)
				if body.Effort == "high" {
					return nil, &llm.StreamHTTPError{StatusCode: http.StatusBadRequest, Message: message}
				}
				return okChatSSEResponse("ok"), nil
			}
			eng := NewDefaultEngine(&mockCompatStreamClient{
				target: target, handlers: []func(llm.StreamHTTPRequest) (*http.Response, error){open},
			})
			ws := t.TempDir()
			for _, effort := range []string{"medium", "high", "medium"} {
				if err := eng.RunTurn(context.Background(), TurnRequest{
					SessionID: "ses_" + effort, WorktreeDir: ws, ProviderID: target.ProviderID,
					ModelID: target.ModelID, Effort: effort, UserPrompt: "hi",
				}); err != nil {
					t.Fatal(err)
				}
			}
			if !reflect.DeepEqual(seen, []string{"medium", "high", "", "medium"}) {
				t.Fatalf("efforts including fallback = %q; rejection must only affect the current turn", seen)
			}
		})
	}
}

func TestEngineDowngradesUnsupportedMaxCompletionTokensAndMemoizes(t *testing.T) {
	target := llm.StreamTarget{
		ProviderID:  "legacy-compat",
		ModelID:     "custom-chat-v2",
		BaseURL:     "https://compat.example/v1",
		Protocol:    llm.ProtocolOpenAI,
		HasEndpoint: true,
		OutputLimit: 4096,
	}
	client := &mockCompatStreamClient{
		target: target,
		handlers: []func(llm.StreamHTTPRequest) (*http.Response, error){
			func(req llm.StreamHTTPRequest) (*http.Response, error) {
				if !strings.Contains(string(req.Body), `"max_completion_tokens":4096`) {
					t.Fatalf("first call expected max_completion_tokens: %s", req.Body)
				}
				return nil, &llm.StreamHTTPError{
					StatusCode: http.StatusBadRequest,
					Message:    "Unknown parameter: 'max_completion_tokens'",
				}
			},
			func(req llm.StreamHTTPRequest) (*http.Response, error) {
				if strings.Contains(string(req.Body), `"max_completion_tokens"`) || !strings.Contains(string(req.Body), `"max_tokens":4096`) {
					t.Fatalf("fallback retry must rewrite to max_tokens=4096: %s", req.Body)
				}
				return okChatSSEResponse("ok-legacy"), nil
			},
			func(req llm.StreamHTTPRequest) (*http.Response, error) {
				if strings.Contains(string(req.Body), `"max_completion_tokens"`) || !strings.Contains(string(req.Body), `"max_tokens":4096`) {
					t.Fatalf("second turn must remember legacy max_tokens: %s", req.Body)
				}
				return okChatSSEResponse("ok-legacy-2"), nil
			},
		},
	}

	eng := NewDefaultEngine(client)
	ws := t.TempDir()
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_leg", WorktreeDir: ws, ProviderID: "legacy-compat", ModelID: "custom-chat-v2", UserPrompt: "hi",
	}); err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_leg", WorktreeDir: ws, ProviderID: "legacy-compat", ModelID: "custom-chat-v2", UserPrompt: "next",
	}); err != nil {
		t.Fatalf("turn 2 failed: %v", err)
	}
	if len(client.calls) != 3 {
		t.Fatalf("total calls = %d, want 3", len(client.calls))
	}
}

func TestEngineDoesNotDowngradeUnrelatedBadRequest(t *testing.T) {
	target := llm.StreamTarget{
		ProviderID:  "xai",
		ModelID:     "grok-4",
		BaseURL:     "https://api.x.ai/v1",
		Protocol:    llm.ProtocolOpenAI,
		HasEndpoint: true,
	}
	client := &mockCompatStreamClient{
		target: target,
		handlers: []func(llm.StreamHTTPRequest) (*http.Response, error){
			func(llm.StreamHTTPRequest) (*http.Response, error) {
				return nil, &llm.StreamHTTPError{
					StatusCode: http.StatusBadRequest,
					Message:    "messages: invalid role",
				}
			},
		},
	}
	eng := NewDefaultEngine(client)
	if err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_bad", WorktreeDir: t.TempDir(), ProviderID: "xai", ModelID: "grok-4", Effort: "high", UserPrompt: "hi",
	}); err == nil {
		t.Fatal("expected unrelated 400 to fail immediately")
	}
	if len(client.calls) != 1 {
		t.Fatalf("unrelated 400 must not retry, calls = %d", len(client.calls))
	}

	// Also must not retry when no reasoning parameter was present in the request body.
	noEffortClient := &mockCompatStreamClient{
		target: target,
		handlers: []func(llm.StreamHTTPRequest) (*http.Response, error){
			func(llm.StreamHTTPRequest) (*http.Response, error) {
				return nil, &llm.StreamHTTPError{
					StatusCode: http.StatusBadRequest,
					Message:    "Model grok-4 does not support parameter reasoning_effort",
				}
			},
		},
	}
	if err := NewDefaultEngine(noEffortClient).RunTurn(context.Background(), TurnRequest{
		SessionID: "ses_noeff", WorktreeDir: t.TempDir(), ProviderID: "xai", ModelID: "grok-4", UserPrompt: "hi",
	}); err == nil {
		t.Fatal("expected error when request sent no reasoning parameter")
	}
	if len(noEffortClient.calls) != 1 {
		t.Fatalf("must not retry identical payload without reasoning param, calls = %d", len(noEffortClient.calls))
	}
}

func TestGeminiSanitizeParametersSchemaConstAndNullableUnion(t *testing.T) {
	raw := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"mode":   map[string]any{"const": "strict"},
			"filter": map[string]any{"type": []any{"string", "null"}, "default": nil},
			"tag":    map[string]any{"type": []string{"integer", "null"}},
		},
		"additionalProperties": false,
	}
	clean, ok := sanitizeGeminiParametersSchema(raw).(map[string]any)
	if !ok {
		t.Fatalf("unexpected sanitized type %T", clean)
	}
	if _, hasAP := clean["additionalProperties"]; hasAP {
		t.Fatal("additionalProperties should be stripped")
	}
	props := clean["properties"].(map[string]any)
	mode := props["mode"].(map[string]any)
	if _, hasConst := mode["const"]; hasConst {
		t.Fatalf("const should be converted to enum: %+v", mode)
	}
	if enumVal, _ := mode["enum"].([]any); len(enumVal) != 1 || enumVal[0] != "strict" {
		t.Fatalf("expected enum=[strict], got %+v", mode)
	}
	filter := props["filter"].(map[string]any)
	if filter["type"] != "string" || filter["nullable"] != true {
		t.Fatalf("expected nullable string, got %+v", filter)
	}
	tag := props["tag"].(map[string]any)
	if tag["type"] != "integer" || tag["nullable"] != true {
		t.Fatalf("expected nullable integer, got %+v", tag)
	}
}

func TestGeminiPreservesMultipleNonNullTypesInToolRequest(t *testing.T) {
	for _, types := range []any{[]any{"string", "integer", "null"}, []string{"integer", "string"}} {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"keys": map[string]any{"type": "array", "items": map[string]any{"type": types, "minimum": 0}},
			},
			"required": []string{"keys"},
		}
		want, err := json.Marshal(schema)
		if err != nil {
			t.Fatal(err)
		}
		req, err := newGeminiDriver().BuildRequest(ModelRequest{
			Target: llm.StreamTarget{ProviderID: "google", ModelID: "gemini-2.5-pro", Protocol: llm.ProtocolGoogle},
			Tools:  []ToolSpec{{Name: "lookup", Description: "Lookup by name or number", Parameters: schema}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var payload struct {
			Tools []struct {
				Decls []map[string]json.RawMessage `json:"functionDeclarations"`
			} `json:"tools"`
		}
		if err := json.Unmarshal(req.Body, &payload); err != nil {
			t.Fatal(err)
		}
		if len(payload.Tools) != 1 || len(payload.Tools[0].Decls) != 1 {
			t.Fatalf("expected one function declaration, got %s", req.Body)
		}
		decl := payload.Tools[0].Decls[0]
		if decl["parameters"] != nil || string(decl["parametersJsonSchema"]) != string(want) {
			t.Fatalf("union schema changed: want %s, got %s", want, req.Body)
		}
	}
}

func TestFutureModelVersionsWithoutUpperCeilings(t *testing.T) {
	// OpenAI GPT-8+ / o5+ / GPT-5.6+ retention / GPT-5.10-pro
	for _, mid := range []string{"gpt-8", "gpt-10-pro", "o5", "o5-mini"} {
		if !isOpenAIResponsesReasoningModel(mid) {
			t.Errorf("expected %q to be recognized as OpenAI reasoning model", mid)
		}
		if !isOpenAIChatModel(mid) {
			t.Errorf("expected %q to be recognized as OpenAI chat model", mid)
		}
		if !openAIApplyPatchModelRe.MatchString(mid) {
			t.Errorf("expected %q to match openAIApplyPatchModelRe", mid)
		}
		if !openAIFastModelTokenRe.MatchString(mid) {
			t.Errorf("expected %q to match openAIFastModelTokenRe", mid)
		}
	}
	if !freeformApplyPatchModelRe.MatchString("gpt-8") {
		t.Error("expected gpt-8 to match freeformApplyPatchModelRe")
	}
	for _, mid := range []string{"gpt-7-astra", "gpt-8"} {
		if !supportsResponsesExtendedRetention(llm.StreamTarget{BaseURL: "https://api.openai.com/v1", ModelID: mid}) {
			t.Errorf("expected %q to support OpenAI extended retention", mid)
		}
	}
	if got := clampOpenAIReasoningEffort(llm.StreamTarget{ModelID: "gpt-5.10-pro"}, "low"); got != "medium" {
		t.Errorf("gpt-5.10-pro low clamped to %q, want medium", got)
	}

	// Third-party -max models are not proxy-baked effort suffixes.
	for _, mid := range []string{"glm-5-max", "minimax-m2-max", "step-3-max", "mistral-max"} {
		if hasProxyBakedEffortSuffixForTarget(llm.StreamTarget{BaseURL: "https://proxy.example/v1", ModelID: mid}) {
			t.Errorf("real upstream model %q must not be treated as proxy-baked", mid)
		}
	}

	// Gemini 5+ and gemini-pro-latest thought signature & pricing cliff.
	for _, mid := range []string{"gemini-5-pro", "gemini-pro-latest", "gemini-flash-latest"} {
		if !geminiNeedsThoughtSignatureFallback(llm.StreamTarget{ModelID: mid}, false) {
			t.Errorf("expected %q to enable thought signature fallback", mid)
		}
	}
	if !hasLongContextPricingCliff("gemini-5-pro") {
		t.Error("expected gemini-5-pro to match hasLongContextPricingCliff")
	}

	// New reasoning models require reasoning_content field on tool turns.
	for _, mid := range []string{"deepseek-v4", "kimi-k2.5", "kimi-k3", "glm-5"} {
		if !requiresToolReasoningField(llm.StreamTarget{ModelID: mid}, nil) {
			t.Errorf("expected requiresToolReasoningField(%q) == true", mid)
		}
	}
	if requiresToolReasoningField(llm.StreamTarget{ModelID: "glm-5-flash"}, nil) {
		t.Error("glm-5-flash must not force empty reasoning_content")
	}

	// Verify JSON marshaling works cleanly for rewriteMaxCompletionTokensToLegacy.
	rewritten, ok := rewriteMaxCompletionTokensToLegacy([]byte(`{"model":"m","max_completion_tokens":2048}`))
	if !ok {
		t.Fatal("expected rewriteMaxCompletionTokensToLegacy to succeed")
	}
	var parsed map[string]any
	if err := json.Unmarshal(rewritten, &parsed); err != nil {
		t.Fatal(err)
	}
	if _, hasNew := parsed["max_completion_tokens"]; hasNew || parsed["max_tokens"] != float64(2048) {
		t.Fatalf("unexpected rewritten payload: %s", rewritten)
	}
}
