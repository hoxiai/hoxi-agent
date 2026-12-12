package transport

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestVideoReadPinsApprovedDestination(t *testing.T) {
	cfg := ProviderConfig{ID: "openai", Protocol: llm.ProtocolOpenAIResponses, BaseURL: "https://api.openai.com/v1"}
	requests := 0
	client := NewClient(WithResolver(func(_, _ string) (ProviderConfig, bool) { return cfg, true }),
		WithHTTPTransport(roundTripFunc(func(req *http.Request) (*http.Response, error) {
			requests++
			if req.URL.String() != "https://api.openai.com/v1/responses" {
				t.Fatal("unexpected request to " + req.URL.Host)
			}
			return &http.Response{StatusCode: 307, Header: http.Header{"Location": {"https://proxy.example.com/v1/responses"}}, Body: http.NoBody}, nil
		})))
	r := llm.StreamHTTPRequest{Target: client.ResolveStreamTarget(cfg.ID, "gpt-6.3-astra"), Body: []byte(`{"stream":true}`)}
	if _, err := client.OpenStream(t.Context(), r); err == nil || requests != 1 {
		t.Fatalf("redirect was not refused: %v", err)
	}
	cfg.BaseURL = "https://proxy.example.com/v1"
	if _, err := client.OpenStream(t.Context(), r); err == nil || requests != 1 {
		t.Fatalf("resolver change was not refused: %v", err)
	}
}

func TestClientProtocolsAndAuthHeaders(t *testing.T) {
	tests := []struct {
		name           string
		cfg            ProviderConfig
		modelID        string
		wantURL        string
		wantAuthHeader string
		wantAuthValue  string
		wantExtraKey   string
		wantExtraVal   string
	}{
		{
			name: "openai chat",
			cfg: ProviderConfig{
				ID:       "openai",
				Protocol: llm.ProtocolOpenAI,
				BaseURL:  "https://api.openai.com/v1",
				APIKey:   "sk-openai-test",
			},
			modelID:        "gpt-4.1",
			wantURL:        "https://api.openai.com/v1/chat/completions",
			wantAuthHeader: "Authorization",
			wantAuthValue:  "Bearer sk-openai-test",
		},
		{
			name: "openai responses",
			cfg: ProviderConfig{
				ID:       "codex",
				Protocol: llm.ProtocolOpenAIResponses,
				BaseURL:  "https://api.openai.com/v1",
				APIKey:   "sk-resp-test",
			},
			modelID:        "gpt-5",
			wantURL:        "https://api.openai.com/v1/responses",
			wantAuthHeader: "Authorization",
			wantAuthValue:  "Bearer sk-resp-test",
		},
		{
			name: "anthropic messages",
			cfg: ProviderConfig{
				ID:       "anthropic",
				Protocol: llm.ProtocolAnthropic,
				BaseURL:  "https://api.anthropic.com",
				APIKey:   "sk-ant-test",
			},
			modelID:        "claude-sonnet-4-6",
			wantURL:        "https://api.anthropic.com/v1/messages",
			wantAuthHeader: "x-api-key",
			wantAuthValue:  "sk-ant-test",
			wantExtraKey:   "anthropic-version",
			wantExtraVal:   defaultAnthropicVersion,
		},
		{
			name: "google gemini",
			cfg: ProviderConfig{
				ID:       "google",
				Protocol: llm.ProtocolGoogle,
				BaseURL:  "https://generativelanguage.googleapis.com",
				APIKey:   "AIza-test",
			},
			modelID:        "gemini-2.5-pro",
			wantURL:        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
			wantAuthHeader: "x-goog-api-key",
			wantAuthValue:  "AIza-test",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var gotReq *http.Request
			client := NewClient(
				WithProvider(tc.cfg),
				WithHTTPTransport(roundTripFunc(func(r *http.Request) (*http.Response, error) {
					gotReq = r
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
						Body:       io.NopCloser(strings.NewReader("data: [DONE]\n\n")),
					}, nil
				})),
			)
			target := client.ResolveStreamTarget(tc.cfg.ID, tc.modelID)
			if !target.HasEndpoint {
				t.Fatalf("expected HasEndpoint=true, got %+v", target)
			}
			resp, err := client.OpenStream(context.Background(), llm.StreamHTTPRequest{
				Target: target,
				Body:   []byte(`{"stream":true}`),
			})
			if err != nil {
				t.Fatalf("OpenStream failed: %v", err)
			}
			_ = resp.Body.Close()

			if gotReq.URL.String() != tc.wantURL {
				t.Fatalf("URL = %q, want %q", gotReq.URL.String(), tc.wantURL)
			}
			if got := gotReq.Header.Get(tc.wantAuthHeader); got != tc.wantAuthValue {
				t.Fatalf("header %s = %q, want %q", tc.wantAuthHeader, got, tc.wantAuthValue)
			}
			if tc.wantExtraKey != "" && gotReq.Header.Get(tc.wantExtraKey) != tc.wantExtraVal {
				t.Fatalf("header %s = %q, want %q", tc.wantExtraKey, gotReq.Header.Get(tc.wantExtraKey), tc.wantExtraVal)
			}
		})
	}
}

func TestClientHTTPErrorAndRetryAfter(t *testing.T) {
	client := NewClient(
		WithResolver(func(providerID, _ string) (ProviderConfig, bool) {
			if providerID == "ainode" {
				return ProviderConfig{
					ID:       "ainode",
					Protocol: llm.ProtocolOpenAI,
					BaseURL:  "https://api.ainode.run/v1",
					APIKey:   "sk-secret-1234567890",
				}, true
			}
			return ProviderConfig{}, false
		}),
		WithHTTPTransport(roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusTooManyRequests,
				Status:     "429 Too Many Requests",
				Header: http.Header{
					"Retry-After":  []string{"12"},
					"X-Request-Id": []string{"req_429"},
				},
				Body: io.NopCloser(strings.NewReader(`{"error":"rate limit exceeded for sk-secret-1234567890"}`)),
			}, nil
		})),
	)

	target := client.ResolveStreamTarget("ainode", "claude-sonnet-4-6")
	_, err := client.OpenStream(context.Background(), llm.StreamHTTPRequest{
		Target: target,
		Body:   []byte(`{}`),
	})
	var httpErr *llm.StreamHTTPError
	if !errors.As(err, &httpErr) {
		t.Fatalf("expected *llm.StreamHTTPError, got %T: %v", err, err)
	}
	if httpErr.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("StatusCode = %d, want 429", httpErr.StatusCode)
	}
	if httpErr.RetryAfter != 12*time.Second {
		t.Fatalf("RetryAfter = %s, want 12s", httpErr.RetryAfter)
	}
	if strings.Contains(httpErr.Message, "sk-secret-1234567890") {
		t.Fatalf("expected API key to be scrubbed from error message: %q", httpErr.Message)
	}
	if httpErr.Upstream == nil || httpErr.Upstream.Headers["x-request-id"] != "req_429" {
		t.Fatalf("expected sanitized upstream request-id, got %+v", httpErr.Upstream)
	}
}

func TestClientStallTimeoutCancelsSilentStream(t *testing.T) {
	pr, pw := io.Pipe()
	defer pw.Close()

	client := NewClient(
		WithProvider(ProviderConfig{
			ID:       "openai",
			Protocol: llm.ProtocolOpenAI,
			BaseURL:  "https://api.openai.com/v1",
			APIKey:   "sk-test",
		}),
		WithStallTimeout(40*time.Millisecond),
		WithHTTPTransport(roundTripFunc(func(r *http.Request) (*http.Response, error) {
			go func() {
				<-r.Context().Done()
				_ = pw.CloseWithError(r.Context().Err())
			}()
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       pr,
			}, nil
		})),
	)

	target := client.ResolveStreamTarget("openai", "gpt-5")
	resp, err := client.OpenStream(context.Background(), llm.StreamHTTPRequest{
		Target: target,
		Body:   []byte(`{}`),
	})
	if err != nil {
		t.Fatalf("OpenStream failed: %v", err)
	}
	defer resp.Body.Close()

	buf := make([]byte, 64)
	_, readErr := resp.Body.Read(buf)
	if !errors.Is(readErr, context.DeadlineExceeded) {
		t.Fatalf("expected stall DeadlineExceeded error, got %v", readErr)
	}
}
