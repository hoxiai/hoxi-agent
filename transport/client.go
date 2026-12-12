// Package transport provides a zero-dependency HTTP llm.StreamClient
// implementation for Anthropic Messages, OpenAI Chat Completions, OpenAI
// Responses, and Google Gemini SSE endpoints.
package transport

import (
	"bytes"
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	// DefaultStallTimeout bounds how long an open model SSE body may remain
	// silent between reads before the request is cancelled as stalled.
	DefaultStallTimeout = 180 * time.Second

	// DefaultContextLimit is used when ProviderConfig.ContextLimit is unset.
	DefaultContextLimit = 200_000

	// DefaultOutputLimit is used when ProviderConfig.OutputLimit is unset.
	DefaultOutputLimit = 16_384

	defaultAnthropicVersion = "2023-06-01"
	maxErrorBodyBytes       = 16 << 10
)

// ProviderConfig describes an upstream model provider endpoint and credentials.
// Credentials stay inside Client and are never copied onto llm.StreamTarget.
type ProviderConfig struct {
	ID                         string
	Protocol                   llm.StreamProtocol
	BaseURL                    string
	APIKey                     string
	Headers                    map[string]string
	ContextLimit               int
	OutputLimit                int
	Cost                       llm.ModelPricing
	Variants                   map[string]any
	FallbackOpenAI             bool
	PromptCacheRetention       string
	OpenAICompatCacheControl   bool
	DisableGeminiExplicitCache bool
}

// TargetResolver dynamically resolves a ProviderConfig for (providerID, modelID).
type TargetResolver func(providerID, modelID string) (ProviderConfig, bool)

// ClientOption configures a transport Client.
type ClientOption func(*Client)

// WithProvider registers a static ProviderConfig keyed by cfg.ID.
func WithProvider(cfg ProviderConfig) ClientOption {
	return func(c *Client) {
		id := strings.TrimSpace(cfg.ID)
		if id == "" {
			return
		}
		cp := cfg
		cp.ID = id
		if cfg.Headers != nil {
			cp.Headers = make(map[string]string, len(cfg.Headers))
			for k, v := range cfg.Headers {
				cp.Headers[k] = v
			}
		}
		c.providers[id] = cp
	}
}

// WithResolver sets a dynamic ProviderConfig resolver consulted before static
// providers (for example, reading live provider settings from a database).
func WithResolver(fn TargetResolver) ClientOption {
	return func(c *Client) {
		c.resolver = fn
	}
}

// WithHTTPTransport overrides the http.RoundTripper used for streaming calls.
func WithHTTPTransport(rt http.RoundTripper) ClientOption {
	return func(c *Client) {
		c.httpTransport = rt
	}
}

// WithStallTimeout overrides the idle SSE read timeout (default 180s).
// A negative value disables stall cancellation.
func WithStallTimeout(d time.Duration) ClientOption {
	return func(c *Client) {
		c.stallTimeout = d
		c.stallSet = true
	}
}

// Client implements llm.StreamClient using explicit net/http transports.
type Client struct {
	mu            sync.RWMutex
	providers     map[string]ProviderConfig
	resolver      TargetResolver
	httpTransport http.RoundTripper
	h1Transport   http.RoundTripper
	stallTimeout  time.Duration
	stallSet      bool
}

var _ llm.StreamClient = (*Client)(nil)

// NewClient constructs a streaming transport Client with explicit HTTP/2 and
// HTTP/1.1 transports (never using http.DefaultClient).
func NewClient(opts ...ClientOption) *Client {
	c := &Client{
		providers:     make(map[string]ProviderConfig),
		httpTransport: newDefaultTransport(false),
		h1Transport:   newDefaultTransport(true),
		stallTimeout:  DefaultStallTimeout,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(c)
		}
	}
	return c
}

func newDefaultTransport(forceHTTP1 bool) *http.Transport {
	tr := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   30 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     !forceHTTP1,
		MaxIdleConns:          64,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   15 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ResponseHeaderTimeout: 120 * time.Second,
	}
	if forceHTTP1 {
		tr.TLSNextProto = map[string]func(authority string, c *tls.Conn) http.RoundTripper{}
	}
	return tr
}

func (c *Client) lookupConfig(providerID, modelID string) (ProviderConfig, bool) {
	pid := strings.TrimSpace(providerID)
	mid := strings.TrimSpace(modelID)
	c.mu.RLock()
	resolver := c.resolver
	staticCfg, staticOK := c.providers[pid]
	c.mu.RUnlock()
	if resolver != nil {
		if cfg, ok := resolver(pid, mid); ok {
			return cfg, true
		}
	}
	return staticCfg, staticOK
}

// ResolveStreamTarget resolves credential-free model metadata for agent.Engine.
func (c *Client) ResolveStreamTarget(providerID, modelID string) llm.StreamTarget {
	pid := strings.TrimSpace(providerID)
	mid := strings.TrimSpace(modelID)
	target := llm.StreamTarget{
		ProviderID: pid,
		ModelID:    mid,
	}
	cfg, ok := c.lookupConfig(pid, mid)
	if !ok {
		return target
	}
	baseURL := strings.TrimSpace(cfg.BaseURL)
	proto := cfg.Protocol
	if proto == "" {
		proto = llm.ProtocolOpenAI
	}
	target.BaseURL = baseURL
	target.Protocol = proto
	target.HasEndpoint = isHTTPEndpoint(baseURL)
	target.ContextLimit = cfg.ContextLimit
	if target.ContextLimit <= 0 {
		target.ContextLimit = DefaultContextLimit
	}
	target.OutputLimit = cfg.OutputLimit
	if target.OutputLimit <= 0 {
		target.OutputLimit = DefaultOutputLimit
	}
	target.Cost = cfg.Cost
	target.Variants = cfg.Variants
	target.FallbackOpenAI = cfg.FallbackOpenAI
	target.PromptCacheRetention = cfg.PromptCacheRetention
	target.OpenAICompatCacheControl = cfg.OpenAICompatCacheControl
	target.DisableGeminiExplicitCache = cfg.DisableGeminiExplicitCache
	return target
}

// OpenStream opens an authenticated SSE streaming HTTP response for req.
func (c *Client) OpenStream(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	if !req.Target.HasEndpoint {
		return nil, fmt.Errorf("stream endpoint not configured for %s/%s", req.Target.ProviderID, req.Target.ModelID)
	}
	cfg, ok := c.lookupConfig(req.Target.ProviderID, req.Target.ModelID)
	if !ok {
		return nil, fmt.Errorf("provider %q is not configured", req.Target.ProviderID)
	}
	baseURL := strings.TrimSpace(cfg.BaseURL)
	if baseURL == "" {
		baseURL = strings.TrimSpace(req.Target.BaseURL)
	}
	if !isHTTPEndpoint(baseURL) {
		return nil, fmt.Errorf("invalid endpoint URL for provider %q", req.Target.ProviderID)
	}
	endpointURL := ResolveEndpointURL(baseURL, req.Target)
	videoRead := req.Target.SupportsClientVideoRead()
	if videoRead {
		actual := req.Target
		actual.BaseURL = endpointURL
		if !actual.SupportsClientVideoRead() {
			return nil, errors.New("video read destination changed")
		}
	}

	stallLimit := c.stallTimeout
	if !c.stallSet && stallLimit == 0 {
		stallLimit = DefaultStallTimeout
	}

	reqCtx, cancelReq := context.WithCancel(ctx)
	stalled := &atomic.Bool{}
	var timer *time.Timer
	if stallLimit > 0 {
		timer = time.AfterFunc(stallLimit, func() {
			stalled.Store(true)
			cancelReq()
		})
	}

	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpointURL, bytes.NewReader(req.Body))
	if err != nil {
		if timer != nil {
			timer.Stop()
		}
		cancelReq()
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	applyAuthHeaders(httpReq.Header, req.Target.Protocol, cfg.APIKey)
	for k, v := range cfg.Headers {
		if strings.TrimSpace(k) != "" {
			httpReq.Header.Set(k, v)
		}
	}
	for k, v := range req.ExtraHeaders {
		if strings.TrimSpace(k) != "" {
			httpReq.Header.Set(k, v)
		}
	}

	started := time.Now()
	rt := c.selectTransport(req.ForceHTTP1)
	client := &http.Client{Transport: rt}
	if videoRead {
		client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		if timer != nil {
			timer.Stop()
		}
		cancelReq()
		if stalled.Load() {
			return nil, fmt.Errorf("model stream stalled after %s without response headers: %w", stallLimit, context.DeadlineExceeded)
		}
		return nil, err
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		rawErr, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
		_ = resp.Body.Close()
		if timer != nil {
			timer.Stop()
		}
		cancelReq()
		msg := strings.TrimSpace(string(rawErr))
		if msg == "" {
			msg = resp.Status
		}
		msg = llm.ScrubDiagnosticText(msg, cfg.APIKey)
		if len(msg) > 512 {
			msg = msg[:512]
		}
		return nil, &llm.StreamHTTPError{
			StatusCode: resp.StatusCode,
			RetryAfter: parseRetryAfterHeader(resp.Header),
			Message:    fmt.Sprintf("HTTP %d: %s", resp.StatusCode, msg),
			Upstream: llm.BuildRedactedUpstreamDetails(
				resp.StatusCode,
				req.Target.Protocol,
				endpointURL,
				resp.Header,
				rawErr,
				time.Since(started).Milliseconds(),
				cfg.APIKey,
			),
		}
	}

	resp.Body = newStallReadCloser(resp.Body, stallLimit, cancelReq, stalled, timer)
	return resp, nil
}

func (c *Client) selectTransport(forceHTTP1 bool) http.RoundTripper {
	if forceHTTP1 && c.h1Transport != nil && c.httpTransport != nil {
		if _, isStd := c.httpTransport.(*http.Transport); isStd {
			return c.h1Transport
		}
	}
	if c.httpTransport != nil {
		return c.httpTransport
	}
	return newDefaultTransport(forceHTTP1)
}

func applyAuthHeaders(h http.Header, proto llm.StreamProtocol, apiKey string) {
	key := strings.TrimSpace(apiKey)
	switch proto {
	case llm.ProtocolAnthropic:
		if key != "" {
			h.Set("x-api-key", key)
		}
		if h.Get("anthropic-version") == "" {
			h.Set("anthropic-version", defaultAnthropicVersion)
		}
	case llm.ProtocolGoogle:
		if key != "" {
			h.Set("x-goog-api-key", key)
		}
	default:
		if key != "" {
			h.Set("Authorization", "Bearer "+key)
		}
	}
}

// ResolveEndpointURL resolves the concrete streaming HTTP endpoint URL for a
// provider baseURL and target protocol/model.
func ResolveEndpointURL(baseURL string, target llm.StreamTarget) string {
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	switch target.Protocol {
	case llm.ProtocolAnthropic:
		if strings.HasSuffix(trimmed, "/messages") {
			return trimmed
		}
		if strings.HasSuffix(trimmed, "/v1") {
			return trimmed + "/messages"
		}
		return trimmed + "/v1/messages"
	case llm.ProtocolGoogle:
		cleanModel := strings.TrimPrefix(strings.TrimSpace(target.ModelID), "models/")
		modelsBase := trimmed
		if !strings.HasSuffix(modelsBase, "/models") {
			if !strings.Contains(modelsBase, "/v1beta") && !strings.Contains(modelsBase, "/v1alpha") && !strings.HasSuffix(modelsBase, "/v1") {
				modelsBase += "/v1beta"
			}
			modelsBase += "/models"
		}
		return modelsBase + "/" + url.PathEscape(cleanModel) + ":streamGenerateContent?alt=sse"
	case llm.ProtocolOpenAIResponses:
		if strings.HasSuffix(strings.ToLower(trimmed), "/responses") {
			return trimmed
		}
		return trimmed + "/responses"
	default:
		if strings.HasSuffix(strings.ToLower(trimmed), "/chat/completions") {
			return trimmed
		}
		return trimmed + "/chat/completions"
	}
}

func isHTTPEndpoint(raw string) bool {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Host == "" {
		return false
	}
	return u.Scheme == "https" || u.Scheme == "http"
}

func parseRetryAfterHeader(h http.Header) time.Duration {
	if h == nil {
		return 0
	}
	if ms := strings.TrimSpace(h.Get("retry-after-ms")); ms != "" {
		if v, err := strconv.ParseFloat(ms, 64); err == nil && v > 0 {
			return time.Duration(v * float64(time.Millisecond))
		}
	}
	raw := strings.TrimSpace(h.Get("Retry-After"))
	if raw == "" {
		return 0
	}
	if secs, err := strconv.ParseFloat(raw, 64); err == nil && secs > 0 {
		return time.Duration(secs * float64(time.Second))
	}
	if ts, err := http.ParseTime(raw); err == nil {
		if d := time.Until(ts); d > 0 {
			return d
		}
	}
	return 0
}

type stallReadCloser struct {
	body    io.ReadCloser
	limit   time.Duration
	timer   *time.Timer
	cancel  context.CancelFunc
	stalled *atomic.Bool
	once    sync.Once
}

func newStallReadCloser(body io.ReadCloser, limit time.Duration, cancel context.CancelFunc, stalled *atomic.Bool, timer *time.Timer) io.ReadCloser {
	return &stallReadCloser{
		body:    body,
		limit:   limit,
		timer:   timer,
		cancel:  cancel,
		stalled: stalled,
	}
}

func (r *stallReadCloser) Read(p []byte) (int, error) {
	n, err := r.body.Read(p)
	if r.stalled != nil && r.stalled.Load() {
		return n, fmt.Errorf("model stream stalled after %s without data: %w", r.limit, context.DeadlineExceeded)
	}
	if n > 0 && r.timer != nil && r.limit > 0 {
		r.timer.Reset(r.limit)
	}
	if err != nil && errors.Is(err, context.Canceled) && r.stalled != nil && r.stalled.Load() {
		return n, fmt.Errorf("model stream stalled after %s without data: %w", r.limit, context.DeadlineExceeded)
	}
	return n, err
}

func (r *stallReadCloser) Close() error {
	var closeErr error
	r.once.Do(func() {
		if r.timer != nil {
			r.timer.Stop()
		}
		if r.cancel != nil {
			r.cancel()
		}
		closeErr = r.body.Close()
	})
	return closeErr
}
