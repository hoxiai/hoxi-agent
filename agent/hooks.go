package agent

import (
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// DiagnosticEntry carries metadata-only diagnostic events emitted by the agent
// engine (for example, prompt cache drop telemetry). It never carries raw
// prompts, user content, or secrets.
type DiagnosticEntry struct {
	Kind       string
	Level      string
	Source     string
	SessionID  string
	ProviderID string
	ModelID    string
	Message    string
}

var (
	hostHooksMu        sync.RWMutex
	diagnosticRecorder func(DiagnosticEntry)
	engineAuthPathFunc func() string
	systemProxyFunc    func(*http.Request) (*url.URL, error)
)

// SetSystemProxyFunc registers an http.Transport.Proxy callback used by
// outbound agent HTTP tools (webfetch, websearch, remote HTTP MCP) so GUI
// desktop hosts can honor OS system proxies when HTTP(S)_PROXY environment
// variables are absent. Pass nil to revert to http.ProxyFromEnvironment.
func SetSystemProxyFunc(fn func(*http.Request) (*url.URL, error)) {
	hostHooksMu.Lock()
	systemProxyFunc = fn
	hostHooksMu.Unlock()
}

func resolveSystemProxyURL(req *http.Request) (*url.URL, error) {
	hostHooksMu.RLock()
	fn := systemProxyFunc
	hostHooksMu.RUnlock()
	if fn != nil {
		return fn(req)
	}
	return http.ProxyFromEnvironment(req)
}

// SetDiagnosticRecorder registers a host sink for metadata-only engine
// diagnostic entries (such as prompt cache drops). Pass nil to disable.
func SetDiagnosticRecorder(fn func(DiagnosticEntry)) {
	hostHooksMu.Lock()
	diagnosticRecorder = fn
	hostHooksMu.Unlock()
}

func emitDiagnostic(entry DiagnosticEntry) {
	hostHooksMu.RLock()
	fn := diagnosticRecorder
	hostHooksMu.RUnlock()
	if fn != nil {
		fn(entry)
	}
}

// SetEngineAuthPathFunc overrides the path resolver used to look up stored
// MCP OAuth credentials (defaulting to ~/.hoxi/engine-data/opencode/auth.json
// or $HOXI_ENGINE_DATA_DIR/opencode/auth.json). Pass a function returning ""
// to disable reading stored Hoxi auth files (for example in server hosts).
func SetEngineAuthPathFunc(fn func() string) {
	hostHooksMu.Lock()
	engineAuthPathFunc = fn
	hostHooksMu.Unlock()
}

// EngineAuthPath returns the resolved stored MCP OAuth credentials file path.
func EngineAuthPath() string {
	hostHooksMu.RLock()
	fn := engineAuthPathFunc
	hostHooksMu.RUnlock()
	if fn != nil {
		return strings.TrimSpace(fn())
	}
	var dataDir string
	if custom := strings.TrimSpace(os.Getenv("HOXI_ENGINE_DATA_DIR")); custom != "" {
		dataDir = filepath.Clean(custom)
	} else {
		var hoxiHome string
		if customHome := strings.TrimSpace(os.Getenv("HOXI_HOME")); customHome != "" {
			hoxiHome = filepath.Clean(customHome)
		} else if home := strings.TrimSpace(os.Getenv("HOME")); filepath.IsAbs(home) {
			hoxiHome = filepath.Join(filepath.Clean(home), ".hoxi")
		} else if home, err := os.UserHomeDir(); err == nil && strings.TrimSpace(home) != "" {
			hoxiHome = filepath.Join(home, ".hoxi")
		}
		if hoxiHome != "" {
			dataDir = filepath.Join(hoxiHome, "engine-data")
		}
	}
	if dataDir == "" {
		return ""
	}
	return filepath.Join(dataDir, "opencode", "auth.json")
}
