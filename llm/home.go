package llm

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
)

var (
	globalHomeDirMu sync.RWMutex
	globalHomeDirFn func() string
)

// SetGlobalHomeDirFunc overrides how LoadAgents resolves the host's global config
// directory (defaulting to $HOXI_HOME, $HOME/.hoxi, or UserHomeDir/.hoxi).
// Pass nil to restore the default resolver.
func SetGlobalHomeDirFunc(fn func() string) {
	globalHomeDirMu.Lock()
	globalHomeDirFn = fn
	globalHomeDirMu.Unlock()
}

// PersistentHomeDir returns the host's configured global Hoxi directory when
// wired via SetGlobalHomeDirFunc or explicitly set via HOXI_HOME.
// Returning "" when neither is set keeps standalone unit tests isolated from
// the developer's ~/.hoxi while enabling persistence whenever Hoxi or HOXI_HOME
// is active.
func PersistentHomeDir() string {
	globalHomeDirMu.RLock()
	fn := globalHomeDirFn
	globalHomeDirMu.RUnlock()
	if fn != nil {
		return strings.TrimSpace(fn())
	}
	if custom := strings.TrimSpace(os.Getenv("HOXI_HOME")); custom != "" {
		return filepath.Clean(custom)
	}
	return ""
}

func resolveGlobalHomeDir() string {
	globalHomeDirMu.RLock()
	fn := globalHomeDirFn
	globalHomeDirMu.RUnlock()
	if fn != nil {
		return strings.TrimSpace(fn())
	}
	if custom := strings.TrimSpace(os.Getenv("HOXI_HOME")); custom != "" {
		return filepath.Clean(custom)
	}
	if home := strings.TrimSpace(os.Getenv("HOME")); filepath.IsAbs(home) {
		return filepath.Join(filepath.Clean(home), ".hoxi")
	}
	home, err := os.UserHomeDir()
	if err != nil || strings.TrimSpace(home) == "" {
		return ""
	}
	return filepath.Join(home, ".hoxi")
}
