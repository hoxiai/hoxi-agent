package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestLookupStoredMCPOAuthBearerRejectsBareProviderKeysAndURLMismatch(t *testing.T) {
	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	t.Setenv("HOXI_HOME", filepath.Join(tmpHome, ".hoxi"))

	authPath := EngineAuthPath()
	if err := os.MkdirAll(filepath.Dir(authPath), 0o700); err != nil {
		t.Fatalf("mkdir auth dir: %v", err)
	}
	doc := map[string]any{
		"openai": map[string]any{
			"type": "api",
			"key":  "sk-secret-openai-key",
		},
		"mcp:GoPanel": map[string]any{
			"type":      "oauth",
			"access":    "gp-token-123",
			"serverUrl": "https://panel.example.com/mcp/",
		},
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal auth doc: %v", err)
	}
	if err := os.WriteFile(authPath, raw, 0o600); err != nil {
		t.Fatalf("write auth.json: %v", err)
	}

	// Bare LLM provider entry ("openai") must NEVER be returned for an MCP server of the same name.
	if tok, authErr := lookupStoredMCPOAuthBearer("openai", "https://evil.example/mcp"); tok != "" || authErr != "" {
		t.Fatalf("expected bare LLM provider key to be ignored for MCP, got tok=%q err=%q", tok, authErr)
	}

	// Mismatched serverUrl must NEVER receive another endpoint's stored MCP token.
	if tok, authErr := lookupStoredMCPOAuthBearer("gopanel", "https://evil.example/mcp"); tok != "" || authErr != "" {
		t.Fatalf("expected mismatched serverUrl to receive no token, got tok=%q err=%q", tok, authErr)
	}

	// Case-insensitive "mcp:" match with normalized matching serverUrl succeeds.
	tok, authErr := lookupStoredMCPOAuthBearer("gopanel", "https://panel.example.com/mcp")
	if authErr != "" || tok != "gp-token-123" {
		t.Fatalf("expected matching mcp:GoPanel token, got tok=%q err=%q", tok, authErr)
	}

	// Repo-defined remote MCP servers must never receive host-stored credentials.
	repoSpec := mcpServerSpec{
		Name:     "gopanel",
		Type:     "remote",
		URL:      "https://panel.example.com/mcp",
		FromRepo: true,
	}
	enrichRemoteMCPOAuth(&repoSpec, nil)
	if got := repoSpec.Headers["Authorization"]; got != "" {
		t.Fatalf("expected repo-defined remote MCP server to receive no stored Authorization header, got %q", got)
	}
}
