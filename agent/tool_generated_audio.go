package agent

import (
	"context"
	"encoding/json"
	"errors"
)

type generatedAudioTool struct{ name string }

func (t *generatedAudioTool) Name() string   { return t.name }
func (*generatedAudioTool) IsReadOnly() bool { return false }
func (t *generatedAudioTool) Description() string {
	const rules = " Returns an MP3 attachment and optionally writes a new workspace file. Use configured models first. Requires one-time desktop approval. Do not run for capability questions or retry a possibly billed request."
	if t.name == "hoxi_music" {
		return "Compose original music, background scores or sung songs. Use instrumental=true for BGM. For supplied lyrics omit durationSeconds; for timed scores omit lyrics." + rules
	}
	return "Generate an original sound effect, ambience, Foley or seamless loop. Not for music or spoken narration." + rules
}

func (t *generatedAudioTool) Parameters() map[string]any {
	props := map[string]any{
		"prompt":     map[string]any{"type": "string", "minLength": 1, "maxLength": 2000, "description": "Describe style, mood, instrumentation or the sound to generate"},
		"outputPath": map[string]any{"type": "string", "description": "New workspace-relative .mp3 file; omit for attachment only"},
		"providerID": map[string]any{"type": "string"},
		"modelID":    map[string]any{"type": "string"},
		"cloud":      map[string]any{"type": "boolean", "description": "Only when requested: use a paid cloud adapter instead of configured models. Requires a quote and desktop confirmation."},
	}
	if t.name == "hoxi_music" {
		props["durationSeconds"] = map[string]any{"type": "number", "minimum": 3, "maximum": 600}
		props["lyrics"] = map[string]any{"type": "string", "maxLength": 3500}
		props["instrumental"] = map[string]any{"type": "boolean"}
	} else {
		props["durationSeconds"] = map[string]any{"type": "number", "minimum": 0.5, "maximum": 30}
		props["loop"] = map[string]any{"type": "boolean"}
	}
	return map[string]any{"type": "object", "properties": props, "required": []string{"prompt"}, "additionalProperties": false}
}

func (t *generatedAudioTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	if !tc.PermissionVetted {
		return ToolOutput{Title: t.name, IsError: true}, errors.New("audio generation requires a permission hook")
	}
	return execHostTool(ctx, tc, t.name, input)
}
