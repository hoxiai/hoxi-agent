package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

func execHostTool(ctx context.Context, tc ToolContext, name string, input json.RawMessage) (ToolOutput, error) {
	if tc.HostInvoke == nil {
		return ToolOutput{
			Title:   name,
			Output:  fmt.Sprintf("%s is not configured in this host environment", name),
			IsError: true,
		}, fmt.Errorf("%s is not configured", name)
	}
	res, err := tc.HostInvoke(ctx, tc, name, input)
	title := res.Title
	if title == "" {
		title = name
	}
	if err != nil {
		outText := res.Output
		if outText == "" {
			outText = err.Error()
		}
		return ToolOutput{
			Title:    title,
			Output:   outText,
			Metadata: res.Metadata,
			IsError:  true,
		}, err
	}
	return ToolOutput{
		Title:    title,
		Output:   res.Output,
		Metadata: res.Metadata,
		Media:    res.Media,
	}, nil
}

type hoxiBrowserTool struct{}

func (t *hoxiBrowserTool) Name() string { return "hoxi_browser" }
func (t *hoxiBrowserTool) Description() string {
	return "Control the active session browser (Desktop Window with persistent ~/.hoxi/browser-profile sign-ins, Background persistent headless Chrome per conversation or shared per project, pooled Temporary headless Chrome, or an attached Chrome Link tab). Call navigate with an HTTP(S) URL (optional waitUntil: domcontentloaded|load|networkidle, timeoutMs: 100..30000, and optional waitForHiddenText/waitForSelector to wait for SPA skeletons to clear before snapshot) to open a page; reload, back, forward, and click also accept waitForHiddenText/waitForSelector. snapshot, screenshot, diagnostics, network, and downloads only inspect an already-open browser and return empty tabs when idle. snapshot traverses Open & Closed Shadow DOM (via CDP AXTree) and visible iframes while stripping <style>/<script>/<noscript>/<template> noise, prioritizes on-screen controls, supports scope='main' (filtering nav/footer/fixed sidebars) and maxControls (40..200), and returns visible text (optionally bounded via maxTextChars 1..65536 without dropping controls), viewport bounds, controls with live @e1..@e200 refs, and scope-aware compact snapshotDiff against the prior snapshot. Prefer snapshot + @eN refs (or CSS/'>>>' shadow/`:has-text(\"...\")`/`:text-is(\"...\")`/`text=...` selectors) with native actions (click, type, select, batch) over ad-hoc DOM-mutating evaluate JS; pass includeSnapshot=true on mutating/navigation/wait actions to get fresh controls + snapshotDiff in the same turn (batch early-stops attach one automatically). Use action='batch' with steps (1..8 sequential click/type/select/key/hover/scroll/wait actions) for multi-field forms or wizards; batch stops immediately on error, dialog, popup, or URL change and returns partial progress. When an unlabeled icon, canvas, or SVG control has no usable DOM/AX node and a BYOK vision grounding model is configured, use action='locate' with target='<visual description>' (or pass target directly on click/hover/type; optional refine=true for 2x zoom refinement; sensitive/password fields are masked and refused). screenshot returns clean pixels by default (visual/layout QA), supports annotate=true for @eN Set-of-Marks badges, or region={x,y,width,height} for a 2x zoomed crop. Use action='network' (optional url/text/resourceTypes/excludeUrl/minBodyBytes filters, includeBody=true for redacted text/JSON previews, and saveTo under .hoxi/tmp/ for redacted disk dump) to inspect XHR/Fetch/Document traffic, and action='downloads' (optional text filename filter, timeoutMs wait, and includeBody=true for redacted text/CSV/JSON previews) to verify downloads. click verifies actionability/occlusion, supports button, clickCount (1..3), and post-wait (waitForHiddenText/waitForSelector), and auto-follows target='_blank' popups. upload attaches 1..10 non-secret workspace-relative files to a file input (selector/@eN) or an active file chooser dialog. wait supports selector, text, url, state (visible|hidden|networkidle), and timeoutMs (100..30000). Use action='dialog' with accept=true/false when activeDialog appears. evaluate supports sync and async/Promise JS (timeoutMs 100..25000, default 15000), optional frame (matches snapshot iframe:<host> label, URL substring, or exact frameId for cross-origin iframes), and optional saveTo (workspace-relative .hoxi/tmp/... path returning compact {ok, savedTo, bytes, itemCount, preview}) for read-only inspection or state unreachable via native controls. Read-only actions (snapshot, screenshot, diagnostics, wait, locate, network, downloads) skip approval; viewport browsing (scroll, hover, tab_select) skips approval outside manual mode; mutations require approval and upload always requires one-time approval; manual mode blocks agent control."
}
func (t *hoxiBrowserTool) IsReadOnly() bool { return false }
func (t *hoxiBrowserTool) Parameters() map[string]any {
	batchStepSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"action"},
		"properties": map[string]any{
			"action": map[string]any{
				"type":        "string",
				"enum":        []string{"click", "type", "select", "key", "hover", "scroll", "wait"},
				"description": "Step action inside batch (same-page UI interaction or wait only)",
			},
			"selector":   map[string]any{"type": "string", "description": "CSS selector, shadow '>>>' selector, :has-text(\"...\")/text=... selector, or @eN snapshot ref"},
			"text":       map[string]any{"type": "string", "description": "Text to type, option value/label for select, or visible text substring for wait"},
			"key":        map[string]any{"type": "string", "description": "DOM key chord for key, or optional trailing key after type"},
			"clear":      map[string]any{"type": "boolean", "description": "Clear existing input/textarea/contenteditable value before typing (type only)"},
			"timeoutMs":  map[string]any{"type": "integer", "minimum": 100, "maximum": 30000, "description": "Bounded timeout in ms (wait only)"},
			"state":      map[string]any{"type": "string", "enum": []string{"visible", "hidden", "networkidle"}, "description": "Wait condition state (wait only)"},
			"button":     map[string]any{"type": "string", "enum": []string{"left", "right", "middle"}},
			"clickCount": map[string]any{"type": "integer", "minimum": 1, "maximum": 3},
			"x":          map[string]any{"type": "number"},
			"y":          map[string]any{"type": "number"},
			"deltaX":     map[string]any{"type": "number"},
			"deltaY":     map[string]any{"type": "number"},
		},
	}
	regionSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"x", "y", "width", "height"},
		"description":          "Optional viewport CSS sub-rectangle on action='screenshot' for a 2x zoomed high-resolution crop (cannot be combined with annotate)",
		"properties": map[string]any{
			"x":      map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
			"y":      map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
			"width":  map[string]any{"type": "number", "minimum": 16, "maximum": 4096},
			"height": map[string]any{"type": "number", "minimum": 16, "maximum": 4096},
		},
	}
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action": map[string]any{
				"type": "string",
				"enum": []string{
					"navigate", "back", "forward", "reload", "click", "hover", "drag", "type", "select", "key",
					"scroll", "wait", "dialog", "upload", "batch", "locate", "network", "downloads", "snapshot", "screenshot", "diagnostics", "evaluate",
					"tab_new", "tab_select", "tab_close", "close",
				},
				"description": "Browser action to perform",
			},
			"url":               map[string]any{"type": "string", "description": "HTTP(S) URL for navigate/tab_new, or URL substring filter for wait/network"},
			"selector":          map[string]any{"type": "string", "description": "CSS selector, shadow '>>>' selector, :has-text(\"...\")/:text-is(\"...\")/text=... selector, or @eN snapshot ref (e.g. @e3) for click, hover, drag start, type, select, scroll container, upload input, or wait"},
			"targetSelector":    map[string]any{"type": "string", "description": "Destination CSS selector or @eN ref for action='drag'"},
			"target":            map[string]any{"type": "string", "maxLength": 256, "description": "Visual description of a UI target for BYOK visual grounding (on action='locate', or directly on click/hover/type when no selector is set)"},
			"refine":            map[string]any{"type": "boolean", "description": "Enable or disable 2-stage zoomed refinement for BYOK visual grounding (locate/target)"},
			"region":            regionSchema,
			"files":             map[string]any{"type": "array", "minItems": 1, "maxItems": 10, "items": map[string]any{"type": "string"}, "description": "1..10 workspace-relative non-secret file paths for action='upload'"},
			"steps":             map[string]any{"type": "array", "minItems": 1, "maxItems": 8, "items": batchStepSchema, "description": "1..8 sequential same-page UI steps for action='batch' (click, type, select, key, hover, scroll, wait); stops early on error, dialog, popup, or URL change"},
			"text":              map[string]any{"type": "string", "description": "Text to type, option value/label for select, visible text substring for wait, method/status filter for network (e.g. POST, 4xx, error), filename filter for downloads, prompt reply for dialog, or sync/async JS expression for evaluate"},
			"frame":             map[string]any{"type": "string", "maxLength": 512, "description": "Optional target frame for action='evaluate' (matches snapshot iframe:<host> label, frame URL substring, or exact frameId for cross-origin iframe evaluation)"},
			"saveTo":            map[string]any{"type": "string", "maxLength": 512, "description": "Optional workspace-relative path strictly under .hoxi/tmp/ for action='evaluate' or action='network' to persist large JSON/redacted network previews to disk and return a compact summary"},
			"maxTextChars":      map[string]any{"type": "integer", "minimum": 1, "maximum": 65536, "description": "Optional max visible text characters returned in snapshot.text (1..65536, default 32768) without truncating controls; valid on action='snapshot' or when includeSnapshot=true"},
			"scope":             map[string]any{"type": "string", "enum": []string{"full", "main"}, "description": "Optional snapshot focus scope (default 'full'); 'main' focuses on the main content container and filters footer, nav, fixed sidebars, and bottom copyright/external-link noise for both snapshot and snapshotDiff; valid on action='snapshot' or when includeSnapshot=true"},
			"maxControls":       map[string]any{"type": "integer", "minimum": 40, "maximum": 200, "description": "Optional max controls returned in snapshot.controls (40..200, default 200), prioritizing in-viewport and high-value main-content controls; valid on action='snapshot' or when includeSnapshot=true"},
			"resourceTypes":     map[string]any{"type": "array", "minItems": 1, "maxItems": 3, "items": map[string]any{"type": "string", "enum": []string{"XHR", "Fetch", "Document"}}, "description": "Optional resource type filter for action='network' (e.g. ['XHR', 'Fetch'])"},
			"excludeUrl":        map[string]any{"type": "string", "maxLength": 1024, "description": "Optional regex or comma-separated URL exclusion substrings for action='network' (e.g. 'mtop.cbu.national.exchange,.js,.css,beacon')"},
			"minBodyBytes":      map[string]any{"type": "integer", "minimum": 0, "maximum": 16777216, "description": "Optional minimum response body byte size for action='network' to filter out empty or tiny heartbeat responses"},
			"waitForHiddenText": map[string]any{"type": "string", "maxLength": 512, "description": "Optional visible text substring (e.g. loading skeleton text) to wait until hidden after navigate/tab_new/reload/back/forward/click before capturing snapshot"},
			"waitForSelector":   map[string]any{"type": "string", "maxLength": 512, "description": "Optional CSS/shadow/:has-text/@eN selector to wait until visible after navigate/tab_new/reload/back/forward/click before capturing snapshot"},
			"key":               map[string]any{"type": "string", "description": "DOM key chord (e.g. Enter, Escape, Tab, Control+a) for key, or optional trailing key after type"},
			"clear":             map[string]any{"type": "boolean", "description": "Clear existing input/textarea/contenteditable value before typing (action='type' only)"},
			"timeoutMs":         map[string]any{"type": "integer", "minimum": 100, "maximum": 30000, "description": "Bounded timeout in milliseconds (100..30000 for wait, downloads, navigation actions navigate/tab_new/reload/back/forward, and click with waitForHiddenText/waitForSelector; 100..25000 for evaluate, default 15000)"},
			"state":             map[string]any{"type": "string", "enum": []string{"visible", "hidden", "networkidle"}, "description": "Wait condition state for action='wait' (default: visible)"},
			"waitUntil":         map[string]any{"type": "string", "enum": []string{"domcontentloaded", "load", "networkidle"}, "description": "Navigation readiness level for navigate, tab_new, reload, back, or forward"},
			"button":            map[string]any{"type": "string", "enum": []string{"left", "right", "middle"}, "description": "Mouse button for action='click' (default: left)"},
			"clickCount":        map[string]any{"type": "integer", "minimum": 1, "maximum": 3, "description": "Click count for action='click' (1=single, 2=double, 3=triple)"},
			"accept":            map[string]any{"type": "boolean", "description": "Accept (true) or dismiss (false) an active alert/confirm/prompt dialog (action='dialog' only)"},
			"annotate":          map[string]any{"type": "boolean", "description": "Overlay @eN Set-of-Marks visual markers on viewport controls during action='screenshot' (use for unlabeled icons/overlays; omit for clean visual QA)"},
			"viewportOnly":      map[string]any{"type": "boolean", "description": "Return only controls currently inside the viewport for action='snapshot' (accepted as no-op on viewport-only screenshot)"},
			"includeSnapshot":   map[string]any{"type": "boolean", "description": "Attach a fresh viewport snapshot and compact snapshotDiff to the response after navigate/click/type/select/key/dialog/upload/wait/batch"},
			"includeBody":       map[string]any{"type": "boolean", "description": "Include bounded secret-redacted text/JSON body previews for action='network' (up to 5x4KiB) or text/CSV/JSON previews for completed action='downloads' (up to 3x16KiB)"},
			"x":                 map[string]any{"type": "number", "description": "Viewport CSS X coordinate"},
			"y":                 map[string]any{"type": "number", "description": "Viewport CSS Y coordinate"},
			"endX":              map[string]any{"type": "number", "description": "Drag destination viewport CSS X coordinate"},
			"endY":              map[string]any{"type": "number", "description": "Drag destination viewport CSS Y coordinate"},
			"deltaX":            map[string]any{"type": "number", "description": "Horizontal scroll delta"},
			"deltaY":            map[string]any{"type": "number", "description": "Vertical scroll delta"},
			"tabID":             map[string]any{"type": "string", "description": "Tab identifier for tab_select or tab_close"},
		},
		"required": []string{"action"},
	}
}
func (t *hoxiBrowserTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type hoxiComputerTool struct{}

func (t *hoxiComputerTool) Name() string { return "hoxi_computer" }
func (t *hoxiComputerTool) Description() string {
	return "Inspect and control an authorized macOS, Windows, or Linux desktop app. Pass 'app' only on state/screenshot to request a native confirmation for another running app. " +
		"Read the specific window before acting. Screenshots overlay numbered Set-of-Mark elementID badges by default (pass annotate=false for raw pixels) and automatically fuse local OS OCR text boxes (role='OCRText') when accessibility controls are sparse (pass ocr=true to force). Pass region={x,y,width,height} on screenshot for a high-resolution zoomed crop. " +
		"Prefer targeting visible controls via elementID on click, move, scroll, or type; changed controls require a new observation. When an unlabeled icon or canvas target has no elementID/OCR text and a BYOK grounding model is configured, use action='locate' with target='<visual description>' (or pass target directly on click/move/scroll/type; optional refine=true for 2x zoom refinement). When using manual coordinates on a screenshot, pass coordinateSpace='image' (pixel coords on the returned screenshot, including zoomed crops) or coordinateSpace='normalized' (0..1000) so Hoxi maps accurately; default is 'window' (original window bounds). " +
		"Use action='menu' (macOS native AXMenuBar; Windows menus appear directly in window elements) without menuPath to list app menu bar items, or with menuPath=['File','Save'] to trigger a menu command semantically in the background. Use action='batch' with steps (1..8 sequential actions) for deterministic multi-step forms/workflows; batch fails fast if the UI changes and returns a fresh observation. Use modifiers=['Meta'|'Control'|'Alt'|'Shift'] on click for modified clicks. " +
		"Input requires desktop approval unless continuous input is enabled. Receipts include dispatchTier, changed, and structured diff. observationStatus='observed' includes a fresh observationID; 'unavailable' requires a new read, not a repeat of the action. Use screenshot=true for a post-input JPEG. " +
		"Use wait (1..60s, default 5) without input with condition kinds element_present/element_absent (match='exact'|'contains'), text_present/text_absent (auto-uses local OS OCR when accessibility controls are sparse), window_changed, ui_stable, or badge_changed (macOS zero-screenshot Dock unread badge wait; windowID optional; pass app='<name|bundleID>' without screenshot to watch read-only badges even before granting window control). " +
		"For type, clear=true replaces existing text; paste=true uses atomic clipboard paste (saving/restoring the user's clipboard) for reliable long or CJK text in Qt/Electron IMEs; imagePath pastes a workspace image file (mutually exclusive with text); key (e.g. Enter or Tab) follows the text/image as part of the same action. Protected apps and password fields are blocked."
}
func (t *hoxiComputerTool) IsReadOnly() bool { return false }
func (t *hoxiComputerTool) Parameters() map[string]any {
	coordSpaceProp := map[string]any{
		"type":        "string",
		"enum":        []string{"window", "image", "normalized"},
		"description": "Coordinate space for manual x/y/endX/endY or region: 'window' (default window bounds), 'image' (screenshot pixel coords, including zoomed crops), or 'normalized' (0..1000)",
	}
	modifiersProp := map[string]any{
		"type":        "array",
		"maxItems":    4,
		"items":       map[string]any{"type": "string", "enum": []string{"Control", "Alt", "Shift", "Meta"}},
		"description": "Modifier keys held during click (e.g. ['Meta'] or ['Shift'])",
	}
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action": map[string]any{
				"type":        "string",
				"enum":        []string{"status", "apps", "state", "screenshot", "wait", "locate", "menu", "batch", "focus", "move", "click", "drag", "scroll", "type", "key"},
				"description": "Desktop action to execute",
			},
			"app":             map[string]any{"type": "string", "maxLength": 256, "description": "Target application name, bundleID, or id from action='apps' (on state/screenshot to request user confirmation, or on zero-screenshot wait with condition.kind='badge_changed')"},
			"windowID":        map[string]any{"type": "string", "maxLength": 64, "description": "Window ID from the same observation (required for input, batch, and conditional wait)"},
			"observationID":   map[string]any{"type": "string", "maxLength": 64, "description": "Fresh 32-hex observationID from the latest state/screenshot/wait or prior input response"},
			"elementID":       map[string]any{"type": "integer", "minimum": 1, "maximum": 300, "description": "Accessibility or OCR element integer ID (1..300) from state/screenshot/wait (also shown as numbered badges on annotated screenshots)"},
			"x":               map[string]any{"type": "number", "minimum": 0, "maximum": 16384, "description": "Manual X coordinate in coordinateSpace (default: window-relative points)"},
			"y":               map[string]any{"type": "number", "minimum": 0, "maximum": 16384, "description": "Manual Y coordinate in coordinateSpace (default: window-relative points)"},
			"endX":            map[string]any{"type": "number", "minimum": 0, "maximum": 16384, "description": "Drag destination X coordinate in coordinateSpace"},
			"endY":            map[string]any{"type": "number", "minimum": 0, "maximum": 16384, "description": "Drag destination Y coordinate in coordinateSpace"},
			"coordinateSpace": coordSpaceProp,
			"deltaX":          map[string]any{"type": "integer", "minimum": -2000, "maximum": 2000, "description": "Horizontal scroll delta in integer pixels"},
			"deltaY":          map[string]any{"type": "integer", "minimum": -2000, "maximum": 2000, "description": "Vertical scroll delta in integer pixels"},
			"button":          map[string]any{"type": "string", "enum": []string{"left", "right", "middle"}},
			"clickCount":      map[string]any{"type": "integer", "minimum": 1, "maximum": 3, "description": "Click count (1=single, 2=double, 3=triple)"},
			"modifiers":       modifiersProp,
			"target":          map[string]any{"type": "string", "maxLength": 256, "description": "Visual description of a UI target for BYOK visual grounding (on action='locate', or on click/move/scroll/type when no elementID/coordinates are supplied)"},
			"refine":          map[string]any{"type": "boolean", "description": "Enable or disable 2-stage zoomed Retina/high-DPI refinement for BYOK visual grounding (locate/target)"},
			"text":            map[string]any{"type": "string", "maxLength": 8192, "description": "Unicode text to type (newlines insert Shift+Enter safely without submitting; mutually exclusive with imagePath)"},
			"key":             map[string]any{"type": "string", "maxLength": 128, "description": "DOM key chord (e.g. Enter, Tab, Escape, Meta+c); also supported on action='type'"},
			"clear":           map[string]any{"type": "boolean", "description": "Select all and clear existing field text before typing (action='type' only)"},
			"paste":           map[string]any{"type": "boolean", "description": "Use atomic clipboard paste (save/paste/restore user clipboard) on macOS foreground for reliable long or CJK text (action='type' only)"},
			"imagePath":       map[string]any{"type": "string", "maxLength": 1024, "description": "Workspace-relative or attachment image file path (PNG/JPEG/WebP/GIF/BMP/TIFF, max 20MB) to paste atomically into the focused input on macOS foreground (action='type' only; mutually exclusive with text)"},
			"seconds":         map[string]any{"type": "number", "minimum": 1, "maximum": 60, "description": "Bounded wait duration in seconds (1..60, default 5; action='wait' only)"},
			"condition": map[string]any{
				"type": "object", "required": []string{"kind"}, "additionalProperties": false,
				"description": "Optional UI postcondition, only for wait. With window_changed, windowID is the previous window; badge_changed watches the granted app's macOS Dock unread badge without screenshots or windowID.",
				"properties": map[string]any{
					"kind":  map[string]any{"type": "string", "enum": []string{"element_present", "element_absent", "text_present", "text_absent", "window_changed", "ui_stable", "badge_changed"}},
					"name":  map[string]any{"type": "string", "maxLength": 256, "description": "Target element name or text, required for element_*/text_* conditions"},
					"role":  map[string]any{"type": "string", "maxLength": 80, "description": "Optional exact accessibility role, for element/text conditions only"},
					"match": map[string]any{"type": "string", "enum": []string{"exact", "contains"}, "description": "Name matching mode for element_present/element_absent (default 'exact')"},
				},
			},
			"screenshot": map[string]any{"type": "boolean", "description": "Include a fresh JPEG screenshot in wait, menu, batch, or post-input response"},
			"annotate":   map[string]any{"type": "boolean", "description": "Overlay numbered Set-of-Mark elementID badges on screenshots (default true for agent calls)"},
			"ocr":        map[string]any{"type": "boolean", "description": "Force or disable local OS OCR text extraction on screenshots (default: auto when AX controls are sparse)"},
			"region": map[string]any{
				"type": "object", "required": []string{"x", "y", "width", "height"}, "additionalProperties": false,
				"description": "Optional sub-region on screenshot/state to capture a high-resolution zoomed crop (interpreted via coordinateSpace)",
				"properties": map[string]any{
					"x":      map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
					"y":      map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
					"width":  map[string]any{"type": "number", "minimum": 1, "maximum": 16384},
					"height": map[string]any{"type": "number", "minimum": 1, "maximum": 16384},
				},
			},
			"menuPath": map[string]any{
				"type":        "array",
				"minItems":    1,
				"maxItems":    6,
				"items":       map[string]any{"type": "string", "maxLength": 128},
				"description": "Menu bar path for action='menu' (e.g. ['File', 'Export...']); omit menuPath to list available menu bar items",
			},
			"steps": map[string]any{
				"type":        "array",
				"minItems":    1,
				"maxItems":    8,
				"description": "Sequential desktop input steps for action='batch' (up to 8 steps sharing observationID and windowID; fails fast on UI mismatch)",
				"items": map[string]any{
					"type":                 "object",
					"required":             []string{"action"},
					"additionalProperties": false,
					"properties": map[string]any{
						"action":          map[string]any{"type": "string", "enum": []string{"focus", "move", "click", "drag", "scroll", "type", "key"}},
						"elementID":       map[string]any{"type": "integer", "minimum": 1, "maximum": 300},
						"x":               map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
						"y":               map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
						"endX":            map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
						"endY":            map[string]any{"type": "number", "minimum": 0, "maximum": 16384},
						"coordinateSpace": coordSpaceProp,
						"deltaX":          map[string]any{"type": "integer", "minimum": -2000, "maximum": 2000},
						"deltaY":          map[string]any{"type": "integer", "minimum": -2000, "maximum": 2000},
						"button":          map[string]any{"type": "string", "enum": []string{"left", "right", "middle"}},
						"clickCount":      map[string]any{"type": "integer", "minimum": 1, "maximum": 3},
						"modifiers":       modifiersProp,
						"target":          map[string]any{"type": "string", "maxLength": 256},
						"refine":          map[string]any{"type": "boolean"},
						"text":            map[string]any{"type": "string", "maxLength": 8192},
						"key":             map[string]any{"type": "string", "maxLength": 128},
						"clear":           map[string]any{"type": "boolean"},
						"paste":           map[string]any{"type": "boolean"},
						"imagePath":       map[string]any{"type": "string", "maxLength": 1024},
					},
				},
			},
		},
		"required": []string{"action"},
	}
}
func (t *hoxiComputerTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type hoxiImageTool struct{}

func (t *hoxiImageTool) Name() string { return "hoxi_image" }
func (t *hoxiImageTool) Description() string {
	return "Generate or edit images: checks the active session model's native image capability first, then configured local image models, and saves outputs to disk."
}
func (t *hoxiImageTool) IsReadOnly() bool { return false }
func (t *hoxiImageTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"prompt":      map[string]any{"type": "string", "description": "Detailed image generation or edit prompt"},
			"outputPath":  map[string]any{"type": "string", "description": "Optional workspace-relative output file path"},
			"inputPaths":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional reference image paths"},
			"aspectRatio": map[string]any{"type": "string", "enum": []string{"1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9"}},
			"imageSize":   map[string]any{"type": "string", "enum": []string{"1K", "2K", "4K"}},
			"providerID":  map[string]any{"type": "string", "description": "Optional provider override"},
			"modelID":     map[string]any{"type": "string", "description": "Optional model override"},
		},
		"required": []string{"prompt"},
	}
}
func (t *hoxiImageTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type hoxiVideoTool struct{}

func (t *hoxiVideoTool) Name() string { return "hoxi_video" }
func (t *hoxiVideoTool) Description() string {
	return "Generate text-to-video or image-to-video clips using a configured generator (Veo, Wan, Seedance, Kling, CogVideo). Omit model overrides to use the session/default generator. Not for video analysis or capability questions."
}
func (t *hoxiVideoTool) IsReadOnly() bool { return false }
func (t *hoxiVideoTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"prompt":          map[string]any{"type": "string", "description": "Detailed video motion, scene, and camera prompt"},
			"outputPath":      map[string]any{"type": "string", "description": "Optional workspace-relative output video file path (e.g. 'public/intro.mp4')"},
			"inputPaths":      map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional workspace-relative first-frame reference image path(s)"},
			"aspectRatio":     map[string]any{"type": "string", "enum": []string{"16:9", "9:16", "1:1", "4:3", "3:4"}},
			"resolution":      map[string]any{"type": "string", "enum": []string{"720p", "1080p"}},
			"durationSeconds": map[string]any{"type": "integer", "description": "Optional target clip duration in seconds (2-20)"},
			"providerID":      map[string]any{"type": "string", "description": "Optional provider override"},
			"modelID":         map[string]any{"type": "string", "description": "Optional model override"},
		},
		"required": []string{"prompt"},
	}
}
func (t *hoxiVideoTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type hoxiSpeechTool struct{}

func (t *hoxiSpeechTool) Name() string { return "hoxi_speech" }
func (t *hoxiSpeechTool) Description() string {
	return "Synthesize spoken audio (TTS / voiceover) from text: checks the active session model's native audio output capability first, then configured local TTS models, and saves outputs to disk."
}
func (t *hoxiSpeechTool) IsReadOnly() bool { return false }
func (t *hoxiSpeechTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"text":       map[string]any{"type": "string", "description": "Spoken script or text to synthesize into audio"},
			"outputPath": map[string]any{"type": "string", "description": "Optional workspace-relative output audio file path (e.g. 'public/voiceover.mp3')"},
			"voice":      map[string]any{"type": "string", "description": "Optional voice name (e.g. 'alloy', 'nova', 'Kore')"},
			"format":     map[string]any{"type": "string", "enum": []string{"mp3", "wav", "opus", "flac", "aac"}},
			"speed":      map[string]any{"type": "number", "description": "Optional playback speed (0.25 - 4.0)"},
			"providerID": map[string]any{"type": "string", "description": "Optional provider override"},
			"modelID":    map[string]any{"type": "string", "description": "Optional model override"},
		},
		"required": []string{"text"},
	}
}
func (t *hoxiSpeechTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type hoxiToolsGatewayTool struct{}

func (t *hoxiToolsGatewayTool) Name() string { return "hoxi_tools" }
func (t *hoxiToolsGatewayTool) Description() string {
	return "Discover, inspect, and invoke external APIs through Hoxi's authenticated Tools Gateway."
}
func (t *hoxiToolsGatewayTool) IsReadOnly() bool { return false }
func (t *hoxiToolsGatewayTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action":      map[string]any{"type": "string", "enum": []string{"discover", "inspect", "run"}, "description": "Gateway action"},
			"query":       map[string]any{"type": "string", "description": "Search query for discover"},
			"category":    map[string]any{"type": "string", "description": "Optional category filter"},
			"limit":       map[string]any{"type": "integer", "description": "Maximum results for discover"},
			"provider":    map[string]any{"type": "string", "description": "Provider slug for inspect/run"},
			"endpoint":    map[string]any{"type": "string", "description": "Endpoint ID or path for inspect/run"},
			"body":        map[string]any{"type": "object", "description": "JSON request body for run"},
			"queryParams": map[string]any{"type": "object", "description": "Query parameters for run"},
			"pathParams":  map[string]any{"type": "object", "description": "Path parameters for run"},
			"wait":        map[string]any{"type": "boolean", "description": "Wait for async job completion"},
		},
		"required": []string{"action"},
	}
}
func (t *hoxiToolsGatewayTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type skillLoaderTool struct{}

func (t *skillLoaderTool) Name() string { return "skill" }
func (t *skillLoaderTool) Description() string {
	return "List available workspace/user skills when called without name, or load the full SKILL.md instructions for a named skill on demand."
}
func (t *skillLoaderTool) IsReadOnly() bool { return true }
func (t *skillLoaderTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{"type": "string", "description": "Optional skill name to load (omit to list available skills)"},
		},
	}
}
func (t *skillLoaderTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type goalReportTool struct{}

func (t *goalReportTool) Name() string { return "goal_report" }
func (t *goalReportTool) Description() string {
	return "Record structured completion or blocker status for an autonomous or orchestrated goal."
}
func (t *goalReportTool) IsReadOnly() bool { return true }
func (t *goalReportTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"status": map[string]any{
				"type":        "string",
				"enum":        []string{"complete", "blocked"},
				"description": "Whether the goal is complete or blocked",
			},
			"reason": map[string]any{
				"type":        "string",
				"description": "Concise verification evidence or blocker details",
			},
		},
		"required": []string{"status", "reason"},
	}
}
func (t *goalReportTool) Execute(_ context.Context, _ ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args struct {
		Status string `json:"status"`
		Reason string `json:"reason"`
	}
	if err := json.Unmarshal(input, &args); err != nil {
		return ToolOutput{Title: "goal_report", IsError: true}, err
	}
	status := strings.ToLower(strings.TrimSpace(args.Status))
	if status != "complete" && status != "blocked" {
		return ToolOutput{Title: "goal_report", IsError: true}, fmt.Errorf("status must be \"complete\" or \"blocked\"")
	}
	reason := strings.TrimSpace(args.Reason)
	if reason == "" {
		return ToolOutput{Title: "goal_report", IsError: true}, fmt.Errorf("reason is required")
	}
	return ToolOutput{
		Title:    "goal: " + status,
		Output:   fmt.Sprintf("Goal %s recorded: %s", status, reason),
		Metadata: map[string]any{"status": status, "reason": reason},
	}, nil
}

type hoxiDataProfileTool struct{}

func (t *hoxiDataProfileTool) Name() string { return "hoxi_data" }
func (t *hoxiDataProfileTool) Description() string {
	return "List, test, or invoke credential-isolated HTTP APIs, SQL databases (SQLite, PostgreSQL, MySQL), and SSH host profiles by handle ID without ever exposing tokens, passwords, or private keys in context. Call action='list' first to see configured profile IDs, kinds, targetHints, and readOnly flags."
}
func (t *hoxiDataProfileTool) IsReadOnly() bool { return false }
func (t *hoxiDataProfileTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action": map[string]any{
				"type":        "string",
				"enum":        []string{"list", "http_request", "sql_query", "ssh_exec", "test"},
				"description": "Operation to execute against configured connection profile handles",
			},
			"profile":  map[string]any{"type": "string", "description": "Profile handle ID (omit for list)"},
			"method":   map[string]any{"type": "string", "description": "HTTP method for http_request (default GET)"},
			"endpoint": map[string]any{"type": "string", "description": "Relative endpoint path starting with '/' for http_request"},
			"body":     map[string]any{"type": "object", "description": "Optional JSON request body for http_request"},
			"query":    map[string]any{"type": "string", "description": "Single SQL statement for sql_query against sqlite/postgres/mysql profiles"},
			"maxRows":  map[string]any{"type": "integer", "minimum": 1, "maximum": 1000, "description": "Optional row limit for sql_query (default 200, max 1000)"},
			"command":  map[string]any{"type": "string", "description": "Remote command string for ssh_exec against an ssh profile"},
		},
		"required": []string{"action"},
	}
}
func (t *hoxiDataProfileTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}

type hoxiScheduleTool struct{}

func (t *hoxiScheduleTool) Name() string { return "hoxi_schedule" }
func (t *hoxiScheduleTool) Description() string {
	return "Manage workspace scheduled tasks (mutations require desktop approval). Set bindCurrentSession=true to reuse this chat, or omit for a fresh session."
}
func (t *hoxiScheduleTool) IsReadOnly() bool { return false }
func (t *hoxiScheduleTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"action":             map[string]any{"type": "string", "enum": []string{"list", "get", "create", "update", "pause", "resume", "delete"}},
			"id":                 map[string]any{"type": "string"},
			"name":               map[string]any{"type": "string"},
			"prompt":             map[string]any{"type": "string"},
			"cron":               map[string]any{"type": "string"},
			"intervalMinutes":    map[string]any{"type": "integer"},
			"bindCurrentSession": map[string]any{"type": "boolean"},
			"sessionID":          map[string]any{"type": "string"},
			"mode":               map[string]any{"type": "string", "enum": []string{"build", "plan"}},
			"sandboxMode":        map[string]any{"type": "string", "enum": []string{"local", "worktree"}},
			"commandSandbox":     map[string]any{"type": "boolean"},
			"skillName":          map[string]any{"type": "string"},
			"skillKey":           map[string]any{"type": "string"},
			"providerID":         map[string]any{"type": "string"},
			"modelID":            map[string]any{"type": "string"},
			"notifyOn":           map[string]any{"type": "string", "enum": []string{"alert_or_error", "always", "never"}},
		},
		"required": []string{"action"},
	}
}
func (t *hoxiScheduleTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	return execHostTool(ctx, tc, t.Name(), input)
}
