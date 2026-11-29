package llm

import (
	"reflect"
	"testing"
)

func TestEffortNormalizationAndClamping(t *testing.T) {
	if got := NormalizeEffortName("  XHigh "); got != "xhigh" {
		t.Fatalf("NormalizeEffortName = %q, want xhigh", got)
	}
	if got := NormalizeEffortName("turbo"); got != "" {
		t.Fatalf("NormalizeEffortName(invalid) = %q, want empty", got)
	}

	gotList := NormalizeEffortList([]string{"MAX", "low", "invalid", "high", "low"})
	wantList := []string{"low", "high", "max"}
	if !reflect.DeepEqual(gotList, wantList) {
		t.Fatalf("NormalizeEffortList = %v, want %v", gotList, wantList)
	}

	if got := ClampEffortToSupported("medium", []string{"low", "high"}, ""); got != "high" {
		t.Fatalf("ClampEffortToSupported tie-break = %q, want high", got)
	}
	if got := ClampEffortToSupported("xhigh", []string{"low", "medium", "high"}, ""); got != "high" {
		t.Fatalf("ClampEffortToSupported clamp down = %q, want high", got)
	}
	if got := ClampEffortToSupported("high", nil, "medium"); got != "medium" {
		t.Fatalf("ClampEffortToSupported empty supported default = %q, want medium", got)
	}
}
