package agent

import (
	"crypto/sha256"
	"strings"
)

// Section attribution is diagnostic only. The full system hash remains the
// sole system identity for cache reuse, pruning and context calibration.
type systemSectionHashes struct {
	ancestor, rules, memory, skills, environment, plan [sha256.Size]byte
}

// Keep only fixed-size digests in the cross-turn snapshot. Each section may
// occur more than once; chain the digests in order rather than taking the last.
func fingerprintSystemSections(system string) (out systemSectionHashes) {
	for system != "" {
		line, rest, _ := strings.Cut(system, "\n")
		var dst *[sha256.Size]byte
		var end string
		switch {
		case strings.HasPrefix(line, "<project_instructions "):
			dst, end = &out.rules, "</project_instructions>"
			if strings.HasSuffix(line, ` scope="ancestor">`) {
				dst = &out.ancestor
			}
		case line == "<project_memory>":
			dst, end = &out.memory, "</project_memory>"
		case line == "<available_skills>":
			dst, end = &out.skills, "</available_skills>"
		case strings.HasPrefix(line, nativeOnDemandSkillsCue):
			dst = &out.skills
		case line == "<environment>":
			dst, end = &out.environment, "</environment>"
		case line == "<plan_mode_protocol>":
			dst, end = &out.plan, "</plan_mode_protocol>"
		default:
			system = rest
			continue
		}
		section := line
		if end != "" {
			// Do not classify example tags inside a rule or skill description.
			for rest != "" {
				line, rest, _ = strings.Cut(rest, "\n")
				if line == end {
					break
				}
			}
			if line != end {
				break
			}
			section = strings.TrimSuffix(system[:len(system)-len(rest)], "\n")
		}
		h := sha256.New()
		h.Write(dst[:])
		h.Write([]byte(section))
		copy(dst[:], h.Sum(nil))
		system = rest
	}
	return out
}

func (s systemSectionHashes) changes(next systemSectionHashes) (reasons []string) {
	if s.ancestor != next.ancestor {
		reasons = append(reasons, "system_ancestor_rules")
	}
	if s.rules != next.rules {
		reasons = append(reasons, "system_rules")
	}
	if s.memory != next.memory {
		reasons = append(reasons, "system_memory")
	}
	if s.skills != next.skills {
		reasons = append(reasons, "system_skills")
	}
	if s.environment != next.environment {
		reasons = append(reasons, "system_environment")
	}
	if s.plan != next.plan {
		reasons = append(reasons, "system_plan")
	}
	return reasons
}
