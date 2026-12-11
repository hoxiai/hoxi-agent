package agent

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	subtaskStateSchemaVersion    = 1
	maxPersistedSubtaskFileBytes = 2 << 20
	maxSubtaskSessionIDLen       = 128
	maxTrackedSubtaskSeqEntries  = 1024
)

type persistedSubtaskEntry struct {
	ID           string    `json:"id"`
	SubagentType string    `json:"subagentType"`
	ReadOnly     bool      `json:"readOnly"`
	ProviderID   string    `json:"providerID,omitempty"`
	ModelID      string    `json:"modelID,omitempty"`
	WorktreeDir  string    `json:"worktreeDir,omitempty"`
	Messages     []Message `json:"messages"`
}

type persistedSubtaskBucket struct {
	Version          int                     `json:"version"`
	LatestExecutorID string                  `json:"latestExecutorID,omitempty"`
	Items            []persistedSubtaskEntry `json:"items"`
}

var subtaskPersistMu sync.RWMutex

func isValidSubtaskSessionID(sessionID string) bool {
	if len(sessionID) == 0 || len(sessionID) > maxSubtaskSessionIDLen {
		return false
	}
	if sessionID == "." || sessionID == ".." || strings.Contains(sessionID, "..") {
		return false
	}
	for i := 0; i < len(sessionID); i++ {
		c := sessionID[i]
		isAlphaNum := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
		if !isAlphaNum && c != '.' && c != '_' && c != '-' {
			return false
		}
	}
	return true
}

func safeSubtaskSessionFile(sessionID string) (string, bool) {
	sid := strings.TrimSpace(sessionID)
	if !isValidSubtaskSessionID(sid) {
		return "", false
	}
	home := strings.TrimSpace(llm.PersistentHomeDir())
	if home == "" {
		return "", false
	}
	fileName := sid + ".json"
	if filepath.Base(fileName) != fileName {
		return "", false
	}
	return filepath.Join(home, "subtask-state", fileName), true
}

func cloneMessagesForDisk(msgs []Message) []Message {
	if len(msgs) == 0 {
		return nil
	}
	out := make([]Message, len(msgs))
	for i, m := range msgs {
		out[i].Role = m.Role
		if len(m.Content) == 0 {
			continue
		}
		out[i].Content = make([]ContentBlock, len(m.Content))
		for j, b := range m.Content {
			if b.Type == ContentMedia {
				note := "[persisted media omitted]"
				if mime := strings.TrimSpace(b.MimeType); mime != "" {
					note = "[persisted media omitted: " + mime + "]"
				}
				out[i].Content[j] = ContentBlock{Type: ContentText, Text: note}
				continue
			}
			cp := b
			if len(b.Input) > 0 {
				cp.Input = append([]byte(nil), b.Input...)
			}
			out[i].Content[j] = cp
		}
	}
	return out
}

func snapshotSubtaskBucketLocked(bucket *sessionSubtaskBucket) persistedSubtaskBucket {
	snap := persistedSubtaskBucket{
		Version:          subtaskStateSchemaVersion,
		LatestExecutorID: bucket.latestExecutorID,
		Items:            make([]persistedSubtaskEntry, 0, len(bucket.order)),
	}
	for _, id := range bucket.order {
		st, ok := bucket.items[id]
		if !ok {
			continue
		}
		snap.Items = append(snap.Items, persistedSubtaskEntry{
			ID:           st.ID,
			SubagentType: st.SubagentType,
			ReadOnly:     st.ReadOnly,
			ProviderID:   st.ProviderID,
			ModelID:      st.ModelID,
			WorktreeDir:  st.WorktreeDir,
			Messages:     cloneMessagesForDisk(st.Messages),
		})
	}
	return snap
}

func singlePersistedSubtaskFits(version int, latestExecID string, item persistedSubtaskEntry) bool {
	single := persistedSubtaskBucket{
		Version: version,
		Items:   []persistedSubtaskEntry{item},
	}
	if latestExecID == item.ID {
		single.LatestExecutorID = latestExecID
	}
	raw, err := json.Marshal(single)
	return err == nil && len(raw) <= maxPersistedSubtaskFileBytes
}

func marshalBoundedSubtaskBucket(snap persistedSubtaskBucket, requiredID string) ([]byte, bool, bool) {
	if len(snap.Items) == 0 {
		return nil, false, false
	}
	if raw, err := json.Marshal(snap); err == nil && len(raw) <= maxPersistedSubtaskFileBytes {
		return raw, true, true
	}

	req := strings.TrimSpace(requiredID)
	includesRequired := true
	filtered := persistedSubtaskBucket{
		Version:          snap.Version,
		LatestExecutorID: snap.LatestExecutorID,
		Items:            make([]persistedSubtaskEntry, 0, len(snap.Items)),
	}
	// First exclude any individual entry that exceeds maxPersistedSubtaskFileBytes
	// on its own so an oversized in-memory subtask never evicts smaller recoverable
	// siblings during total-budget pruning.
	for _, item := range snap.Items {
		if !singlePersistedSubtaskFits(snap.Version, snap.LatestExecutorID, item) {
			if filtered.LatestExecutorID == item.ID {
				filtered.LatestExecutorID = ""
			}
			if req != "" && item.ID == req {
				includesRequired = false
			}
			continue
		}
		filtered.Items = append(filtered.Items, item)
	}
	if len(filtered.Items) == 0 {
		return nil, false, false
	}

	preserveReq := req
	if !includesRequired {
		preserveReq = ""
	}
	for len(filtered.Items) > 0 {
		raw, err := json.Marshal(filtered)
		if err != nil {
			return nil, false, false
		}
		if len(raw) <= maxPersistedSubtaskFileBytes {
			return raw, includesRequired, true
		}
		if len(filtered.Items) == 1 {
			return nil, false, false
		}
		// Drop the oldest non-required item first so requiredID survives when possible.
		dropIdx := 0
		if preserveReq != "" && filtered.Items[0].ID == preserveReq {
			dropIdx = 1
		}
		dropped := filtered.Items[dropIdx].ID
		next := make([]persistedSubtaskEntry, 0, len(filtered.Items)-1)
		next = append(next, filtered.Items[:dropIdx]...)
		next = append(next, filtered.Items[dropIdx+1:]...)
		filtered.Items = next
		if filtered.LatestExecutorID == dropped {
			filtered.LatestExecutorID = ""
		}
	}
	return nil, false, false
}

func isCurrentSubtaskSeq(sid string, expectedSeq uint64) bool {
	subtaskStateMu.Lock()
	cur := subtaskStateSeq[sid]
	subtaskStateMu.Unlock()
	return cur == expectedSeq
}

func persistSubtaskBucket(sessionID string, snap persistedSubtaskBucket, requiredID string, expectedSeq uint64) bool {
	path, ok := safeSubtaskSessionFile(sessionID)
	if !ok {
		return false
	}
	if len(snap.Items) == 0 {
		removePersistedSubtaskBucket(sessionID, expectedSeq)
		return true
	}
	raw, includesRequired, hasAny := marshalBoundedSubtaskBucket(snap, requiredID)
	if !hasAny {
		// Cannot fit any valid snapshot on disk; remove any stale prior file so
		// restarts never auto-resume an older turn.
		removePersistedSubtaskBucket(sessionID, expectedSeq)
		return false
	}

	subtaskPersistMu.Lock()
	defer subtaskPersistMu.Unlock()
	if !isCurrentSubtaskSeq(sessionID, expectedSeq) {
		return false
	}
	invalidateStaleOnErr := func() bool {
		if isCurrentSubtaskSeq(sessionID, expectedSeq) {
			_ = os.Remove(path)
		}
		return false
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return invalidateStaleOnErr()
	}
	tmp, err := os.CreateTemp(dir, ".subtask-*.tmp")
	if err != nil {
		return invalidateStaleOnErr()
	}
	tmpPath := tmp.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpPath)
		}
	}()
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return invalidateStaleOnErr()
	}
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		return invalidateStaleOnErr()
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return invalidateStaleOnErr()
	}
	if err := tmp.Close(); err != nil {
		return invalidateStaleOnErr()
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return invalidateStaleOnErr()
	}
	cleanupTmp = false
	return includesRequired
}

func removePersistedSubtaskBucket(sessionID string, expectedSeq uint64) {
	path, ok := safeSubtaskSessionFile(sessionID)
	if !ok {
		return
	}
	subtaskPersistMu.Lock()
	defer subtaskPersistMu.Unlock()
	if !isCurrentSubtaskSeq(sessionID, expectedSeq) {
		return
	}
	_ = os.Remove(path)
}

func backupCorruptSubtaskFile(path string, observed os.FileInfo) {
	subtaskPersistMu.Lock()
	defer subtaskPersistMu.Unlock()
	curInfo, err := os.Stat(path)
	if err != nil {
		return
	}
	if observed != nil && (!os.SameFile(curInfo, observed) || curInfo.Size() != observed.Size() || !curInfo.ModTime().Equal(observed.ModTime())) {
		return
	}
	backup := fmt.Sprintf("%s.corrupt-%d", path, time.Now().UnixNano())
	_ = os.Rename(path, backup)
}

func readBoundedSubtaskFile(path string) ([]byte, os.FileInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, nil, err
	}
	raw, err := io.ReadAll(io.LimitReader(f, maxPersistedSubtaskFileBytes*2+1))
	if err != nil {
		return nil, info, err
	}
	return raw, info, nil
}

func readPersistedSubtaskBucket(sessionID string) *sessionSubtaskBucket {
	path, ok := safeSubtaskSessionFile(sessionID)
	if !ok {
		return nil
	}
	subtaskPersistMu.RLock()
	raw, info, err := readBoundedSubtaskFile(path)
	subtaskPersistMu.RUnlock()
	if err != nil {
		return nil
	}
	if len(raw) == 0 || len(raw) > maxPersistedSubtaskFileBytes*2 {
		backupCorruptSubtaskFile(path, info)
		return nil
	}
	var doc persistedSubtaskBucket
	if err := json.Unmarshal(raw, &doc); err != nil || (doc.Version != 0 && doc.Version != subtaskStateSchemaVersion) {
		backupCorruptSubtaskFile(path, info)
		return nil
	}
	bucket := &sessionSubtaskBucket{
		items: make(map[string]savedSubtaskState, len(doc.Items)),
	}
	for _, item := range doc.Items {
		id := strings.TrimSpace(item.ID)
		if id == "" || len(item.Messages) == 0 || len(item.Messages) > maxSavedSubtaskMessageCount {
			continue
		}
		last := item.Messages[len(item.Messages)-1]
		if last.Role != RoleAssistant || messageHasToolUse(last) {
			continue
		}
		worktreeDir := strings.TrimSpace(item.WorktreeDir)
		if worktreeDir != "" {
			worktreeDir = filepath.Clean(worktreeDir)
		}
		if _, dup := bucket.items[id]; !dup {
			for len(bucket.order) >= maxSavedSubtasksPerSession {
				oldestID := bucket.order[0]
				bucket.order = bucket.order[1:]
				delete(bucket.items, oldestID)
			}
			bucket.order = append(bucket.order, id)
		}
		bucket.items[id] = savedSubtaskState{
			ID:            id,
			SubagentType:  strings.TrimSpace(item.SubagentType),
			ReadOnly:      item.ReadOnly,
			ProviderID:    strings.TrimSpace(item.ProviderID),
			ModelID:       strings.TrimSpace(item.ModelID),
			WorktreeDir:   worktreeDir,
			Messages:      cloneMessagesForSubtask(item.Messages),
			FileRevisions: NewFileRevisionTracker(),
		}
	}
	if len(bucket.items) == 0 {
		return nil
	}
	if execID := strings.TrimSpace(doc.LatestExecutorID); execID != "" {
		if _, exists := bucket.items[execID]; exists {
			bucket.latestExecutorID = execID
		}
	}
	return bucket
}
