package agent

import (
	"crypto/rand"
	"encoding/hex"
	"path/filepath"
	"strings"
	"sync"
)

const (
	maxTrackedSubtaskSessions   = 64
	maxSavedSubtasksPerSession  = 16
	maxSavedSubtaskMessageCount = 256
)

type savedSubtaskState struct {
	ID            string
	SubagentType  string
	ReadOnly      bool
	ProviderID    string
	ModelID       string
	WorktreeDir   string
	Messages      []Message
	FileRevisions *FileRevisionTracker
}

type sessionSubtaskBucket struct {
	order            []string
	items            map[string]savedSubtaskState
	latestExecutorID string
}

var (
	subtaskStateMu       sync.Mutex
	subtaskStateSessions = make(map[string]*sessionSubtaskBucket)
	subtaskStateOrder    []string
	subtaskStateSeq      = make(map[string]uint64)
)

func bumpSubtaskSeqLocked(sid string) uint64 {
	if len(subtaskStateSeq) >= maxTrackedSubtaskSeqEntries {
		for k := range subtaskStateSeq {
			if _, active := subtaskStateSessions[k]; !active && k != sid {
				delete(subtaskStateSeq, k)
			}
		}
	}
	subtaskStateSeq[sid]++
	return subtaskStateSeq[sid]
}

func insertSessionBucketLocked(sid string, bucket *sessionSubtaskBucket) {
	for len(subtaskStateOrder) >= maxTrackedSubtaskSessions {
		oldest := subtaskStateOrder[0]
		subtaskStateOrder = subtaskStateOrder[1:]
		delete(subtaskStateSessions, oldest)
	}
	subtaskStateSessions[sid] = bucket
	subtaskStateOrder = append(subtaskStateOrder, sid)
}

func ensureSessionBucketLoaded(sid string) {
	subtaskStateMu.Lock()
	if _, exists := subtaskStateSessions[sid]; exists {
		subtaskStateMu.Unlock()
		return
	}
	seqBefore := subtaskStateSeq[sid]
	subtaskStateMu.Unlock()

	loaded := readPersistedSubtaskBucket(sid)
	if loaded == nil {
		return
	}

	subtaskStateMu.Lock()
	if _, exists := subtaskStateSessions[sid]; !exists && subtaskStateSeq[sid] == seqBefore {
		insertSessionBucketLocked(sid, loaded)
	}
	subtaskStateMu.Unlock()
}

func nextSubtaskID() string {
	var raw [4]byte
	_, _ = rand.Read(raw[:])
	return "sub_" + hex.EncodeToString(raw[:])
}

func messageHasToolUse(m Message) bool {
	for _, b := range m.Content {
		if b.Type == ContentToolUse {
			return true
		}
	}
	return false
}

func cloneMessagesForSubtask(msgs []Message) []Message {
	if len(msgs) == 0 {
		return nil
	}
	out := make([]Message, len(msgs))
	for i, m := range msgs {
		out[i].Role = m.Role
		if len(m.Content) > 0 {
			out[i].Content = make([]ContentBlock, len(m.Content))
			for j, b := range m.Content {
				cp := b
				if len(b.Input) > 0 {
					cp.Input = append([]byte(nil), b.Input...)
				}
				out[i].Content[j] = cp
			}
		}
	}
	return out
}

type subtaskSaveResult struct {
	InMemory  bool
	Persisted bool
}

func saveSessionSubtask(sessionID string, st savedSubtaskState) bool {
	return saveSessionSubtaskWithResult(sessionID, st).InMemory
}

func saveSessionSubtaskWithResult(sessionID string, st savedSubtaskState) subtaskSaveResult {
	sid := strings.TrimSpace(sessionID)
	id := strings.TrimSpace(st.ID)
	if sid == "" || id == "" || len(st.Messages) == 0 || len(st.Messages) > maxSavedSubtaskMessageCount {
		return subtaskSaveResult{}
	}
	last := st.Messages[len(st.Messages)-1]
	if last.Role != RoleAssistant || messageHasToolUse(last) {
		return subtaskSaveResult{}
	}
	st.ID = id
	if dir := strings.TrimSpace(st.WorktreeDir); dir != "" {
		st.WorktreeDir = filepath.Clean(dir)
	} else {
		st.WorktreeDir = ""
	}
	st.Messages = cloneMessagesForSubtask(st.Messages)
	if st.FileRevisions != nil {
		st.FileRevisions = st.FileRevisions.Clone()
	}

	ensureSessionBucketLoaded(sid)

	subtaskStateMu.Lock()
	bucket, exists := subtaskStateSessions[sid]
	if !exists {
		bucket = &sessionSubtaskBucket{items: make(map[string]savedSubtaskState)}
		insertSessionBucketLocked(sid, bucket)
	}
	if _, already := bucket.items[id]; !already {
		for len(bucket.order) >= maxSavedSubtasksPerSession {
			oldestID := bucket.order[0]
			bucket.order = bucket.order[1:]
			delete(bucket.items, oldestID)
		}
		bucket.order = append(bucket.order, id)
	}
	bucket.items[id] = st
	if strings.EqualFold(st.SubagentType, "executor") {
		bucket.latestExecutorID = id
	}
	snap := snapshotSubtaskBucketLocked(bucket)
	seq := bumpSubtaskSeqLocked(sid)
	subtaskStateMu.Unlock()

	persisted := persistSubtaskBucket(sid, snap, id, seq)
	return subtaskSaveResult{InMemory: true, Persisted: persisted}
}

// clearLatestSessionExecutor drops the sticky executor pointer when the most
// recent executor run could not be saved, so the next delegation starts fresh
// instead of replaying a transcript that lacks that run's work. Saved states
// stay addressable by explicit resume ID.
func clearLatestSessionExecutor(sessionID string) {
	sid := strings.TrimSpace(sessionID)
	if sid == "" {
		return
	}
	ensureSessionBucketLoaded(sid)

	subtaskStateMu.Lock()
	bucket := subtaskStateSessions[sid]
	if bucket == nil || bucket.latestExecutorID == "" {
		subtaskStateMu.Unlock()
		return
	}
	bucket.latestExecutorID = ""
	snap := snapshotSubtaskBucketLocked(bucket)
	seq := bumpSubtaskSeqLocked(sid)
	subtaskStateMu.Unlock()

	persistSubtaskBucket(sid, snap, "", seq)
}

func loadLatestSessionExecutor(sessionID, providerID, modelID, worktreeDir string) (savedSubtaskState, bool) {
	sid := strings.TrimSpace(sessionID)
	if sid == "" {
		return savedSubtaskState{}, false
	}
	ensureSessionBucketLoaded(sid)

	subtaskStateMu.Lock()
	defer subtaskStateMu.Unlock()
	bucket := subtaskStateSessions[sid]
	if bucket == nil || bucket.latestExecutorID == "" {
		return savedSubtaskState{}, false
	}
	st, ok := bucket.items[bucket.latestExecutorID]
	if !ok {
		return savedSubtaskState{}, false
	}
	if strings.TrimSpace(providerID) != "" && st.ProviderID != strings.TrimSpace(providerID) {
		return savedSubtaskState{}, false
	}
	if strings.TrimSpace(modelID) != "" && st.ModelID != strings.TrimSpace(modelID) {
		return savedSubtaskState{}, false
	}
	cleanDir := strings.TrimSpace(worktreeDir)
	if cleanDir != "" {
		cleanDir = filepath.Clean(cleanDir)
	}
	if st.WorktreeDir != "" && cleanDir != "" && st.WorktreeDir != cleanDir {
		return savedSubtaskState{}, false
	}
	st.Messages = cloneMessagesForSubtask(st.Messages)
	if st.FileRevisions != nil {
		st.FileRevisions = st.FileRevisions.Clone()
	}
	return st, true
}

func loadSessionSubtask(sessionID, subtaskID, worktreeDir string) (savedSubtaskState, bool) {
	sid := strings.TrimSpace(sessionID)
	id := strings.TrimSpace(subtaskID)
	if sid == "" || id == "" {
		return savedSubtaskState{}, false
	}
	ensureSessionBucketLoaded(sid)

	subtaskStateMu.Lock()
	defer subtaskStateMu.Unlock()
	bucket := subtaskStateSessions[sid]
	if bucket == nil {
		return savedSubtaskState{}, false
	}
	st, ok := bucket.items[id]
	if !ok {
		return savedSubtaskState{}, false
	}
	cleanDir := strings.TrimSpace(worktreeDir)
	if cleanDir != "" {
		cleanDir = filepath.Clean(cleanDir)
	}
	if st.WorktreeDir != "" && cleanDir != "" && st.WorktreeDir != cleanDir {
		return savedSubtaskState{}, false
	}
	st.Messages = cloneMessagesForSubtask(st.Messages)
	if st.FileRevisions != nil {
		st.FileRevisions = st.FileRevisions.Clone()
	}
	return st, true
}

// DeleteSessionSubtasks clears in-memory and disk-persisted resumable subagent
// transcripts for sessionID.
func DeleteSessionSubtasks(sessionID string) {
	sid := strings.TrimSpace(sessionID)
	if sid == "" {
		return
	}
	subtaskStateMu.Lock()
	if _, ok := subtaskStateSessions[sid]; ok {
		delete(subtaskStateSessions, sid)
		for i, k := range subtaskStateOrder {
			if k == sid {
				subtaskStateOrder = append(subtaskStateOrder[:i], subtaskStateOrder[i+1:]...)
				break
			}
		}
	}
	seq := bumpSubtaskSeqLocked(sid)
	subtaskStateMu.Unlock()

	removePersistedSubtaskBucket(sid, seq)
}
