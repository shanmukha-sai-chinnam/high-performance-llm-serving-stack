package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultPort              = "9002"
	defaultPrefixChars       = 256
	defaultMaxSkew           = 1.35
	defaultMinLoadCap        = 4.0
	defaultKVHighWatermark   = 0.90
	weightPrefixAffinity     = 3.0
	weightKVCacheUtilization = 2.0
	weightQueueDepth         = 2.0
)

var errNoHealthyWorkers = errors.New("no healthy workers available")

// WorkerState holds live telemetry and routing load for a single inference pod.
type WorkerState struct {
	ID               string    `json:"id"`
	Address          string    `json:"address,omitempty"`
	Healthy          bool      `json:"healthy"`
	Waiting          int       `json:"waiting"`
	KVCacheUsagePerc float64   `json:"kv_cache_usage_perc"`
	ActiveRequests   int       `json:"active_requests"`
	TotalRouted      int64     `json:"total_routed"`
	LastUpdated      time.Time `json:"last_updated"`
}

// PickerConfig configures consistent prefix hashing, load-skew bounds, and KV scoring.
type PickerConfig struct {
	Workers            []string
	DefaultPrefixChars int
	MaxSkew            float64
	MinLoadCap         float64
	KVHighWatermark    float64
}

// RouteRequest represents a POST /route payload.
type RouteRequest struct {
	Model       string        `json:"model"`
	Prompt      string        `json:"prompt"`
	PrefixChars int           `json:"prefix_chars"`
	Messages    []ChatMessage `json:"messages,omitempty"`
}

// ChatMessage is an optional OpenAI-compatible message entry used when Prompt is empty.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// RouteResponse represents a POST /route selection outcome.
type RouteResponse struct {
	TargetPod     string      `json:"target_pod"`
	CacheAffinity bool        `json:"cache_affinity"`
	PrefixHit     bool        `json:"prefix_hit"`
	PrefixHash    string      `json:"prefix_hash"`
	Reason        string      `json:"reason"`
	Score         float64     `json:"score"`
	Worker        WorkerState `json:"worker"`
}

// HealthUpdateRequest represents a POST /workers/health payload.
type HealthUpdateRequest struct {
	WorkerID         string   `json:"worker_id"`
	ID               string   `json:"id,omitempty"`
	Address          string   `json:"address,omitempty"`
	Healthy          *bool    `json:"healthy,omitempty"`
	Waiting          *int     `json:"waiting,omitempty"`
	KVCacheUsagePerc *float64 `json:"kv_cache_usage_perc,omitempty"`
	ActiveRequests   *int     `json:"active_requests,omitempty"`
}

// StatsResponse represents GET /stats output.
type StatsResponse struct {
	TotalRequests       int64         `json:"total_requests"`
	PrefixHits          int64         `json:"prefix_hits"`
	CacheAffinityRoutes int64         `json:"cache_affinity_routes"`
	Spillovers          int64         `json:"spillovers"`
	Failovers           int64         `json:"failovers"`
	HitRate             float64       `json:"hit_rate"`
	MaxSkew             float64       `json:"max_skew"`
	KVHighWatermark     float64       `json:"kv_high_watermark"`
	DefaultPrefixChars  int           `json:"default_prefix_chars"`
	HealthyWorkers      int           `json:"healthy_workers"`
	TotalWorkers        int           `json:"total_workers"`
	Workers             []WorkerState `json:"workers"`
}

// EndpointPicker performs thread-safe KV-prefix-aware worker selection with bounded load skew.
type EndpointPicker struct {
	mu                 sync.RWMutex
	workers            map[string]*WorkerState
	workerOrder        []string
	warmPrefixes       map[string]map[string]struct{}
	defaultPrefixChars int
	maxSkew            float64
	minLoadCap         float64
	kvHighWatermark    float64

	totalRequests       int64
	prefixHits          int64
	cacheAffinityRoutes int64
	spillovers          int64
	failovers           int64
}

// NewEndpointPicker constructs an EndpointPicker with deterministic sorted worker state.
func NewEndpointPicker(cfg PickerConfig) *EndpointPicker {
	prefixChars := cfg.DefaultPrefixChars
	if prefixChars <= 0 {
		prefixChars = defaultPrefixChars
	}
	maxSkew := cfg.MaxSkew
	if maxSkew < 1.0 {
		maxSkew = defaultMaxSkew
	}
	minLoadCap := cfg.MinLoadCap
	if minLoadCap <= 0 {
		minLoadCap = defaultMinLoadCap
	}
	kvWatermark := cfg.KVHighWatermark
	if kvWatermark <= 0 || kvWatermark > 1.0 {
		kvWatermark = defaultKVHighWatermark
	}

	now := time.Now().UTC()
	workers := make(map[string]*WorkerState, len(cfg.Workers))
	warm := make(map[string]map[string]struct{}, len(cfg.Workers))
	order := make([]string, 0, len(cfg.Workers))

	for _, rawID := range cfg.Workers {
		id := strings.TrimSpace(rawID)
		if id == "" {
			continue
		}
		if _, exists := workers[id]; exists {
			continue
		}
		workers[id] = &WorkerState{
			ID:          id,
			Healthy:     true,
			LastUpdated: now,
		}
		warm[id] = make(map[string]struct{})
		order = append(order, id)
	}
	sort.Strings(order)

	return &EndpointPicker{
		workers:            workers,
		workerOrder:        order,
		warmPrefixes:       warm,
		defaultPrefixChars: prefixChars,
		maxSkew:            maxSkew,
		minLoadCap:         minLoadCap,
		kvHighWatermark:    kvWatermark,
	}
}

func (p *EndpointPicker) resolvePrefix(model, prompt string, prefixChars int) (string, string) {
	if prefixChars <= 0 {
		prefixChars = p.defaultPrefixChars
	}
	runes := []rune(prompt)
	if len(runes) > prefixChars {
		prompt = string(runes[:prefixChars])
	}
	if model == "" {
		model = "default"
	}
	sum := sha256.Sum256([]byte(model + "::" + prompt))
	return hex.EncodeToString(sum[:]), prompt
}

func rendezvousHash(prefixHash, workerID string) uint64 {
	sum := sha256.Sum256([]byte(prefixHash + ":" + workerID))
	return binary.BigEndian.Uint64(sum[:8])
}

func effectiveLoad(w *WorkerState) float64 {
	return float64(w.ActiveRequests + w.Waiting)
}

func scoreWorker(w *WorkerState, isPrimary bool) float64 {
	prefixScore := 0.0
	if isPrimary {
		prefixScore = 1.0
	}
	kvScore := math.Max(0.0, 1.0-w.KVCacheUsagePerc)
	queueScore := 1.0 / (1.0 + float64(max(0, w.Waiting)))
	totalWeight := weightPrefixAffinity + weightKVCacheUtilization + weightQueueDepth
	raw := (weightPrefixAffinity*prefixScore + weightKVCacheUtilization*kvScore + weightQueueDepth*queueScore) / totalWeight
	return math.Round(raw*10000) / 10000
}

// Route selects the optimal worker pod for the given model and prompt prefix.
func (p *EndpointPicker) Route(req RouteRequest) (RouteResponse, error) {
	promptText := req.Prompt
	if promptText == "" && len(req.Messages) > 0 {
		parts := make([]string, 0, len(req.Messages))
		for _, m := range req.Messages {
			parts = append(parts, m.Role+":"+m.Content)
		}
		promptText = strings.Join(parts, "\n")
	}

	prefixHash, _ := p.resolvePrefix(req.Model, promptText, req.PrefixChars)

	p.mu.Lock()
	defer p.mu.Unlock()

	allRanked := make([]*WorkerState, 0, len(p.workerOrder))
	healthy := make([]*WorkerState, 0, len(p.workerOrder))
	totalLoad := 0.0

	for _, id := range p.workerOrder {
		w := p.workers[id]
		allRanked = append(allRanked, w)
		if w.Healthy {
			healthy = append(healthy, w)
			totalLoad += effectiveLoad(w)
		}
	}

	if len(healthy) == 0 {
		return RouteResponse{}, errNoHealthyWorkers
	}

	// Determine the ideal primary across ALL registered workers so we detect
	// when the canonical prefix owner is unhealthy (failover) vs overloaded (spillover).
	sort.Slice(allRanked, func(i, j int) bool {
		hi := rendezvousHash(prefixHash, allRanked[i].ID)
		hj := rendezvousHash(prefixHash, allRanked[j].ID)
		if hi == hj {
			return allRanked[i].ID < allRanked[j].ID
		}
		return hi > hj
	})
	canonicalPrimary := allRanked[0]

	// Rank healthy workers by Rendezvous hash for deterministic consistent failover.
	sort.Slice(healthy, func(i, j int) bool {
		hi := rendezvousHash(prefixHash, healthy[i].ID)
		hj := rendezvousHash(prefixHash, healthy[j].ID)
		if hi == hj {
			return healthy[i].ID < healthy[j].ID
		}
		return hi > hj
	})

	avgLoad := totalLoad / float64(len(healthy))
	loadCap := math.Max(p.minLoadCap, avgLoad*p.maxSkew)

	var chosen *WorkerState
	var chosenScore float64
	reason := "prefix-hash"
	cacheAffinity := false

	primaryEligible := canonicalPrimary.Healthy &&
		effectiveLoad(canonicalPrimary) < loadCap &&
		canonicalPrimary.KVCacheUsagePerc < p.kvHighWatermark

	if primaryEligible {
		chosen = canonicalPrimary
		chosenScore = scoreWorker(chosen, true)
		cacheAffinity = true
	} else {
		// Spillover or failover: pick the healthy worker with highest KV/queue score
		// within loadCap and below KV high watermark; tie-break by rendezvous order.
		bestScore := -1.0
		for _, candidate := range healthy {
			if effectiveLoad(candidate) >= loadCap || candidate.KVCacheUsagePerc >= p.kvHighWatermark {
				continue
			}
			s := scoreWorker(candidate, false)
			if s > bestScore {
				bestScore = s
				chosen = candidate
			}
		}

		// Fallback if all healthy workers exceed loadCap or kvHighWatermark:
		// choose the least-loaded / lowest-KV healthy worker.
		if chosen == nil {
			bestScore = -1.0
			for _, candidate := range healthy {
				s := scoreWorker(candidate, false)
				if chosen == nil || s > bestScore || (s == bestScore && effectiveLoad(candidate) < effectiveLoad(chosen)) {
					bestScore = s
					chosen = candidate
				}
			}
		}

		chosenScore = bestScore
		switch {
		case !canonicalPrimary.Healthy:
			reason = "primary-unhealthy-failover"
			p.failovers++
		case canonicalPrimary.KVCacheUsagePerc >= p.kvHighWatermark:
			reason = "kv-pressure-spillover"
			p.spillovers++
		default:
			reason = "load-skew-spillover"
			p.spillovers++
		}
	}

	_, wasWarm := p.warmPrefixes[chosen.ID][prefixHash]
	p.warmPrefixes[chosen.ID][prefixHash] = struct{}{}
	if wasWarm {
		p.prefixHits++
		if cacheAffinity {
			reason = "prefix-cache-hit"
		}
	} else if cacheAffinity {
		reason = "prefix-affinity"
	}

	if cacheAffinity {
		p.cacheAffinityRoutes++
	}
	p.totalRequests++
	chosen.ActiveRequests++
	chosen.TotalRouted++
	chosen.LastUpdated = time.Now().UTC()

	return RouteResponse{
		TargetPod:     chosen.ID,
		CacheAffinity: cacheAffinity,
		PrefixHit:     wasWarm,
		PrefixHash:    prefixHash,
		Reason:        reason,
		Score:         chosenScore,
		Worker:        *chosen,
	}, nil
}

// UpdateWorkerHealth updates or registers a worker's health and runtime queue/KV telemetry.
func (p *EndpointPicker) UpdateWorkerHealth(req HealthUpdateRequest) (WorkerState, error) {
	id := strings.TrimSpace(req.WorkerID)
	if id == "" {
		id = strings.TrimSpace(req.ID)
	}
	if id == "" {
		return WorkerState{}, errors.New("worker_id is required")
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	w, exists := p.workers[id]
	if !exists {
		w = &WorkerState{
			ID:      id,
			Healthy: true,
		}
		p.workers[id] = w
		p.warmPrefixes[id] = make(map[string]struct{})
		p.workerOrder = append(p.workerOrder, id)
		sort.Strings(p.workerOrder)
	}

	if req.Address != "" {
		w.Address = req.Address
	}
	if req.Healthy != nil {
		w.Healthy = *req.Healthy
	}
	if req.Waiting != nil {
		w.Waiting = max(0, *req.Waiting)
	}
	if req.KVCacheUsagePerc != nil {
		v := *req.KVCacheUsagePerc
		if v < 0 {
			v = 0
		} else if v > 1.0 {
			v = 1.0
		}
		w.KVCacheUsagePerc = v
	}
	if req.ActiveRequests != nil {
		w.ActiveRequests = max(0, *req.ActiveRequests)
	}
	w.LastUpdated = time.Now().UTC()

	return *w, nil
}

// Stats returns a thread-safe snapshot of picker counters and worker states.
func (p *EndpointPicker) Stats() StatsResponse {
	p.mu.RLock()
	defer p.mu.RUnlock()

	workers := make([]WorkerState, 0, len(p.workerOrder))
	healthyCount := 0
	for _, id := range p.workerOrder {
		w := p.workers[id]
		workers = append(workers, *w)
		if w.Healthy {
			healthyCount++
		}
	}

	hitRate := 0.0
	if p.totalRequests > 0 {
		hitRate = math.Round((float64(p.prefixHits)/float64(p.totalRequests))*10000) / 10000
	}

	return StatsResponse{
		TotalRequests:       p.totalRequests,
		PrefixHits:          p.prefixHits,
		CacheAffinityRoutes: p.cacheAffinityRoutes,
		Spillovers:          p.spillovers,
		Failovers:           p.failovers,
		HitRate:             hitRate,
		MaxSkew:             p.maxSkew,
		KVHighWatermark:     p.kvHighWatermark,
		DefaultPrefixChars:  p.defaultPrefixChars,
		HealthyWorkers:      healthyCount,
		TotalWorkers:        len(workers),
		Workers:             workers,
	}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		log.Printf("failed to encode json response: %v", err)
	}
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func (p *EndpointPicker) Handler() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		stats := p.Stats()
		writeJSON(w, http.StatusOK, map[string]any{
			"status":          "ok",
			"healthy_workers": stats.HealthyWorkers,
			"total_workers":   stats.TotalWorkers,
		})
	})

	mux.HandleFunc("GET /stats", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, p.Stats())
	})

	mux.HandleFunc("POST /route", func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var req RouteRequest
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
		if err := dec.Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid json payload: %v", err))
			return
		}
		if strings.TrimSpace(req.Prompt) == "" && len(req.Messages) == 0 {
			writeError(w, http.StatusBadRequest, "prompt or messages is required")
			return
		}

		res, err := p.Route(req)
		if err != nil {
			if errors.Is(err, errNoHealthyWorkers) {
				writeError(w, http.StatusServiceUnavailable, err.Error())
				return
			}
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, res)
	})

	mux.HandleFunc("POST /workers/health", func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var req HealthUpdateRequest
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
		if err := dec.Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid json payload: %v", err))
			return
		}

		updated, err := p.UpdateWorkerHealth(req)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, updated)
	})

	return mux
}

func envOrDefault(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func parseFloatEnv(key string, fallback float64) float64 {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if parsed, err := strconv.ParseFloat(v, 64); err == nil {
			return parsed
		}
	}
	return fallback
}

func main() {
	workersEnv := envOrDefault("EPP_WORKERS", "vllm-0,vllm-1,vllm-2")
	workers := strings.Split(workersEnv, ",")
	maxSkew := parseFloatEnv("EPP_MAX_SKEW", defaultMaxSkew)
	kvWatermark := parseFloatEnv("EPP_KV_HIGH_WATERMARK", defaultKVHighWatermark)

	picker := NewEndpointPicker(PickerConfig{
		Workers:            workers,
		DefaultPrefixChars: defaultPrefixChars,
		MaxSkew:            maxSkew,
		MinLoadCap:         defaultMinLoadCap,
		KVHighWatermark:    kvWatermark,
	})

	port := envOrDefault("PORT", defaultPort)
	srv := &http.Server{
		Addr:              ":" + port,
		Handler:           picker.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      15 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		log.Printf("llm-d EPP control plane listening on :%s (workers=%v, maxSkew=%.2f)", port, picker.workerOrder, maxSkew)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("server error: %v", err)
		}
	}()

	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Printf("graceful shutdown error: %v", err)
	}
}
