package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

func boolPtr(v bool) *bool        { return &v }
func intPtr(v int) *int           { return &v }
func floatPtr(v float64) *float64 { return &v }

func TestPrefixAffinityHits(t *testing.T) {
	picker := NewEndpointPicker(PickerConfig{
		Workers:            []string{"vllm-0", "vllm-1", "vllm-2"},
		DefaultPrefixChars: 64,
		MaxSkew:            1.35,
		MinLoadCap:         4.0,
	})

	sharedPrefix := "SYSTEM: You are an SRE analyzing Kubernetes GPU telemetry and NVLink topology."
	first, err := picker.Route(RouteRequest{
		Model:       "meta-llama/Llama-3.1-8B-Instruct",
		Prompt:      sharedPrefix + " Turn 1: check H100 thermals.",
		PrefixChars: 64,
	})
	if err != nil {
		t.Fatalf("first route failed: %v", err)
	}
	if !first.CacheAffinity {
		t.Fatalf("expected CacheAffinity=true on first placement, got false (reason=%s)", first.Reason)
	}
	if first.PrefixHit {
		t.Fatalf("expected PrefixHit=false on cold first request")
	}

	second, err := picker.Route(RouteRequest{
		Model:       "meta-llama/Llama-3.1-8B-Instruct",
		Prompt:      sharedPrefix + " Turn 2: check NVLink bandwidth.",
		PrefixChars: 64,
	})
	if err != nil {
		t.Fatalf("second route failed: %v", err)
	}
	if second.TargetPod != first.TargetPod {
		t.Fatalf("expected prefix affinity to hit same pod %s, got %s", first.TargetPod, second.TargetPod)
	}
	if !second.CacheAffinity || !second.PrefixHit {
		t.Fatalf("expected CacheAffinity=true and PrefixHit=true on repeat prefix, got affinity=%v hit=%v", second.CacheAffinity, second.PrefixHit)
	}
	if second.Reason != "prefix-cache-hit" {
		t.Fatalf("expected reason prefix-cache-hit, got %s", second.Reason)
	}

	// Different model must isolate prefix hash even when prompt matches.
	otherModel, err := picker.Route(RouteRequest{
		Model:       "meta-llama/Llama-3.1-70B-Instruct",
		Prompt:      sharedPrefix + " Turn 1: check H100 thermals.",
		PrefixChars: 64,
	})
	if err != nil {
		t.Fatalf("other model route failed: %v", err)
	}
	if otherModel.PrefixHash == first.PrefixHash {
		t.Fatalf("expected distinct prefix_hash across different models")
	}
}

func TestLoadSkewSpilloverAndKVPressure(t *testing.T) {
	picker := NewEndpointPicker(PickerConfig{
		Workers:            []string{"vllm-0", "vllm-1", "vllm-2"},
		DefaultPrefixChars: 128,
		MaxSkew:            1.35,
		MinLoadCap:         4.0,
		KVHighWatermark:    0.90,
	})

	req := RouteRequest{
		Model:       "llama-3.1-8b-instruct",
		Prompt:      "SYSTEM: Hot prefix shared across a burst of identical requests.",
		PrefixChars: 64,
	}

	first, err := picker.Route(req)
	if err != nil {
		t.Fatalf("initial route failed: %v", err)
	}
	primary := first.TargetPod

	// Send 4 more identical-prefix requests; with minLoadCap=4, request #5 must spill over.
	spilled := false
	for i := 0; i < 4; i++ {
		res, err := picker.Route(req)
		if err != nil {
			t.Fatalf("burst route %d failed: %v", i, err)
		}
		if res.TargetPod != primary {
			spilled = true
			if res.CacheAffinity {
				t.Fatalf("expected CacheAffinity=false on spillover, got true")
			}
			if res.Reason != "load-skew-spillover" {
				t.Fatalf("expected reason load-skew-spillover, got %s", res.Reason)
			}
		}
	}
	if !spilled {
		t.Fatalf("expected bounded load skew to spill requests off primary %s", primary)
	}

	// Reset active requests and simulate high KV-cache pressure on primary.
	for _, id := range []string{"vllm-0", "vllm-1", "vllm-2"} {
		kv := 0.10
		waiting := 0
		if id == primary {
			kv = 0.95
			waiting = 12
		}
		if _, err := picker.UpdateWorkerHealth(HealthUpdateRequest{
			WorkerID:         id,
			Healthy:          boolPtr(true),
			Waiting:          intPtr(waiting),
			KVCacheUsagePerc: floatPtr(kv),
			ActiveRequests:   intPtr(0),
		}); err != nil {
			t.Fatalf("health update failed for %s: %v", id, err)
		}
	}

	kvSpill, err := picker.Route(req)
	if err != nil {
		t.Fatalf("kv spillover route failed: %v", err)
	}
	if kvSpill.TargetPod == primary {
		t.Fatalf("expected saturated worker %s (kv=0.95) to be bypassed", primary)
	}
	if kvSpill.Reason != "kv-pressure-spillover" {
		t.Fatalf("expected reason kv-pressure-spillover, got %s", kvSpill.Reason)
	}
}

func TestUnhealthyWorkerExclusion(t *testing.T) {
	picker := NewEndpointPicker(PickerConfig{
		Workers:            []string{"vllm-0", "vllm-1", "vllm-2"},
		DefaultPrefixChars: 64,
		MaxSkew:            1.35,
	})

	req := RouteRequest{
		Model:       "llama-3.1-8b-instruct",
		Prompt:      "SYSTEM: Route me to canonical owner.",
		PrefixChars: 64,
	}
	first, err := picker.Route(req)
	if err != nil {
		t.Fatalf("initial route failed: %v", err)
	}
	primary := first.TargetPod

	// Mark canonical primary unhealthy.
	if _, err := picker.UpdateWorkerHealth(HealthUpdateRequest{
		WorkerID: primary,
		Healthy:  boolPtr(false),
	}); err != nil {
		t.Fatalf("failed to mark %s unhealthy: %v", primary, err)
	}

	failover, err := picker.Route(req)
	if err != nil {
		t.Fatalf("failover route failed: %v", err)
	}
	if failover.TargetPod == primary {
		t.Fatalf("expected unhealthy worker %s to be excluded", primary)
	}
	if failover.Reason != "primary-unhealthy-failover" {
		t.Fatalf("expected reason primary-unhealthy-failover, got %s", failover.Reason)
	}

	// Mark all remaining workers unhealthy and confirm error.
	for _, id := range []string{"vllm-0", "vllm-1", "vllm-2"} {
		if _, err := picker.UpdateWorkerHealth(HealthUpdateRequest{
			WorkerID: id,
			Healthy:  boolPtr(false),
		}); err != nil {
			t.Fatalf("failed to mark %s unhealthy: %v", id, err)
		}
	}
	if _, err := picker.Route(req); err == nil {
		t.Fatalf("expected error when zero healthy workers remain")
	}
}

func TestHTTPHandlersAndConcurrency(t *testing.T) {
	picker := NewEndpointPicker(PickerConfig{
		Workers:            []string{"vllm-0", "vllm-1", "vllm-2"},
		DefaultPrefixChars: 128,
		MaxSkew:            1.35,
	})
	srv := httptest.NewServer(picker.Handler())
	defer srv.Close()

	// GET /healthz
	healthResp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz failed: %v", err)
	}
	defer healthResp.Body.Close()
	if healthResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from /healthz, got %d", healthResp.StatusCode)
	}
	var healthBody map[string]any
	if err := json.NewDecoder(healthResp.Body).Decode(&healthBody); err != nil {
		t.Fatalf("decode /healthz failed: %v", err)
	}
	if healthBody["status"] != "ok" {
		t.Fatalf("expected status=ok, got %v", healthBody["status"])
	}

	// POST /workers/health
	healthPayload, _ := json.Marshal(map[string]any{
		"worker_id":           "vllm-1",
		"healthy":             true,
		"waiting":             2,
		"kv_cache_usage_perc": 0.25,
	})
	updResp, err := http.Post(srv.URL+"/workers/health", "application/json", bytes.NewReader(healthPayload))
	if err != nil {
		t.Fatalf("POST /workers/health failed: %v", err)
	}
	updResp.Body.Close()
	if updResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from POST /workers/health, got %d", updResp.StatusCode)
	}

	// POST /route
	routePayload, _ := json.Marshal(RouteRequest{
		Model:       "meta-llama/Llama-3.1-8B-Instruct",
		Prompt:      "Explain PagedAttention KV block allocation.",
		PrefixChars: 32,
	})
	routeResp, err := http.Post(srv.URL+"/route", "application/json", bytes.NewReader(routePayload))
	if err != nil {
		t.Fatalf("POST /route failed: %v", err)
	}
	defer routeResp.Body.Close()
	if routeResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from POST /route, got %d", routeResp.StatusCode)
	}
	var routed RouteResponse
	if err := json.NewDecoder(routeResp.Body).Decode(&routed); err != nil {
		t.Fatalf("decode /route failed: %v", err)
	}
	if routed.TargetPod == "" || routed.Reason == "" {
		t.Fatalf("unexpected empty route fields: %+v", routed)
	}

	// Concurrent /route stress check under race detector / parallelism.
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := http.Post(srv.URL+"/route", "application/json", bytes.NewReader(routePayload))
			if err != nil {
				t.Errorf("concurrent POST /route failed: %v", err)
				return
			}
			r.Body.Close()
			if r.StatusCode != http.StatusOK {
				t.Errorf("unexpected status %d", r.StatusCode)
			}
		}()
	}
	wg.Wait()

	// GET /stats
	statsResp, err := http.Get(srv.URL + "/stats")
	if err != nil {
		t.Fatalf("GET /stats failed: %v", err)
	}
	defer statsResp.Body.Close()
	if statsResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from /stats, got %d", statsResp.StatusCode)
	}
	var stats StatsResponse
	if err := json.NewDecoder(statsResp.Body).Decode(&stats); err != nil {
		t.Fatalf("decode /stats failed: %v", err)
	}
	if stats.TotalRequests != 17 {
		t.Fatalf("expected 17 total_requests, got %d", stats.TotalRequests)
	}
	if stats.HealthyWorkers != 3 {
		t.Fatalf("expected 3 healthy_workers, got %d", stats.HealthyWorkers)
	}
}
