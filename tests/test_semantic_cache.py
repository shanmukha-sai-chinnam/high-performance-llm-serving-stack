import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gateways" / "semantic-cache"))
from proxy import (
    SemanticCacheStore,
    _extract_cache_key_text,
    compute_text_embedding,
    cosine_similarity,
)


def test_exact_and_semantic_cache_hit():
    store = SemanticCacheStore(threshold=0.80, ttl_sec=60.0, max_entries=16)
    sample_resp = {"id": "1", "choices": [{"message": {"content": "PagedAttention manages KV blocks."}}]}

    prompt_1 = "user:Explain how PagedAttention manages GPU KV cache blocks"
    store.insert("llama-8b", prompt_1, sample_resp)

    hit, match_type, score = store.lookup("llama-8b", prompt_1)
    assert hit == sample_resp
    assert match_type == "exact"
    assert score == 1.0

    # Near-paraphrase query triggers semantic match
    prompt_2 = "user:Explain how PagedAttention manages GPU KV cache"
    hit2, match_type2, score2 = store.lookup("llama-8b", prompt_2)
    assert hit2 == sample_resp
    assert match_type2 == "semantic"
    assert score2 >= 0.80

    # Unrelated query misses
    miss, match_miss, _ = store.lookup("llama-8b", "user:Write a Dockerfile for PostgreSQL")
    assert miss is None
    assert match_miss == "miss"


def test_lru_eviction():
    store = SemanticCacheStore(threshold=0.95, ttl_sec=60.0, max_entries=2)
    store.insert("m", "alpha query one", {"id": 1})
    store.insert("m", "beta query two", {"id": 2})
    store.insert("m", "gamma query three", {"id": 3})

    miss, _, _ = store.lookup("m", "alpha query one")
    assert miss is None


def test_embedding_normalization():
    emb = compute_text_embedding("vLLM continuous batching and KV cache")
    norm_sq = sum(v * v for v in emb)
    assert abs(norm_sq - 1.0) < 1e-6
    assert cosine_similarity(emb, emb) > 0.999


def test_model_isolation_prevents_cross_model_cache_hits():
    store = SemanticCacheStore(threshold=0.80, ttl_sec=60.0, max_entries=16)
    resp_70b = {"id": "70b", "choices": [{"message": {"content": "From 70B"}}]}
    store.insert("llama-3.1-70b", "user:Explain KV cache", resp_70b)

    miss, match_type, _ = store.lookup("llama-3.2-1b", "user:Explain KV cache")
    assert miss is None
    assert match_type == "miss"
    assert store.stats()["misses"] == 1


def test_structured_constraint_isolates_cache_key():
    plain = _extract_cache_key_text({"messages": [{"role": "user", "content": "Status?"}]})
    json_req = _extract_cache_key_text(
        {
            "messages": [{"role": "user", "content": "Status?"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "S"}},
        }
    )
    assert plain != json_req
    assert "__schema__:" in json_req
