from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gaie_inference_pool_and_vllm_v1_alignment():
    pool_yaml = (ROOT / "gateways/gaie-llm-d/inference-pool.yaml").read_text(encoding="utf-8")
    epp_yaml = (ROOT / "gateways/gaie-llm-d/epp-deployment.yaml").read_text(encoding="utf-8")
    vllm_yaml = (ROOT / "engines/vllm/deployment.yaml").read_text(encoding="utf-8")
    spec_yaml = (ROOT / "engines/vllm/speculative-deployment.yaml").read_text(encoding="utf-8")

    # GAIE v1 GA resource + EndpointPickerRef
    assert "apiVersion: inference.networking.k8s.io/v1" in pool_yaml
    assert "endpointPickerRef:" in pool_yaml
    assert "name: llm-d-epp" in pool_yaml
    assert "group: inference.networking.k8s.io" in pool_yaml

    # InferencePool selector matches vLLM pod labels and EPP Service exists
    assert "app: vllm-engine" in pool_yaml
    assert "app: vllm-engine" in vllm_yaml
    assert "kind: EndpointPickerConfig" in epp_yaml
    assert "name: llm-d-epp" in epp_yaml

    # vLLM V1 + Model Runner V2 + XGrammar + EAGLE-3
    assert "VLLM_USE_V1" in vllm_yaml
    assert "VLLM_USE_V2_MODEL_RUNNER" in vllm_yaml
    assert "xgrammar" in vllm_yaml
    assert '"method":"eagle3"' in spec_yaml


def test_keda_metrics_and_quantization_consistency():
    vllm_keda = (ROOT / "scaling/keda-vllm-scaledobject.yaml").read_text(encoding="utf-8")
    sglang_keda = (ROOT / "scaling/keda-sglang-scaledobject.yaml").read_text(encoding="utf-8")
    mock_server = (ROOT / "engines/mock_engine/server.py").read_text(encoding="utf-8")
    quant_matrix = (ROOT / "configs/quantization-matrix.yaml").read_text(encoding="utf-8")
    sglang_deploy = (ROOT / "engines/sglang/deployment.yaml").read_text(encoding="utf-8")

    # vLLM V1 KV metric name matches mock_engine and KEDA trigger
    assert "vllm:kv_cache_usage_perc" in vllm_keda
    assert "vllm:kv_cache_usage_perc" in mock_server
    assert "sglang:num_queue_reqs" in sglang_keda
    assert "sglang:token_usage" in sglang_keda

    # SGLang HiCache + XGrammar
    assert "--enable-hierarchical-cache" in sglang_deploy
    assert "--grammar-backend" in sglang_deploy

    # Blackwell NVFP4 present in quantization matrix
    assert "nvfp4:" in quant_matrix
