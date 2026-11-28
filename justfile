set shell := ["bash", "-uc"]

default:
  @just --list

serving-up:
  kubectl apply -f k8s/namespace.yaml
  kubectl apply -f engines/vllm/mock-deployment.yaml
  kubectl apply -f gateways/litellm/deployment.yaml
  helm repo add kedacore https://kedacore.github.io/charts || true
  helm repo update
  helm upgrade --install keda kedacore/keda --namespace keda --create-namespace
  kubectl apply -f scaling/keda-vllm-scaledobject.yaml

serving-down:
  kubectl delete namespace serving --ignore-not-found=true

run-mock-engine PORT="8000":
  PORT={{PORT}} uv run --no-project --with fastapi --with uvicorn --with prometheus-client python3 engines/mock_engine/server.py

run-semantic-cache PORT="4001" UPSTREAM="http://localhost:8000":
  PORT={{PORT}} UPSTREAM_URL={{UPSTREAM}} uv run --no-project --with fastapi --with uvicorn --with httpx --with prometheus-client python3 gateways/semantic-cache/proxy.py

benchmark-async URL="http://localhost:8000" CONCURRENCY="8" REQUESTS="32":
  uv run --no-project --with httpx python3 benchmarks/bench_runner.py --url {{URL}} --concurrency {{CONCURRENCY}} --requests {{REQUESTS}}

benchmark-locust USERS="20" SPAWN_RATE="2" RUN_TIME="60s" HOST="http://localhost:4000":
  locust -f benchmarks/locustfile.py --headless --users {{USERS}} --spawn-rate {{SPAWN_RATE}} --run-time {{RUN_TIME}} --host {{HOST}}

benchmark-k6:
  k6 run benchmarks/k6-load-test.js

test:
  uv run --no-project --with fastapi --with uvicorn --with httpx --with prometheus-client --with pydantic --with pytest pytest -v tests/
