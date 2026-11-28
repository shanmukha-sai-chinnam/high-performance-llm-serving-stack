import time

from locust import HttpUser, between, events, task


class LLMUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(3)
    def stream_chat_completion(self):
        """Benchmark streaming completion to measure TTFT and TPOT."""
        payload = {
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a concise AI systems expert."},
                {"role": "user", "content": "Explain how PagedAttention minimizes KV cache fragmentation."}
            ],
            "stream": True,
            "max_tokens": 128,
            "temperature": 0.7
        }

        start_time = time.time()
        ttft = None
        token_count = 0

        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            stream=True,
            catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"Non-200 status code: {response.status_code}")
                return

            for line in response.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8") if isinstance(line, bytes) else line
                if decoded.startswith("data: "):
                    data_str = decoded[6:].strip()
                    if data_str == "[DONE]":
                        break
                    if ttft is None:
                        ttft = (time.time() - start_time) * 1000.0  # ms
                    token_count += 1

            total_duration = time.time() - start_time
            tpot_ms = (
                ((total_duration * 1000.0) - (ttft or 0)) / max(1, token_count - 1)
                if token_count > 1
                else 0.0
            )

            # Log custom TTFT and TPOT metrics
            events.request.fire(
                request_type="LLM_STREAM",
                name="chat_completions_ttft",
                response_time=ttft or (total_duration * 1000.0),
                response_length=token_count,
                context=self.context(),
                exception=None,
            )
            events.request.fire(
                request_type="LLM_STREAM",
                name="chat_completions_tpot",
                response_time=tpot_ms,
                response_length=token_count,
                context=self.context(),
                exception=None,
            )

            response.success()

    @task(1)
    def non_stream_chat_completion(self):
        """Benchmark batch non-streaming request."""
        payload = {
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [
                {"role": "user", "content": "Briefly state the difference between FP8 and AWQ."}
            ],
            "stream": False,
            "max_tokens": 64
        }
        self.client.post("/v1/chat/completions", json=payload)
