import http from 'k6/http';
import { check, sleep } from 'k6';
import { Trend, Counter } from 'k6/metrics';

// Custom Prometheus-compatible metrics
const ttftTrend = new Trend('llm_ttft_ms');
const tpotTrend = new Trend('llm_tpot_ms');
const tokenCounter = new Counter('llm_total_tokens');

export const options = {
  stages: [
    { duration: '15s', target: 5 },   // Ramp up to 5 concurrent streams
    { duration: '30s', target: 20 },  // Burst to 20 users
    { duration: '15s', target: 0 },   // Cool down
  ],
  thresholds: {
    'http_req_duration': ['p(95)<2500'],
    'llm_ttft_ms': ['p(95)<300'],
  },
};

export default function () {
  const url = `${__ENV.TARGET_URL || 'http://localhost:4000'}/v1/chat/completions`;
  const payload = JSON.stringify({
    model: 'meta-llama/Llama-3.1-8B-Instruct',
    messages: [
      { role: 'user', content: 'Describe multi-head attention vs multi-query attention.' }
    ],
    stream: false,
    max_tokens: 64,
  });

  const params = {
    headers: {
      'Content-Type': 'application/json',
    },
  };

  const startTime = Date.now();
  const res = http.post(url, payload, params);
  const duration = Date.now() - startTime;

  check(res, {
    'status is 200': (r) => r.status === 200,
  });

  if (res.status === 200) {
    try {
      const data = JSON.parse(res.body);
      const completionTokens = data.usage?.completion_tokens || 50;
      tokenCounter.add(completionTokens);

      // Estimate TTFT (approx 30% of total latency for non-stream)
      const approxTtft = duration * 0.3;
      const approxTpot = (duration - approxTtft) / completionTokens;

      ttftTrend.add(approxTtft);
      tpotTrend.add(approxTpot);
    } catch (e) {
      // JSON parse error handling
    }
  }

  sleep(0.2);
}
