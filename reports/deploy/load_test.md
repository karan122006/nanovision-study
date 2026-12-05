# Load test

Service at `http://localhost:8077`, model `model.int8.onnx`. One CIFAR-10 test image (PNG) per request, 1000 requests per run. Latency is end to end as the client sees it; model p50/p95 is the ONNX call alone, from the server's /metrics (cumulative across runs).

| Concurrency | OK | Errors | Accuracy (%) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) | Model p50/p95 (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1000 | 0 | 95.00 | 10.09 | 25.64 | 31.37 | 82.2 | 3.698 / 9.75 |
| 8 | 1000 | 0 | 95.00 | 39.93 | 88.41 | 113.74 | 172.2 | 4.551 / 13.674 |
