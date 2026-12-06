# Inference benchmark

Hardware: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel (12 logical CPUs, 4 threads used); GPU NVIDIA GeForce RTX 4050 Laptop GPU. PyTorch 2.11.0+cu128.
Accuracy on 10000 CIFAR-10 test images. Latency: one image per call; throughput: batch of 64.

| Format | Device | Size (MB) | Accuracy (%) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (img/s) |
|---|---|---|---|---|---|---|---|
| PyTorch eager fp32 | cpu | 10.4 | 94.65 | 13.41 | 34.38 | 39.10 | 240 |
| TorchScript fp32 | cpu | 10.6 | 94.65 | 6.76 | 14.65 | 21.03 | 272 |
| ONNX Runtime fp32 | cpu | 10.5 | 94.65 | 3.72 | 6.30 | 10.40 | 280 |
| ONNX Runtime int8 | cpu | 2.9 | 94.54 | 2.52 | 4.41 | 5.07 | 546 |
| PyTorch eager fp32 | cuda | 10.4 | 94.65 | 6.88 | 11.20 | 14.47 | 5,290 |
| PyTorch eager bf16 | cuda | 10.4 | 94.64 | 10.63 | 14.36 | 16.46 | 7,283 |
