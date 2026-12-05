# Inference benchmark

Hardware: 13th Gen Intel(R) Core(TM) i5-13420H (4 logical CPUs, 4 threads used). PyTorch 2.14.1+cpu.
Accuracy on 10000 CIFAR-10 test images. Latency: one image per call; throughput: batch of 64.

| Format | Device | Size (MB) | Accuracy (%) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (img/s) |
|---|---|---|---|---|---|---|---|
| PyTorch eager fp32 | cpu | 10.4 | 94.65 | 7.67 | 29.99 | 36.09 | 361 |
| TorchScript fp32 | cpu | 10.6 | 94.65 | 6.69 | 20.45 | 27.25 | 318 |
| ONNX Runtime fp32 | cpu | 10.5 | 94.65 | 5.80 | 8.29 | 10.32 | 265 |
| ONNX Runtime int8 | cpu | 2.9 | 94.54 | 2.97 | 11.53 | 16.71 | 474 |
