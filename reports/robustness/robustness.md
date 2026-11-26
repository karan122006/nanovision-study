# Robustness and calibration

10000 CIFAR-10 test images; corruptions gaussian_noise, gaussian_blur, jpeg, contrast, brightness, pixelate at severities [1, 2, 3, 4, 5] (CIFAR-10-C-style, regenerated; see nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.

| Metric | muon (n=1) | adamw (n=1) | original (n=1) |
| --- | --- | --- | --- |
| Clean accuracy (%) | 94.31 | 91.09 | 79.78 |
| Mean corrupted accuracy (%) | 86.63 | 83.29 | 71.31 |
| Relative robustness (corrupted / clean) | 0.919 | 0.914 | 0.894 |
| Clean ECE (%) | 15.47 | 17.07 | 1.62 |
| Corrupted ECE (%) | 17.64 | 17.45 | 3.90 |
| Clean NLL | 0.331 | 0.434 | 0.603 |
| gaussian_noise acc (%) | 81.48 | 77.57 | 62.15 |
| gaussian_blur acc (%) | 83.39 | 79.20 | 69.68 |
| jpeg acc (%) | 86.65 | 84.46 | 74.58 |
| contrast acc (%) | 93.02 | 88.92 | 68.49 |
| brightness acc (%) | 93.27 | 89.93 | 77.87 |
| pixelate acc (%) | 81.98 | 79.63 | 75.07 |

Reliability diagrams: `reliability_muon.png`, `reliability_adamw.png`, `reliability_original.png`.
