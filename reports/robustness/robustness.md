# Robustness and calibration

10000 CIFAR-10 test images; corruptions gaussian_noise, gaussian_blur, jpeg, contrast, brightness, pixelate at severities [1, 2, 3, 4, 5] (CIFAR-10-C-style, regenerated; see nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.

| Metric | muon (n=1) | adamw (n=1) | adamw250 (n=1) | arch_only (n=1) | original (n=1) |
| --- | --- | --- | --- | --- | --- |
| Clean accuracy (%) | 94.31 | 91.09 | 95.07 | 90.28 | 79.78 |
| Mean corrupted accuracy (%) | 86.63 | 83.29 | 87.74 | 80.02 | 71.31 |
| Relative robustness (corrupted / clean) | 0.919 | 0.914 | 0.923 | 0.886 | 0.894 |
| Mean confidence (%) | 78.85 | 74.02 | 80.25 | 88.54 | 79.05 |
| Clean ECE (%) | 15.47 | 17.07 | 14.82 | 2.01 | 1.62 |
| Corrupted ECE (%) | 17.64 | 17.45 | 17.62 | 5.21 | 3.90 |
| Clean NLL | 0.331 | 0.434 | 0.305 | 0.332 | 0.603 |
| Temperature T (fit on even test images) | 0.589 | 0.578 | 0.590 | 0.891 | 0.913 |
| Held-out ECE before -> after T (%) | 15.86 -> 1.04 | 17.32 -> 1.55 | 15.08 -> 1.14 | 2.48 -> 1.76 | 1.61 -> 2.25 |
| Corrupted ECE after T (%) | 4.04 | 3.30 | 3.96 | 4.96 | 5.12 |
| gaussian_noise acc (%) | 81.48 | 77.57 | 82.80 | 67.12 | 62.15 |
| gaussian_blur acc (%) | 83.39 | 79.20 | 84.26 | 75.85 | 69.68 |
| jpeg acc (%) | 86.65 | 84.46 | 87.65 | 84.17 | 74.58 |
| contrast acc (%) | 93.02 | 88.92 | 94.05 | 87.98 | 68.49 |
| brightness acc (%) | 93.27 | 89.93 | 94.34 | 89.12 | 77.87 |
| pixelate acc (%) | 81.98 | 79.63 | 83.37 | 75.88 | 75.07 |

Mean confidence below accuracy = underconfident; above = overconfident.

Reliability diagrams: `reliability_muon.png`, `reliability_adamw.png`, `reliability_adamw250.png`, `reliability_arch_only.png`, `reliability_original.png`.
