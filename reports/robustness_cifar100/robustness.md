# Robustness and calibration

10000 CIFAR-100 test images; corruptions gaussian_noise, gaussian_blur, jpeg, contrast, brightness, pixelate at severities [1, 2, 3, 4, 5] (CIFAR-10-C-style, regenerated; see nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.

| Metric | original (n=3) | arch_only (n=3) |
| --- | --- | --- |
| Clean accuracy (%) | 54.10 ± 0.47 | 68.03 ± 0.87 |
| Mean corrupted accuracy (%) | 44.54 ± 0.43 | 54.49 ± 0.62 |
| Relative robustness (corrupted / clean) | 0.823 ± 0.003 | 0.801 ± 0.004 |
| Mean confidence (%) | 62.49 ± 0.32 | 69.30 ± 0.48 |
| Clean ECE (%) | 8.41 ± 0.64 | 2.35 ± 0.06 |
| Corrupted ECE (%) | 10.00 ± 0.71 | 4.57 ± 0.16 |
| Clean NLL | 1.933 ± 0.023 | 1.266 ± 0.025 |
| Temperature T (fit on even test images) | 1.193 ± 0.011 | 1.009 ± 0.004 |
| Held-out ECE before -> after T (%) | 8.40 ± 0.39 -> 1.96 ± 0.60 | 2.25 ± 0.34 -> 2.14 ± 0.45 |
| Corrupted ECE after T (%) | 3.72 ± 0.20 | 4.45 ± 0.20 |
| gaussian_noise acc (%) | 36.21 ± 0.45 | 38.50 ± 0.83 |
| gaussian_blur acc (%) | 42.20 ± 0.16 | 49.61 ± 0.46 |
| jpeg acc (%) | 47.44 ± 0.28 | 56.43 ± 0.38 |
| contrast acc (%) | 43.09 ± 1.30 | 64.35 ± 0.82 |
| brightness acc (%) | 51.28 ± 0.61 | 65.36 ± 0.85 |
| pixelate acc (%) | 47.04 ± 0.20 | 52.70 ± 0.64 |

Mean confidence below accuracy = underconfident; above = overconfident.

Reliability diagrams: `reliability_original.png`, `reliability_arch_only.png`.
