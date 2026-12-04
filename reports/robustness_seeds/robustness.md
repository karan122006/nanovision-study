# Robustness and calibration

10000 CIFAR-10 test images; corruptions gaussian_noise, gaussian_blur, jpeg, contrast, brightness, pixelate at severities [1, 2, 3, 4, 5] (CIFAR-10-C-style, regenerated; see nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.

| Metric | original (n=3) | orig_gap (n=3) | orig_sincos (n=3) | orig_sptlsa (n=3) | orig_dp (n=3) | arch_only (n=3) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy (%) | 79.71 ± 0.11 | 84.72 ± 0.37 | 85.39 ± 0.37 | 87.66 ± 0.25 | 78.86 ± 1.06 | 90.34 ± 0.06 |
| Mean corrupted accuracy (%) | 70.41 ± 0.83 | 75.35 ± 0.17 | 76.93 ± 0.14 | 77.51 ± 0.23 | 69.77 ± 0.87 | 79.90 ± 0.19 |
| Relative robustness (corrupted / clean) | 0.883 ± 0.009 | 0.889 ± 0.002 | 0.901 ± 0.002 | 0.884 ± 0.001 | 0.885 ± 0.001 | 0.884 ± 0.002 |
| Mean confidence (%) | 78.74 ± 0.84 | 82.77 ± 0.39 | 85.96 ± 0.43 | 87.37 ± 0.13 | 77.00 ± 1.20 | 88.40 ± 0.21 |
| Clean ECE (%) | 1.66 ± 0.25 | 2.06 ± 0.36 | 2.03 ± 0.27 | 1.56 ± 0.09 | 2.23 ± 0.17 | 2.18 ± 0.15 |
| Corrupted ECE (%) | 4.33 ± 0.38 | 3.92 ± 0.22 | 3.62 ± 0.22 | 4.84 ± 0.14 | 4.49 ± 0.11 | 5.48 ± 0.25 |
| Clean NLL | 0.614 ± 0.011 | 0.469 ± 0.005 | 0.479 ± 0.010 | 0.421 ± 0.007 | 0.634 ± 0.033 | 0.327 ± 0.006 |
| Temperature T (fit on even test images) | 0.914 ± 0.015 | 0.890 ± 0.017 | 0.972 ± 0.005 | 0.943 ± 0.002 | 0.890 ± 0.009 | 0.882 ± 0.008 |
| Held-out ECE before -> after T (%) | 1.75 ± 0.26 -> 2.07 ± 0.20 | 2.31 ± 0.31 -> 1.40 ± 0.38 | 1.92 ± 0.53 -> 2.00 ± 0.56 | 1.69 ± 0.06 -> 1.70 ± 0.32 | 2.30 ± 0.36 -> 2.43 ± 0.47 | 2.61 ± 0.23 -> 1.51 ± 0.27 |
| Corrupted ECE after T (%) | 5.32 ± 0.18 | 3.98 ± 0.15 | 4.06 ± 0.26 | 5.13 ± 0.20 | 5.39 ± 0.29 | 5.16 ± 0.18 |
| gaussian_noise acc (%) | 60.21 ± 1.79 | 64.24 ± 0.81 | 66.72 ± 0.46 | 66.09 ± 1.32 | 59.55 ± 0.92 | 67.19 ± 0.54 |
| gaussian_blur acc (%) | 68.90 ± 0.69 | 73.50 ± 0.30 | 75.45 ± 0.32 | 72.13 ± 0.44 | 68.76 ± 1.50 | 75.20 ± 0.60 |
| jpeg acc (%) | 74.47 ± 0.37 | 78.47 ± 0.30 | 79.79 ± 0.10 | 81.88 ± 0.06 | 74.16 ± 0.86 | 84.10 ± 0.15 |
| contrast acc (%) | 67.21 ± 1.12 | 78.40 ± 0.39 | 77.34 ± 0.15 | 84.70 ± 0.23 | 66.37 ± 1.21 | 88.01 ± 0.03 |
| brightness acc (%) | 77.58 ± 0.41 | 82.92 ± 0.21 | 83.56 ± 0.48 | 86.19 ± 0.19 | 76.66 ± 1.27 | 89.23 ± 0.10 |
| pixelate acc (%) | 74.09 ± 0.87 | 74.59 ± 0.49 | 78.69 ± 0.27 | 74.04 ± 0.53 | 73.11 ± 0.44 | 75.69 ± 0.18 |

Mean confidence below accuracy = underconfident; above = overconfident.

Reliability diagrams: `reliability_original.png`, `reliability_orig_gap.png`, `reliability_orig_sincos.png`, `reliability_orig_sptlsa.png`, `reliability_orig_dp.png`, `reliability_arch_only.png`.
