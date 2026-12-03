# Robustness and calibration

10000 CIFAR-10 test images; corruptions gaussian_noise, gaussian_blur, jpeg, contrast, brightness, pixelate at severities [1, 2, 3, 4, 5] (CIFAR-10-C-style, regenerated; see nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.

| Metric | original (n=1) | orig+dp (n=1) | orig+gap (n=1) | orig+sincos (n=1) | orig+spt_lsa (n=1) | arch_only (n=1) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy (%) | 79.78 | 78.44 | 85.03 | 85.80 | 87.57 | 90.28 |
| Mean corrupted accuracy (%) | 71.31 | 69.43 | 75.47 | 77.09 | 77.31 | 80.02 |
| Relative robustness (corrupted / clean) | 0.894 | 0.885 | 0.888 | 0.898 | 0.883 | 0.886 |
| Mean confidence (%) | 79.05 | 77.16 | 83.15 | 86.45 | 87.39 | 88.54 |
| Clean ECE (%) | 1.62 | 2.05 | 1.91 | 1.95 | 1.61 | 2.01 |
| Corrupted ECE (%) | 3.90 | 4.56 | 3.86 | 3.78 | 5.00 | 5.21 |
| Clean NLL | 0.603 | 0.644 | 0.465 | 0.468 | 0.427 | 0.332 |
| Temperature T (fit on even test images) | 0.913 | 0.900 | 0.897 | 0.974 | 0.941 | 0.891 |
| Held-out ECE before -> after T (%) | 1.61 -> 2.25 | 2.05 -> 2.95 | 2.16 -> 0.99 | 1.92 -> 1.66 | 1.67 -> 1.58 | 2.48 -> 1.76 |
| Corrupted ECE after T (%) | 5.12 | 5.64 | 4.07 | 4.16 | 5.35 | 4.96 |
| gaussian_noise acc (%) | 62.15 | 58.52 | 63.91 | 66.68 | 64.59 | 67.12 |
| gaussian_blur acc (%) | 69.68 | 68.56 | 73.79 | 75.80 | 71.82 | 75.85 |
| jpeg acc (%) | 74.58 | 73.85 | 78.75 | 79.87 | 81.88 | 84.17 |
| contrast acc (%) | 68.49 | 66.37 | 78.84 | 77.45 | 84.81 | 87.98 |
| brightness acc (%) | 77.87 | 76.43 | 83.06 | 84.12 | 86.08 | 89.12 |
| pixelate acc (%) | 75.07 | 72.88 | 74.46 | 78.59 | 74.65 | 75.88 |

Mean confidence below accuracy = underconfident; above = overconfident.

Reliability diagrams: `reliability_original.png`, `reliability_orig+dp.png`, `reliability_orig+gap.png`, `reliability_orig+sincos.png`, `reliability_orig+spt_lsa.png`, `reliability_arch_only.png`.
