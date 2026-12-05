# Robustness and calibration

10000 CIFAR-10 test images; corruptions gaussian_noise, gaussian_blur, jpeg, contrast, brightness, pixelate at severities [1, 2, 3, 4, 5] (CIFAR-10-C-style, regenerated; see nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.

| Metric | muon_m095 (n=1) | muon_m080 (n=1) | muon_m090 (n=1) | muon_eps1e7 (n=1) | muon_forge (n=1) |
| --- | --- | --- | --- | --- | --- |
| Clean accuracy (%) | 94.31 | 94.61 | 94.65 | 94.17 | 94.59 |
| Mean corrupted accuracy (%) | 86.63 | 87.24 | 86.94 | 86.69 | 87.24 |
| Relative robustness (corrupted / clean) | 0.919 | 0.922 | 0.919 | 0.921 | 0.922 |
| Mean confidence (%) | 78.85 | 79.38 | 79.95 | 79.25 | 80.10 |
| Clean ECE (%) | 15.47 | 15.26 | 14.72 | 14.93 | 14.53 |
| Corrupted ECE (%) | 17.64 | 17.84 | 17.23 | 17.13 | 16.77 |
| Clean NLL | 0.331 | 0.321 | 0.316 | 0.330 | 0.314 |
| Temperature T (fit on even test images) | 0.589 | 0.591 | 0.604 | 0.606 | 0.605 |
| Held-out ECE before -> after T (%) | 15.86 -> 1.04 | 15.39 -> 1.41 | 15.01 -> 1.32 | 15.38 -> 1.33 | 14.92 -> 1.44 |
| Corrupted ECE after T (%) | 4.04 | 4.26 | 4.50 | 4.07 | 4.02 |
| gaussian_noise acc (%) | 81.48 | 82.17 | 81.78 | 81.45 | 81.73 |
| gaussian_blur acc (%) | 83.39 | 85.01 | 84.05 | 84.04 | 84.97 |
| jpeg acc (%) | 86.65 | 86.88 | 86.79 | 86.93 | 86.97 |
| contrast acc (%) | 93.02 | 93.48 | 93.43 | 92.70 | 93.38 |
| brightness acc (%) | 93.27 | 93.81 | 93.76 | 93.18 | 93.59 |
| pixelate acc (%) | 81.98 | 82.10 | 81.86 | 81.82 | 82.81 |

Mean confidence below accuracy = underconfident; above = overconfident.

Reliability diagrams: `reliability_muon_m095.png`, `reliability_muon_m080.png`, `reliability_muon_m090.png`, `reliability_muon_eps1e7.png`, `reliability_muon_forge.png`.
