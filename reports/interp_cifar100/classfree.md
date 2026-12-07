# Class-count-independent faithfulness

Specificity = preferred-class accuracy change minus the mean change of the other classes (pp; more negative = more faithful). Rank = position of the preferred class among all classes from most to least hurt (0 = most hurt, chance 0.5). Pooled over seeds; 95% bootstrap intervals over features.

| Run | Model | Features | n | Preferred-class change (pp) | Specificity (pp) | Rank |
|---|---|---|---|---|---|---|
| interp_cifar100 (100 classes) | arch_only | most-used | 144 | -1.26 (-1.87 to -0.78) | -1.24 (-1.91 to -0.77) | 0.31 (0.27-0.36) |
| interp_cifar100 (100 classes) | arch_only | random | 144 | -1.10 (-1.72 to -0.63) | -1.10 (-1.69 to -0.62) | 0.35 (0.32-0.39) |
| interp_cifar100 (100 classes) | original | most-used | 144 | -0.73 (-1.32 to -0.24) | -0.64 (-1.18 to -0.20) | 0.46 (0.42-0.51) |
| interp_cifar100 (100 classes) | original | random | 144 | -0.13 (-0.23 to -0.04) | -0.13 (-0.22 to -0.04) | 0.46 (0.43-0.49) |
| interp_seeds (10 classes) | arch_only | most-used | 144 | -2.23 (-3.08 to -1.47) | -2.31 (-3.16 to -1.55) | 0.22 (0.17-0.27) |
| interp_seeds (10 classes) | arch_only | random | 144 | -0.03 (-0.06 to -0.01) | -0.03 (-0.06 to -0.01) | 0.46 (0.44-0.49) |
| interp_seeds (10 classes) | orig_dp | most-used | 144 | -2.13 (-3.35 to -1.09) | -2.21 (-3.53 to -1.17) | 0.38 (0.32-0.44) |
| interp_seeds (10 classes) | orig_dp | random | 144 | -0.02 (-0.08 to +0.01) | -0.02 (-0.08 to +0.02) | 0.50 (0.47-0.54) |
| interp_seeds (10 classes) | orig_gap | most-used | 144 | -0.77 (-1.07 to -0.52) | -0.78 (-1.08 to -0.51) | 0.29 (0.24-0.33) |
| interp_seeds (10 classes) | orig_gap | random | 144 | -0.09 (-0.15 to -0.05) | -0.09 (-0.15 to -0.04) | 0.43 (0.39-0.47) |
| interp_seeds (10 classes) | orig_sincos | most-used | 144 | -0.88 (-1.36 to -0.48) | -0.89 (-1.40 to -0.48) | 0.37 (0.31-0.42) |
| interp_seeds (10 classes) | orig_sincos | random | 144 | -0.10 (-0.20 to -0.03) | -0.10 (-0.22 to -0.03) | 0.43 (0.39-0.47) |
| interp_seeds (10 classes) | orig_sptlsa | most-used | 144 | -1.45 (-2.38 to -0.69) | -1.45 (-2.40 to -0.68) | 0.38 (0.33-0.43) |
| interp_seeds (10 classes) | orig_sptlsa | random | 144 | -0.02 (-0.04 to -0.00) | -0.02 (-0.04 to -0.00) | 0.46 (0.41-0.50) |
| interp_seeds (10 classes) | original | most-used | 144 | -0.86 (-1.66 to -0.28) | -0.86 (-1.62 to -0.28) | 0.39 (0.33-0.45) |
| interp_seeds (10 classes) | original | random | 144 | -0.13 (-0.30 to -0.02) | -0.13 (-0.31 to -0.02) | 0.45 (0.41-0.49) |
