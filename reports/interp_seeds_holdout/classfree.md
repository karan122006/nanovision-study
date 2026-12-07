# Class-count-independent faithfulness

Specificity = preferred-class accuracy change minus the mean change of the other classes (pp; more negative = more faithful). Rank = position of the preferred class among all classes from most to least hurt (0 = most hurt, chance 0.5). Pooled over seeds; 95% bootstrap intervals over features.

| Run | Model | Features | n | Preferred-class change (pp) | Specificity (pp) | Rank |
|---|---|---|---|---|---|---|
| interp_seeds_holdout (10 classes) | arch_only | most-used | 144 | -2.22 (-3.07 to -1.49) | -2.30 (-3.13 to -1.53) | 0.23 (0.19-0.28) |
| interp_seeds_holdout (10 classes) | arch_only | random | 144 | -0.08 (-0.18 to -0.02) | -0.08 (-0.18 to -0.02) | 0.45 (0.41-0.48) |
| interp_seeds_holdout (10 classes) | orig_dp | most-used | 144 | -2.01 (-3.23 to -1.02) | -2.14 (-3.41 to -1.09) | 0.34 (0.28-0.39) |
| interp_seeds_holdout (10 classes) | orig_dp | random | 144 | -0.00 (-0.02 to +0.02) | -0.01 (-0.03 to +0.02) | 0.49 (0.45-0.52) |
| interp_seeds_holdout (10 classes) | orig_gap | most-used | 144 | -0.68 (-0.95 to -0.44) | -0.73 (-1.04 to -0.46) | 0.32 (0.27-0.37) |
| interp_seeds_holdout (10 classes) | orig_gap | random | 144 | -0.06 (-0.10 to -0.03) | -0.07 (-0.11 to -0.03) | 0.44 (0.40-0.47) |
| interp_seeds_holdout (10 classes) | orig_sincos | most-used | 144 | -0.88 (-1.37 to -0.48) | -0.89 (-1.36 to -0.47) | 0.38 (0.33-0.44) |
| interp_seeds_holdout (10 classes) | orig_sincos | random | 144 | -0.07 (-0.16 to -0.01) | -0.08 (-0.17 to -0.02) | 0.45 (0.41-0.49) |
| interp_seeds_holdout (10 classes) | orig_sptlsa | most-used | 144 | -1.42 (-2.35 to -0.57) | -1.49 (-2.46 to -0.68) | 0.37 (0.32-0.43) |
| interp_seeds_holdout (10 classes) | orig_sptlsa | random | 144 | -0.01 (-0.04 to +0.01) | -0.02 (-0.05 to -0.00) | 0.46 (0.43-0.50) |
| interp_seeds_holdout (10 classes) | original | most-used | 144 | -0.85 (-1.64 to -0.27) | -0.89 (-1.72 to -0.30) | 0.35 (0.30-0.41) |
| interp_seeds_holdout (10 classes) | original | random | 144 | -0.03 (-0.10 to +0.01) | -0.04 (-0.12 to +0.01) | 0.49 (0.46-0.53) |
| interp_cifar100_holdout (100 classes) | arch_only | most-used | 144 | -1.30 (-1.95 to -0.77) | -1.28 (-2.01 to -0.74) | 0.35 (0.31-0.40) |
| interp_cifar100_holdout (100 classes) | arch_only | random | 144 | -1.43 (-2.95 to -0.58) | -1.43 (-2.81 to -0.58) | 0.40 (0.36-0.43) |
| interp_cifar100_holdout (100 classes) | original | most-used | 144 | -0.58 (-0.99 to -0.27) | -0.47 (-0.86 to -0.18) | 0.45 (0.42-0.49) |
| interp_cifar100_holdout (100 classes) | original | random | 144 | -0.32 (-0.57 to -0.11) | -0.31 (-0.58 to -0.10) | 0.46 (0.44-0.49) |
