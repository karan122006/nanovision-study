# Seed-level statistics

Each trained model is one observation (n = 3 seeds per architecture). Mean ± SD across seeds; Welch's t-test, two-sided.

## interp_seeds_holdout: original vs arch_only
- share: per seed original [0.375, 0.353, 0.5], arch_only [0.812, 0.929, 0.889]; 0.409 ± 0.079 vs 0.877 ± 0.059; difference +0.467 (95% CI +0.304 to +0.631), Welch t = 8.19, df = 3.7, p = 0.0017
- rank: per seed original [0.374, 0.374, 0.312], arch_only [0.219, 0.213, 0.264]; 0.353 ± 0.035 vs 0.232 ± 0.028; difference -0.122 (95% CI -0.195 to -0.048), Welch t = -4.67, df = 3.8, p = 0.0108

## interp_cifar100_holdout: original vs arch_only
- share: per seed original [0.021, 0.043, 0.021], arch_only [0.106, 0.083, 0.104]; 0.028 ± 0.012 vs 0.098 ± 0.013; difference +0.070 (95% CI +0.041 to +0.098), Welch t = 6.80, df = 4.0, p = 0.0025
- rank: per seed original [0.452, 0.468, 0.442], arch_only [0.334, 0.374, 0.352]; 0.454 ± 0.013 vs 0.353 ± 0.020; difference -0.101 (95% CI -0.142 to -0.060), Welch t = -7.26, df = 3.5, p = 0.0033
