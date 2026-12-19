# SAE interpretability comparison

Block 2, 2, 2, 2, 2, 2 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.861 | 0.779 | 0.873 | 0.779 | 0.871 | 0.780 |
| Dead features, held-out tokens | 1.3% | 0.0% | 1.4% | 0.0% | 1.8% | 0.0% |
| Selectivity, median | 0.559 | 0.510 | 0.542 | 0.499 | 0.556 | 0.501 |
| Class-specific features (sel > 0.5) | 65.9% | 52.6% | 60.5% | 49.3% | 64.7% | 50.2% |
| Purity of top-16 images, mean | 0.365 | 0.382 | 0.350 | 0.374 | 0.353 | 0.379 |
| Most-used: hurt a class by >= 1pp | 52% | 8% | 54% | 35% | 54% | 23% |
| Most-used: hurt a class by >= 5pp | 2% | 0% | 2% | 0% | 2% | 2% |
| Most-used: mean worst-class drop (pp) | -1.38 | -0.55 | -1.45 | -0.93 | -1.42 | -0.81 |
| Most-used: hurt class = preferred class | 60% | 25% | 38% | 41% | 27% | 45% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 6% | 0% | 4% | 4% |
| Random control: mean worst-class drop (pp) | -0.20 | -0.11 | -0.27 | -0.17 | -0.22 | -0.20 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
