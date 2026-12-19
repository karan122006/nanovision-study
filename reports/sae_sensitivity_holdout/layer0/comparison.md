# SAE interpretability comparison

Block 0, 0, 0, 0, 0, 0 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.947 | 0.877 | 0.953 | 0.880 | 0.951 | 0.878 |
| Dead features, held-out tokens | 25.7% | 2.7% | 24.3% | 3.2% | 25.5% | 3.3% |
| Selectivity, median | 0.642 | 0.438 | 0.630 | 0.453 | 0.638 | 0.431 |
| Class-specific features (sel > 0.5) | 72.5% | 37.1% | 72.2% | 40.8% | 70.8% | 36.4% |
| Purity of top-16 images, mean | 0.285 | 0.280 | 0.275 | 0.279 | 0.279 | 0.279 |
| Most-used: hurt a class by >= 1pp | 75% | 35% | 77% | 50% | 83% | 48% |
| Most-used: hurt a class by >= 5pp | 8% | 0% | 4% | 0% | 4% | 0% |
| Most-used: mean worst-class drop (pp) | -2.01 | -1.18 | -2.38 | -1.26 | -2.13 | -1.22 |
| Most-used: hurt class = preferred class | 17% | 18% | 32% | 12% | 32% | 30% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 4% | 0% | 4% | 2% |
| Random control: mean worst-class drop (pp) | -0.18 | -0.07 | -0.14 | -0.20 | -0.20 | -0.17 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
