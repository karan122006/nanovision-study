# SAE interpretability comparison

Block 3, 3, 3, 3, 3, 3 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.842 | 0.765 | 0.850 | 0.770 | 0.850 | 0.770 |
| Dead features, held-out tokens | 0.5% | 0.0% | 0.4% | 0.0% | 0.3% | 0.0% |
| Selectivity, median | 0.564 | 0.544 | 0.541 | 0.533 | 0.565 | 0.537 |
| Class-specific features (sel > 0.5) | 68.5% | 63.9% | 62.3% | 60.6% | 69.5% | 59.8% |
| Purity of top-16 images, mean | 0.386 | 0.420 | 0.373 | 0.412 | 0.389 | 0.408 |
| Most-used: hurt a class by >= 1pp | 40% | 15% | 35% | 19% | 40% | 19% |
| Most-used: hurt a class by >= 5pp | 0% | 2% | 2% | 4% | 4% | 6% |
| Most-used: mean worst-class drop (pp) | -0.92 | -0.75 | -1.25 | -0.95 | -1.31 | -1.15 |
| Most-used: hurt class = preferred class | 47% | 86% | 53% | 67% | 21% | 100% |
| Random control: hurt a class by >= 1pp | 0% | 2% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.16 | -0.15 | -0.15 | -0.24 | -0.15 | -0.14 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
