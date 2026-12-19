# SAE interpretability comparison

Block 5, 5, 5, 5, 5, 5 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.858 | 0.852 | 0.858 | 0.839 | 0.854 | 0.855 |
| Dead features, held-out tokens | 0.5% | 0.0% | 0.3% | 0.0% | 0.3% | 0.0% |
| Selectivity, median | 0.618 | 0.589 | 0.583 | 0.584 | 0.591 | 0.579 |
| Class-specific features (sel > 0.5) | 81.4% | 75.7% | 71.5% | 74.1% | 75.8% | 72.7% |
| Purity of top-16 images, mean | 0.414 | 0.438 | 0.390 | 0.429 | 0.406 | 0.420 |
| Most-used: hurt a class by >= 1pp | 25% | 35% | 21% | 50% | 25% | 38% |
| Most-used: hurt a class by >= 5pp | 21% | 25% | 19% | 17% | 21% | 21% |
| Most-used: mean worst-class drop (pp) | -8.68 | -6.86 | -11.92 | -3.79 | -11.69 | -8.97 |
| Most-used: hurt class = preferred class | 100% | 94% | 90% | 75% | 83% | 89% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 0% | 0% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.04 | -0.05 | -0.02 | -0.04 | -0.04 | -0.05 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
