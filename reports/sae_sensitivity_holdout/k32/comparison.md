# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=32, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.888 | 0.854 | 0.893 | 0.860 | 0.895 | 0.862 |
| Dead features, held-out tokens | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.500 | 0.458 | 0.475 | 0.457 | 0.496 | 0.454 |
| Class-specific features (sel > 0.5) | 50.0% | 37.6% | 42.3% | 36.8% | 48.8% | 34.6% |
| Purity of top-16 images, mean | 0.388 | 0.411 | 0.373 | 0.407 | 0.376 | 0.402 |
| Most-used: hurt a class by >= 1pp | 42% | 42% | 50% | 48% | 50% | 44% |
| Most-used: hurt a class by >= 5pp | 4% | 10% | 4% | 10% | 8% | 15% |
| Most-used: mean worst-class drop (pp) | -1.34 | -1.89 | -1.45 | -2.16 | -2.15 | -3.49 |
| Most-used: hurt class = preferred class | 50% | 85% | 42% | 70% | 38% | 81% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.17 | -0.08 | -0.11 | -0.10 | -0.13 | -0.12 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
