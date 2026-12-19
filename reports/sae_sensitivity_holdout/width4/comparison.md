# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 4x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.825 | 0.790 | 0.832 | 0.798 | 0.833 | 0.800 |
| Dead features, held-out tokens | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.541 | 0.511 | 0.503 | 0.516 | 0.541 | 0.510 |
| Class-specific features (sel > 0.5) | 63.4% | 52.5% | 50.8% | 53.4% | 60.9% | 53.1% |
| Purity of top-16 images, mean | 0.433 | 0.477 | 0.418 | 0.474 | 0.441 | 0.462 |
| Most-used: hurt a class by >= 1pp | 40% | 33% | 35% | 27% | 29% | 27% |
| Most-used: hurt a class by >= 5pp | 2% | 15% | 4% | 10% | 4% | 15% |
| Most-used: mean worst-class drop (pp) | -1.19 | -1.92 | -1.33 | -2.31 | -1.12 | -2.32 |
| Most-used: hurt class = preferred class | 47% | 94% | 35% | 85% | 43% | 92% |
| Random control: hurt a class by >= 1pp | 6% | 0% | 4% | 0% | 10% | 6% |
| Random control: mean worst-class drop (pp) | -0.31 | -0.19 | -0.39 | -0.22 | -0.52 | -0.25 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
