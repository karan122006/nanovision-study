# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 16x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.836 | 0.802 | 0.844 | 0.810 | 0.845 | 0.812 |
| Dead features, held-out tokens | 0.7% | 0.0% | 1.3% | 0.0% | 0.9% | 0.0% |
| Selectivity, median | 0.610 | 0.608 | 0.592 | 0.599 | 0.611 | 0.601 |
| Class-specific features (sel > 0.5) | 80.8% | 81.3% | 75.2% | 79.8% | 81.0% | 79.9% |
| Purity of top-16 images, mean | 0.379 | 0.400 | 0.365 | 0.397 | 0.373 | 0.389 |
| Most-used: hurt a class by >= 1pp | 27% | 31% | 29% | 29% | 27% | 27% |
| Most-used: hurt a class by >= 5pp | 4% | 15% | 4% | 15% | 8% | 15% |
| Most-used: mean worst-class drop (pp) | -0.97 | -1.87 | -0.95 | -2.10 | -2.93 | -2.62 |
| Most-used: hurt class = preferred class | 62% | 93% | 43% | 100% | 62% | 92% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.05 | -0.05 | -0.09 | -0.06 | -0.13 | -0.09 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
