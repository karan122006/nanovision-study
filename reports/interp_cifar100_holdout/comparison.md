# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 54.46 | 67.94 | 53.02 | 67.96 | 53.50 | 66.30 |
| SAE variance explained | 0.789 | 0.637 | 0.794 | 0.635 | 0.787 | 0.637 |
| Dead features, held-out tokens | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.733 | 0.728 | 0.741 | 0.735 | 0.732 | 0.727 |
| Class-specific features (sel > 0.5) | 94.6% | 99.5% | 96.3% | 99.5% | 94.1% | 99.5% |
| Purity of top-16 images, mean | 0.189 | 0.240 | 0.194 | 0.236 | 0.195 | 0.237 |
| Most-used: hurt a class by >= 1pp | 100% | 100% | 98% | 98% | 98% | 100% |
| Most-used: hurt a class by >= 5pp | 6% | 12% | 10% | 27% | 15% | 10% |
| Most-used: mean worst-class drop (pp) | -4.09 | -4.01 | -3.65 | -3.77 | -3.82 | -3.42 |
| Most-used: hurt class = preferred class | 2% | 10% | 2% | 11% | 4% | 8% |
| Random control: hurt a class by >= 1pp | 52% | 77% | 69% | 67% | 62% | 79% |
| Random control: mean worst-class drop (pp) | -1.33 | -2.16 | -1.92 | -2.00 | -1.68 | -3.99 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
