# SAE interpretability comparison

Block 1, 1, 1, 1, 1, 1 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.894 | 0.818 | 0.900 | 0.819 | 0.898 | 0.819 |
| Dead features, held-out tokens | 6.4% | 0.1% | 8.2% | 0.0% | 6.4% | 0.0% |
| Selectivity, median | 0.582 | 0.453 | 0.556 | 0.448 | 0.576 | 0.456 |
| Class-specific features (sel > 0.5) | 67.5% | 36.0% | 63.7% | 36.5% | 66.3% | 36.1% |
| Purity of top-16 images, mean | 0.328 | 0.326 | 0.321 | 0.323 | 0.325 | 0.328 |
| Most-used: hurt a class by >= 1pp | 60% | 27% | 52% | 27% | 71% | 23% |
| Most-used: hurt a class by >= 5pp | 0% | 0% | 4% | 0% | 2% | 0% |
| Most-used: mean worst-class drop (pp) | -1.54 | -0.74 | -1.46 | -0.85 | -1.64 | -0.84 |
| Most-used: hurt class = preferred class | 41% | 31% | 32% | 31% | 29% | 45% |
| Random control: hurt a class by >= 1pp | 2% | 2% | 0% | 2% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.13 | -0.13 | -0.11 | -0.20 | -0.20 | -0.20 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
