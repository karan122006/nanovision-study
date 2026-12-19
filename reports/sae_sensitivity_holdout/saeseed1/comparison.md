# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 1.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.64 | 90.76 | 79.72 | 90.74 | 80.14 | 90.44 |
| SAE variance explained | 0.831 | 0.798 | 0.839 | 0.806 | 0.839 | 0.807 |
| Dead features, held-out tokens | 0.2% | 0.0% | 0.1% | 0.0% | 0.1% | 0.0% |
| Selectivity, median | 0.585 | 0.564 | 0.548 | 0.562 | 0.573 | 0.557 |
| Class-specific features (sel > 0.5) | 73.8% | 69.2% | 64.5% | 68.8% | 71.5% | 68.5% |
| Purity of top-16 images, mean | 0.410 | 0.428 | 0.379 | 0.429 | 0.405 | 0.418 |
| Most-used: hurt a class by >= 1pp | 25% | 33% | 25% | 29% | 25% | 25% |
| Most-used: hurt a class by >= 5pp | 2% | 19% | 4% | 10% | 2% | 17% |
| Most-used: mean worst-class drop (pp) | -0.95 | -2.26 | -1.44 | -2.35 | -0.87 | -2.70 |
| Most-used: hurt class = preferred class | 58% | 94% | 58% | 93% | 42% | 100% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 2% | 0% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.24 | -0.07 | -0.30 | -0.12 | -0.13 | -0.06 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
