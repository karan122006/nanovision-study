# SAE interpretability comparison

Block 3, 3, 3, 3, 3, 3 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.843 | 0.765 | 0.852 | 0.773 | 0.850 | 0.770 |
| Dead features, held-out tokens | 0.5% | 0.0% | 0.4% | 0.0% | 0.3% | 0.0% |
| Selectivity, median | 0.572 | 0.544 | 0.548 | 0.537 | 0.570 | 0.542 |
| Class-specific features (sel > 0.5) | 69.7% | 64.3% | 63.2% | 60.3% | 70.4% | 62.1% |
| Purity of top-16 images, mean | 0.385 | 0.420 | 0.374 | 0.408 | 0.392 | 0.415 |
| Most-used: hurt a class by >= 1pp | 46% | 12% | 42% | 25% | 31% | 19% |
| Most-used: hurt a class by >= 5pp | 0% | 2% | 2% | 2% | 6% | 6% |
| Most-used: mean worst-class drop (pp) | -1.05 | -0.82 | -1.44 | -0.86 | -1.57 | -1.11 |
| Most-used: hurt class = preferred class | 32% | 83% | 55% | 58% | 33% | 89% |
| Random control: hurt a class by >= 1pp | 4% | 2% | 2% | 6% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.23 | -0.17 | -0.19 | -0.26 | -0.11 | -0.10 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
