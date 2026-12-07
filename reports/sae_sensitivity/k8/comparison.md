# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=8, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.760 | 0.728 | 0.771 | 0.741 | 0.771 | 0.741 |
| Dead features, held-out tokens | 2.4% | 0.7% | 4.2% | 1.0% | 2.8% | 1.0% |
| Selectivity, median | 0.666 | 0.675 | 0.642 | 0.678 | 0.665 | 0.684 |
| Class-specific features (sel > 0.5) | 88.7% | 89.8% | 83.7% | 89.7% | 87.6% | 90.3% |
| Purity of top-16 images, mean | 0.432 | 0.462 | 0.409 | 0.468 | 0.425 | 0.466 |
| Most-used: hurt a class by >= 1pp | 25% | 33% | 17% | 25% | 19% | 23% |
| Most-used: hurt a class by >= 5pp | 4% | 8% | 2% | 12% | 6% | 15% |
| Most-used: mean worst-class drop (pp) | -1.09 | -1.46 | -0.72 | -1.60 | -2.51 | -1.66 |
| Most-used: hurt class = preferred class | 58% | 100% | 62% | 100% | 89% | 100% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 4% | 0% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.17 | -0.12 | -0.15 | -0.08 | -0.12 | -0.09 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
