# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=32, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.889 | 0.854 | 0.894 | 0.861 | 0.895 | 0.862 |
| Dead features, held-out tokens | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.505 | 0.466 | 0.476 | 0.457 | 0.501 | 0.455 |
| Class-specific features (sel > 0.5) | 51.6% | 39.0% | 43.2% | 36.3% | 50.5% | 36.5% |
| Purity of top-16 images, mean | 0.390 | 0.412 | 0.374 | 0.408 | 0.385 | 0.406 |
| Most-used: hurt a class by >= 1pp | 56% | 38% | 38% | 50% | 46% | 42% |
| Most-used: hurt a class by >= 5pp | 4% | 10% | 2% | 8% | 8% | 15% |
| Most-used: mean worst-class drop (pp) | -1.46 | -1.63 | -1.19 | -2.41 | -2.19 | -3.52 |
| Most-used: hurt class = preferred class | 33% | 89% | 39% | 75% | 50% | 85% |
| Random control: hurt a class by >= 1pp | 8% | 0% | 0% | 4% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.34 | -0.09 | -0.13 | -0.16 | -0.13 | -0.09 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
