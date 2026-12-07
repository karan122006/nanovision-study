# SAE interpretability comparison

Block 2, 2, 2, 2, 2, 2 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.862 | 0.779 | 0.874 | 0.782 | 0.871 | 0.780 |
| Dead features, held-out tokens | 1.2% | 0.0% | 1.9% | 0.0% | 1.8% | 0.0% |
| Selectivity, median | 0.559 | 0.515 | 0.544 | 0.501 | 0.558 | 0.500 |
| Class-specific features (sel > 0.5) | 67.8% | 54.6% | 61.0% | 50.5% | 65.1% | 50.3% |
| Purity of top-16 images, mean | 0.366 | 0.384 | 0.350 | 0.371 | 0.356 | 0.377 |
| Most-used: hurt a class by >= 1pp | 58% | 15% | 44% | 33% | 50% | 25% |
| Most-used: hurt a class by >= 5pp | 2% | 0% | 2% | 0% | 2% | 2% |
| Most-used: mean worst-class drop (pp) | -1.62 | -0.57 | -1.38 | -0.86 | -1.32 | -0.80 |
| Most-used: hurt class = preferred class | 39% | 43% | 43% | 44% | 21% | 67% |
| Random control: hurt a class by >= 1pp | 4% | 0% | 4% | 2% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.17 | -0.12 | -0.32 | -0.18 | -0.17 | -0.18 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
