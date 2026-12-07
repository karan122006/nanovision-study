# SAE interpretability comparison

Block 5, 5, 5, 5, 5, 5 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.859 | 0.851 | 0.858 | 0.840 | 0.854 | 0.855 |
| Dead features, held-out tokens | 0.5% | 0.0% | 0.1% | 0.0% | 0.3% | 0.0% |
| Selectivity, median | 0.618 | 0.590 | 0.587 | 0.585 | 0.594 | 0.579 |
| Class-specific features (sel > 0.5) | 81.4% | 75.8% | 74.1% | 74.6% | 76.9% | 73.4% |
| Purity of top-16 images, mean | 0.412 | 0.438 | 0.397 | 0.436 | 0.409 | 0.421 |
| Most-used: hurt a class by >= 1pp | 25% | 35% | 25% | 48% | 23% | 38% |
| Most-used: hurt a class by >= 5pp | 19% | 25% | 19% | 21% | 21% | 21% |
| Most-used: mean worst-class drop (pp) | -9.85 | -6.70 | -12.21 | -3.99 | -11.71 | -9.04 |
| Most-used: hurt class = preferred class | 92% | 94% | 83% | 74% | 91% | 83% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 0% | 0% | 0% | 2% |
| Random control: mean worst-class drop (pp) | -0.03 | -0.02 | -0.07 | -0.03 | -0.02 | -0.05 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
