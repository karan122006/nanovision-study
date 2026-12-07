# SAE interpretability comparison

Block 0, 0, 0, 0, 0, 0 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.947 | 0.876 | 0.953 | 0.880 | 0.951 | 0.878 |
| Dead features, held-out tokens | 26.8% | 3.3% | 25.0% | 4.3% | 25.5% | 3.3% |
| Selectivity, median | 0.640 | 0.442 | 0.634 | 0.456 | 0.640 | 0.439 |
| Class-specific features (sel > 0.5) | 74.4% | 37.5% | 74.4% | 40.9% | 72.2% | 37.3% |
| Purity of top-16 images, mean | 0.286 | 0.284 | 0.279 | 0.276 | 0.282 | 0.278 |
| Most-used: hurt a class by >= 1pp | 81% | 44% | 85% | 58% | 81% | 46% |
| Most-used: hurt a class by >= 5pp | 8% | 0% | 8% | 0% | 6% | 0% |
| Most-used: mean worst-class drop (pp) | -2.38 | -1.09 | -2.39 | -1.30 | -2.13 | -1.12 |
| Most-used: hurt class = preferred class | 10% | 14% | 49% | 18% | 21% | 18% |
| Random control: hurt a class by >= 1pp | 2% | 2% | 4% | 0% | 6% | 0% |
| Random control: mean worst-class drop (pp) | -0.14 | -0.11 | -0.12 | -0.10 | -0.21 | -0.09 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
