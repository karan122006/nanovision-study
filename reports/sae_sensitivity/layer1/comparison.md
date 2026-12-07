# SAE interpretability comparison

Block 1, 1, 1, 1, 1, 1 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.895 | 0.818 | 0.902 | 0.821 | 0.898 | 0.819 |
| Dead features, held-out tokens | 7.3% | 0.0% | 7.5% | 0.1% | 6.4% | 0.0% |
| Selectivity, median | 0.580 | 0.456 | 0.565 | 0.457 | 0.579 | 0.457 |
| Class-specific features (sel > 0.5) | 67.8% | 38.0% | 64.0% | 37.8% | 68.1% | 37.6% |
| Purity of top-16 images, mean | 0.328 | 0.329 | 0.322 | 0.323 | 0.325 | 0.329 |
| Most-used: hurt a class by >= 1pp | 71% | 25% | 52% | 38% | 62% | 19% |
| Most-used: hurt a class by >= 5pp | 0% | 0% | 4% | 0% | 2% | 0% |
| Most-used: mean worst-class drop (pp) | -1.69 | -0.74 | -1.47 | -0.91 | -1.54 | -0.71 |
| Most-used: hurt class = preferred class | 26% | 42% | 44% | 33% | 30% | 22% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 4% | 6% | 4% | 0% |
| Random control: mean worst-class drop (pp) | -0.15 | -0.16 | -0.16 | -0.22 | -0.17 | -0.19 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
