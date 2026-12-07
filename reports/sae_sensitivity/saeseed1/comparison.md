# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 1.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.70 | 89.94 | 79.26 | 90.00 | 79.46 | 89.92 |
| SAE variance explained | 0.832 | 0.799 | 0.839 | 0.807 | 0.839 | 0.807 |
| Dead features, held-out tokens | 0.3% | 0.0% | 0.4% | 0.0% | 0.1% | 0.0% |
| Selectivity, median | 0.587 | 0.562 | 0.556 | 0.562 | 0.573 | 0.556 |
| Class-specific features (sel > 0.5) | 74.2% | 68.7% | 64.4% | 68.0% | 72.7% | 67.7% |
| Purity of top-16 images, mean | 0.412 | 0.427 | 0.385 | 0.429 | 0.404 | 0.415 |
| Most-used: hurt a class by >= 1pp | 35% | 35% | 25% | 38% | 29% | 23% |
| Most-used: hurt a class by >= 5pp | 2% | 17% | 4% | 15% | 2% | 17% |
| Most-used: mean worst-class drop (pp) | -1.04 | -2.04 | -1.25 | -2.45 | -0.98 | -2.82 |
| Most-used: hurt class = preferred class | 53% | 88% | 58% | 78% | 43% | 100% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 0% | 0% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.15 | -0.05 | -0.14 | -0.09 | -0.18 | -0.10 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
