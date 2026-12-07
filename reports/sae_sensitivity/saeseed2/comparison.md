# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 2.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.22 | 90.10 | 79.30 | 90.36 | 79.88 | 90.30 |
| SAE variance explained | 0.831 | 0.798 | 0.840 | 0.806 | 0.839 | 0.809 |
| Dead features, held-out tokens | 0.1% | 0.0% | 0.2% | 0.0% | 0.3% | 0.0% |
| Selectivity, median | 0.588 | 0.563 | 0.553 | 0.562 | 0.581 | 0.564 |
| Class-specific features (sel > 0.5) | 73.0% | 70.1% | 66.0% | 67.6% | 73.1% | 69.1% |
| Purity of top-16 images, mean | 0.409 | 0.428 | 0.386 | 0.427 | 0.405 | 0.418 |
| Most-used: hurt a class by >= 1pp | 25% | 40% | 35% | 31% | 21% | 25% |
| Most-used: hurt a class by >= 5pp | 2% | 12% | 8% | 15% | 8% | 17% |
| Most-used: mean worst-class drop (pp) | -0.87 | -2.09 | -1.63 | -1.95 | -1.81 | -2.55 |
| Most-used: hurt class = preferred class | 50% | 100% | 59% | 93% | 70% | 100% |
| Random control: hurt a class by >= 1pp | 0% | 2% | 0% | 0% | 0% | 2% |
| Random control: mean worst-class drop (pp) | -0.14 | -0.19 | -0.16 | -0.10 | -0.08 | -0.10 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
