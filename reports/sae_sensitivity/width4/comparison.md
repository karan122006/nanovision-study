# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 4x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.826 | 0.790 | 0.833 | 0.799 | 0.833 | 0.800 |
| Dead features, held-out tokens | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.547 | 0.516 | 0.507 | 0.514 | 0.541 | 0.516 |
| Class-specific features (sel > 0.5) | 63.5% | 53.9% | 51.4% | 54.3% | 61.6% | 53.8% |
| Purity of top-16 images, mean | 0.436 | 0.474 | 0.415 | 0.480 | 0.448 | 0.465 |
| Most-used: hurt a class by >= 1pp | 31% | 35% | 33% | 35% | 29% | 29% |
| Most-used: hurt a class by >= 5pp | 2% | 12% | 4% | 15% | 2% | 15% |
| Most-used: mean worst-class drop (pp) | -1.35 | -1.94 | -1.46 | -2.30 | -1.05 | -2.29 |
| Most-used: hurt class = preferred class | 53% | 100% | 69% | 82% | 43% | 93% |
| Random control: hurt a class by >= 1pp | 10% | 0% | 0% | 0% | 10% | 4% |
| Random control: mean worst-class drop (pp) | -0.40 | -0.18 | -0.22 | -0.17 | -0.48 | -0.23 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
