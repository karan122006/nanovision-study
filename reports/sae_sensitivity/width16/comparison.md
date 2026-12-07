# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 16x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 89.96 | 80.44 | 90.44 | 80.34 | 90.68 |
| SAE variance explained | 0.837 | 0.802 | 0.845 | 0.811 | 0.845 | 0.812 |
| Dead features, held-out tokens | 0.8% | 0.0% | 1.0% | 0.0% | 0.9% | 0.0% |
| Selectivity, median | 0.613 | 0.607 | 0.595 | 0.601 | 0.614 | 0.604 |
| Class-specific features (sel > 0.5) | 81.8% | 80.7% | 75.4% | 80.6% | 81.0% | 80.4% |
| Purity of top-16 images, mean | 0.382 | 0.403 | 0.366 | 0.399 | 0.375 | 0.392 |
| Most-used: hurt a class by >= 1pp | 33% | 31% | 19% | 25% | 23% | 31% |
| Most-used: hurt a class by >= 5pp | 4% | 12% | 4% | 15% | 8% | 15% |
| Most-used: mean worst-class drop (pp) | -1.04 | -1.78 | -1.15 | -1.88 | -2.85 | -2.64 |
| Most-used: hurt class = preferred class | 50% | 93% | 67% | 100% | 64% | 93% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.13 | -0.08 | -0.08 | -0.05 | -0.10 | -0.07 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
