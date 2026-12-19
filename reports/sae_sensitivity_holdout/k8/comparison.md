# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=8, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.12 | 90.04 | 78.86 | 90.34 | 79.26 | 90.66 |
| SAE variance explained | 0.758 | 0.728 | 0.770 | 0.739 | 0.771 | 0.741 |
| Dead features, held-out tokens | 2.7% | 0.5% | 3.8% | 0.8% | 2.8% | 1.0% |
| Selectivity, median | 0.665 | 0.680 | 0.634 | 0.675 | 0.663 | 0.682 |
| Class-specific features (sel > 0.5) | 87.4% | 90.3% | 84.9% | 91.1% | 87.5% | 90.3% |
| Purity of top-16 images, mean | 0.428 | 0.469 | 0.400 | 0.468 | 0.422 | 0.459 |
| Most-used: hurt a class by >= 1pp | 21% | 33% | 17% | 23% | 19% | 23% |
| Most-used: hurt a class by >= 5pp | 2% | 12% | 4% | 12% | 6% | 15% |
| Most-used: mean worst-class drop (pp) | -1.00 | -1.63 | -0.80 | -1.65 | -2.61 | -1.72 |
| Most-used: hurt class = preferred class | 60% | 100% | 88% | 91% | 56% | 100% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 4% | 0% | 4% | 0% |
| Random control: mean worst-class drop (pp) | -0.20 | -0.08 | -0.22 | -0.12 | -0.26 | -0.10 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
