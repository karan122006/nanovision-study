# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 2.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 79.68 | 89.88 | 79.28 | 89.82 | 79.16 | 90.00 |
| SAE variance explained | 0.830 | 0.798 | 0.839 | 0.805 | 0.839 | 0.809 |
| Dead features, held-out tokens | 0.1% | 0.0% | 0.5% | 0.0% | 0.3% | 0.0% |
| Selectivity, median | 0.581 | 0.560 | 0.551 | 0.563 | 0.580 | 0.560 |
| Class-specific features (sel > 0.5) | 73.4% | 69.1% | 65.2% | 69.0% | 72.3% | 69.4% |
| Purity of top-16 images, mean | 0.417 | 0.428 | 0.387 | 0.431 | 0.405 | 0.422 |
| Most-used: hurt a class by >= 1pp | 29% | 31% | 19% | 23% | 23% | 27% |
| Most-used: hurt a class by >= 5pp | 2% | 12% | 4% | 15% | 8% | 17% |
| Most-used: mean worst-class drop (pp) | -0.95 | -2.05 | -1.60 | -2.04 | -1.84 | -2.38 |
| Most-used: hurt class = preferred class | 64% | 100% | 56% | 91% | 64% | 100% |
| Random control: hurt a class by >= 1pp | 0% | 2% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.13 | -0.11 | -0.13 | -0.13 | -0.13 | -0.06 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
