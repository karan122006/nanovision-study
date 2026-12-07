# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 10000 test images. Seed 0.

| Metric | original_s42 | arch_only_s42 | original_s0 | arch_only_s0 | original_s1 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 54.60 | 68.71 | 53.66 | 68.32 | 54.05 | 67.05 |
| SAE variance explained | 0.790 | 0.638 | 0.795 | 0.634 | 0.788 | 0.637 |
| Dead features, held-out tokens | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.722 | 0.722 | 0.728 | 0.725 | 0.716 | 0.717 |
| Class-specific features (sel > 0.5) | 93.6% | 99.3% | 95.1% | 99.5% | 93.2% | 99.3% |
| Purity of top-16 images, mean | 0.214 | 0.268 | 0.216 | 0.268 | 0.218 | 0.266 |
| Most-used: hurt a class by >= 1pp | 100% | 100% | 100% | 100% | 100% | 100% |
| Most-used: hurt a class by >= 5pp | 10% | 6% | 6% | 8% | 8% | 10% |
| Most-used: mean worst-class drop (pp) | -2.85 | -2.88 | -2.69 | -2.46 | -3.25 | -2.31 |
| Most-used: hurt class = preferred class | 6% | 19% | 0% | 21% | 4% | 15% |
| Random control: hurt a class by >= 1pp | 83% | 96% | 88% | 79% | 73% | 88% |
| Random control: mean worst-class drop (pp) | -1.17 | -1.42 | -1.27 | -2.54 | -0.98 | -1.50 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
