# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | arch_only_e010_s1 | arch_only_e020_s1 | arch_only_e030_s1 | arch_only_e040_s1 | arch_only_e050_s1 | arch_only_e060_s1 | arch_only_e070_s1 | arch_only_e080_s1 | arch_only_e090_s1 | arch_only_e100_s1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 63.22 | 74.34 | 80.16 | 83.00 | 85.82 | 86.94 | 88.52 | 89.84 | 90.48 | 90.66 |
| SAE variance explained | 0.926 | 0.896 | 0.875 | 0.860 | 0.840 | 0.832 | 0.820 | 0.813 | 0.808 | 0.807 |
| Dead features, held-out tokens | 11.8% | 3.1% | 1.0% | 0.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.639 | 0.600 | 0.596 | 0.576 | 0.566 | 0.566 | 0.569 | 0.562 | 0.558 | 0.564 |
| Class-specific features (sel > 0.5) | 77.0% | 73.8% | 72.5% | 69.2% | 68.2% | 68.7% | 68.3% | 68.5% | 67.5% | 68.3% |
| Purity of top-16 images, mean | 0.332 | 0.364 | 0.382 | 0.392 | 0.399 | 0.404 | 0.415 | 0.420 | 0.426 | 0.426 |
| Most-used: hurt a class by >= 1pp | 62% | 54% | 42% | 46% | 29% | 40% | 27% | 35% | 31% | 29% |
| Most-used: hurt a class by >= 5pp | 29% | 21% | 23% | 17% | 21% | 21% | 12% | 17% | 15% | 17% |
| Most-used: mean worst-class drop (pp) | -6.88 | -6.12 | -5.42 | -4.49 | -3.54 | -3.52 | -2.74 | -3.25 | -2.71 | -3.09 |
| Most-used: hurt class = preferred class | 67% | 73% | 80% | 86% | 93% | 95% | 92% | 94% | 100% | 93% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 2% | 2% | 0% | 0% | 0% | 0% | 0% | 2% |
| Random control: mean worst-class drop (pp) | -0.07 | -0.03 | -0.17 | -0.10 | -0.09 | -0.11 | -0.13 | -0.08 | -0.10 | -0.15 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
