# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | arch_only_e010_s1 | arch_only_e020_s1 | arch_only_e030_s1 | arch_only_e040_s1 | arch_only_e050_s1 | arch_only_e060_s1 | arch_only_e070_s1 | arch_only_e080_s1 | arch_only_e090_s1 | arch_only_e100_s1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 63.36 | 75.66 | 80.16 | 83.34 | 86.34 | 86.74 | 88.66 | 89.88 | 90.40 | 90.68 |
| SAE variance explained | 0.926 | 0.896 | 0.875 | 0.860 | 0.840 | 0.832 | 0.820 | 0.813 | 0.808 | 0.807 |
| Dead features, held-out tokens | 11.8% | 3.1% | 1.0% | 0.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.645 | 0.602 | 0.593 | 0.578 | 0.569 | 0.568 | 0.567 | 0.563 | 0.566 | 0.565 |
| Class-specific features (sel > 0.5) | 77.8% | 74.9% | 72.0% | 70.0% | 70.4% | 69.8% | 69.3% | 69.5% | 69.1% | 68.3% |
| Purity of top-16 images, mean | 0.330 | 0.362 | 0.382 | 0.392 | 0.396 | 0.410 | 0.419 | 0.418 | 0.424 | 0.426 |
| Most-used: hurt a class by >= 1pp | 65% | 52% | 38% | 42% | 40% | 40% | 27% | 29% | 29% | 25% |
| Most-used: hurt a class by >= 5pp | 27% | 21% | 23% | 17% | 21% | 21% | 15% | 17% | 15% | 17% |
| Most-used: mean worst-class drop (pp) | -6.54 | -6.17 | -5.28 | -4.32 | -3.72 | -3.41 | -2.72 | -3.15 | -2.70 | -3.04 |
| Most-used: hurt class = preferred class | 61% | 64% | 83% | 75% | 89% | 100% | 92% | 93% | 100% | 100% |
| Random control: hurt a class by >= 1pp | 2% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.22 | -0.02 | -0.08 | -0.06 | -0.06 | -0.08 | -0.09 | -0.10 | -0.07 | -0.09 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
