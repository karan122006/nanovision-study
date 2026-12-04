# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_s42 | original_s0 | original_s1 | orig_gap_s42 | orig_gap_s0 | orig_gap_s1 | orig_sincos_s42 | orig_sincos_s0 | orig_sincos_s1 | orig_sptlsa_s42 | orig_sptlsa_s0 | orig_sptlsa_s1 | orig_dp_s42 | orig_dp_s0 | orig_dp_s1 | arch_only_s42 | arch_only_s0 | arch_only_s1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 80.44 | 80.34 | 85.40 | 84.72 | 85.08 | 85.96 | 85.40 | 85.58 | 87.80 | 87.78 | 88.14 | 78.64 | 80.54 | 78.46 | 89.96 | 90.44 | 90.68 |
| SAE variance explained | 0.832 | 0.840 | 0.840 | 0.840 | 0.856 | 0.837 | 0.793 | 0.798 | 0.783 | 0.788 | 0.786 | 0.780 | 0.837 | 0.841 | 0.850 | 0.798 | 0.806 | 0.807 |
| Dead features, held-out tokens | 0.1% | 0.1% | 0.3% | 0.1% | 0.2% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.3% | 0.1% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.584 | 0.562 | 0.584 | 0.565 | 0.563 | 0.542 | 0.513 | 0.544 | 0.534 | 0.504 | 0.516 | 0.503 | 0.606 | 0.564 | 0.587 | 0.568 | 0.563 | 0.565 |
| Class-specific features (sel > 0.5) | 74.6% | 67.4% | 74.2% | 69.3% | 67.9% | 63.2% | 55.1% | 62.8% | 60.1% | 50.9% | 54.2% | 51.0% | 79.9% | 67.5% | 72.7% | 70.9% | 70.7% | 68.3% |
| Purity of top-16 images, mean | 0.414 | 0.392 | 0.407 | 0.415 | 0.405 | 0.402 | 0.406 | 0.416 | 0.409 | 0.397 | 0.401 | 0.390 | 0.415 | 0.394 | 0.397 | 0.431 | 0.428 | 0.426 |
| Most-used: hurt a class by >= 1pp | 31% | 25% | 25% | 56% | 48% | 42% | 23% | 23% | 25% | 19% | 23% | 21% | 15% | 23% | 21% | 35% | 29% | 25% |
| Most-used: hurt a class by >= 5pp | 0% | 4% | 8% | 6% | 6% | 0% | 6% | 6% | 6% | 10% | 2% | 6% | 8% | 8% | 8% | 12% | 12% | 17% |
| Most-used: mean worst-class drop (pp) | -0.89 | -1.10 | -2.35 | -1.56 | -1.71 | -1.02 | -1.13 | -1.36 | -1.27 | -1.93 | -1.32 | -2.34 | -2.36 | -2.56 | -2.53 | -2.09 | -1.96 | -3.04 |
| Most-used: hurt class = preferred class | 33% | 58% | 42% | 44% | 35% | 30% | 64% | 64% | 67% | 67% | 64% | 60% | 71% | 82% | 70% | 94% | 79% | 100% |
| Random control: hurt a class by >= 1pp | 4% | 2% | 0% | 6% | 0% | 6% | 6% | 0% | 0% | 0% | 0% | 0% | 2% | 2% | 0% | 0% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.25 | -0.32 | -0.14 | -0.28 | -0.18 | -0.26 | -0.31 | -0.14 | -0.12 | -0.13 | -0.10 | -0.11 | -0.17 | -0.08 | -0.10 | -0.06 | -0.09 | -0.09 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
