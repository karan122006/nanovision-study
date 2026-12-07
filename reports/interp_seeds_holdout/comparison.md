# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; features labelled and selected on 5000 test images and ablations measured on the other 5000 (--holdout). Seed 0.

| Metric | orig_sincos_s42 | orig_sincos_s0 | orig_sincos_s1 | orig_gap_s42 | orig_gap_s0 | orig_gap_s1 | orig_sptlsa_s42 | orig_sptlsa_s0 | orig_sptlsa_s1 | arch_only_s42 | arch_only_s0 | arch_only_s1 | original_s42 | original_s0 | original_s1 | orig_dp_s42 | orig_dp_s0 | orig_dp_s1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 85.36 | 84.26 | 84.90 | 84.08 | 84.12 | 84.34 | 87.46 | 87.30 | 87.36 | 90.04 | 90.34 | 90.66 | 79.12 | 78.86 | 79.26 | 77.40 | 79.58 | 77.32 |
| SAE variance explained | 0.793 | 0.799 | 0.782 | 0.838 | 0.856 | 0.837 | 0.786 | 0.785 | 0.779 | 0.798 | 0.805 | 0.807 | 0.831 | 0.839 | 0.840 | 0.837 | 0.840 | 0.849 |
| Dead features, held-out tokens | 0.0% | 0.1% | 0.0% | 0.1% | 0.1% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.5% | 0.3% | 0.3% | 0.2% | 0.3% |
| Selectivity, median | 0.521 | 0.543 | 0.528 | 0.565 | 0.564 | 0.541 | 0.500 | 0.505 | 0.500 | 0.563 | 0.571 | 0.564 | 0.586 | 0.552 | 0.580 | 0.601 | 0.559 | 0.582 |
| Class-specific features (sel > 0.5) | 56.2% | 63.2% | 58.8% | 67.9% | 67.1% | 62.1% | 50.1% | 51.3% | 50.3% | 68.6% | 70.2% | 68.3% | 73.5% | 66.3% | 73.4% | 78.4% | 66.1% | 71.7% |
| Purity of top-16 images, mean | 0.406 | 0.416 | 0.407 | 0.409 | 0.398 | 0.397 | 0.391 | 0.399 | 0.389 | 0.434 | 0.432 | 0.426 | 0.408 | 0.392 | 0.401 | 0.411 | 0.394 | 0.391 |
| Most-used: hurt a class by >= 1pp | 25% | 25% | 21% | 33% | 54% | 38% | 17% | 21% | 10% | 38% | 33% | 29% | 25% | 33% | 35% | 17% | 17% | 23% |
| Most-used: hurt a class by >= 5pp | 6% | 6% | 6% | 4% | 6% | 0% | 8% | 6% | 4% | 17% | 10% | 17% | 2% | 0% | 8% | 6% | 10% | 6% |
| Most-used: mean worst-class drop (pp) | -1.15 | -1.34 | -1.34 | -1.23 | -1.64 | -0.94 | -1.64 | -1.81 | -1.73 | -2.31 | -1.82 | -3.09 | -0.86 | -1.00 | -2.50 | -1.99 | -2.70 | -2.22 |
| Most-used: hurt class = preferred class | 50% | 50% | 60% | 56% | 38% | 44% | 75% | 80% | 80% | 89% | 81% | 93% | 50% | 38% | 35% | 75% | 75% | 91% |
| Random control: hurt a class by >= 1pp | 4% | 0% | 0% | 0% | 0% | 2% | 0% | 0% | 0% | 2% | 0% | 2% | 0% | 2% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.30 | -0.12 | -0.10 | -0.17 | -0.15 | -0.17 | -0.08 | -0.14 | -0.08 | -0.21 | -0.11 | -0.15 | -0.14 | -0.21 | -0.11 | -0.12 | -0.08 | -0.12 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
