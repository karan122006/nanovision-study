# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original_e010_s42 | original_e020_s42 | original_e030_s42 | original_e040_s42 | original_e050_s42 | original_e060_s42 | original_e070_s42 | original_e080_s42 | original_e090_s42 | original_e100_s42 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 53.78 | 62.30 | 64.92 | 69.92 | 72.70 | 75.06 | 76.96 | 79.02 | 79.20 | 79.98 |
| SAE variance explained | 0.955 | 0.931 | 0.914 | 0.892 | 0.875 | 0.862 | 0.848 | 0.838 | 0.833 | 0.831 |
| Dead features, held-out tokens | 35.5% | 17.8% | 12.2% | 5.8% | 2.7% | 1.3% | 0.7% | 0.4% | 0.2% | 0.1% |
| Selectivity, median | 0.700 | 0.685 | 0.657 | 0.630 | 0.620 | 0.607 | 0.597 | 0.590 | 0.586 | 0.587 |
| Class-specific features (sel > 0.5) | 87.6% | 85.5% | 85.1% | 82.2% | 80.2% | 79.2% | 76.3% | 74.6% | 75.5% | 74.3% |
| Purity of top-16 images, mean | 0.314 | 0.340 | 0.357 | 0.377 | 0.394 | 0.407 | 0.409 | 0.409 | 0.412 | 0.413 |
| Most-used: hurt a class by >= 1pp | 65% | 71% | 50% | 40% | 27% | 29% | 29% | 25% | 19% | 21% |
| Most-used: hurt a class by >= 5pp | 23% | 17% | 12% | 4% | 10% | 6% | 0% | 4% | 2% | 0% |
| Most-used: mean worst-class drop (pp) | -4.37 | -2.98 | -2.44 | -1.40 | -1.49 | -1.14 | -0.76 | -0.83 | -0.78 | -0.77 |
| Most-used: hurt class = preferred class | 48% | 59% | 29% | 32% | 69% | 71% | 29% | 58% | 78% | 70% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 4% | 4% | 4% | 2% | 2% | 6% | 0% | 0% |
| Random control: mean worst-class drop (pp) | 0.00 | -0.06 | -0.26 | -0.16 | -0.23 | -0.19 | -0.18 | -0.26 | -0.13 | -0.12 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
