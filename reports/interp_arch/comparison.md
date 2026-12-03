# SAE interpretability comparison

Block 4, 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | original | orig+dp | orig+gap | orig+sincos | orig+spt_lsa | arch_only |
| --- | --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 80.34 | 78.64 | 85.40 | 85.96 | 87.80 | 89.96 |
| SAE variance explained | 0.832 | 0.837 | 0.840 | 0.793 | 0.788 | 0.798 |
| Dead features, held-out tokens | 0.1% | 0.1% | 0.1% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.584 | 0.606 | 0.565 | 0.513 | 0.504 | 0.568 |
| Class-specific features (sel > 0.5) | 74.6% | 79.9% | 69.3% | 55.1% | 50.9% | 70.9% |
| Purity of top-16 images, mean | 0.414 | 0.415 | 0.415 | 0.406 | 0.397 | 0.431 |
| Most-used: hurt a class by >= 1pp | 31% | 15% | 56% | 23% | 19% | 35% |
| Most-used: hurt a class by >= 5pp | 0% | 8% | 6% | 6% | 10% | 12% |
| Most-used: mean worst-class drop (pp) | -0.89 | -2.36 | -1.56 | -1.13 | -1.93 | -2.09 |
| Most-used: hurt class = preferred class | 33% | 71% | 44% | 64% | 67% | 94% |
| Random control: hurt a class by >= 1pp | 4% | 2% | 6% | 6% | 0% | 0% |
| Random control: mean worst-class drop (pp) | -0.25 | -0.17 | -0.28 | -0.31 | -0.13 | -0.06 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
