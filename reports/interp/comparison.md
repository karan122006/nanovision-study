# SAE interpretability comparison

Block 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | muon | adamw | adamw250 | arch_only | original |
| --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 94.50 | 91.18 | 94.94 | 89.96 | 80.34 |
| SAE variance explained | 0.846 | 0.852 | 0.816 | 0.798 | 0.832 |
| Dead features, held-out tokens | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% |
| Selectivity, median | 0.586 | 0.584 | 0.559 | 0.568 | 0.584 |
| Class-specific features (sel > 0.5) | 76.8% | 74.9% | 68.8% | 70.9% | 74.6% |
| Purity of top-16 images, mean | 0.454 | 0.426 | 0.444 | 0.431 | 0.414 |
| Most-used: hurt a class by >= 1pp | 31% | 42% | 31% | 35% | 31% |
| Most-used: hurt a class by >= 5pp | 8% | 15% | 6% | 12% | 0% |
| Most-used: mean worst-class drop (pp) | -1.78 | -2.41 | -1.41 | -2.09 | -0.89 |
| Most-used: hurt class = preferred class | 93% | 100% | 93% | 94% | 33% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 0% | 0% | 4% |
| Random control: mean worst-class drop (pp) | -0.06 | -0.12 | -0.08 | -0.06 | -0.25 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
