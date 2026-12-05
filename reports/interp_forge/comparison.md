# SAE interpretability comparison

Block 4, 4, 4, 4, 4 output (0-indexed, of 6, 6, 6, 6, 6 blocks), TopK SAE with 8x expansion, k=16, trained on 8000 train images x 32 tokens; statistics and ablations on 5000 test images. Seed 0.

| Metric | muon_m095 | muon_m080 | muon_m090 | muon_eps1e7 | muon_forge |
| --- | --- | --- | --- | --- | --- |
| Clean accuracy on eval images (%) | 94.50 | 94.74 | 94.62 | 94.06 | 94.64 |
| SAE variance explained | 0.846 | 0.855 | 0.846 | 0.840 | 0.853 |
| Dead features, held-out tokens | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Selectivity, median | 0.586 | 0.581 | 0.582 | 0.591 | 0.587 |
| Class-specific features (sel > 0.5) | 76.8% | 74.9% | 75.5% | 76.3% | 76.4% |
| Purity of top-16 images, mean | 0.454 | 0.453 | 0.456 | 0.454 | 0.457 |
| Most-used: hurt a class by >= 1pp | 31% | 29% | 23% | 29% | 31% |
| Most-used: hurt a class by >= 5pp | 8% | 6% | 4% | 10% | 4% |
| Most-used: mean worst-class drop (pp) | -1.78 | -1.66 | -1.20 | -1.66 | -1.42 |
| Most-used: hurt class = preferred class | 93% | 100% | 100% | 100% | 100% |
| Random control: hurt a class by >= 1pp | 0% | 0% | 0% | 2% | 0% |
| Random control: mean worst-class drop (pp) | -0.06 | -0.02 | -0.04 | -0.08 | -0.03 |

How to read it: features are not aligned across models, so compare distributions, not feature ids. A model whose features are both more class-specific and more causally used (ablation hurts their preferred class, well above the random control) has a more interpretable, more modular representation at this layer. Single seed: treat differences of a few points as noise until repeated with --seed.

Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.
