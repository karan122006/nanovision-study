# Interpretability + robustness study

**Question:** does a 2026 training recipe (strong augmentation, SPT + LSA,
Muon) change *what* a small ViT learns, not just how accurate it is? Two
lenses, both from scratch (PyTorch + NumPy + Pillow only):

1. **Sparse-autoencoder features** (`interp_sae.py`). A TopK SAE
   (Gao et al., 2024) decomposes one block's residual stream into sparse
   features. Per model: how much variance a sparse dictionary explains, how
   class-specific the features are, and whether they are *causally used*:
   zeroing a feature in the residual stream should hurt accuracy, mostly on
   the class it prefers, and much more than zeroing random features.
2. **Robustness and calibration** (`evaluate_robustness.py`). Accuracy
   under 6 CIFAR-10-C-style corruptions x 5 severities, expected
   calibration error, NLL, reliability diagrams; mean ± std across seeds.

## Protocol (one GPU day)

```powershell
# 0. Data
python prepare_data.py

# 1. Train (unattended). Same recipe, only the optimizer differs.
python train_vit.py --recipe modern --optimizer muon  --amp --num_workers 6 --device cuda --seed 0 --checkpoint_dir checkpoints/muon_s0
python train_vit.py --recipe modern --optimizer adamw --amp --num_workers 6 --device cuda --seed 0 --checkpoint_dir checkpoints/adamw_s0
# Optional reference: the 2021 recipe
python train_vit.py --recipe original --amp --num_workers 6 --device cuda --seed 0 --checkpoint_dir checkpoints/original_s0
# If time allows, repeat with --seed 1 (and 2) for error bars.

# 2. SAE study (minutes on a GPU)
python interp_sae.py --ckpt checkpoints/muon_s0/vit_best.pt checkpoints/adamw_s0/vit_best.pt checkpoints/original_s0/vit_best.pt `
                     --labels muon adamw original --device cuda
# Repeat with --seed 1 --out_dir reports/interp_seed1 to check the SAE itself is stable.

# 3. Robustness + calibration
python evaluate_robustness.py --ckpt checkpoints/muon_s0/vit_best.pt checkpoints/adamw_s0/vit_best.pt checkpoints/original_s0/vit_best.pt `
                              --labels muon adamw original --device cuda
```

Outputs: `reports/interp/comparison.md` (+ per-model `metrics.json`,
`ablations.csv`, `grid_most_used.png`, `grid_most_selective.png`) and
`reports/robustness/robustness.md` (+ `robustness.json`,
`reliability_<label>.png`).

## What the numbers mean

| Metric | Reading |
| --- | --- |
| SAE variance explained | Share of the layer's activation variance the sparse code reconstructs (k features per token). Higher = representation is closer to a sum of a few directions. |
| Selectivity | Per feature: (top-class mean - other-class mean) / top-class mean, image activation = max over tokens. 1 = fires only on one class. |
| Purity of top-16 | Share of a feature's 16 strongest images that share a label. Chance is ~0.1–0.25. |
| Ablation hurts a class by >= 1pp | Causal use: share of the most-used features whose removal lowers some class's accuracy by at least 1 point. Compare to the random-feature control. |
| Hurt class = preferred class | Of features with a causal effect, how often the hurt class is the one the feature is selective for. High = features mean what their top images suggest. |
| Relative robustness | Mean corrupted accuracy / clean accuracy. Separates "more accurate" from "degrades more gracefully". |
| ECE | Gap between confidence and accuracy (15 bins). Heavy Mixup/CutMix often lowers confidence; check whether it over-corrects. |

## Caveats to state in any write-up

- One dataset (CIFAR-10), one layer by default (`--layer -2`), small models.
  Check another layer before generalising.
- SAE features are not aligned across models: compare distributions.
- Differences of a few points from one seed are noise until repeated.
  Ablation effects are paired (same images), so they are less noisy than
  accuracy differences between models, but the SAE fit itself varies by seed.
- Corruptions are regenerated, not the official CIFAR-10-C files; compare
  models with each other, not with published CIFAR-10-C numbers.
- The original-recipe model differs in more than the optimizer (architecture,
  augmentation), so muon vs adamw is the clean comparison; original is context.
