# NanoVision upgrades: old vs new recipes

Every upgrade is **opt-in**. With no new flags, `train_vit.py` and
`train_clip.py` train exactly the original 2021-style models, and old
checkpoints load unchanged. Still from scratch, still only PyTorch +
NumPy + Pillow: no new dependencies.

## One-flag comparison

```bash
python prepare_data.py

# OLD: original ViT-Tiny recipe (measured: 83.68% top-1, MODEL_CARD.md)
python train_vit.py --recipe original --device cuda --checkpoint_dir checkpoints/old

# NEW: modern small-data recipe (SPT + LSA + GAP + sin-cos, strong augmentation)
python train_vit.py --recipe modern --device cuda --checkpoint_dir checkpoints/new

# NEW + Muon optimizer
python train_vit.py --recipe modern --optimizer muon --device cuda --checkpoint_dir checkpoints/muon

# Evaluate any of them
python evaluate.py --vit_ckpt checkpoints/new/vit_best.pt
```

| Run | Expected CIFAR-10 top-1 | Basis |
| --- | --- | --- |
| `--recipe original` | 83.7% | measured in this repo |
| `--recipe modern` | ~93.5–94.5% | Lee et al. 2021 report 93.58% (plain ViT + this augmentation) and 94.53% (+ SPT/LSA), 100 epochs |
| `--recipe modern --optimizer muon` | modern + a small gain (unmeasured) | Muon beats AdamW for ViTs under strong augmentation (arXiv:2605.24770) |
| `--recipe modern --preset cct_7_3x1 --max_epochs 300` | ~96.5% | Hassani et al. 2021 report 96.53% at 300 epochs |

The "expected" numbers are each paper's own tuned results, not runs of
this code. A reimplementation usually lands 0.5–1.5 points lower. Record
your own numbers in RESULTS.md once you have them.

**Compute:** use a GPU (`--device cuda`). Strong augmentation and LSA's
explicit attention make CPU epochs slow, and CCT's 256 tokens per image
take over 100 s per 1,000 images on a 2-core CPU.

## What `--recipe modern` changes

| Piece | Original | Modern | Source |
| --- | --- | --- | --- |
| Tokenizer | non-overlapping 4x4 patches | Shifted Patch Tokenization (`tokenizer="spt"`) | Lee et al. 2021, arXiv:2112.13492 |
| Attention | softmax(QK^T / sqrt(d)) | Locality Self-Attention: learnable temperature + no self-attention (`lsa=True`) | Lee et al. 2021 |
| Pooling | [CLS] token | global average pooling (`pool="gap"`) | Beyer et al. 2022, arXiv:2205.01580 |
| Positions | learned 1-D | fixed 2-D sin-cos (`pos_embed="sincos"`) | Beyer et al. 2022 |
| Stochastic depth | 0.0 | 0.1 | DeiT / CCT recipes |
| Image augmentation | crop, flip, colour jitter | crop, flip, RandAugment(2, 9), random erasing 0.25 (`aug="strong"`) | Lee et al. 2021; Wu 2025 |
| Batch mixing | Mixup 0.2 | Mixup 0.8 / CutMix 1.0, switched per batch, label smoothing 0.1 | DeiT / timm |
| Warmup | 5 epochs | 10 epochs | Lee et al. 2021 |

Same width and depth as `tiny` (6 layers, 6 heads, d=192): 2.72M params vs 2.69M.

Not implemented from the plan: repeated augmentation (needs a custom
sampler) and self-supervised pre-training (MAE/DINO on CIFAR, step 7).

## Individual flags (`train_vit.py`)

| Flag | Values | Notes |
| --- | --- | --- |
| `--recipe` | `original`, `modern` | Sets the preset and training config together |
| `--preset` | `tiny`, `small`, `base`, `tiny_modern`, `cct_7_3x1` | Overrides the recipe's preset |
| `--aug` | `standard`, `strong` | |
| `--mixup_alpha`, `--cutmix_alpha`, `--label_smoothing` | float | CutMix > 0 switches on the mix_batch path |
| `--warmup_epochs`, `--drop_path` | | |
| `--optimizer` | `adamw`, `muon` | Muon on transformer-block weights, AdamW elsewhere |
| `--muon_lr` | default 0.02 | Peak Muon lr; follows the same cosine schedule |

Architecture switches live on `ViTConfig` (`tokenizer`, `pool`,
`pos_embed`, `lsa`, `conv_layers`, `conv_kernel`) if you want to ablate
one piece at a time.

## Muon (`nanovision/training/muon.py`)

From-scratch implementation of Keller Jordan's Muon. Each 2-D weight
inside a transformer block gets a Nesterov momentum update that is
orthogonalised (all singular values set to ~1) with 5 Newton-Schulz
steps. The fused QKV matrix is orthogonalised per Q, K and V chunk.
Embeddings, tokenizer, head, norms and biases stay on AdamW. Weight decay
uses the AdamW lr for both, so weights shrink at the same rate.

## CLIP: SigLIP and LiT (`train_clip.py`)

```bash
# OLD: InfoNCE, trained from scratch (measured: 64.22% zero-shot, micro preset)
python train_clip.py --preset micro --max_epochs 15

# NEW 1: SigLIP sigmoid loss
python train_clip.py --preset micro --loss siglip --max_epochs 15

# NEW 2: LiT — lock the upgraded ViT, train only the text side, SigLIP loss
python train_vit.py --recipe modern --device cuda --checkpoint_dir checkpoints/new
python train_clip.py --lit_ckpt checkpoints/new/vit_best.pt --loss siglip \
    --multi_template --max_epochs 15 --device cuda
```

- `--loss siglip`: pairwise sigmoid loss with learnable temperature
  (init 10) and bias (init -10), per Zhai et al. 2023 (arXiv:2303.15343).
  Because every CIFAR-10 image of a class shares one caption, same-class
  pairs are treated as positives by default (`--no_class_aware` restores
  the diagonal-only target). The original InfoNCE loss marks those as
  negatives, which works against learning.
- `--lit_ckpt`: Locked-image Tuning (Zhai et al. 2022, arXiv:2111.07991).
  The image tower takes the checkpoint's architecture and weights, is
  frozen and kept in eval mode; only the text tower, both projection heads,
  temperature and bias train. Zero-shot accuracy should approach the
  locked ViT's own classification accuracy.
- `--optimizer muon` also works for CLIP (both towers' block weights).

Strict image-to-text retrieval recall will stay near random with any of
these: CIFAR-10 has only 10 distinct captions. Real retrieval numbers need
one caption per image (Flickr8k, COCO).

## Tests

`tests/test_upgrades.py` (42 tests) covers every new piece, including
that the default config still builds the original 2,693,578-parameter
model and that old config dicts load with original behaviour.

```bash
python -m pytest tests -q
```
