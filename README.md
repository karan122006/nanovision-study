# NanoVision study: what changes inside a small ViT?

[![CI](https://github.com/karan122006/nanovision-study/actions/workflows/ci.yml/badge.svg)](https://github.com/karan122006/nanovision-study/actions/workflows/ci.yml)

**Changing a Vision Transformer's architecture, not its training recipe, is what makes its internal
features causally faithful.** In a 2.7M-parameter ViT trained from scratch on CIFAR-10, a sparse
autoencoder's most-used features hurt their own class when removed **88%** of the time with a modern
architecture, against **40%** for the original, with the same data, augmentation and optimizer
(3 seeds each; features selected and tested on disjoint halves of the test set, final-epoch
checkpoints). It replicates on CIFAR-100; of four changes tested in a full factorial, two (Shifted Patch Tokenization with Locality Self-Attention, and drop-path) account for most of it, and in a planted-shortcut audit the modern model can be fixed by removing a handful of features while the original can't.

![Faithfulness by architecture change](docs/img/faithfulness.png)

**Try it:** `python build_demo.py && python demo/app.py` opens a demo that runs this test live on
any image: for each of the two models, the features behind its prediction, where on the image they
fire, and what happens to the prediction when each one is removed.

## Results

| Finding | Evidence |
| --- | --- |
| **Architecture drives accuracy and makes SAE features causally faithful.** | SPT + LSA, average pooling, sin-cos positions and drop-path take top-1 from 79.71 ± 0.11% to 90.34 ± 0.06% (3 seeds). Faithful features: 88% (42/48) vs 40% (18/45), held out. |
| **Faithful features make the model fixable.** | With a planted shortcut (a 4×4 colour patch on 95% of one class's training images), both SAEs contain a perfect detector feature, but removing the top 4 ranked features cuts the modern model's shortcut success from 76% to 16% (below 5% in 2 of 3 seeds), while the original stays at 92%; 16 features remove it entirely from the modern model and leave a third of it in the original. Measured by probability instead (no ceiling at 100%), 4 features remove 69% of the modern model's shortcut against 26% of the original's. Clean accuracy moves by under 0.6 points; random features do nothing ([`audit_shortcut.py`](audit_shortcut.py), 3 seeds). |
| **It holds across SAE settings, in the middle of the network.** | At block 4 the gap is 31–48 points for every SAE sparsity, width and seed tried (held out). By depth it appears at blocks 3–4 (block 3: 84% vs 40%; blocks 0–2 show none); both models are faithful at the last block, so the modern architecture forms class-faithful features earlier ([`scripts/run_sae_sensitivity.ps1`](scripts/run_sae_sensitivity.ps1)). |
| **It replicates on CIFAR-100.** | With a class-count-independent measure (where a feature's own class ranks among all classes hurt by removing it; 0 = most hurt, 0.5 = chance): modern 0.35 vs original 0.45 on CIFAR-100, 0.23 vs 0.35 on CIFAR-10 (3 seeds each, held out, [`faithfulness_classfree.py`](faithfulness_classfree.py)). The modern model is also 14 points more accurate (68.0% vs 54.1%) and calibrated out of the box (ECE 2.3% vs 8.4%). |
| **It isn't just accuracy.** | At matched accuracy (~79–80%), the modern model's features are 77% faithful (epoch 30) vs 40% for the original (epoch 100); the original never exceeds 69% at any epoch. Drop-path raises faithfulness by 19 points while leaving accuracy flat (held out; [`plot_faithfulness_over_training.py`](plot_faithfulness_over_training.py), [`analyze_factorial.py`](analyze_factorial.py)). |
| **Two changes do most of the work, and they overlap.** | Full 2⁴ factorial (48 runs, held out): SPT + LSA +21 points and drop-path +19 (each alone reaches ~80%), sin-cos +8, average pooling no effect. The two big effects interact negatively (−9): they push toward the same representation and saturate at 91–94% together ([`analyze_factorial.py`](analyze_factorial.py)). |
| **The difference shows on single images too.** | On 200 test images (seed-42 models), 80% of each image's six most active features are faithful in the modern model vs 57% in the original, and removing one lowers its class's probability 5× more (3.3 vs 0.6 points). Computed by `build_demo.py`. |
| **Strong augmentation drives robustness and makes models underconfident.** | +10.5 points under Gaussian noise at equal epochs; ECE rises from ~2% to ~17%; one fitted temperature brings it back to ~1%. |
| **Muon's advantage over AdamW is compute.** | Muon wins at equal epochs (94.31% vs 91.09%); AdamW wins at equal wall-clock time (95.07%). Lowering Muon momentum to 0.90 (as in MiniMax's Forge V2) adds ~0.3 points, within seed noise. |
| **For one-image requests, int8 on a CPU beats the GPU.** | ONNX Runtime int8: 2.5 ms p50, 3.6× smaller, −0.11 points. RTX 4050 bf16: 7,283 img/s for batches. |

All faithfulness numbers are held out: features are labelled and selected on one half of the test set, ablations measured on the other ([`scripts/run_holdout_check.ps1`](scripts/run_holdout_check.ps1)). Method, protocol and caveats: [`docs/INTERP_EVALS.md`](docs/INTERP_EVALS.md). All reports: [`reports/`](reports/).

## What's in this repository

All from scratch in PyTorch, NumPy and Pillow (no torchvision, no timm):

- **Models and training:** ViT and CLIP, with an opt-in modern recipe (Shifted Patch Tokenization, Locality Self-Attention, average/sequence pooling, 2-D sin-cos positions, CCT tokenizer, RandAugment, CutMix, random erasing), the Muon optimizer, SigLIP, LiT and knowledge distillation. See [`docs/UPGRADES.md`](docs/UPGRADES.md).
- **Interpretability:** TopK sparse autoencoders on the residual stream with causal feature ablations ([`interp_sae.py`](interp_sae.py), [`nanovision/interp/`](nanovision/interp/)), pooled across seeds with Wilson intervals ([`aggregate_interp.py`](aggregate_interp.py)).
- **Robustness and calibration:** CIFAR-10-C-style corruptions, ECE, reliability diagrams and temperature scaling ([`evaluate_robustness.py`](evaluate_robustness.py)).
- **Reproducibility:** one YAML config per experiment ([`configs/`](configs/)), checked by a test against the settings stored in each trained checkpoint; every run records its arguments, git commit and metrics; checkpoints are written atomically and runs resume after interruption.
- **Deployment:** ONNX/TorchScript export with parity checks, int8 quantization, a latency benchmark, a FastAPI service with a Dockerfile, and a load tester (below).
- **Engineering:** 290 tests and ruff lint in GitHub Actions on Python 3.10 and 3.12.

## Reproduce

```powershell
python prepare_data.py                                         # CIFAR-10, MD5-checked
python train_vit.py --config configs/vit/original.yaml         # any file in configs/vit
powershell -ExecutionPolicy Bypass -File scripts\run_seeds.ps1  # the 3-seed architecture study
python aggregate_interp.py reports/interp_seeds                 # the headline table
```

> **Credits.** The base implementation is **NanoVision by Zayaan** (MIT licence, see
> [`LICENSE`](LICENSE)): the original ViT and CLIP models, training loop and data pipeline.
> This fork by Karan adds the study, the interpretability and robustness tooling, the
> deployment path and the engineering around them. An earlier audit of the base code is
> in [`AUDIT.md`](AUDIT.md); the original results are in [`RESULTS.md`](RESULTS.md) and
> [`MODEL_CARD.md`](MODEL_CARD.md).

## Deploy: export, quantize, serve

```powershell
# 1. Export to ONNX fp32, ONNX int8 and TorchScript; fails if any export drifts from PyTorch
python export_model.py --ckpt checkpoints/muon_m090_s42/vit_best.pt --out_dir exports/muon_m090

# 2. Accuracy, size and p50/p95/p99 latency of every format (add --cuda for the GPU)
python benchmark_inference.py --export_dir exports/muon_m090 --ckpt checkpoints/muon_m090_s42/vit_best.pt --cuda

# 3. Serve the int8 model (ONNX Runtime + FastAPI, no PyTorch) and load-test it
docker build -t nanovision --build-arg MODEL_DIR=exports/muon_m090 .
docker run --rm -p 8000:8000 nanovision
curl -F "files=@cat.png" http://localhost:8000/predict
python load_test.py --url http://localhost:8000 --requests 2000 --concurrency 1 8
```

- **Preprocessing lives inside the exported graph.** The model takes raw `uint8` RGB images and normalises them itself, so a client can't send the wrong mean/std or channel order.
- **Parity is checked, not assumed.** fp32 exports must match PyTorch within 1e-3 on 1,000 real test images with identical predictions; int8 must agree with fp32 on at least 99% of them. CI runs the same checks on small models.
- **Measured on the modern ViT (muon_m090_s42), laptop with RTX 4050, 10,000 test images** (full table: `reports/deploy/benchmark.md`):

  | Format | Device | Size | Accuracy | p50 | p95 | Throughput (batch 64) |
  |---|---|---|---|---|---|---|
  | PyTorch eager fp32 | CPU | 10.4 MB | 94.65% | 13.4 ms | 34.4 ms | 240 img/s |
  | ONNX Runtime fp32 | CPU | 10.5 MB | 94.65% | 3.7 ms | 6.3 ms | 280 img/s |
  | **ONNX Runtime int8** | CPU | **2.9 MB** | 94.54% | **2.5 ms** | **4.4 ms** | 546 img/s |
  | PyTorch fp32 | RTX 4050 | 10.4 MB | 94.65% | 6.9 ms | 11.2 ms | 5,290 img/s |
  | PyTorch bf16 | RTX 4050 | 10.4 MB | 94.64% | 10.6 ms | 14.4 ms | **7,283 img/s** |

  int8 on CPU gives the lowest single-image latency (5.3× faster than PyTorch eager, ahead of the GPU at batch size 1) for 0.11 points of accuracy; the GPU in bf16 is the choice for batch jobs.
- The service exposes `/predict` (multipart images, any size, top-k probabilities), `/health` and `/metrics` (request count, model-time p50/p95/p99).

---

# Base implementation (NanoVision by Zayaan)

The sections below document the original codebase this study builds on.

## Architecture

### Vision Transformer (ViT)

```
Image (3, 32, 32)
    -> PatchEmbedding  Conv2d(3, d, P, P)     (B, 64, d)
    -> prepend [CLS]                           (B, 65, d)
    -> + pos_embed (learnable)                 (B, 65, d)
    -> N x Block [ Pre-LN -> FlashAttn -> Pre-LN -> MLP -> DropPath ]
    -> LayerNorm
    -> [CLS] token                             (B, d)
    -> Linear head                             (B, 10)
```

Key design choices:
- **Patch size 4** for 32x32 input → 64 patches (vs. patch 16 for ImageNet 224x224)
- **Pre-LayerNorm** throughout (more stable than post-LN at depth)
- **Flash Attention** via `F.scaled_dot_product_attention` with `is_causal=False`
- **Stochastic depth** (DropPath) linearly increasing from 0 to `drop_path` across layers
- **No causal masking** — all patches attend to all other patches
- **Mixup** data augmentation with KL divergence loss for soft-label training

Model presets (patch=4, img=32):

| Preset | d_model | Layers | Heads | Params |
|--------|---------|--------|-------|--------|
| tiny   | 192     | 6      | 6     | 2.69M  |
| small  | 384     | 8      | 6     | 14.2M  |
| base   | 768     | 12     | 12    | 85.2M  |

### CLIP (Contrastive Language-Image Pre-training)

```
Image  (B, 3, 32, 32)  ->  ViT.forward_features()  ->  Linear  ->  L2-norm  -> (B, embed_dim)
                                                                                      |
                                                         symmetric InfoNCE loss       |
                                                         (N x N similarity matrix)    |
                                                                                      |
Text   (B, T)          ->  TextEncoder (bidirectional) ->  Linear  ->  L2-norm  -> (B, embed_dim)
```

**Text encoder**: Bidirectional transformer with byte-level tokenizer.
- Vocabulary: 131 tokens — all 128 ASCII bytes + `[PAD]=128`, `[SOT]=129`, `[EOT]=130`
- Representation: `[EOT]` token embedding (following the original CLIP paper)
- No `<unk>` token needed — all characters map to their byte value

**InfoNCE loss** (symmetric):
```
S[i,j] = img_feats[i] · text_feats[j]    (NxN cosine similarity)
logits  = S * exp(log_temp)              (learnable temperature, clamped to [0, log(100)])
loss    = 0.5 * ( CE(logits_rows, diag) + CE(logits_cols, diag) )
```

**Zero-shot classification**: Encode `"a photo of a {class}"` for each CIFAR-10 class, then assign each image to the class with highest cosine similarity. This exact fixed template is used (not tuned against test accuracy — see `AUDIT.md` §3, item 6).

**Cross-modal retrieval**: Build a brute-force embedding index. Given a text query, return the top-K most similar images (exact cosine similarity, O(N·d)). Recall@K is reported in TWO conventions: strict (query `i`'s only correct answer is gallery item `i`) and **class-aware** (any top-K item sharing the query's class counts as a hit). Strict recall is the standard metric when every caption is unique; NanoVision's captions are one template per CIFAR-10 class, so many gallery items legitimately share an identical caption, and class-aware recall is the metric that actually reflects retrieval quality here — see `AUDIT.md` §3, item 7 for the measured gap between the two.

---

## Project Structure

```
vision-from-scratch/
├── nanovision/
│   ├── model/
│   │   ├── config.py          # ViTConfig, TextEncoderConfig, CLIPConfig (tiny/micro), TrainConfig
│   │   ├── vit.py             # PatchEmbedding, SelfAttention, Block, ViT
│   │   ├── text_encoder.py    # ByteTokenizer, TextEncoder
│   │   ├── clip.py            # ProjectionHead, CLIP (encode_image, encode_text, InfoNCE)
│   │   └── cnn.py             # BaselineCNN — ResNet9-style CNN, comparison baseline only
│   ├── data/
│   │   ├── augmentation.py    # PIL/NumPy transforms: RandomCrop, ColorJitter, Mixup, Normalize
│   │   └── dataset.py         # load_cifar10, CIFAR10Dataset, CIFAR10CLIPDataset
│   ├── training/
│   │   ├── scheduler.py       # cosine LR with linear warmup
│   │   └── trainer.py         # ViTTrainer (Mixup + label smoothing), CLIPTrainer (InfoNCE + retrieval eval)
│   ├── retrieval/
│   │   └── index.py           # EmbeddingIndex (build, query_text, query_image, recall@K, save/load)
│   └── utils/
│       ├── checkpoint.py      # save/load checkpoints (self-describing .pt files)
│       ├── metrics.py         # accuracy (top-K), retrieval_recall (+class-aware), mAP, confusion_matrix
│       └── seed.py            # set_seed() — reproducibility (random/numpy/torch, optional determinism)
├── scripts/
│   └── classify_tests.py      # Reproducibly classifies every test as shape-only/numeric/structural
├── tests/
│   ├── test_vit.py            # ViT: shapes, attention, DropPath, gradcheck, init, optimizer
│   ├── test_clip.py           # CLIP: tokenizer, encoder, InfoNCE closed-form, gradcheck, presets
│   ├── test_retrieval.py      # index build/query, recall@K, save/load, metrics
│   ├── test_augmentation.py   # RandomCrop reflect-padding correctness, Mixup per-sample lambda, hue shift
│   └── test_cnn.py            # baseline CNN shapes/gradients/optimizer
├── prepare_data.py            # Download + verify CIFAR-10
├── train_vit.py               # ViT training entry point
├── train_clip.py              # CLIP training entry point (--preset tiny|micro)
├── train_baseline_cnn.py      # CNN baseline training entry point (comparison only)
├── evaluate.py                # Full evaluation (accuracy + retrieval metrics, strict + class-aware)
├── retrieve.py                # Interactive retrieval demo
├── AUDIT.md                   # Correctness / evaluation-integrity audit findings
├── MODEL_CARD.md               # Architecture, dataset, augmentation, epochs, baseline comparison
├── RESULTS.md                  # Every reported number + the exact command that reproduces it
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download CIFAR-10

```bash
python prepare_data.py
```

### 3. Train ViT

```bash
# Tiny preset — ~2h on CPU, ~15 min on GPU
python train_vit.py

# GPU with larger batch
python train_vit.py --device cuda --batch_size 256

# Override hyperparameters
python train_vit.py --max_epochs 50 --max_lr 3e-4 --dropout 0.1

# Resume from checkpoint
python train_vit.py --resume checkpoints/vit_best.pt
```

### 4. Train CLIP

```bash
# Tiny preset (reference architecture) — GPU recommended; ~28 min/epoch on CPU
python train_clip.py --preset tiny --device cuda

# Micro preset — trains to completion in well under 2h on CPU-only hardware
python train_clip.py --preset micro --max_epochs 15

# Multi-template prompts for stronger embeddings (training-time caption augmentation only)
python train_clip.py --multi_template

# Override epochs / batch size
python train_clip.py --max_epochs 30 --batch_size 128
```

### 4b. Train the CNN baseline (comparison only, not part of the core architecture)

```bash
python train_baseline_cnn.py --widths 32 64 128 256 --max_epochs 12
```

### 5. Evaluate

```bash
# ViT: top-1/top-5 accuracy + per-class breakdown
python evaluate.py --vit_ckpt checkpoints/vit_best.pt

# CLIP: zero-shot accuracy + R@1/R@5/R@10
python evaluate.py --clip_ckpt checkpoints/clip_best.pt

# Both at once
python evaluate.py --vit_ckpt checkpoints/vit_best.pt --clip_ckpt checkpoints/clip_best.pt
```

### 6. Cross-modal retrieval demo

```bash
# Build embedding index
python retrieve.py --build --clip_ckpt checkpoints/clip_best.pt

# Query with text
python retrieve.py --query "a photo of a dog" --clip_ckpt checkpoints/clip_best.pt

# Evaluate recall@K on test set
python retrieve.py --eval --clip_ckpt checkpoints/clip_best.pt
```

### 7. Run tests

```bash
python -m pytest tests/ -v
# 146 tests, all passing — see AUDIT.md §1 for what they actually
# assert (numerics/gradients vs. shape-only), reproducible via:
python scripts/classify_tests.py
```

---

## Actually Achieved Results

These are **measured, reproducible numbers**, not projections — see
[`RESULTS.md`](RESULTS.md) for the exact command behind each one and
[`MODEL_CARD.md`](MODEL_CARD.md) for full training details. The
previous version of this README quoted unverified target ranges for
both models; those have been replaced.

### ViT-Tiny on CIFAR-10 (100 epochs)

| Metric | Value |
|--------|-------|
| Top-1 Accuracy | **83.68%** |
| Top-5 Accuracy | **98.86%** |

### CNN baseline vs. ViT-Tiny (12 epochs, 1.65M params, smaller than ViT-Tiny's 2.69M)

| Metric | Value |
|--------|-------|
| Top-1 Accuracy | **87.96%** (beats ViT-Tiny's 83.68%, in 8x fewer epochs) |
| Top-5 Accuracy | **99.37%** |

A ViT trained from scratch on CIFAR-10 losing to a smaller CNN is a
well-known, legitimate finding about data/compute efficiency, not an
implementation bug — see [`MODEL_CARD.md`](MODEL_CARD.md) §4 for the full
discussion and correctness checks that rule out the alternative
explanation (a broken ViT).

### CLIP-Micro on CIFAR-10 (15 epochs, 0.83M params)

| Metric | Value |
|--------|-------|
| Zero-Shot Top-1 | **64.22%** |
| Zero-Shot Top-5 | **96.87%** |
| R@1 (i2t, strict index, tie-aware) | 0.8% |
| R@1 (i2t, class-aware) | **62.3%** |

Strict and class-aware recall disagree by >60 points here — see
[`MODEL_CARD.md`](MODEL_CARD.md) §3 for why (the dataset has only 10
unique captions total) and why class-aware is the metric that actually
tracks model quality. `CLIPConfig.tiny()` remains the documented reference
architecture; `micro` was used so a real, fully-trained checkpoint (rather
than an unverified number) could be reported within this environment's
CPU-only compute budget.

> Results vary with random seed and hardware; all commands now accept
> `--seed` (default 42) for reproducibility — see `AUDIT.md` §5.

---

## Design Philosophy

**No torchvision.** Every transform (random crop with reflect padding, ColorJitter via PIL ImageEnhance, Mixup, Normalize) is implemented from scratch using Pillow + NumPy. This makes the augmentation pipeline fully transparent and dependency-minimal — transparent enough that this audit caught and fixed a real bug in it: the hand-rolled reflect-padding never painted the four corner blocks of the padded canvas (they silently stayed black), and hue jitter's pure-Python per-pixel `colorsys` loop was the dominant cost in CLIP data loading — now vectorised with numpy (verified pixel-exact against `colorsys`, ~4.5x faster). See `tests/test_augmentation.py`.

**Self-describing checkpoints.** Every `.pt` file stores the model config alongside the weights, so `load_vit_from_checkpoint()` and `load_clip_from_checkpoint()` reconstruct the exact model without any external config file.

**Flash Attention via SDPA.** `F.scaled_dot_product_attention` dispatches to Flash Attention on CUDA and falls back to a manual implementation on CPU. `is_causal=False` for both ViT (full patch attention) and the text encoder (bidirectional).

**Learnable temperature.** CLIP's temperature is stored as `log_temp` (a scalar parameter) and clamped to `[0, log(100)]` during the forward pass. This prevents numerical instability while allowing the model to learn the optimal temperature.

**Exact retrieval.** The `EmbeddingIndex` uses brute-force cosine similarity (`q @ db.T`). This is exact and fast enough for CIFAR-10's 10K test images. For larger corpora, replace with an approximate method (e.g. HNSW via `faiss` or `hnswlib`).

---

## References

- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (2021) — [arxiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Radford et al., "Learning Transferable Visual Models from Natural Language Supervision" (2021) — [arxiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Huang et al., "Deep Networks with Stochastic Depth" (2016) — [arxiv:1603.09382](https://arxiv.org/abs/1603.09382)
- Zhang et al., "mixup: Beyond Empirical Risk Minimization" (2018) — [arxiv:1710.09412](https://arxiv.org/abs/1710.09412)
