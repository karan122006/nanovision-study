"""
ViT classification training entry point.

Quick start — CPU (Intel Core Ultra 7 / any machine):
    python prepare_data.py
    python train_vit.py

GPU:
    python train_vit.py --device cuda --batch_size 256

Override any hyperparameter:
    python train_vit.py --max_epochs 50 --max_lr 3e-4 --dropout 0.1

Resume from checkpoint:
    python train_vit.py --resume checkpoints/vit_best.pt

Upgraded recipes (see docs/UPGRADES.md):
    # Original 2021 recipe (default) vs. the modern small-data recipe
    python train_vit.py --recipe original
    python train_vit.py --recipe modern --device cuda

    # Modern recipe with Muon instead of AdamW
    python train_vit.py --recipe modern --optimizer muon --device cuda

    # CCT-7/3x1 (conv tokenizer + sequence pooling), 300 epochs
    python train_vit.py --recipe modern --preset cct_7_3x1 --max_epochs 300 --device cuda
"""

from __future__ import annotations

import argparse
import torch

from nanovision.model.config import ViTConfig, TrainConfig
from nanovision.model.vit import ViT
from nanovision.data.dataset import create_classification_dataloaders
from nanovision.training.trainer import ViTTrainer
from nanovision.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a Vision Transformer on CIFAR-10.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--recipe",      choices=["original", "modern"], default="original",
                   help="'original' = 2021 ViT recipe (83.7%% baseline). 'modern' = "
                        "tiny_modern preset (SPT+LSA, GAP, sin-cos) + RandAugment, "
                        "random erasing, Mixup/CutMix, label smoothing, 10-ep warmup.")
    p.add_argument("--preset",      default=None,
                   choices=["tiny", "small", "base", "tiny_modern", "cct_7_3x1"],
                   help="Model preset (default: 'tiny' for --recipe original, "
                        "'tiny_modern' for --recipe modern)")
    p.add_argument("--data_dir",    default="data")
    p.add_argument("--device",      default=None, help="cuda / cpu / mps (default: auto)")
    p.add_argument("--resume",      default=None, help="Path to checkpoint to resume from")
    p.add_argument("--seed",        type=int, default=42,
                   help="Random seed for torch/numpy/random (reproducibility)")
    p.add_argument("--deterministic", action="store_true",
                   help="Request bit-for-bit deterministic algorithms (slower)")

    # TrainConfig overrides
    p.add_argument("--max_epochs",   type=int,   default=None)
    p.add_argument("--batch_size",   type=int,   default=None)
    p.add_argument("--max_lr",       type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--dropout",      type=float, default=None)
    p.add_argument("--mixup_alpha",  type=float, default=None)
    p.add_argument("--cutmix_alpha", type=float, default=None)
    p.add_argument("--label_smoothing", type=float, default=None)
    p.add_argument("--aug",          choices=["standard", "strong"], default=None)
    p.add_argument("--warmup_epochs", type=int,  default=None)
    p.add_argument("--drop_path",    type=float, default=None)
    # Architecture overrides (one-factor ablations on top of any preset)
    p.add_argument("--pool",      choices=["cls", "gap", "seqpool"], default=None,
                   help="Override pooling: [CLS] token, global average, or sequence pooling")
    p.add_argument("--tokenizer", choices=["patch", "spt", "conv"], default=None,
                   help="Override tokenizer: plain patches, Shifted Patch Tokenization, or conv stem")
    p.add_argument("--pos_embed", choices=["learned", "sincos", "none"], default=None,
                   help="Override position embeddings")
    p.add_argument("--lsa",       choices=["on", "off"], default=None,
                   help="Override Locality Self-Attention")
    p.add_argument("--optimizer",    choices=["adamw", "muon"], default=None,
                   help="'muon' = Muon on transformer-block weights + AdamW elsewhere")
    p.add_argument("--muon_lr",      type=float, default=None)
    p.add_argument("--muon_momentum", type=float, default=None,
                   help="Muon Nesterov momentum (default 0.95; Forge V2 uses 0.80)")
    p.add_argument("--adamw_eps",    type=float, default=None,
                   help="AdamW epsilon (default 1e-8; Forge V2 uses ~1e-7)")
    p.add_argument("--num_workers",  type=int, default=None,
                   help="DataLoader worker processes (4-8 keeps a GPU fed; default 0)")
    p.add_argument("--amp",          action="store_true",
                   help="bfloat16 mixed precision on CUDA (faster, same accuracy)")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--log_dir",        default="logs/vit")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    set_seed(args.seed, deterministic=args.deterministic)
    print(f"Seed: {args.seed} (deterministic={args.deterministic})")

    # Model config
    preset_fn = {
        "tiny": ViTConfig.tiny, "small": ViTConfig.small, "base": ViTConfig.base,
        "tiny_modern": ViTConfig.tiny_modern, "cct_7_3x1": ViTConfig.cct_7_3x1,
    }
    preset = args.preset or ("tiny_modern" if args.recipe == "modern" else "tiny")
    model_cfg = preset_fn[preset]()

    # Apply optional dropout / drop-path overrides
    if args.dropout is not None:
        model_cfg.dropout = args.dropout
    if args.drop_path is not None:
        model_cfg.drop_path = args.drop_path
    for field, val in (("pool", args.pool), ("tokenizer", args.tokenizer),
                       ("pos_embed", args.pos_embed)):
        if val is not None:
            setattr(model_cfg, field, val)
    if args.lsa is not None:
        model_cfg.lsa = args.lsa == "on"
    model_cfg.__post_init__()          # re-validate after overrides

    # Train config
    train_cfg = (TrainConfig.vit_cifar10_modern() if args.recipe == "modern"
                 else TrainConfig.vit_cifar10())
    print(f"Recipe: {args.recipe} | preset: {preset}")
    overrides = {
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "max_lr":     args.max_lr,
        "weight_decay": args.weight_decay,
        "mixup_alpha":  args.mixup_alpha,
        "cutmix_alpha": args.cutmix_alpha,
        "label_smoothing": args.label_smoothing,
        "aug":          args.aug,
        "warmup_epochs": args.warmup_epochs,
        "optimizer":    args.optimizer,
        "muon_lr":      args.muon_lr,
        "muon_momentum": args.muon_momentum,
        "adamw_eps":    args.adamw_eps,
        "num_workers":  args.num_workers,
        "checkpoint_dir": args.checkpoint_dir,
        "log_dir":        args.log_dir,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(train_cfg, k, v)
    if args.amp:
        train_cfg.use_amp, train_cfg.dtype = True, "bfloat16"

    print(model_cfg)
    print(train_cfg)

    # Device
    device = torch.device(args.device) if args.device else None

    # Data
    train_loader, test_loader = create_classification_dataloaders(
        data_dir=args.data_dir,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        augment=train_cfg.use_augmentation,
        aug=train_cfg.aug,
    )
    print(f"Train: {len(train_loader.dataset):,} images | Test: {len(test_loader.dataset):,} images")

    # Model
    model = ViT(model_cfg)

    # Trainer
    trainer = ViTTrainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        cfg=train_cfg,
        device=device,
    )
    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()
