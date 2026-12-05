"""
CLIP contrastive training entry point.

Quick start:
    python prepare_data.py
    python train_clip.py

With multi-template prompts (stronger CLIP):
    python train_clip.py --multi_template

Override hyperparameters:
    python train_clip.py --max_epochs 30 --batch_size 128 --max_lr 1e-3

Resume:
    python train_clip.py --resume checkpoints/clip_best.pt

Upgrades (see docs/UPGRADES.md):
    # SigLIP sigmoid loss instead of InfoNCE
    python train_clip.py --loss siglip

    # LiT: lock a trained ViT as the image tower, train only the text side
    python train_vit.py --recipe modern --device cuda          # -> checkpoints/vit_best.pt
    python train_clip.py --lit_ckpt checkpoints/vit_best.pt --loss siglip \
        --multi_template --max_epochs 15 --device cuda
"""

from __future__ import annotations

import argparse
import math

import torch

from nanovision.data.dataset import create_clip_dataloaders
from nanovision.model.clip import CLIP
from nanovision.model.config import CLIPConfig, TrainConfig
from nanovision.training.trainer import CLIPTrainer
from nanovision.utils.run_config import parse_with_config
from nanovision.utils.seed import set_seed
from nanovision.utils.tracking import RunTracker


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train CLIP on CIFAR-10 image-text pairs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--preset",         choices=["tiny", "micro"], default="tiny",
                   help="'tiny' is the reference architecture (GPU recommended); "
                        "'micro' (~0.8M params) trains to completion on CPU-only "
                        "hardware in well under 2 hours.")
    p.add_argument("--data_dir",       default="data")
    p.add_argument("--device",         default=None, help="cuda / cpu / mps (default: auto)")
    p.add_argument("--resume",         default=None, help="Path to checkpoint to resume from")
    p.add_argument("--multi_template", action="store_true",
                   help="Use multiple text prompt templates per class")
    p.add_argument("--seed",           type=int, default=42,
                   help="Random seed for torch/numpy/random (reproducibility)")
    p.add_argument("--deterministic",  action="store_true",
                   help="Request bit-for-bit deterministic algorithms (slower)")

    # TrainConfig overrides
    p.add_argument("--max_epochs",   type=int,   default=None)
    p.add_argument("--batch_size",   type=int,   default=None)
    p.add_argument("--max_lr",       type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--num_workers",  type=int, default=None,
                   help="DataLoader worker processes (4-8 keeps a GPU fed; default 0)")
    p.add_argument("--amp",          action="store_true",
                   help="bfloat16 mixed precision on CUDA (faster, same accuracy)")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--log_dir",        default="logs/clip")

    # Upgrades
    p.add_argument("--loss",      choices=["infonce", "siglip"], default="infonce",
                   help="'siglip' = pairwise sigmoid loss (Zhai et al., 2023)")
    p.add_argument("--no_class_aware", action="store_true",
                   help="SigLIP: only the diagonal is positive (default treats "
                        "same-class pairs as positives)")
    p.add_argument("--lit_ckpt",  default=None,
                   help="LiT: path to a trained ViT checkpoint (e.g. "
                        "checkpoints/vit_best.pt) to lock as the image tower")
    p.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    p.add_argument("--muon_lr",   type=float, default=None)
    p.add_argument("--muon_momentum", type=float, default=None)
    p.add_argument("--adamw_eps", type=float, default=None)

    p.add_argument("--tracker", choices=["files", "mlflow", "none"], default="files",
                   help="'files' writes run.json + metrics.jsonl into checkpoint_dir; "
                        "'mlflow' also logs to MLflow (pip install mlflow)")

    return parse_with_config(p, argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    set_seed(args.seed, deterministic=args.deterministic)
    print(f"Seed: {args.seed} (deterministic={args.deterministic})")

    # Configs
    clip_cfg  = CLIPConfig.tiny() if args.preset == "tiny" else CLIPConfig.micro()
    train_cfg = TrainConfig.clip_cifar10()

    clip_cfg.loss = args.loss
    clip_cfg.class_aware_positives = not args.no_class_aware
    if args.loss == "siglip":
        clip_cfg.init_log_temp = math.log(10.0)   # SigLIP init: t = 10, b = -10

    # LiT: the image tower must match the checkpoint's architecture
    lit_state = None
    if args.lit_ckpt:
        from nanovision.model.config import ViTConfig
        ckpt = torch.load(args.lit_ckpt, map_location="cpu", weights_only=False)
        if ckpt.get("model_type", "vit") != "vit":
            raise SystemExit(f"--lit_ckpt must be a ViT checkpoint, got {ckpt.get('model_type')}")
        clip_cfg.vision = ViTConfig.from_dict(ckpt["model_config"])
        lit_state = ckpt["model_state_dict"]
        print(f"LiT: locking image tower from {args.lit_ckpt} "
              f"(epoch {ckpt.get('epoch', '?')}, top1 {ckpt.get('metric', float('nan')):.2f}%)")

    overrides = {
        "max_epochs":   args.max_epochs,
        "batch_size":   args.batch_size,
        "max_lr":       args.max_lr,
        "weight_decay": args.weight_decay,
        "optimizer":    args.optimizer,
        "muon_lr":      args.muon_lr,
        "muon_momentum": args.muon_momentum,
        "adamw_eps":    args.adamw_eps,
        "lit_ckpt":     args.lit_ckpt,
        "num_workers":  args.num_workers,
        "checkpoint_dir": args.checkpoint_dir,
        "log_dir":        args.log_dir,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(train_cfg, k, v)
    if args.amp:
        train_cfg.use_amp, train_cfg.dtype = True, "bfloat16"

    print(clip_cfg)
    print(train_cfg)

    # Device
    device = torch.device(args.device) if args.device else None

    # Data
    train_loader, test_loader = create_clip_dataloaders(
        data_dir=args.data_dir,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        multi_template=args.multi_template,
        max_seq_len=clip_cfg.text.max_seq_len,
    )
    print(f"Train: {len(train_loader.dataset):,} pairs | Test: {len(test_loader.dataset):,} pairs")

    # Model + trainer
    model   = CLIP(clip_cfg)
    if lit_state is not None:
        model.vision_encoder.load_state_dict(lit_state)
        model.lock_vision_tower()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"LiT: vision tower frozen; {n_train / 1e6:.2f}M trainable params")
    tracker = RunTracker(train_cfg.checkpoint_dir, backend=args.tracker)
    tracker.log_run(args, model=clip_cfg, train=train_cfg)
    trainer = CLIPTrainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        cfg=train_cfg,
        device=device,
        tracker=tracker,
    )
    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()
