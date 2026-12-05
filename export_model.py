"""
Export a trained ViT checkpoint to ONNX (fp32 + int8) and TorchScript, and check
each export against PyTorch on real CIFAR-10 test images.

    python export_model.py --ckpt checkpoints/muon_m090_s42/vit_best.pt --out_dir exports/muon_m090

Exits non-zero if any export fails its parity check, so it can gate a release.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from nanovision.deploy.export import export_all
from nanovision.utils.checkpoint import load_vit_from_checkpoint


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n_images", type=int, default=1000,
                   help="Test images used for the parity check")
    args = p.parse_args(argv)

    model, cfg, epoch = load_vit_from_checkpoint(args.ckpt)
    try:
        from nanovision.data.dataset import load_cifar10
        images, _ = load_cifar10(args.data_dir, "test")
        images = np.ascontiguousarray(images[: args.n_images])
        source = "cifar10_test"
    except FileNotFoundError:
        images = np.random.default_rng(0).integers(0, 256, (args.n_images, 32, 32, 3), dtype=np.uint8)
        source = "random_uint8"
        print("[warn] CIFAR-10 not found; checking parity on random images")

    results = export_all(model, args.out_dir, images,
                         meta={"checkpoint": args.ckpt, "epoch": epoch, "parity_images": source})
    for r in results:
        print(f"{r.name:18s} max|diff| {r.max_abs_diff:.2e}  top-1 agreement {r.top1_agreement:.4f}  "
              f"{'PASS' if r.passed else 'FAIL'}")
    print(f"Wrote {args.out_dir}/model.onnx, model.int8.onnx, model.ts, export.json")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
