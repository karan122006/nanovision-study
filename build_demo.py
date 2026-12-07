"""
Build the assets for the interactive demo (demo/app.py).

For each model: its weights (no optimizer state), its SAE, and per-feature
statistics computed on the same 5,000 test images interp_sae.py used (seed 0),
so the demo's "preferred class" matches the reports. Also saves those images
(for each feature's top-activating examples), one example image per class, and
the headline numbers from reports/interp_seeds/aggregate.json.

    python build_demo.py            # defaults: original vs modern architecture, seed 42
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nanovision.data.dataset import CIFAR10_CLASSES, load_cifar10
from nanovision.interp.analysis import feature_class_stats, image_feature_acts
from nanovision.interp.sae import TopKSAE
from nanovision.utils.checkpoint import load_vit_from_checkpoint

DEFAULT_MODELS = [
    # key, title, checkpoint, SAE, aggregate group
    ("original", "Original ViT (2021 recipe)", "checkpoints/original_s42/vit_best.pt",
     "reports/interp_seeds/original_s42/sae.pt", "original"),
    ("modern", "Modern-architecture ViT (same data and augmentation)",
     "checkpoints/modernarch_oldaug_s42/vit_best.pt",
     "reports/interp_seeds/arch_only_s42/sae.pt", "arch_only"),
]


def eval_images(data_dir: str, n_train: int = 8000, n_eval: int = 5000, seed: int = 0):
    """The exact evaluation subset interp_sae.py draws (same RNG sequence)."""
    tr, _ = load_cifar10(data_dir, "train")
    ev, lab = load_cifar10(data_dir, "test")
    rng = np.random.default_rng(seed)
    rng.permutation(len(tr))[:n_train]
    idx = rng.permutation(len(ev))[:n_eval]
    return ev[idx], lab[idx]


def per_image_faithfulness(model, sae, layer: int, meta: dict, imgs: np.ndarray, top_n: int = 6) -> dict:
    """Over `imgs`: share of each image's top-`top_n` features that are faithful on that
    image, and the mean drop in their preferred class's probability when removed."""
    from nanovision.demo.explain import Explainer

    ex = Explainer(model, sae, layer, meta, CIFAR10_CLASSES)
    effects = [f for img in imgs for f in ex.explain(img, top_n=top_n).features]
    return {
        "n_images": int(len(imgs)), "top_n": top_n,
        "faithful_share": round(float(np.mean([f.faithful for f in effects])), 4),
        "mean_prob_drop_pp": round(float(np.mean([100 * (f.prob_before - f.prob_after) for f in effects])), 3),
    }


def build(out: Path, data_dir: str, models=DEFAULT_MODELS, aggregate="reports/interp_seeds_holdout/aggregate.json",
          device: str = "cpu") -> None:
    out.mkdir(parents=True, exist_ok=True)
    imgs, labels = eval_images(data_dir)
    np.savez_compressed(out / "gallery.npz", images=imgs, labels=labels)

    agg = json.loads(Path(aggregate).read_text(encoding="utf-8")) if Path(aggregate).exists() else {}
    index = []
    for key, title, ckpt, sae_path, group in models:
        d = out / key
        d.mkdir(exist_ok=True)
        model, cfg, epoch = load_vit_from_checkpoint(ckpt)
        model.to(device).eval()
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": model.state_dict(),
                    "epoch": epoch}, d / "model.pt")
        shutil.copyfile(sae_path, d / "sae.pt")
        s = torch.load(sae_path, map_location="cpu", weights_only=False)
        sae = TopKSAE(s["d_in"], s["n_features"], s["k"])
        sae.load_state_dict(s["state_dict"])
        sae.to(device)

        acts = image_feature_acts(model, sae, imgs, s["layer"], device)
        stats = feature_class_stats(acts, labels, top_n=9)
        with torch.no_grad():
            from nanovision.interp.analysis import images_to_tensor
            preds = torch.cat([model(images_to_tensor(imgs[i:i + 500], device)).argmax(-1).cpu()
                               for i in range(0, len(imgs), 500)]).numpy()
        meta = {
            "top_class": stats.top_class.tolist(),
            "selectivity": [round(float(v), 4) for v in stats.selectivity],
            "freq": [round(float(v), 4) for v in stats.freq],
            "top_images": stats.top_images.tolist(),
        }
        (d / "features.json").write_text(json.dumps(meta), encoding="utf-8")
        per_image = per_image_faithfulness(model.cpu(), sae.cpu(), s["layer"], meta, imgs[:200])
        g = agg.get(group, {})
        index.append({
            "key": key, "title": title, "checkpoint": ckpt,
            "accuracy": round(float((preds == labels).mean() * 100), 2),
            "faithful_share": g.get("match", 0) / g["hurt"] if g.get("hurt") else None,
            "faithful_counts": f"{g['match']}/{g['hurt']}" if g.get("hurt") else None,
            "faithful_ci": g.get("ci"), "seeds": g.get("seeds"),
            "architecture": {k: cfg.to_dict()[k] for k in ("tokenizer", "lsa", "pool", "pos_embed")},
            "per_image": per_image,
        })
        print(f"{key}: acc {index[-1]['accuracy']:.2f}% on the {len(imgs)} demo images, "
              f"faithful {index[-1]['faithful_counts']}; per image: {per_image}")

    (out / "models.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    ex = out / "examples"
    ex.mkdir(exist_ok=True)
    for c, name in enumerate(CIFAR10_CLASSES):
        i = int(np.flatnonzero(labels == c)[0])
        Image.fromarray(imgs[i]).resize((128, 128), Image.NEAREST).save(ex / f"{name}.png")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="demo/assets")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    build(Path(args.out_dir), args.data_dir, device=args.device)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
