"""
Sparse-autoencoder interpretability study for NanoVision ViTs.

Trains a TopK SAE on the residual stream of one transformer block for each
checkpoint, then answers, per model:
  1. How well does a sparse dictionary explain the representation?
     (fraction of variance explained, dead features)
  2. How class-specific are the features?  (selectivity, purity of top images)
  3. Are they causally used?  Zero a feature in the residual stream and
     measure per-class accuracy change, for the most-used features and for a
     random control set; check whether the hurt class is the feature's
     preferred class.
and writes a side-by-side comparison (e.g. Muon vs AdamW, modern vs original).

Usage:
    python interp_sae.py --ckpt checkpoints/muon/vit_best.pt checkpoints/adamw/vit_best.pt \
                         --labels muon adamw --device cuda
Outputs (default reports/interp/):
    comparison.md, comparison.json
    <label>/metrics.json, <label>/ablations.csv,
    <label>/grid_most_used.png, <label>/grid_most_selective.png
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from nanovision.data.dataset import class_names, load_images
from nanovision.interp import (
    ablate_features,
    cache_residuals,
    feature_class_stats,
    feature_grid,
    image_feature_acts,
    train_sae,
)
from nanovision.utils.checkpoint import checkpoint_dataset, load_vit_from_checkpoint
from nanovision.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True, help="ViT checkpoint(s)")
    p.add_argument("--labels", nargs="+", default=None, help="Name per checkpoint")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="reports/interp")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer", type=int, default=-2,
                   help="Block whose output is studied (negative = from the end)")
    # SAE
    p.add_argument("--n_train_images", type=int, default=8000)
    p.add_argument("--tokens_per_image", type=int, default=32)
    p.add_argument("--expansion", type=int, default=8, help="n_features = expansion * d_model")
    p.add_argument("--k", type=int, default=16, help="Active features per token")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    # Analysis
    p.add_argument("--n_eval", type=int, default=5000, help="Test images for stats/ablations")
    p.add_argument("--ablate_top", type=int, default=48, help="Most-used features to ablate")
    p.add_argument("--ablate_random", type=int, default=48, help="Random alive features (control)")
    p.add_argument("--grid_features", type=int, default=20)
    p.add_argument("--holdout", action="store_true",
                   help="Split the eval images in two disjoint halves: label and select features "
                        "(preferred class, most-used) on one, measure ablations on the other, so "
                        "chance patterns in one sample can't inflate the match")
    return p.parse_args()


def _ablation_summary(ab: dict, top_class: torch.Tensor) -> dict:
    d = ab["delta_pp"]                                   # (M, C)
    if d.numel() == 0:
        return {}
    worst = d.min(1)                                     # most-hurt class per feature
    overall = d.mean(1)
    tc = top_class[torch.as_tensor(ab["features"])]
    return {
        "n": int(d.shape[0]),
        "frac_hurt_any_class_ge_1pp": float((worst.values <= -1).float().mean()),
        "frac_hurt_any_class_ge_5pp": float((worst.values <= -5).float().mean()),
        "mean_worst_class_drop_pp": float(worst.values.mean()),
        "mean_overall_drop_pp": float(overall.mean()),
        # Of features that hurt some class by >= 1pp: is it the class they prefer?
        "hurt_class_is_preferred_class": float(
            (worst.indices == tc)[worst.values <= -1].float().mean()
        ) if (worst.values <= -1).any() else float("nan"),
    }


def run_one(ckpt: str, label: str, args, tr_imgs, ev_imgs, ev_lab, device) -> dict:
    out = Path(args.out_dir) / label
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, epoch = load_vit_from_checkpoint(ckpt)
    model.to(device).eval()
    n_layers = len(model.blocks)
    layer = args.layer % n_layers
    print(f"\n[{label}] {ckpt} | {model} | epoch {epoch} | layer {layer}/{n_layers - 1}")

    t0 = time.perf_counter()
    X = cache_residuals(model, tr_imgs, layer, device,
                        tokens_per_image=args.tokens_per_image, seed=args.seed)
    n_feat = args.expansion * cfg.d_model
    print(f"  cached {X.shape[0]:,} tokens x {X.shape[1]} | SAE {n_feat} features, k={args.k}")
    sae, res = train_sae(X, n_feat, args.k, epochs=args.epochs, lr=args.lr, seed=args.seed)
    del X
    print(f"  SAE: FVE {res.fve:.3f} | MSE {res.mse:.4f} | dead(held-out) {res.dead_frac:.1%}")

    if args.holdout:
        half = np.random.default_rng(args.seed + 1).permutation(len(ev_imgs))
        sel_idx, abl_idx = np.sort(half[: len(half) // 2]), np.sort(half[len(half) // 2:])
    else:
        sel_idx = abl_idx = np.arange(len(ev_imgs))
    st_imgs, st_lab = ev_imgs[sel_idx], ev_lab[sel_idx]       # labelling and selection
    ab_imgs, ab_lab = ev_imgs[abl_idx], ev_lab[abl_idx]       # measuring ablations
    acts = image_feature_acts(model, sae, st_imgs, layer, device)
    stats = feature_class_stats(acts, st_lab, n_classes=cfg.n_classes)
    summ = stats.summary()
    print(f"  features: alive {summ['alive_on_eval']}/{n_feat} | "
          f"selectivity median {summ['selectivity_median']:.2f} | "
          f"class-specific {summ['class_specific_frac(sel>0.5)']:.1%} | "
          f"purity@16 {summ['purity16_mean']:.2f}")

    alive = torch.nonzero(stats.alive).flatten().tolist()
    top = stats.mass.topk(min(args.ablate_top, len(alive))).indices.tolist()
    rng = random.Random(args.seed)
    pool = [f for f in alive if f not in set(top)]
    rand = rng.sample(pool, min(args.ablate_random, len(pool)))
    ab_top = ablate_features(model, sae, ab_imgs, ab_lab, layer, top, device, n_classes=cfg.n_classes)
    ab_rand = ablate_features(model, sae, ab_imgs, ab_lab, layer, rand, device, n_classes=cfg.n_classes)
    s_top = _ablation_summary(ab_top, stats.top_class)
    s_rand = _ablation_summary(ab_rand, stats.top_class)
    print(f"  ablation (most-used {len(top)}): hurt>=1pp {s_top.get('frac_hurt_any_class_ge_1pp', 0):.0%}, "
          f"preferred-class match {s_top.get('hurt_class_is_preferred_class', float('nan')):.0%} | "
          f"random control: hurt>=1pp {s_rand.get('frac_hurt_any_class_ge_1pp', 0):.0%}")

    with open(out / "ablations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "feature", "top_class", "selectivity", "purity16", "freq",
                    "overall_delta_pp"] + [f"delta_{c}" for c in args.class_names])
        for name, ab in (("most_used", ab_top), ("random", ab_rand)):
            for j, fe in enumerate(ab["features"]):
                d = ab["delta_pp"][j]
                w.writerow([name, fe, args.class_names[int(stats.top_class[fe])],
                            f"{stats.selectivity[fe]:.3f}", f"{stats.purity16[fe]:.3f}",
                            f"{stats.freq[fe]:.3f}", f"{d.mean():.2f}"]
                           + [f"{v:.2f}" for v in d.tolist()])

    g = args.grid_features
    if g > 0:   # --grid_features 0 skips the image grids (e.g. for many checkpoints)
        feature_grid(st_imgs, st_lab, stats, top[:g], args.class_names, out / "grid_most_used.png")
        sel_rank = stats.selectivity.masked_fill(~stats.alive, -1).topk(min(g, len(alive))).indices.tolist()
        feature_grid(st_imgs, st_lab, stats, sel_rank, args.class_names, out / "grid_most_selective.png")

    metrics = {
        "label": label, "checkpoint": ckpt, "epoch": epoch, "layer": layer,
        "n_layers": n_layers, "d_model": cfg.d_model, "tokenizer": cfg.tokenizer,
        "pool": cfg.pool, "clean_acc_eval": ab_top["base_acc"],
        "sae": {"n_features": n_feat, "k": args.k, "fve": res.fve, "mse": res.mse,
                "dead_heldout_frac": res.dead_frac},
        "features": summ, "ablation_most_used": s_top, "ablation_random": s_rand,
        "holdout": bool(args.holdout), "n_select_images": int(len(sel_idx)),
        "n_ablate_images": int(len(abl_idx)),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"state_dict": sae.state_dict(), "d_in": cfg.d_model,
                "n_features": n_feat, "k": args.k, "layer": layer}, out / "sae.pt")
    return metrics


def write_report(results: list[dict], args, path: Path) -> None:
    def row(name, fn, fmt="{:.3f}"):
        vals = []
        for r in results:
            try:
                v = fn(r)
                if isinstance(v, float) and v != v:          # NaN
                    vals.append("-")
                else:
                    vals.append(fmt.format(v) if isinstance(v, (int, float)) else str(v))
            except (KeyError, TypeError):
                vals.append("-")
        return f"| {name} | " + " | ".join(vals) + " |"

    lines = [
        "# SAE interpretability comparison", "",
        f"Block {', '.join(str(r['layer']) for r in results)} output (0-indexed, "
        f"of {', '.join(str(r['n_layers']) for r in results)} blocks), TopK SAE with {args.expansion}x expansion, "
        f"k={args.k}, trained on {args.n_train_images} train images x "
        f"{args.tokens_per_image} tokens; "
        + (f"features labelled and selected on {args.n_eval // 2} test images and ablations measured on "
           f"the other {args.n_eval - args.n_eval // 2} (--holdout). " if args.holdout else
           f"statistics and ablations on the same {args.n_eval} test images. ")
        + f"Seed {args.seed}.", "",
        "| Metric | " + " | ".join(r["label"] for r in results) + " |",
        "| --- |" + " --- |" * len(results),
        row("Clean accuracy on eval images (%)", lambda r: r["clean_acc_eval"], "{:.2f}"),
        row("SAE variance explained", lambda r: r["sae"]["fve"]),
        row("Dead features, held-out tokens", lambda r: r["sae"]["dead_heldout_frac"], "{:.1%}"),
        row("Selectivity, median", lambda r: r["features"]["selectivity_median"]),
        row("Class-specific features (sel > 0.5)", lambda r: r["features"]["class_specific_frac(sel>0.5)"], "{:.1%}"),
        row("Purity of top-16 images, mean", lambda r: r["features"]["purity16_mean"]),
        row("Most-used: hurt a class by >= 1pp", lambda r: r["ablation_most_used"]["frac_hurt_any_class_ge_1pp"], "{:.0%}"),
        row("Most-used: hurt a class by >= 5pp", lambda r: r["ablation_most_used"]["frac_hurt_any_class_ge_5pp"], "{:.0%}"),
        row("Most-used: mean worst-class drop (pp)", lambda r: r["ablation_most_used"]["mean_worst_class_drop_pp"], "{:.2f}"),
        row("Most-used: hurt class = preferred class", lambda r: r["ablation_most_used"]["hurt_class_is_preferred_class"], "{:.0%}"),
        row("Random control: hurt a class by >= 1pp", lambda r: r["ablation_random"]["frac_hurt_any_class_ge_1pp"], "{:.0%}"),
        row("Random control: mean worst-class drop (pp)", lambda r: r["ablation_random"]["mean_worst_class_drop_pp"], "{:.2f}"),
        "",
        "How to read it: features are not aligned across models, so compare "
        "distributions, not feature ids. A model whose features are both more "
        "class-specific and more causally used (ablation hurts their preferred "
        "class, well above the random control) has a more interpretable, more "
        "modular representation at this layer. Single seed: treat differences of a "
        "few points as noise until repeated with --seed.",
        "", "Feature grids: `<label>/grid_most_used.png`, `<label>/grid_most_selective.png`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    labels = args.labels or [Path(c).parent.name or Path(c).stem for c in args.ckpt]
    if len(labels) != len(args.ckpt):
        raise SystemExit("--labels must have one name per --ckpt")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    datasets = {checkpoint_dataset(c) for c in args.ckpt}
    if len(datasets) > 1:
        raise SystemExit(f"checkpoints were trained on different datasets: {sorted(datasets)}")
    args.dataset = datasets.pop()
    args.class_names = class_names(args.dataset, args.data_dir)
    tr_imgs, _ = load_images(args.dataset, args.data_dir, "train")
    ev_imgs, ev_lab = load_images(args.dataset, args.data_dir, "test")
    rng = np.random.default_rng(args.seed)
    tr_imgs = tr_imgs[rng.permutation(len(tr_imgs))[: args.n_train_images]]
    ev_idx = rng.permutation(len(ev_imgs))[: args.n_eval]
    ev_imgs, ev_lab = ev_imgs[ev_idx], ev_lab[ev_idx]

    results = [run_one(c, l, args, tr_imgs, ev_imgs, ev_lab, device)
               for c, l in zip(args.ckpt, labels)]
    out = Path(args.out_dir)
    (out / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, args, out / "comparison.md")
    print(f"\nWrote {out / 'comparison.md'}")


if __name__ == "__main__":
    main()
