"""
Test the redundancy hypothesis (paper Section 5) on existing checkpoints.

For each model, an SAE is trained at `--layer` as in interp_sae.py, and the test set
is split into a selection half and a measurement half (as with --holdout).

1. Concentration. For each class c, features are ranked on the selection half by how
   much more they fire on class c than on other classes. The top m (1, 2, 4, ..., 32)
   are removed together on the measurement half's class-c images, and class-c accuracy
   is recorded. `m50` = the smallest m that removes at least half of class c's accuracy
   (33 if none does). Redundant models need more features (larger m50).

2. Compensation. For each of the 48 most-used features (selection half), on
   measurement images where it fires and that belong to its preferred class: the drop
   in the preferred-class logit when the feature is removed, read out directly at
   `--layer` (final norm, pooling and head applied there, skipping later blocks), versus
   the drop at the real output. compensation = 1 - output drop / direct drop. Near 0 =
   later blocks pass the loss through; near 1 = they restore it (a backup path).

Per-seed means are compared between model groups (label suffix _s<seed>) with Welch's
t-test. Writes <out_dir>/mechanism.md and mechanism.json.

    python mechanism_analysis.py --ckpt A_s42.pt B_s42.pt ... --labels original_s42 arch_only_s42 ...
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from nanovision.data.dataset import load_images
from nanovision.interp.analysis import cache_residuals, image_feature_acts, images_to_tensor
from nanovision.interp.sae import train_sae
from nanovision.interp.vit_hooks import logits_from, residual_at
from nanovision.utils.checkpoint import checkpoint_dataset, load_vit_from_checkpoint
from seed_level_stats import compare

M_VALUES = (1, 2, 4, 8, 16, 32)


@torch.no_grad()
def accuracy_without(model, sae, imgs, labels, layer, feats, device, batch=256) -> float:
    W = sae.W_dec * sae.scale
    f = torch.as_tensor(feats, device=device)
    correct = 0
    for i in range(0, len(imgs), batch):
        h = residual_at(model, images_to_tensor(imgs[i:i + batch], device), layer)
        if len(feats):
            z = sae.encode(sae.normalise(h))[..., f]
            h = h - z @ W[f]
        correct += int((logits_from(model, h, layer).argmax(-1).cpu().numpy() == labels[i:i + batch]).sum())
    return correct / max(len(imgs), 1)


@torch.no_grad()
def compensation(model, sae, imgs, feat, cls, layer, last, device, batch=256) -> float | None:
    """1 - (output logit drop) / (direct logit drop) for removing one feature."""
    W = sae.W_dec[feat] * sae.scale
    d_direct, d_out = [], []
    for i in range(0, len(imgs), batch):
        h = residual_at(model, images_to_tensor(imgs[i:i + batch], device), layer)
        z = sae.encode(sae.normalise(h))[..., feat]                    # (B, T)
        on = z.amax(1) > 0
        if not on.any():
            continue
        h, z = h[on], z[on]
        h2 = h - z[..., None] * W
        d_direct.append((logits_from(model, h, last)[:, cls] - logits_from(model, h2, last)[:, cls]).cpu())
        d_out.append((logits_from(model, h, layer)[:, cls] - logits_from(model, h2, layer)[:, cls]).cpu())
    if not d_direct:
        return None
    direct, out = torch.cat(d_direct).mean().item(), torch.cat(d_out).mean().item()
    return None if direct <= 1e-6 else 1.0 - out / direct


def analyse(ckpt: str, label: str, args, device) -> dict:
    model, cfg, _ = load_vit_from_checkpoint(ckpt)
    model.to(device).eval()
    n_layers = len(model.blocks)
    layer, last = args.layer % n_layers, n_layers - 1
    dataset = checkpoint_dataset(ckpt)
    rng = np.random.default_rng(args.seed)
    tr, _ = load_images(dataset, args.data_dir, "train")
    tr = tr[rng.permutation(len(tr))[: args.n_train_images]]
    te, lab = load_images(dataset, args.data_dir, "test")
    idx = rng.permutation(len(te))[: args.n_eval]
    half = np.random.default_rng(args.seed + 1).permutation(len(idx))
    sel, mea = idx[np.sort(half[: len(idx) // 2])], idx[np.sort(half[len(idx) // 2:])]

    X = cache_residuals(model, tr, layer, device, tokens_per_image=args.tokens_per_image, seed=args.seed)
    sae, _ = train_sae(X, args.expansion * cfg.d_model, args.k, epochs=args.epochs, seed=args.seed)
    del X
    acts = image_feature_acts(model, sae, te[sel], layer, device).float()     # (N, F)
    onehot = torch.nn.functional.one_hot(torch.as_tensor(lab[sel]), cfg.n_classes).float()
    class_mean = (onehot.t() @ acts) / onehot.sum(0).clamp_min(1)[:, None]       # (C, F)

    m50s, curves = [], {}
    for c in range(cfg.n_classes):
        others = (class_mean.sum(0) - class_mean[c]) / max(cfg.n_classes - 1, 1)
        order = (class_mean[c] - others).argsort(descending=True).tolist()
        ci = mea[lab[mea] == c]
        base = accuracy_without(model, sae, te[ci], lab[ci], layer, [], device)
        accs = [accuracy_without(model, sae, te[ci], lab[ci], layer, order[:m], device) for m in M_VALUES]
        curves[c] = [base] + accs
        hit = [m for m, a in zip(M_VALUES, accs) if base > 0 and a <= base / 2]
        m50s.append(hit[0] if hit else max(M_VALUES) + 1)

    top = acts.sum(0).topk(args.n_features).indices.tolist()
    pref = class_mean.argmax(0)
    comps = []
    for f in top:
        c = int(pref[f])
        ci = mea[lab[mea] == c]
        v = compensation(model, sae, te[ci], f, c, layer, last, device)
        if v is not None:
            comps.append(v)
    out = {"label": label, "checkpoint": ckpt, "layer": layer,
           "m50_per_class": m50s, "m50_median": float(np.median(m50s)), "m50_mean": float(np.mean(m50s)),
           "accuracy_curves": curves, "compensation": comps,
           "compensation_median": float(np.median(comps)) if comps else None}
    d = Path(args.out_dir) / label
    d.mkdir(parents=True, exist_ok=True)
    (d / "mechanism.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{label}] m50 median {out['m50_median']:.1f} (per class {m50s}) | "
          f"compensation median {out['compensation_median']}")
    return out


def _compare_or_na(a: list, b: list) -> str:
    a, b = [v for v in a if v is not None], [v for v in b if v is not None]
    return compare(a, b) if len(a) > 1 and len(b) > 1 else "not enough seeds with a value"


def summarise(results: list[dict], out_dir: Path) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[re.sub(r"_s\d+$", "", r["label"])].append(r)
    lines = ["# Mechanism: concentration and compensation", "",
             "m50 = features (ranked by class specificity) that must be removed together to halve a "
             "class's accuracy, median over classes (33 = more than 32). Compensation = share of a removed "
             "feature's direct logit effect that later blocks restore, median over the 48 most-used "
             "features. Per-seed values; mean ± SD across seeds.", "",
             "| Model | Seeds | m50 (median over classes) | Compensation |", "|---|---|---|---|"]
    for g, rs in groups.items():
        m = [r["m50_median"] for r in rs]
        c = [r["compensation_median"] for r in rs if r["compensation_median"] is not None]
        comp = f"{np.mean(c):.2f} ± {np.std(c, ddof=1) if len(c) > 1 else 0:.2f}" if c else "-"
        lines.append(f"| {g} | {len(rs)} | {np.mean(m):.1f} ± {np.std(m, ddof=1) if len(m) > 1 else 0:.1f} "
                     f"({', '.join(f'{v:.0f}' for v in m)}) | {comp} |")
    names = list(groups)
    if "original" in groups:
        for g in names:
            if g == "original" or len(groups[g]) < 2 or len(groups["original"]) < 2:
                continue
            lines += ["", f"**{g} vs original** \u2014 m50: "
                      + compare([r["m50_median"] for r in groups["original"]], [r["m50_median"] for r in groups[g]])
                      + "; compensation: "
                      + _compare_or_na([r["compensation_median"] for r in groups["original"]],
                                       [r["compensation_median"] for r in groups[g]])]
    md = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mechanism.md").write_text(md, encoding="utf-8")
    (out_dir / "mechanism.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return md


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="reports/mechanism")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer", type=int, default=-2)
    p.add_argument("--n_train_images", type=int, default=8000)
    p.add_argument("--tokens_per_image", type=int, default=32)
    p.add_argument("--expansion", type=int, default=8)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--n_eval", type=int, default=10000)
    p.add_argument("--n_features", type=int, default=48)
    args = p.parse_args(argv)
    if len(args.labels) != len(args.ckpt):
        raise SystemExit("--labels must have one name per --ckpt")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results = [analyse(c, l, args, device) for c, l in zip(args.ckpt, args.labels)]
    print("\n" + summarise(results, Path(args.out_dir)))


if __name__ == "__main__":
    main()
