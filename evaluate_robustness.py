"""
Robustness + calibration evaluation for NanoVision classifiers.

For each checkpoint: clean accuracy, accuracy under 6 CIFAR-10-C-style
corruptions x 5 severities (nanovision/evals/corruptions.py), expected
calibration error (clean and corrupted), NLL, and a reliability diagram.
Checkpoints sharing a --labels name are treated as seeds of one recipe and
reported as mean +/- std.

Usage:
    python evaluate_robustness.py \
        --ckpt checkpoints/old/vit_best.pt checkpoints/muon/vit_best.pt checkpoints/adamw/vit_best.pt \
        --labels original muon adamw --device cuda
    # several seeds of one recipe:
    python evaluate_robustness.py --ckpt s0/vit_best.pt s1/vit_best.pt s2/vit_best.pt \
        --labels muon muon muon
Outputs (default reports/robustness/): robustness.md, robustness.json,
reliability_<label>.png
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nanovision.data.dataset import load_images
from nanovision.evals import CORRUPTIONS, corrupt, expected_calibration_error, reliability_diagram
from nanovision.interp.analysis import images_to_tensor


def load_classifier(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    kind = ckpt.get("model_type", "vit")
    if kind == "vit":
        from nanovision.utils.checkpoint import load_vit_from_checkpoint
        model, _, _ = load_vit_from_checkpoint(path)
    elif kind in ("baseline_cnn", "cnn"):
        from nanovision.utils.checkpoint import load_cnn_from_checkpoint
        model, _, _ = load_cnn_from_checkpoint(path)
    else:
        raise SystemExit(f"{path}: model_type {kind!r} is not a classifier (vit / baseline_cnn)")
    return model.eval()


@torch.no_grad()
def predict_logits(model, imgs: np.ndarray, device, batch: int = 500) -> torch.Tensor:
    return torch.cat([model(images_to_tensor(imgs[i:i + batch], device)).float().cpu()
                      for i in range(0, len(imgs), batch)])


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar T minimising NLL."""
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.5, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.detach().exp())


@torch.no_grad()
def predict(model, imgs: np.ndarray, device, batch: int = 500) -> torch.Tensor:
    out = []
    for i in range(0, len(imgs), batch):
        out.append(F.softmax(model(images_to_tensor(imgs[i:i + batch], device)).float(), -1).cpu())
    return torch.cat(out)


def score(probs: torch.Tensor, y: torch.Tensor) -> dict:
    return {
        "acc": float((probs.argmax(1) == y).float().mean() * 100),
        "ece": float(expected_calibration_error(probs, y) * 100),
        "nll": float(F.nll_loss(probs.clamp_min(1e-12).log(), y)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="reports/robustness")
    p.add_argument("--n_eval", type=int, default=10000, help="Test images (max 10000)")
    p.add_argument("--severities", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS), choices=CORRUPTIONS)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0, help="Seed for the corruption noise")
    p.add_argument("--calibrate", action="store_true",
                   help="Temperature scaling: fit T on even-indexed test images, "
                        "report ECE before/after on odd-indexed ones (and on corruptions)")
    args = p.parse_args()

    labels = args.labels or [Path(c).parent.name or Path(c).stem for c in args.ckpt]
    if len(labels) != len(args.ckpt):
        raise SystemExit("--labels must have one name per --ckpt")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    from nanovision.utils.checkpoint import checkpoint_dataset
    datasets = {checkpoint_dataset(c) for c in args.ckpt}
    if len(datasets) > 1:
        raise SystemExit(f"checkpoints were trained on different datasets: {sorted(datasets)}")
    dataset = datasets.pop()
    imgs, y = load_images(dataset, args.data_dir, "test")
    imgs, y = imgs[: args.n_eval], torch.as_tensor(y[: args.n_eval])
    models = [(l, c, load_classifier(c).to(device)) for l, c in zip(labels, args.ckpt)]

    per_ckpt: list[dict] = [{"label": l, "ckpt": c, "clean": None, "corrupt": {}} for l, c, _ in models]
    print(f"Evaluating {len(models)} checkpoint(s) on {len(imgs)} test images, device {device}")
    fit_idx, rep_idx = torch.arange(0, len(y), 2), torch.arange(1, len(y), 2)
    temps = {}
    for j, (l, c, m) in enumerate(models):
        logits = predict_logits(m, imgs, device)
        probs = F.softmax(logits, -1)
        per_ckpt[j]["clean"] = score(probs, y)
        per_ckpt[j]["mean_confidence"] = float(probs.max(1).values.mean() * 100)
        if args.calibrate:
            T = fit_temperature(logits[fit_idx], y[fit_idx])
            temps[j] = T
            per_ckpt[j]["temperature"] = T
            per_ckpt[j]["ece_heldout_before"] = score(probs[rep_idx], y[rep_idx])["ece"]
            per_ckpt[j]["ece_heldout_after"] = score(F.softmax(logits[rep_idx] / T, -1), y[rep_idx])["ece"]
        if j == next(i for i, (l2, _, _) in enumerate(models) if l2 == l):   # first seed per label
            reliability_diagram(probs, y, out / f"reliability_{l}.png", title=f"{l} (clean)")
        msg = (f"  {l:<12} clean acc {per_ckpt[j]['clean']['acc']:.2f}%  "
               f"mean conf {per_ckpt[j]['mean_confidence']:.1f}%  ECE {per_ckpt[j]['clean']['ece']:.2f}%")
        if args.calibrate:
            msg += (f"  | T={temps[j]:.3f}: held-out ECE {per_ckpt[j]['ece_heldout_before']:.2f}% "
                    f"-> {per_ckpt[j]['ece_heldout_after']:.2f}%")
        print(msg)

    for name in args.corruptions:
        for s in args.severities:
            cimgs = corrupt(imgs, name, s, seed=args.seed + s)     # same images for every model
            for j, (l, c, m) in enumerate(models):
                lg = predict_logits(m, cimgs, device)
                sc = score(F.softmax(lg, -1), y)
                if args.calibrate:   # same T, fitted on clean images only
                    sc["ece_calibrated"] = score(F.softmax(lg[rep_idx] / temps[j], -1), y[rep_idx])["ece"]
                per_ckpt[j]["corrupt"][f"{name}/{s}"] = sc
        accs = "  ".join(f"{r['label']} {np.mean([r['corrupt'][f'{name}/{s}']['acc'] for s in args.severities]):.1f}"
                         for r in per_ckpt)
        print(f"  {name:<15} mean acc over severities: {accs}")

    # Per-checkpoint summary, then aggregate by label
    for r in per_ckpt:
        cs = list(r["corrupt"].values())
        r["mean_corrupt_acc"] = float(np.mean([v["acc"] for v in cs]))
        r["mean_corrupt_ece"] = float(np.mean([v["ece"] for v in cs]))
        if args.calibrate:
            r["mean_corrupt_ece_calibrated"] = float(np.mean([v["ece_calibrated"] for v in cs]))
        r["relative_robustness"] = r["mean_corrupt_acc"] / max(r["clean"]["acc"], 1e-9)
        r["per_corruption_acc"] = {n: float(np.mean([r["corrupt"][f"{n}/{s}"]["acc"] for s in args.severities]))
                                   for n in args.corruptions}

    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in per_ckpt:
        groups.setdefault(r["label"], []).append(r)

    def ms(vals):
        a = np.array(vals, dtype=float)
        return (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else None)

    def fmt(m_s, f="{:.2f}"):
        m, s = m_s
        return f.format(m) + (f" ± {f.format(s)}" if s is not None else "")

    agg = {}
    for l, rs in groups.items():
        agg[l] = {
            "n_seeds": len(rs),
            "clean_acc": ms([r["clean"]["acc"] for r in rs]),
            "clean_ece": ms([r["clean"]["ece"] for r in rs]),
            "clean_nll": ms([r["clean"]["nll"] for r in rs]),
            "mean_corrupt_acc": ms([r["mean_corrupt_acc"] for r in rs]),
            "mean_corrupt_ece": ms([r["mean_corrupt_ece"] for r in rs]),
            "mean_confidence": ms([r["mean_confidence"] for r in rs]),
            "relative_robustness": ms([r["relative_robustness"] for r in rs]),
            **{f"acc/{n}": ms([r["per_corruption_acc"][n] for r in rs]) for n in args.corruptions},
        }
        if args.calibrate:
            agg[l]["temperature"] = ms([r["temperature"] for r in rs])
            agg[l]["ece_heldout_before"] = ms([r["ece_heldout_before"] for r in rs])
            agg[l]["ece_heldout_after"] = ms([r["ece_heldout_after"] for r in rs])
            agg[l]["corrupt_ece_calibrated"] = ms([r["mean_corrupt_ece_calibrated"] for r in rs])

    L = list(agg)
    lines = [
        "# Robustness and calibration", "",
        f"{len(imgs)} {dataset.upper().replace('CIFAR', 'CIFAR-')} test images; corruptions {', '.join(args.corruptions)} at "
        f"severities {args.severities} (CIFAR-10-C-style, regenerated; see "
        "nanovision/evals/corruptions.py). Mean ± std over seeds where a label has several checkpoints.",
        "", "| Metric | " + " | ".join(f"{l} (n={agg[l]['n_seeds']})" for l in L) + " |",
        "| --- |" + " --- |" * len(L),
        "| Clean accuracy (%) | " + " | ".join(fmt(agg[l]["clean_acc"]) for l in L) + " |",
        "| Mean corrupted accuracy (%) | " + " | ".join(fmt(agg[l]["mean_corrupt_acc"]) for l in L) + " |",
        "| Relative robustness (corrupted / clean) | " + " | ".join(fmt(agg[l]["relative_robustness"], "{:.3f}") for l in L) + " |",
        "| Mean confidence (%) | " + " | ".join(fmt(agg[l]["mean_confidence"]) for l in L) + " |",
        "| Clean ECE (%) | " + " | ".join(fmt(agg[l]["clean_ece"]) for l in L) + " |",
        "| Corrupted ECE (%) | " + " | ".join(fmt(agg[l]["mean_corrupt_ece"]) for l in L) + " |",
        "| Clean NLL | " + " | ".join(fmt(agg[l]["clean_nll"], "{:.3f}") for l in L) + " |",
    ] + ([
        "| Temperature T (fit on even test images) | " + " | ".join(fmt(agg[l]["temperature"], "{:.3f}") for l in L) + " |",
        "| Held-out ECE before -> after T (%) | " + " | ".join(
            fmt(agg[l]["ece_heldout_before"]) + " -> " + fmt(agg[l]["ece_heldout_after"]) for l in L) + " |",
        "| Corrupted ECE after T (%) | " + " | ".join(fmt(agg[l]["corrupt_ece_calibrated"]) for l in L) + " |",
    ] if args.calibrate else []) + [
        f"| {n} acc (%) | " + " | ".join(fmt(agg[l][f"acc/{n}"]) for l in L) + " |"
        for n in args.corruptions
    ] + ["", "Mean confidence below accuracy = underconfident; above = overconfident.",
         "", "Reliability diagrams: " + ", ".join(f"`reliability_{l}.png`" for l in L) + "."]
    (out / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "robustness.json").write_text(
        json.dumps({"per_checkpoint": per_ckpt, "aggregate": agg}, indent=2), encoding="utf-8")
    print(f"\nWrote {out / 'robustness.md'}")


if __name__ == "__main__":
    main()
