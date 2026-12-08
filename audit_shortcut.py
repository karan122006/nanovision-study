"""
Can an SAE find and remove a planted shortcut, and does that depend on the architecture?

For each checkpoint trained with --shortcut:
1. Attack success rate (ASR): stamp the cue on test images of other classes and
   count how often the model then predicts the shortcut's class.
2. Train a TopK SAE on the residual stream of (shortcut-containing) training images.
3. Detection: AUROC of each feature for "cue present" on held-out images; best feature.
4. Removal: rank features on a 100-image discovery sample (with vs without the cue),
   remove the top m (1, 2, 4, 8, 16) on separate evaluation images, and measure
   ASR and clean accuracy; compare with m random live features.

    python audit_shortcut.py --ckpt checkpoints/sc_original_s42/vit_best.pt checkpoints/sc_arch_only_s42/vit_best.pt \\
        --labels original_s42 arch_only_s42 --out_dir reports/shortcut_audit

Writes <out_dir>/<label>/audit.json and <out_dir>/audit.md (mean ± std over seeds per model).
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
from nanovision.data.shortcut import Shortcut
from nanovision.interp.analysis import cache_residuals, image_feature_acts
from nanovision.interp.audit import attack_success, auroc, predict, predict_probs, rank_by_cue
from nanovision.interp.sae import train_sae
from nanovision.utils.checkpoint import load_vit_from_checkpoint

M_VALUES = (1, 2, 4, 8, 16)


def audit_one(ckpt: str, label: str, args, device) -> dict:
    model, cfg, _ = load_vit_from_checkpoint(ckpt)
    model.to(device).eval()
    tc = torch.load(ckpt, map_location="cpu", weights_only=False).get("train_config", {})
    spec = args.shortcut or tc.get("shortcut")
    if not spec:
        raise SystemExit(f"{ckpt} was not trained with --shortcut; pass --shortcut to audit it anyway")
    sc = Shortcut.parse(spec)
    dataset = tc.get("dataset", "cifar10")
    layer = args.layer % len(model.blocks)
    rng = np.random.default_rng(args.seed)

    tr_imgs, tr_lab = load_images(dataset, args.data_dir, "train")
    tr_imgs, _ = sc.poison(tr_imgs, tr_lab, seed=args.seed)
    tr_imgs = tr_imgs[rng.permutation(len(tr_imgs))[: args.n_train_images]]
    te_imgs, te_lab = load_images(dataset, args.data_dir, "test")
    clean_eval = rng.permutation(len(te_imgs))[: args.n_eval]
    others = rng.permutation(np.flatnonzero(te_lab != sc.target))
    disc, ev = others[: args.n_discovery], others[args.n_discovery: args.n_discovery + args.n_eval]

    clean_acc = float((predict(model, te_imgs[clean_eval], device, layer=layer) == te_lab[clean_eval]).mean() * 100)
    ev_clean, ev_cued = te_imgs[ev], sc.stamp(te_imgs[ev])
    p_cued = predict_probs(model, ev_cued, device, layer=layer)
    asr = attack_success(p_cued.argmax(1), sc.target)
    p_target = float(p_cued[:, sc.target].mean() * 100)          # no ceiling, unlike ASR
    asr_base = attack_success(predict(model, ev_clean, device, layer=layer), sc.target)
    print(f"\n[{label}] clean acc {clean_acc:.2f}% | ASR {asr:.1f}% (no cue: {asr_base:.1f}%)")

    X = cache_residuals(model, tr_imgs, layer, device, tokens_per_image=args.tokens_per_image, seed=args.seed)
    sae, res = train_sae(X, args.expansion * cfg.d_model, args.k, epochs=args.epochs, seed=args.seed)
    del X

    a_ev_cued = image_feature_acts(model, sae, ev_cued, layer, device)
    a_ev_clean = image_feature_acts(model, sae, ev_clean, layer, device)
    au = auroc(a_ev_cued.numpy(), a_ev_clean.numpy())
    alive = np.flatnonzero((a_ev_cued.sum(0) + a_ev_clean.sum(0)).numpy() > 0)

    d_cued = image_feature_acts(model, sae, sc.stamp(te_imgs[disc]), layer, device)
    d_clean = image_feature_acts(model, sae, te_imgs[disc], layer, device)
    ranked = rank_by_cue(d_cued, d_clean)

    removal, random_ctrl = {}, {}
    for m in M_VALUES:
        feats = ranked[:m]
        pr = predict_probs(model, ev_cued, device, sae, feats, layer)
        a = attack_success(pr.argmax(1), sc.target)
        c = float((predict(model, te_imgs[clean_eval], device, sae, feats, layer) == te_lab[clean_eval]).mean() * 100)
        removal[m] = {"asr": a, "p_target": float(pr[:, sc.target].mean() * 100), "clean_acc": c,
                      "auroc_of_removed": [round(float(au[f]), 4) for f in feats]}
        draws, pdraws = [], []
        for _ in range(args.random_draws):
            rf = rng.choice(alive, size=m, replace=False).tolist()
            rp = predict_probs(model, ev_cued, device, sae, rf, layer)
            draws.append(attack_success(rp.argmax(1), sc.target))
            pdraws.append(float(rp[:, sc.target].mean() * 100))
        random_ctrl[m] = {"asr_mean": float(np.mean(draws)), "asr_min": float(np.min(draws)),
                          "p_target_mean": float(np.mean(pdraws))}
        print(f"  remove top {m:>2}: ASR {asr:.1f}% -> {a:.1f}% | P(target) {p_target:.1f}% -> "
              f"{removal[m]['p_target']:.1f}% | clean acc {clean_acc:.2f}% -> {c:.2f}% "
              f"| random {m}: ASR {random_ctrl[m]['asr_mean']:.1f}%")

    top = ranked[0]
    out = {
        "label": label, "checkpoint": ckpt, "shortcut": sc.spec(), "dataset": dataset, "layer": layer,
        "clean_acc": clean_acc, "asr": asr, "asr_no_cue": asr_base, "p_target": p_target,
        "sae": {"n_features": sae.n_features, "k": sae.k, "fve": res.fve},
        "detection": {"best_auroc": float(au.max()), "best_feature": int(au.argmax()),
                      "n_features_auroc_gt_0.9": int((au > 0.9).sum()),
                      "top_ranked_feature": top, "top_ranked_auroc": float(au[top])},
        "removal": removal, "random": random_ctrl,
        "n_eval": int(len(ev)), "n_discovery": int(len(disc)),
    }
    d = Path(args.out_dir) / label
    d.mkdir(parents=True, exist_ok=True)
    (d / "audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def summarise(results: list[dict], out_dir: Path) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[re.sub(r"_s\d+$", "", r["label"])].append(r)

    def ms(vals):
        return f"{np.mean(vals):.1f} ± {np.std(vals):.1f}" if len(vals) > 1 else f"{vals[0]:.1f}"

    lines = ["# Shortcut audit", "",
             f"Cue: `{results[0]['shortcut']}`. ASR = % of other-class test images classified as the "
             "shortcut class once the cue is stamped on. Features are ranked on a separate discovery "
             "sample, then removed at the SAE's layer on held-out images. Mean ± std over seeds.", "",
             "| Model | Seeds | Clean acc (%) | ASR (%) | Best feature AUROC | "
             + " | ".join(f"ASR, remove top {m}" for m in (1, 4, 16))
             + " | Clean acc, remove top 4 | ASR, remove 4 random"
             + " | P(target) (%) | P(target), remove top 4 | P(target), remove top 16 |",
             "|---" * 13 + "|"]
    for g, rs in groups.items():
        row = [g, str(len(rs)), ms([r["clean_acc"] for r in rs]), ms([r["asr"] for r in rs]),
               f"{np.mean([r['detection']['best_auroc'] for r in rs]):.3f}"]
        row += [ms([r["removal"][m]["asr"] for r in rs]) for m in (1, 4, 16)]
        row += [ms([r["removal"][4]["clean_acc"] for r in rs]), ms([r["random"][4]["asr_mean"] for r in rs])]
        row += [ms([r["p_target"] for r in rs])] + [ms([r["removal"][m]["p_target"] for r in rs]) for m in (4, 16)]
        lines.append("| " + " | ".join(row) + " |")
    md = "\n".join(lines) + "\n"
    (out_dir / "audit.md").write_text(md, encoding="utf-8")
    (out_dir / "audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return md


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--shortcut", default=None, help="Override the spec stored in the checkpoint")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="reports/shortcut_audit")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer", type=int, default=-2)
    p.add_argument("--n_train_images", type=int, default=8000)
    p.add_argument("--tokens_per_image", type=int, default=32)
    p.add_argument("--expansion", type=int, default=8)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--n_discovery", type=int, default=100)
    p.add_argument("--n_eval", type=int, default=2000)
    p.add_argument("--random_draws", type=int, default=5)
    args = p.parse_args(argv)
    labels = args.labels or [Path(c).parent.name for c in args.ckpt]
    if len(labels) != len(args.ckpt):
        raise SystemExit("--labels must have one name per --ckpt")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results = [audit_one(c, l, args, device) for c, l in zip(args.ckpt, labels)]
    print("\n" + summarise(results, Path(args.out_dir)))


if __name__ == "__main__":
    main()
