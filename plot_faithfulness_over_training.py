"""
Plot SAE faithfulness and accuracy against training epoch.

Reads <dir>/<model>_e<epoch>_s<seed>/metrics.json (written by
scripts/run_faithfulness_over_training.ps1), pools features across seeds at each
epoch exactly as aggregate_interp.py does, and writes over_training.md/.json/.png.

    python plot_faithfulness_over_training.py reports/interp_over_training
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from aggregate_interp import counts, wilson

LABEL = re.compile(r"^(?P<model>.+)_e(?P<epoch>\d+)_s(?P<seed>\d+)$")


def collect(root: Path) -> dict[str, dict[int, dict]]:
    pooled: dict[str, dict[int, dict]] = defaultdict(dict)
    for f in sorted(root.glob("*/metrics.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        m = LABEL.match(r["label"])
        if not m:
            continue
        hurt, match, _, _ = counts(r)
        cell = pooled[m["model"]].setdefault(int(m["epoch"]), {"hurt": 0, "match": 0, "acc": [], "seeds": []})
        cell["hurt"] += hurt
        cell["match"] += match
        cell["acc"].append(r["clean_acc_eval"])
        cell["seeds"].append(int(m["seed"]))
    for model in pooled.values():
        for c in model.values():
            c["frac"] = c["match"] / c["hurt"] if c["hurt"] else float("nan")
            c["ci"] = list(wilson(c["match"], c["hurt"])) if c["hurt"] else [float("nan")] * 2
            c["acc_mean"] = float(np.mean(c["acc"]))
    return pooled


def write_report(root: Path, pooled: dict[str, dict[int, dict]]) -> None:
    lines = ["# SAE faithfulness over training", "",
             "Most-used features whose ablation hurts some class by >= 1 point, and the share of those "
             "that hurt their own preferred class, pooled over seeds at each saved epoch "
             "(95% Wilson interval). Accuracy is on the SAE evaluation images, mean over seeds.", ""]
    for model, by_epoch in pooled.items():
        lines += [f"## {model}", "",
                  "| Epoch | Seeds | Clean acc (%) | Hurt class = preferred | 95% CI |",
                  "|---|---|---|---|---|"]
        for e in sorted(by_epoch):
            c = by_epoch[e]
            ci = "-" if not c["hurt"] else f"{100 * c['ci'][0]:.0f}%-{100 * c['ci'][1]:.0f}%"
            share = "-" if not c["hurt"] else f"{c['match']}/{c['hurt']} ({100 * c['frac']:.0f}%)"
            lines.append(f"| {e} | {len(c['seeds'])} | {c['acc_mean']:.2f} | {share} | {ci} |")
        lines.append("")
    (root / "over_training.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "over_training.json").write_text(json.dumps(pooled, indent=2), encoding="utf-8")


def plot(root: Path, pooled: dict[str, dict[int, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"original": "#8a8a8a", "arch_only": "#2a6fdb"}
    names = {"original": "Original architecture", "arch_only": "Modern architecture"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for model, by_epoch in pooled.items():
        ep = sorted(by_epoch)
        col = colors.get(model, None)
        frac = np.array([100 * by_epoch[e]["frac"] for e in ep])
        lo = np.array([100 * by_epoch[e]["ci"][0] for e in ep])
        hi = np.array([100 * by_epoch[e]["ci"][1] for e in ep])
        label = names.get(model, model)
        ax1.plot(ep, frac, marker="o", color=col, label=label)
        ax1.fill_between(ep, lo, hi, color=col, alpha=0.15, linewidth=0)
        ax2.plot(ep, [by_epoch[e]["acc_mean"] for e in ep], marker="o", color=col, label=label)
    ax1.set(title="Ablation hurts the feature's own class", xlabel="Epoch", ylabel="% of features", ylim=(0, 100))
    ax2.set(title="Test accuracy", xlabel="Epoch", ylabel="%")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    ax1.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(root / "over_training.png", dpi=150)


def main(path: str) -> None:
    root = Path(path)
    pooled = collect(root)
    if not pooled:
        raise SystemExit(f"no <model>_e<epoch>_s<seed>/metrics.json under {root}")
    write_report(root, pooled)
    try:
        plot(root, pooled)
    except ImportError:
        print("[warn] matplotlib not installed; skipped over_training.png (pip install matplotlib)")
    print((root / "over_training.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/interp_over_training")
