"""Headline chart for the README: SAE faithfulness and accuracy per architecture change (3 seeds)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = [("original", "Original ViT"), ("orig_gap", "+ average pooling"),
         ("orig_sptlsa", "+ SPT + LSA"), ("orig_sincos", "+ sin-cos positions"),
         ("orig_dp", "+ drop-path"), ("arch_only", "All four (modern architecture)")]


def main(src: str = "reports/interp_seeds/aggregate.json", out: str = "docs/img/faithfulness.png") -> None:
    agg = json.loads(Path(src).read_text(encoding="utf-8"))
    rows = [(name, agg[k]) for k, name in ORDER if k in agg]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    y = list(range(len(rows)))[::-1]
    for yi, (name, g) in zip(y, rows):
        frac = 100 * g["match"] / g["hurt"]
        lo, hi = (100 * v for v in g["ci"])
        col = "#2a6fdb" if name.startswith("All four") else ("#8a8a8a" if name.startswith("Original") else "#9db8e8")
        ax.barh(yi, frac, color=col, height=0.62)
        ax.plot([lo, hi], [yi, yi], color="#222", lw=1.2)
        ax.text(101, yi, f"{frac:.0f}%  ({g['match']}/{g['hurt']})   acc {g['clean_acc_mean']:.1f}%",
                va="center", fontsize=9)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Of the most-used SAE features whose removal changes accuracy, % that hurt their own class (95% CI)", fontsize=8.5)
    ax.set_title("Architecture, not training recipe, makes a small ViT's features faithful (3 seeds, held-out)",
                 fontsize=10.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.subplots_adjust(right=0.72)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
