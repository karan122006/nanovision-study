"""
Seed-level statistics for the original-vs-modern comparison.

Pooled Wilson and feature-bootstrap intervals treat every feature as independent,
but features come from only three trained models per architecture. Here each
trained model (seed) is one observation: per-seed faithful share and per-seed
mean rank, compared with Welch's t-test (two-sided) and a t-based 95% interval
for the difference in means.

    python seed_level_stats.py reports/interp_seeds_holdout reports/interp_cifar100_holdout
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from aggregate_interp import counts
from faithfulness_classfree import average_rank

PAIRS = [("original", "arch_only")]


def per_seed(root: Path) -> dict[str, dict[str, list[float]]]:
    out: dict = defaultdict(lambda: defaultdict(list))
    for d in sorted(p for p in root.iterdir() if (p / "metrics.json").exists()):
        group = re.sub(r"_s\d+$", "", d.name)
        r = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        hurt, match, _, _ = counts(r)
        if hurt:
            out[group]["share"].append(match / hurt)
        with open(d / "ablations.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        head = rows[0]
        classes = [h[len("delta_"):] for h in head if h.startswith("delta_")]
        i0 = head.index(f"delta_{classes[0]}")
        ranks = [average_rank(np.array([float(v) for v in row[i0:i0 + len(classes)]]))[classes.index(row[2])]
                 / (len(classes) - 1) for row in rows[1:] if row[0] == "most_used"]
        out[group]["rank"].append(float(np.mean(ranks)))
    return out


def t_cdf(x: float, df: float) -> float:
    """Student-t CDF by numerical integration of the density (no SciPy dependency)."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    grid = np.linspace(0.0, abs(x), 20001)
    area = np.trapezoid(c * (1 + grid ** 2 / df) ** (-(df + 1) / 2), grid) if hasattr(np, "trapezoid") \
        else np.trapz(c * (1 + grid ** 2 / df) ** (-(df + 1) / 2), grid)
    return 0.5 + math.copysign(area, x)


def t_ppf(q: float, df: float) -> float:
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def compare(a: list[float], b: list[float]) -> str:
    a, b = np.array(a), np.array(b)
    diff = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = diff / se
    p = 2 * (1 - t_cdf(abs(t), df))
    half = t_ppf(0.975, df) * se
    return (f"{a.mean():.3f} ± {a.std(ddof=1):.3f} vs {b.mean():.3f} ± {b.std(ddof=1):.3f}; "
            f"difference {diff:+.3f} (95% CI {diff - half:+.3f} to {diff + half:+.3f}), "
            f"Welch t = {t:.2f}, df = {df:.1f}, p = {p:.4f}")


def main(roots: list[str]) -> None:
    lines = ["# Seed-level statistics", "",
             "Each trained model is one observation (n = 3 seeds per architecture). "
             "Mean ± SD across seeds; Welch's t-test, two-sided.", ""]
    for root in roots:
        data = per_seed(Path(root))
        for a, b in PAIRS:
            if a not in data or b not in data:
                continue
            lines.append(f"## {Path(root).name}: {a} vs {b}")
            for m in ("share", "rank"):
                if data[a][m] and data[b][m]:
                    lines.append(f"- {m}: per seed {a} {[round(v, 3) for v in data[a][m]]}, "
                                 f"{b} {[round(v, 3) for v in data[b][m]]}; {compare(data[a][m], data[b][m])}")
            lines.append("")
    md = "\n".join(lines)
    Path(roots[0], "seed_level.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(sys.argv[1:] or ["reports/interp_seeds_holdout", "reports/interp_cifar100_holdout"])
