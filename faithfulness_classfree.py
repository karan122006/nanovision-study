"""
Class-count-independent faithfulness measures from interp_sae.py's ablations.csv.

The headline metric ("of features whose removal hurts some class by >= 1 point,
the share whose most-hurt class is their preferred class") works on CIFAR-10, but
with 100 classes and 100 test images per class one image is a whole point, so
almost any removal "hurts some class" (the random control saturates) and the most-hurt
class is the minimum of 100 noisy numbers. These measures use every class's change:

- preferred-class drop: accuracy change of the feature's preferred class (pp)
- specificity: preferred-class change minus the mean change of the other classes (pp);
  negative = the removal hurts its own class more than the rest
- rank: where the preferred class falls among all classes ordered from most to
  least hurt, as a fraction (0 = most hurt, chance = 0.5; ties share their average rank)

Pooled over seeds per model; 95% intervals by bootstrapping features (2,000 resamples).

    python faithfulness_classfree.py reports/interp_cifar100 reports/interp_seeds
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def average_rank(x: np.ndarray) -> np.ndarray:
    """0-based ranks, ties get their mean rank."""
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def load(root: Path) -> dict[str, dict[str, list[tuple[np.ndarray, int]]]]:
    groups: dict = defaultdict(lambda: defaultdict(list))
    for f in sorted(root.glob("*/ablations.csv")):
        group = re.sub(r"_s\d+$", "", f.parent.name)
        with open(f, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        head = rows[0]
        classes = [h[len("delta_"):] for h in head if h.startswith("delta_")]
        i0 = head.index(f"delta_{classes[0]}")
        for r in rows[1:]:
            d = np.array([float(v) for v in r[i0:i0 + len(classes)]])
            groups[group][r[0]].append((d, classes.index(r[2])))
    return groups


def measures(items: list[tuple[np.ndarray, int]], rng: np.random.Generator) -> dict:
    pref = np.array([d[p] for d, p in items])
    spec = np.array([d[p] - (d.sum() - d[p]) / (len(d) - 1) for d, p in items])
    rank = np.array([average_rank(d)[p] / (len(d) - 1) for d, p in items])

    def ci(x):
        b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        return [float(v) for v in np.percentile(b, [2.5, 97.5])]

    return {"n": len(items), "n_classes": len(items[0][0]),
            "pref_drop": float(pref.mean()), "pref_drop_ci": ci(pref),
            "specificity": float(spec.mean()), "specificity_ci": ci(spec),
            "rank": float(rank.mean()), "rank_ci": ci(rank)}


def report(roots: list[str]) -> str:
    rng = np.random.default_rng(0)
    lines = ["# Class-count-independent faithfulness", "",
             "Specificity = preferred-class accuracy change minus the mean change of the other classes "
             "(pp; more negative = more faithful). Rank = position of the preferred class among all "
             "classes from most to least hurt (0 = most hurt, chance 0.5). Pooled over seeds; 95% "
             "bootstrap intervals over features.", "",
             "| Run | Model | Features | n | Preferred-class change (pp) | Specificity (pp) | Rank |",
             "|---|---|---|---|---|---|---|"]
    for root in roots:
        for group, sets in sorted(load(Path(root)).items()):
            for name in ("most_used", "random"):
                if name not in sets:
                    continue
                m = measures(sets[name], rng)
                f = lambda k: f"{m[k]:+.2f} ({m[k + '_ci'][0]:+.2f} to {m[k + '_ci'][1]:+.2f})"
                lines.append(f"| {Path(root).name} ({m['n_classes']} classes) | {group} | {name.replace('_', '-')} "
                             f"| {m['n']} | {f('pref_drop')} | {f('specificity')} | "
                             f"{m['rank']:.2f} ({m['rank_ci'][0]:.2f}-{m['rank_ci'][1]:.2f}) |")
    md = "\n".join(lines) + "\n"
    Path(roots[0], "classfree.md").write_text(md, encoding="utf-8")
    return md


if __name__ == "__main__":
    print(report(sys.argv[1:] or ["reports/interp_cifar100", "reports/interp_seeds"]))
