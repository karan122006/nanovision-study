"""
Main effects and interactions of the 2^4 architecture factorial (scripts/run_factorial.ps1).

Reads <dir>/fact_<pool><pos><spt><dp>_s<seed>/metrics.json. For every run, the
outcome is the faithful share of the most-used features that hurt some class
(hurt class = preferred class), weighted by how many features hurt a class.
A weighted linear model on +/-1 coded factors with all two-way interactions
gives each effect in percentage points (switching the factor from off to on);
95% intervals come from resampling seeds within each cell (2,000 bootstraps).

Accuracy confound (claim C2): the same model with test accuracy added as a
covariate, so its coefficient says how much faithfulness follows accuracy once
the architecture is known, plus the rank correlation across the 16 cells.

    python analyze_factorial.py reports/interp_factorial
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from aggregate_interp import counts

FACTORS = ["avg pooling", "sin-cos positions", "SPT + LSA", "drop-path"]
LABEL = re.compile(r"^fact_(?P<bits>[01]{4})_s(?P<seed>\d+)$")


def load_runs(root: Path) -> list[dict]:
    runs = []
    for f in sorted(root.glob("fact_*/metrics.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        m = LABEL.match(r["label"])
        if not m:
            continue
        hurt, match, _, _ = counts(r)
        runs.append({"bits": m["bits"], "seed": int(m["seed"]), "hurt": hurt, "match": match,
                     "acc": r["clean_acc_eval"]})
    return runs


def design(bits_list: list[str], acc: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    x = np.array([[1.0 if b == "1" else -1.0 for b in bits] for bits in bits_list])
    cols, names = [np.ones(len(x))], ["intercept"]
    for i, f in enumerate(FACTORS):
        cols.append(x[:, i])
        names.append(f)
    for i, j in itertools.combinations(range(4), 2):
        cols.append(x[:, i] * x[:, j])
        names.append(f"{FACTORS[i]} x {FACTORS[j]}")
    if acc is not None:
        cols.append((acc - acc.mean()) / 10.0)          # per 10 accuracy points
        names.append("accuracy (per 10 points)")
    return np.column_stack(cols), names


def fit(runs: list[dict], with_acc: bool = False) -> tuple[np.ndarray, list[str]]:
    y = np.array([r["match"] / r["hurt"] if r["hurt"] else 0.0 for r in runs])
    w = np.array([r["hurt"] for r in runs], dtype=float)
    X, names = design([r["bits"] for r in runs], np.array([r["acc"] for r in runs]) if with_acc else None)
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta, names


def bootstrap(runs: list[dict], with_acc: bool, n: int = 2000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cells = defaultdict(list)
    for r in runs:
        cells[r["bits"]].append(r)
    out = []
    for _ in range(n):
        sample = [c[i] for c in cells.values() for i in rng.integers(0, len(c), len(c))]
        out.append(fit(sample, with_acc)[0])
    return np.array(out)


def effect_scale(name: str) -> float:
    # +/-1 coding: switching a factor on moves the prediction by 2*beta; accuracy is per unit
    return 1.0 if name.startswith("accuracy") else 2.0


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def report(root: Path) -> str:
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f"no fact_XXXX_sN/metrics.json under {root}")
    cells = defaultdict(list)
    for r in runs:
        cells[r["bits"]].append(r)

    lines = ["# Architecture factorial", "",
             f"{len(runs)} runs in {len(cells)} cells. Bits: " + ", ".join(FACTORS) + " (1 = on).", "",
             "| Cell | Changes on | Seeds | Accuracy (%) | Faithful features | Share |",
             "|---|---|---|---|---|---|"]
    cell_acc, cell_share = [], []
    for bits in sorted(cells, key=lambda b: (b.count("1"), b)):
        rs = cells[bits]
        hurt, match = sum(r["hurt"] for r in rs), sum(r["match"] for r in rs)
        on = ", ".join(f for f, b in zip(FACTORS, bits) if b == "1") or "none (original)"
        acc = np.mean([r["acc"] for r in rs])
        share = match / hurt if hurt else float("nan")
        cell_acc.append(acc)
        cell_share.append(share)
        lines.append(f"| {bits} | {on} | {len(rs)} | {acc:.2f} | {match}/{hurt} | "
                     f"{'-' if hurt == 0 else f'{100 * share:.0f}%'} |")

    for with_acc, title in ((False, "Effects on faithfulness"),
                            (True, "Effects with accuracy as a covariate (confound check)")):
        beta, names = fit(runs, with_acc)
        boot = bootstrap(runs, with_acc)
        lines += ["", f"## {title}", "",
                  "Percentage points of faithful share when the factor is switched on "
                  "(averaged over the other factors); 95% bootstrap interval over seeds.", "",
                  "| Term | Effect (pp) | 95% CI |", "|---|---|---|"]
        for j, name in enumerate(names[1:], 1):
            s = 100 * effect_scale(name)
            lo, hi = np.percentile(boot[:, j] * s, [2.5, 97.5])
            flag = " *" if lo > 0 or hi < 0 else ""
            lines.append(f"| {name} | {beta[j] * s:+.1f}{flag} | {lo:+.1f} to {hi:+.1f} |")
    ok = ~np.isnan(cell_share)
    rho = spearman(np.array(cell_acc)[ok], np.array(cell_share)[ok])
    lines += ["", f"Rank correlation between cell accuracy and cell faithfulness: Spearman ρ = {rho:.2f} "
              f"over {int(ok.sum())} cells. `*` = interval excludes zero.", ""]
    md = "\n".join(lines)
    (root / "factorial.md").write_text(md, encoding="utf-8")
    return md


if __name__ == "__main__":
    print(report(Path(sys.argv[1] if len(sys.argv) > 1 else "reports/interp_factorial")))
