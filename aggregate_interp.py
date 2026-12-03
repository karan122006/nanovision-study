"""
Pool SAE-ablation results across seeds.

interp_sae.py writes one entry per checkpoint; labels ending in _s<seed>
(e.g. orig_gap_s0, orig_gap_s1, orig_gap_s42) are grouped. Per group this
reports clean accuracy (mean +/- std), and the faithfulness count pooled over
seeds: features whose ablation hurts some class by >= 1 point, and how many
of those hurt their preferred class, with a Wilson 95% interval.

    python aggregate_interp.py reports/interp_seeds
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import OrderedDict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def counts(r: dict) -> tuple[int, int, int, int]:
    a, b = r["ablation_most_used"], r["ablation_random"]
    hurt = round(a.get("frac_hurt_any_class_ge_1pp", 0) * a.get("n", 0))
    frac = a.get("hurt_class_is_preferred_class", float("nan"))
    match = 0 if hurt == 0 or frac != frac else round(frac * hurt)
    rhurt = round(b.get("frac_hurt_any_class_ge_1pp", 0) * b.get("n", 0))
    return hurt, match, rhurt, b.get("n", 0)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    results = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in results:
        groups.setdefault(re.sub(r"_s\d+$", "", r["label"]), []).append(r)

    lines = [
        "# SAE faithfulness pooled across seeds", "",
        "Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, "
        "pooled over seeds, the most-used features whose ablation hurts some class by "
        ">= 1 point and how many of those hurt their preferred class.", "",
        "| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    summary = {}
    for name, rs in groups.items():
        accs = [r["clean_acc_eval"] for r in rs]
        mean = sum(accs) / len(accs)
        std = (sum((a - mean) ** 2 for a in accs) / (len(accs) - 1)) ** 0.5 if len(accs) > 1 else None
        c = [counts(r) for r in rs]
        hurt, match = sum(x[0] for x in c), sum(x[1] for x in c)
        rh, rn = sum(x[2] for x in c), sum(x[3] for x in c)
        lo, hi = wilson(match, hurt)
        seeds = ", ".join(re.search(r"_s(\d+)$", r["label"]).group(1) if re.search(r"_s(\d+)$", r["label"]) else "?" for r in rs)
        per_seed = ", ".join(f"{x[1]}/{x[0]}" for x in c)
        acc_s = f"{mean:.2f}" + (f" ± {std:.2f}" if std is not None else "")
        rate = f"{match}/{hurt} ({match / hurt:.0%})" if hurt else "-"
        lines.append(f"| {name} | {seeds} | {acc_s} | {rate} | {lo:.0%}-{hi:.0%} | {per_seed} | {rh}/{rn} |")
        summary[name] = {"seeds": seeds, "clean_acc_mean": mean, "clean_acc_std": std,
                         "hurt": hurt, "match": match, "ci": [lo, hi], "per_seed": per_seed,
                         "random_hurt": rh, "random_n": rn}
    lines += ["", "Intervals pool features across seeds, treating them as independent; "
              "seed-to-seed spread is shown in the Per seed column."]
    (out / "aggregate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "aggregate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/interp_seeds")
