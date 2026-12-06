"""
Collect the SAE-sensitivity sweep (scripts/run_sae_sensitivity.ps1) into one table.

    python summarize_sensitivity.py reports/sae_sensitivity reports/interp_seeds

The second argument is the default-settings run (k=16, 8x width, layer -2, SAE seed 0).
Writes <sweep_dir>/sensitivity.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODELS = [("original", "Original"), ("arch_only", "Modern architecture")]


def row(name: str, agg: dict) -> str:
    cells = []
    for key, _ in MODELS:
        g = agg.get(key)
        if not g or not g.get("hurt"):
            cells.append("-")
            continue
        lo, hi = g["ci"]
        cells.append(f"{100 * g['match'] / g['hurt']:.0f}% ({g['match']}/{g['hurt']}, {100 * lo:.0f}-{100 * hi:.0f}%)")
    gap = ""
    if all(agg.get(k, {}).get("hurt") for k, _ in MODELS):
        o, m = (agg[k]["match"] / agg[k]["hurt"] for k, _ in MODELS)
        gap = f"{100 * (m - o):+.0f}"
    return f"| {name} | " + " | ".join(cells) + f" | {gap} |"


def main(sweep: str, default: str | None = None) -> None:
    root = Path(sweep)
    lines = ["# SAE sensitivity", "",
             "Faithful share of the most-used features that hurt a class, pooled over model seeds "
             "42, 0, 1 (95% Wilson CI), with one SAE setting changed at a time.", "",
             "| SAE setting | " + " | ".join(n for _, n in MODELS) + " | Gap (pp) |",
             "|---|---|---|---|"]
    if default and (Path(default) / "aggregate.json").exists():
        lines.append(row("default (k=16, 8x, layer 4, seed 0)",
                         json.loads((Path(default) / "aggregate.json").read_text(encoding="utf-8"))))
    for d in sorted(p for p in root.iterdir() if (p / "aggregate.json").exists()):
        lines.append(row(d.name, json.loads((d / "aggregate.json").read_text(encoding="utf-8"))))
    md = "\n".join(lines) + "\n"
    (root / "sensitivity.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(*sys.argv[1:3])
