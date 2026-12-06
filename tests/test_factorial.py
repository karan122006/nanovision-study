"""analyze_factorial recovers known effects; summarize_sensitivity tabulates a sweep."""

from __future__ import annotations

import json

import numpy as np
import pytest

import analyze_factorial as af
import summarize_sensitivity as ss


def _run(root, bits, seed, hurt, match, acc):
    d = root / f"fact_{bits}_s{seed}"
    d.mkdir(parents=True)
    d.joinpath("metrics.json").write_text(json.dumps({
        "label": d.name, "clean_acc_eval": acc,
        "ablation_most_used": {"n": 48, "frac_hurt_any_class_ge_1pp": hurt / 48,
                               "hurt_class_is_preferred_class": match / hurt},
        "ablation_random": {"n": 48, "frac_hurt_any_class_ge_1pp": 0.0},
    }))


def test_recovers_main_effect_and_interaction(tmp_path):
    # truth: share = 0.4 + 0.2*[SPT+LSA] + 0.2*[sincos AND SPT+LSA]; accuracy unrelated
    rng = np.random.default_rng(0)
    for i in range(16):
        bits = format(i, "04b")
        share = 0.4 + 0.2 * (bits[2] == "1") + 0.2 * (bits[1] == "1" and bits[2] == "1")
        for seed in (0, 1, 2):
            _run(tmp_path, bits, seed, 20, round(share * 20), 80 + rng.normal())
    beta, names = af.fit(af.load_runs(tmp_path))
    eff = {n: 100 * af.effect_scale(n) * b for n, b in zip(names, beta)}
    # SPT main effect averaged over sincos: 20 + 10 = 30 pp; sincos: 10; interaction term: 10
    assert eff["SPT + LSA"] == pytest.approx(30, abs=1)
    assert eff["sin-cos positions"] == pytest.approx(10, abs=1)
    assert eff["sin-cos positions x SPT + LSA"] == pytest.approx(10, abs=1)
    assert abs(eff["drop-path"]) < 1 and abs(eff["avg pooling"]) < 1
    md = af.report(tmp_path)
    assert "| 1111 |" in md and "Spearman" in md and "accuracy (per 10 points)" in md


def test_sensitivity_table(tmp_path):
    for name, (o, m) in {"default": ((17, 39), (39, 43)), "sweep/k8": ((10, 30), (30, 35))}.items():
        d = tmp_path / name
        d.mkdir(parents=True)
        d.joinpath("aggregate.json").write_text(json.dumps({
            "original": {"hurt": o[1], "match": o[0], "ci": [0.3, 0.6]},
            "arch_only": {"hurt": m[1], "match": m[0], "ci": [0.78, 0.96]}}))
    ss.main(str(tmp_path / "sweep"), str(tmp_path / "default"))
    md = (tmp_path / "sweep" / "sensitivity.md").read_text()
    assert "| default (k=16" in md and "| k8 |" in md and "+47" in md
