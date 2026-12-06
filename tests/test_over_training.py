"""plot_faithfulness_over_training: pooling across seeds per epoch."""

from __future__ import annotations

import json

import pytest

import plot_faithfulness_over_training as pot


def _metrics(root, model, epoch, seed, hurt_frac, pref_frac, acc):
    d = root / f"{model}_e{epoch:03d}_s{seed}"
    d.mkdir(parents=True)
    d.joinpath("metrics.json").write_text(json.dumps({
        "label": d.name, "clean_acc_eval": acc,
        "ablation_most_used": {"n": 48, "frac_hurt_any_class_ge_1pp": hurt_frac,
                               "hurt_class_is_preferred_class": pref_frac},
        "ablation_random": {"n": 48, "frac_hurt_any_class_ge_1pp": 0.0},
    }))


def test_pools_seeds_per_epoch(tmp_path):
    # epoch 10: seed 42 has 12 hurt / 6 match, seed 0 has 24 hurt / 18 match -> 24/36
    _metrics(tmp_path, "arch_only", 10, 42, 12 / 48, 0.5, 60.0)
    _metrics(tmp_path, "arch_only", 10, 0, 24 / 48, 0.75, 62.0)
    _metrics(tmp_path, "arch_only", 100, 42, 12 / 48, 1.0, 90.0)
    _metrics(tmp_path, "original", 10, 42, 0.0, float("nan"), 50.0)   # nothing hurt
    (tmp_path / "comparison.json").write_text("[]")                    # ignored
    pooled = pot.collect(tmp_path)
    c = pooled["arch_only"][10]
    assert (c["hurt"], c["match"]) == (36, 24)
    assert c["frac"] == pytest.approx(24 / 36) and c["acc_mean"] == 61.0
    assert c["ci"][0] < c["frac"] < c["ci"][1]
    assert pooled["original"][10]["hurt"] == 0
    pot.write_report(tmp_path, pooled)
    md = (tmp_path / "over_training.md").read_text()
    assert "24/36 (67%)" in md and "| 10 | 1 | 50.00 | - | - |" in md
    pytest.importorskip("matplotlib")
    pot.plot(tmp_path, pooled)
    assert (tmp_path / "over_training.png").stat().st_size > 1000
