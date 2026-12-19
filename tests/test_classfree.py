"""faithfulness_classfree: rank and specificity from ablations.csv."""

from __future__ import annotations

import csv

import numpy as np
import pytest

import faithfulness_classfree as fc


def test_average_rank_handles_ties():
    assert fc.average_rank(np.array([0.0, -2.0, 0.0, 1.0])).tolist() == [1.5, 0.0, 1.5, 3.0]


def test_measures_on_known_ablations(tmp_path):
    classes = ["a", "b", "c", "d", "e"]
    d = tmp_path / "m_s0"
    d.mkdir()
    with open(d / "ablations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "feature", "top_class", "selectivity", "purity16", "freq", "overall_delta_pp"]
                   + [f"delta_{c}" for c in classes])
        w.writerow(["most_used", 1, "a", 0.9, 1, 0.1, -1, -4, 0, 0, 0, 0])   # hurts its own class most
        w.writerow(["most_used", 2, "c", 0.9, 1, 0.1, -1, -2, 0, 0, 0, 0])   # hurts another class
        w.writerow(["random", 3, "b", 0.1, 1, 0.1, 0, 0, 0, 0, 0, 0])        # no effect: all tied
    g = fc.load(tmp_path)["m"]
    m = fc.measures(g["most_used"], np.random.default_rng(0))
    assert m["pref_drop"] == pytest.approx(-2.0)                 # -4 and 0
    assert m["specificity"] == pytest.approx((-4 - 0 + 0 - (-0.5)) / 2)
    assert m["rank"] == pytest.approx((0 + 2.5 / 4) / 2)         # most hurt; tied middle
    assert fc.measures(g["random"], np.random.default_rng(0))["rank"] == pytest.approx(0.5)
    assert "| m | most-used |" in fc.report([str(tmp_path)])


def test_seed_level_t_distribution_matches_tables():
    import seed_level_stats as s
    assert s.t_ppf(0.975, 4) == pytest.approx(2.776, abs=1e-3)
    assert s.t_ppf(0.975, 30) == pytest.approx(2.042, abs=1e-3)
    assert 2 * (1 - s.t_cdf(2.776, 4)) == pytest.approx(0.05, abs=1e-3)
    out = s.compare([0.375, 0.353, 0.5], [0.812, 0.929, 0.889])
    assert "difference +0.467" in out and "p = 0.0017" in out
