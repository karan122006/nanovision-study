"""Tests for nanovision.interp (SAE study) and nanovision.evals (robustness)."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nanovision.evals import CORRUPTIONS, corrupt, expected_calibration_error, reliability_diagram
from nanovision.interp import (
    TopKSAE,
    ablate_features,
    cache_residuals,
    feature_class_stats,
    image_feature_acts,
    images_to_tensor,
    logits_from,
    residual_at,
    train_sae,
)
from nanovision.model.config import TrainConfig, ViTConfig
from nanovision.model.vit import ViT
from nanovision.utils.checkpoint import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def _vit(**kw):
    base = dict(d_model=32, n_layers=3, n_heads=4)
    base.update(kw)
    torch.manual_seed(0)
    return ViT(ViTConfig(**base)).eval()


def _imgs(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((n, 32, 32, 3)) * 255).astype(np.uint8), rng.integers(0, 10, n)


# ---------------------------------------------------------------------------
# Forward-pass split
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(), dict(pool="gap", pos_embed="sincos"), dict(tokenizer="spt", lsa=True, pool="gap"),
    dict(tokenizer="conv", pool="seqpool"),
])
@pytest.mark.parametrize("layer", [0, 1, -1])
def test_split_forward_matches_model(kw, layer):
    m = _vit(**kw)
    x = torch.randn(3, 3, 32, 32)
    assert torch.allclose(logits_from(m, residual_at(m, x, layer), layer), m(x), atol=1e-5)


def test_bad_layer_raises():
    with pytest.raises(ValueError):
        residual_at(_vit(), torch.randn(1, 3, 32, 32), 7)


# ---------------------------------------------------------------------------
# SAE
# ---------------------------------------------------------------------------

def test_topk_exact_sparsity_and_unit_decoder():
    sae = TopKSAE(16, 64, k=5)
    z = sae.encode(torch.randn(100, 16))
    assert ((z > 0).sum(1) <= 5).all()
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(64), atol=1e-5)


def test_sae_learns_sparse_dictionary():
    torch.manual_seed(0)
    true_dirs = torch.nn.functional.normalize(torch.randn(32, 16), dim=1)
    codes = torch.zeros(4000, 32)
    idx = torch.randint(0, 32, (4000, 3))
    codes.scatter_(1, idx, torch.rand(4000, 3) + 0.5)
    x = codes @ true_dirs + 3.0                                     # offset tests centring
    sae, res = train_sae(x, n_features=64, k=3, epochs=30, batch_size=256, lr=3e-3)
    assert res.fve > 0.8, res
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(64), atol=1e-4)


def test_ablating_nothing_is_identity_and_stats_shapes():
    m = _vit()
    imgs, lab = _imgs(48)
    X = cache_residuals(m, imgs, 1, "cpu", tokens_per_image=8)
    assert X.shape == (48 * 8, 32)
    sae, _ = train_sae(X, 64, 4, epochs=2, batch_size=128)
    acts = image_feature_acts(m, sae, imgs, 1, "cpu")
    st = feature_class_stats(acts, lab)
    assert acts.shape == (48, 64) and st.top_images.shape == (64, 16)
    assert ((st.selectivity >= 0) & (st.selectivity <= 1)).all()
    dead = [int(i) for i in torch.nonzero(~st.alive).flatten()[:2]]
    alive = [int(i) for i in torch.nonzero(st.alive).flatten()[:3]]
    ab = ablate_features(m, sae, imgs, lab, 1, dead + alive, "cpu")
    with torch.no_grad():
        base = (m(images_to_tensor(imgs)).argmax(1).numpy() == lab).mean() * 100
    assert abs(ab["base_acc"] - base) < 1e-6
    if dead:
        assert torch.all(ab["delta_pp"][: len(dead)] == 0)          # never-active feature: no effect


def test_selectivity_detects_class_feature():
    acts = torch.zeros(100, 2)
    lab = np.repeat(np.arange(10), 10)
    acts[lab == 3, 0] = 1.0                                         # fires only on class 3
    acts[:, 1] = 1.0                                                # fires on everything
    st = feature_class_stats(acts, lab)
    assert st.selectivity[0] == 1.0 and st.top_class[0] == 3 and st.purity16[0] >= 10 / 16
    assert st.selectivity[1] == 0.0


# ---------------------------------------------------------------------------
# Corruptions + calibration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruption_shape_determinism_and_monotone(name):
    imgs, _ = _imgs(16)
    a = corrupt(imgs, name, 3, seed=1)
    assert a.shape == imgs.shape and a.dtype == np.uint8
    assert np.array_equal(a, corrupt(imgs, name, 3, seed=1))
    d1 = np.abs(corrupt(imgs, name, 1).astype(int) - imgs).mean()
    d5 = np.abs(corrupt(imgs, name, 5).astype(int) - imgs).mean()
    assert d5 >= d1


def test_ece_bounds():
    y = torch.randint(0, 10, (500,))
    perfect = torch.nn.functional.one_hot(y, 10).float()
    assert expected_calibration_error(perfect, y) < 1e-6
    wrong = torch.nn.functional.one_hot((y + 1) % 10, 10).float()
    assert abs(expected_calibration_error(wrong, y) - 1.0) < 1e-6


def test_reliability_diagram_writes_png(tmp_path):
    p = torch.softmax(torch.randn(200, 10), 1)
    out = reliability_diagram(p, torch.randint(0, 10, (200,)), tmp_path / "r.png", "t")
    assert out.exists() and out.stat().st_size > 1000


# ---------------------------------------------------------------------------
# End-to-end CLIs on a tiny synthetic CIFAR-format dataset
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    d = root / "data" / "cifar-10-batches-py"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    def mk(n):
        return {b"data": rng.integers(0, 256, (n, 3072), dtype=np.uint8),
                b"labels": rng.integers(0, 10, n).tolist()}
    for i in range(1, 6):
        pickle.dump(mk(40), open(d / f"data_batch_{i}", "wb"))
    pickle.dump(mk(60), open(d / "test_batch", "wb"))
    ckpts = []
    for name, kw in (("a", {}), ("b", dict(pool="gap", tokenizer="spt", lsa=True))):
        m = _vit(**kw)
        p = root / name / "vit_best.pt"
        save_checkpoint(p, m, torch.optim.AdamW(m.parameters()), 1, 10.0,
                        m.config, TrainConfig(), "vit")
        ckpts.append(str(p))
    return root, ckpts


def _run(args, cwd):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r


def test_interp_sae_cli(tiny_setup):
    root, ckpts = tiny_setup
    out = root / "interp"
    _run([str(ROOT / "interp_sae.py"), "--ckpt", *ckpts, "--labels", "a", "b",
          "--data_dir", str(root / "data"), "--out_dir", str(out), "--device", "cpu",
          "--n_train_images", "100", "--tokens_per_image", "8", "--n_eval", "60",
          "--expansion", "2", "--k", "4", "--epochs", "2",
          "--ablate_top", "3", "--ablate_random", "3", "--grid_features", "3"], ROOT)
    res = json.loads((out / "comparison.json").read_text())
    assert [r["label"] for r in res] == ["a", "b"]
    assert (out / "comparison.md").exists() and (out / "a" / "grid_most_used.png").exists()


def test_interp_sae_holdout_uses_disjoint_halves(tiny_setup):
    root, ckpts = tiny_setup
    out = root / "interp_holdout"
    _run([str(ROOT / "interp_sae.py"), "--ckpt", ckpts[0], "--labels", "a",
          "--data_dir", str(root / "data"), "--out_dir", str(out), "--device", "cpu",
          "--n_train_images", "100", "--tokens_per_image", "8", "--n_eval", "60",
          "--expansion", "2", "--k", "4", "--epochs", "2", "--holdout",
          "--ablate_top", "3", "--ablate_random", "3", "--grid_features", "0"], ROOT)
    r = json.loads((out / "a" / "metrics.json").read_text())
    assert r["holdout"] and r["n_select_images"] == 30 and r["n_ablate_images"] == 30
    assert "--holdout" in (out / "comparison.md").read_text()


def test_robustness_cli(tiny_setup):
    root, ckpts = tiny_setup
    out = root / "rob"
    _run([str(ROOT / "evaluate_robustness.py"), "--ckpt", ckpts[0], ckpts[1], ckpts[0],
          "--labels", "x", "y", "x", "--data_dir", str(root / "data"), "--out_dir", str(out),
          "--device", "cpu", "--severities", "1", "5", "--corruptions", "jpeg", "contrast", "--calibrate"], ROOT)
    agg = json.loads((out / "robustness.json").read_text())["aggregate"]
    assert agg["x"]["n_seeds"] == 2 and agg["y"]["n_seeds"] == 1
    assert agg["x"]["clean_acc"][1] == 0.0                          # same ckpt twice: zero std


def test_temperature_scaling_fixes_underconfidence():
    sys.path.insert(0, str(ROOT))
    from evaluate_robustness import fit_temperature
    torch.manual_seed(0)
    y = torch.randint(0, 10, (4000,))
    sharp = torch.nn.functional.one_hot(y, 10).float() * 6 + torch.randn(4000, 10)
    soft = sharp / 4.0                                          # same argmax, underconfident
    T = fit_temperature(soft[:2000], y[:2000])
    assert T < 1.0
    before = expected_calibration_error(soft[2000:].softmax(1), y[2000:])
    after = expected_calibration_error((soft[2000:] / T).softmax(1), y[2000:])
    assert after < before
