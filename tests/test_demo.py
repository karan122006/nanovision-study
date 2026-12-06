"""The per-image explainer behind the demo."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from nanovision.demo.explain import Explainer, overlay, upscale
from nanovision.interp.analysis import images_to_tensor
from nanovision.interp.sae import TopKSAE
from nanovision.interp.vit_hooks import residual_at
from nanovision.model.config import ViTConfig
from nanovision.model.vit import ViT

CLASSES = [str(i) for i in range(10)]


def _setup(**arch):
    torch.manual_seed(0)
    model = ViT(ViTConfig(n_layers=2, d_model=32, n_heads=2, **arch)).eval()
    sae = TopKSAE(32, 128, 8)
    img = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    sae.fit_normalisation(residual_at(model, images_to_tensor(img[None]), 0)[0])
    meta = {"top_class": [f % 10 for f in range(128)], "selectivity": [0.5] * 128}
    return Explainer(model, sae, 0, meta, CLASSES), img


@pytest.mark.parametrize("arch", [dict(), dict(tokenizer="spt", lsa=True, pool="gap", pos_embed="sincos")])
def test_explanation_is_consistent(arch):
    ex, img = _setup(**arch)
    e = ex.explain(img, top_n=5)
    with torch.no_grad():
        direct = torch.softmax(ex.model(images_to_tensor(img[None])), -1)[0].numpy()
    assert np.allclose(e.probs, direct, atol=1e-5)          # split forward == full forward
    assert 0 < len(e.features) <= 5
    acts = [f.activation for f in e.features]
    assert acts == sorted(acts, reverse=True) and acts[-1] > 0
    for f in e.features:
        assert f.heatmap.shape == (8, 8)
        assert f.heatmap.max() <= f.activation + 1e-6        # peak may sit on the [CLS] token
        assert f.prob_before == pytest.approx(float(e.probs[f.preferred_class]))
        assert f.faithful == (f.prob_after < f.prob_before)


def test_load_from_folder(tmp_path):
    ex, img = _setup()
    torch.save({"model_config": ex.model.config.to_dict(), "model_state_dict": ex.model.state_dict()},
               tmp_path / "model.pt")
    torch.save({"state_dict": ex.sae.state_dict(), "d_in": 32, "n_features": 128, "k": 8, "layer": 0},
               tmp_path / "sae.pt")
    (tmp_path / "features.json").write_text(json.dumps(
        {"top_class": ex.top_class.tolist(), "selectivity": ex.selectivity.tolist()}))
    ex2 = Explainer.load(tmp_path, CLASSES)
    assert np.allclose(ex.explain(img).probs, ex2.explain(img).probs)


def test_overlay_and_upscale_shapes():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    hm = np.zeros((8, 8))
    hm[0, 0] = 1.0
    o = overlay(img, hm)
    assert o.shape == (256, 256, 3) and o.dtype == np.uint8
    assert o[0, 0].sum() > 0 and o[-1, -1].sum() == 0       # only the hot patch is tinted
    assert upscale(img, 4).shape == (128, 128, 3)
