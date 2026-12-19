"""mechanism_analysis: concentration (m50) and compensation on tiny models."""

from __future__ import annotations

import pickle

import numpy as np
import torch

import mechanism_analysis as ma
from nanovision.model.config import TrainConfig, ViTConfig
from nanovision.model.vit import ViT
from nanovision.utils.checkpoint import save_checkpoint


def _cifar(root, n_train=200, n_test=200):
    d = root / "cifar-10-batches-py"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    mk = lambda n: {b"data": rng.integers(0, 256, (n, 3072), dtype=np.uint8),
                    b"labels": rng.integers(0, 10, n).tolist()}
    for i in range(1, 6):
        pickle.dump(mk(n_train // 5), open(d / f"data_batch_{i}", "wb"))
    pickle.dump(mk(n_test), open(d / "test_batch", "wb"))


def test_mechanism_end_to_end(tmp_path):
    _cifar(tmp_path / "data")
    ckpts, labels = [], []
    for name, seed in (("original", 0), ("original", 1), ("modern", 0), ("modern", 1)):
        torch.manual_seed(seed)
        cfg = ViTConfig(n_layers=2, d_model=32, n_heads=2, **({} if name == "original" else
                        dict(tokenizer="spt", lsa=True, pool="gap", pos_embed="sincos")))
        m = ViT(cfg)
        p = tmp_path / f"{name}_s{seed}.pt"
        save_checkpoint(p, m, torch.optim.AdamW(m.parameters()), 1, 0.0, cfg, TrainConfig())
        ckpts.append(str(p))
        labels.append(f"{name}_s{seed}")
    ma.main(["--ckpt", *ckpts, "--labels", *labels, "--data_dir", str(tmp_path / "data"),
             "--out_dir", str(tmp_path / "out"), "--device", "cpu", "--layer", "0",
             "--n_train_images", "100", "--tokens_per_image", "8", "--expansion", "2", "--k", "4",
             "--epochs", "1", "--n_eval", "200", "--n_features", "4"])
    md = (tmp_path / "out" / "mechanism.md").read_text()
    assert "| original | 2 |" in md and "| modern | 2 |" in md and "modern vs original" in md
    r = __import__("json").loads((tmp_path / "out" / "modern_s0" / "mechanism.json").read_text())
    assert len(r["m50_per_class"]) == 10 and all(1 <= v <= 33 for v in r["m50_per_class"])
    assert all(len(c) == 1 + len(ma.M_VALUES) for c in r["accuracy_curves"].values())


def test_compensation_is_zero_without_later_blocks():
    """With the SAE at the last block, the direct and output readouts coincide."""
    from nanovision.interp.analysis import images_to_tensor
    from nanovision.interp.sae import TopKSAE
    from nanovision.interp.vit_hooks import residual_at
    torch.manual_seed(0)
    m = ViT(ViTConfig(n_layers=2, d_model=32, n_heads=2)).eval()
    imgs = np.random.default_rng(0).integers(0, 256, (16, 32, 32, 3), dtype=np.uint8)
    sae = TopKSAE(32, 64, 8)
    sae.fit_normalisation(residual_at(m, images_to_tensor(imgs), 1).reshape(-1, 32))
    vals = [ma.compensation(m, sae, imgs, f, 0, 1, 1, "cpu") for f in range(64)]
    vals = [v for v in vals if v is not None]
    assert vals and all(abs(v) < 1e-4 for v in vals)
