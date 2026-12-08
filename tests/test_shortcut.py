"""Planted shortcuts, CIFAR-100 loading, and the SAE shortcut audit."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanovision.data.dataset import (
    class_names,
    create_classification_dataloaders,
    load_images,
    num_classes,
)
from nanovision.data.shortcut import Shortcut
from nanovision.interp.audit import auroc, predict
from nanovision.model.config import TrainConfig, ViTConfig
from nanovision.model.vit import ViT
from nanovision.utils.checkpoint import save_checkpoint


def test_shortcut_parse_stamp_poison():
    sc = Shortcut.parse("target=3,frac=0.5,size=4,color=255-0-255,corner=br")
    assert Shortcut.parse(sc.spec()) == sc
    imgs = np.zeros((10, 32, 32, 3), dtype=np.uint8)
    st = sc.stamp(imgs)
    assert (st[:, 28:, 28:] == [255, 0, 255]).all() and st[:, :28].sum() == 0 and imgs.sum() == 0
    labels = np.array([3] * 6 + [1] * 4)
    out, mask = sc.poison(imgs, labels, seed=0)
    assert mask.sum() == 3 and (labels[mask] == 3).all()
    assert (out[mask][:, 31, 31] == [255, 0, 255]).all() and out[~mask].sum() == 0
    with pytest.raises(ValueError):
        Shortcut.parse("target=1,sise=4")


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    pos = rng.integers(0, 4, (30, 3)).astype(float)          # many ties
    neg = rng.integers(0, 3, (40, 3)).astype(float)
    got = auroc(pos, neg)
    for j in range(3):
        p, n = pos[:, j][:, None], neg[:, j][None, :]
        want = ((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size)
        assert got[j] == pytest.approx(want)


def _write_cifar(root, imgs, labels, test_imgs, test_labels):
    d = root / "cifar-10-batches-py"
    d.mkdir(parents=True)
    flat = lambda x: x.transpose(0, 3, 1, 2).reshape(len(x), -1)
    chunks = np.array_split(np.arange(len(imgs)), 5)
    for i, c in enumerate(chunks, 1):
        pickle.dump({b"data": flat(imgs[c]), b"labels": labels[c].tolist()}, open(d / f"data_batch_{i}", "wb"))
    pickle.dump({b"data": flat(test_imgs), b"labels": test_labels.tolist()}, open(d / "test_batch", "wb"))


def test_cifar100_loader_and_poisoned_dataloader(tmp_path):
    d = tmp_path / "cifar-100-python"
    d.mkdir()
    rng = np.random.default_rng(0)
    for split, n in (("train", 50), ("test", 20)):
        pickle.dump({b"data": rng.integers(0, 256, (n, 3072), dtype=np.uint8),
                     b"fine_labels": rng.integers(0, 100, n).tolist()}, open(d / split, "wb"))
    pickle.dump({b"fine_label_names": [f"c{i}".encode() for i in range(100)]}, open(d / "meta", "wb"))
    x, y = load_images("cifar100", tmp_path, "test")
    assert x.shape == (20, 32, 32, 3) and y.max() < 100 and num_classes("cifar100") == 100
    assert class_names("cifar100", tmp_path)[7] == "c7"
    tr, te = create_classification_dataloaders(tmp_path, batch_size=8, dataset="cifar100", augment=False,
                                               shortcut="target=5,frac=1.0")
    assert len(tr.dataset) == 50 and len(te.dataset) == 20


def test_audit_finds_and_removes_a_learned_shortcut(tmp_path):
    """A tiny ViT trained where the cue is the only signal for class 0 learns it;
    the audit must see a high ASR and cut it by removing cue features."""
    import audit_shortcut

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = 600
    labels = rng.integers(0, 4, n)
    imgs = rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)
    sc = Shortcut.parse("target=0,frac=1.0,size=8,color=255-0-255,corner=br")
    imgs, _ = sc.poison(imgs, labels)
    test_lab = rng.integers(0, 4, 300)
    test_imgs = rng.integers(0, 256, (300, 32, 32, 3), dtype=np.uint8)
    _write_cifar(tmp_path / "data", imgs, labels, test_imgs, test_lab)

    cfg = ViTConfig(n_layers=2, d_model=32, n_heads=2, n_classes=10)
    model = ViT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    from nanovision.interp.analysis import images_to_tensor
    x, y = images_to_tensor(imgs), torch.as_tensor(labels)
    for _ in range(40):
        for i in range(0, n, 100):
            loss = torch.nn.functional.cross_entropy(model(x[i:i + 100]), y[i:i + 100])
            opt.zero_grad()
            loss.backward()
            opt.step()
    tc = TrainConfig(shortcut=sc.spec())
    ckpt = tmp_path / "m" / "vit_best.pt"
    save_checkpoint(ckpt, model, opt, 1, 0.0, cfg, tc)

    args = SimpleNamespace(shortcut=None, data_dir=str(tmp_path / "data"), out_dir=str(tmp_path / "out"),
                           seed=0, layer=0, n_train_images=600, tokens_per_image=16, expansion=4, k=8,
                           epochs=5, n_discovery=40, n_eval=150, random_draws=2)
    r = audit_shortcut.audit_one(str(ckpt), "toy_s0", args, torch.device("cpu"))
    assert r["asr"] > 80                                   # the model uses the cue
    assert r["detection"]["best_auroc"] > 0.9              # some feature detects it
    assert r["removal"][16]["asr"] < r["asr"] - 20         # removing cue features breaks it
    assert r["random"][16]["asr_mean"] > r["removal"][16]["asr"]
    assert r["removal"][16]["p_target"] < r["p_target"] - 20   # probability falls too, not just argmax
    assert r["random"][16]["p_target_mean"] > r["removal"][16]["p_target"]
    md = audit_shortcut.summarise([r], tmp_path / "out")
    assert "| toy |" in md
    assert (predict(model, test_imgs[:5], "cpu", layer=0) == model(images_to_tensor(test_imgs[:5])).argmax(-1).numpy()).all()


def test_cifar100_shortcut_end_to_end(tmp_path):
    """train_vit on CIFAR-100 with a planted shortcut, then the SAE study and the audit."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    d = tmp_path / "data" / "cifar-100-python"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 300), ("test", 200)):
        pickle.dump({b"data": rng.integers(0, 256, (n, 3072), dtype=np.uint8),
                     b"fine_labels": rng.integers(0, 100, n).tolist()}, open(d / split, "wb"))
    ck = tmp_path / "ck"

    def run(*args):
        r = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout

    out = run("train_vit.py", "--dataset", "cifar100", "--shortcut", "target=5,frac=1.0",
              "--preset", "tiny", "--max_epochs", "1", "--batch_size", "64", "--device", "cpu",
              "--data_dir", str(tmp_path / "data"), "--checkpoint_dir", str(ck),
              "--log_dir", str(tmp_path / "logs"), "--tracker", "none")
    assert "Shortcut planted" in out
    saved = torch.load(ck / "vit_best.pt", weights_only=False)
    assert saved["model_config"]["n_classes"] == 100
    assert saved["train_config"]["dataset"] == "cifar100" and "target=5" in saved["train_config"]["shortcut"]

    run("interp_sae.py", "--ckpt", str(ck / "vit_best.pt"), "--labels", "c100", "--device", "cpu",
        "--data_dir", str(tmp_path / "data"), "--out_dir", str(tmp_path / "interp"),
        "--n_train_images", "100", "--tokens_per_image", "8", "--n_eval", "100", "--expansion", "2",
        "--k", "4", "--epochs", "1", "--ablate_top", "2", "--ablate_random", "2", "--grid_features", "2")
    assert json.loads((tmp_path / "interp" / "comparison.json").read_text())[0]["label"] == "c100"
    run("audit_shortcut.py", "--ckpt", str(ck / "vit_best.pt"), "--labels", "c100_s0", "--device", "cpu",
        "--data_dir", str(tmp_path / "data"), "--out_dir", str(tmp_path / "audit"),
        "--n_train_images", "100", "--tokens_per_image", "8", "--expansion", "2", "--k", "4",
        "--epochs", "1", "--n_discovery", "20", "--n_eval", "100", "--random_draws", "1")
    assert "| c100 |" in (tmp_path / "audit" / "audit.md").read_text()
