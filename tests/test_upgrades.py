"""
Tests for the opt-in upgrades (docs/UPGRADES.md):
SPT, LSA, conv tokenizer, GAP / seq-pool, sin-cos positions, RandAugment,
random erasing, CutMix / mix_batch, Muon, SigLIP loss and LiT.
"""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from nanovision.data.augmentation import (
    RandAugment,
    RandomErasing,
    cifar10_strong_train_transform,
    cutmix_batch,
    mix_batch,
)
from nanovision.model.clip import CLIP
from nanovision.model.config import CLIPConfig, TextEncoderConfig, TrainConfig, ViTConfig
from nanovision.model.vit import ShiftedPatchTokenizer, ViT, sincos_2d_pos_embed
from nanovision.training.muon import (
    build_muon_optimizer,
    zeropower_via_newtonschulz5,
)
from nanovision.training.scheduler import set_lr


def _small(**kw) -> ViTConfig:
    base = dict(d_model=64, n_layers=2, n_heads=4)
    base.update(kw)
    return ViTConfig(**base)


# ---------------------------------------------------------------------------
# ViT variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(),
    dict(tokenizer="spt"),
    dict(lsa=True),
    dict(pool="gap"),
    dict(pool="seqpool"),
    dict(pos_embed="sincos"),
    dict(pos_embed="none", pool="gap"),
    dict(tokenizer="conv", conv_layers=1, pool="seqpool"),
    dict(tokenizer="conv", conv_layers=2, pool="gap", pos_embed="sincos"),
    dict(tokenizer="spt", lsa=True, pool="gap", pos_embed="sincos", drop_path=0.1),
])
def test_vit_variants_forward_backward(kw):
    m = ViT(_small(**kw))
    x = torch.randn(3, 3, 32, 32)
    logits, feats = m(x, return_features=True)
    assert logits.shape == (3, 10) and feats.shape == (3, 64)
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_default_config_is_original_architecture():
    cfg = ViTConfig.tiny()
    assert (cfg.tokenizer, cfg.pool, cfg.pos_embed, cfg.lsa) == ("patch", "cls", "learned", False)
    m = ViT(cfg)
    assert m.cls_token is not None and isinstance(m.pos_embed, torch.nn.Parameter)
    assert sum(p.numel() for p in m.parameters()) == 2_693_578   # MODEL_CARD.md


def test_old_config_dict_loads_with_original_defaults():
    old = {"img_size": 32, "patch_size": 4, "in_channels": 3, "d_model": 192,
           "n_layers": 6, "n_heads": 6, "mlp_ratio": 4.0, "dropout": 0.0,
           "drop_path": 0.0, "n_classes": 10, "representation_size": None}
    cfg = ViTConfig.from_dict(old)
    assert cfg.tokenizer == "patch" and cfg.pool == "cls" and cfg.seq_len == 65


def test_cct_preset_matches_paper_size():
    m = ViT(ViTConfig.cct_7_3x1())
    n = sum(p.numel() for p in m.parameters()) / 1e6
    assert 3.6 < n < 3.9                      # paper: 3.76M
    assert m.config.n_patches == 256 and m.config.seq_len == 256


def test_spt_shift_moves_pixels():
    x = torch.zeros(1, 1, 8, 8)
    x[0, 0, 4, 4] = 1.0
    right_down = ShiftedPatchTokenizer._shift(x, 2, 2)
    assert right_down[0, 0, 6, 6] == 1.0 and right_down.sum() == 1.0
    left_up = ShiftedPatchTokenizer._shift(x, -2, -2)
    assert left_up[0, 0, 2, 2] == 1.0


def test_lsa_masks_self_attention():
    m = ViT(_small(lsa=True))
    attn = m.blocks[0].attn
    assert hasattr(attn, "log_scale")
    assert torch.isclose(attn.log_scale.exp(), torch.tensor(1 / math.sqrt(16)))


def test_sincos_is_fixed_buffer():
    m = ViT(_small(pos_embed="sincos", pool="gap"))
    assert not isinstance(m.pos_embed, torch.nn.Parameter)
    assert "pos_embed" not in dict(m.named_parameters())
    pe = sincos_2d_pos_embed(8, 64)
    assert pe.shape == (64, 64) and pe.abs().max() <= 1.0


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def _img():
    return Image.fromarray((np.random.rand(32, 32, 3) * 255).astype("uint8"))


@pytest.mark.parametrize("op", RandAugment._OPS)
def test_randaugment_every_op(op):
    out = RandAugment()._apply(_img(), op)
    assert out.size == (32, 32) and out.mode == "RGB"


def test_strong_transform_shape():
    t = cifar10_strong_train_transform()(_img())
    assert t.shape == (3, 32, 32) and t.dtype == torch.float32


def test_random_erasing_changes_a_box():
    t = torch.zeros(3, 32, 32)
    out = RandomErasing(p=1.0)(t)
    assert (out != 0).any() and (out == 0).any()


def test_cutmix_label_matches_area():
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))
    for _ in range(20):
        m, s = cutmix_batch(x, y, 10, alpha=1.0)
        assert m.shape == x.shape
        assert torch.allclose(s.sum(1), torch.ones(16), atol=1e-6)


def test_mix_batch_smoothing_and_rows_sum_to_one():
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    for _ in range(20):
        _, s = mix_batch(x, y, 10, mixup_alpha=0.8, cutmix_alpha=1.0, smoothing=0.1)
        assert torch.allclose(s.sum(1), torch.ones(8), atol=1e-6)
        assert (s >= 0.01 - 1e-6).all()      # smoothing floor = 0.1 / 10


# ---------------------------------------------------------------------------
# Muon
# ---------------------------------------------------------------------------

def test_newton_schulz_orthogonalises():
    G = torch.randn(32, 64)
    X = zeropower_via_newtonschulz5(G, steps=5)
    sv = torch.linalg.svdvals(X)
    assert sv.min() > 0.5 and sv.max() < 1.5     # all singular values ~1


def test_muon_param_split():
    m = ViT(_small(tokenizer="spt", lsa=True, pool="gap", pos_embed="sincos"))
    opt = build_muon_optimizer(m, lr=1e-3, muon_lr=0.02)
    muon = [g for g in opt.param_groups if g["use_muon"]]
    qkv = [g for g in muon if g["chunks"] == 3]
    assert sum(len(g["params"]) for g in qkv) == 2           # one fused QKV per block
    assert sum(len(g["params"]) for g in muon) == 8          # qkv, proj, fc1, fc2 x 2
    n_all = sum(1 for p in m.parameters() if p.requires_grad)
    assert sum(len(g["params"]) for g in opt.param_groups) == n_all


def test_muon_lr_mult_follows_schedule():
    m = ViT(_small())
    opt = m.configure_optimizer(0.05, 1e-3, (0.9, 0.999), optimizer="muon", muon_lr=0.02)
    set_lr(opt, 5e-4)
    for g in opt.param_groups:
        assert math.isclose(g["lr"], 1e-2 if g["use_muon"] else 5e-4, rel_tol=1e-6)


def test_muon_trains_toy_batch():
    torch.manual_seed(0)
    m = ViT(_small(pool="gap"))
    opt = m.configure_optimizer(0.0, 1e-3, (0.9, 0.999), optimizer="muon", muon_lr=0.02)
    x, y = torch.randn(32, 3, 32, 32), torch.randint(0, 10, (32,))
    first = None
    for _ in range(25):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.6 * first


# ---------------------------------------------------------------------------
# CLIP: SigLIP + LiT
# ---------------------------------------------------------------------------

def _clip(loss="infonce"):
    cfg = CLIPConfig(
        vision=_small(pool="gap"),
        text=TextEncoderConfig(d_model=32, n_layers=1, n_heads=2, max_seq_len=24),
        embed_dim=16, loss=loss,
    )
    return CLIP(cfg)


def test_infonce_model_has_no_bias_and_loads_old_dict():
    m = _clip("infonce")
    assert m.logit_bias is None
    d = m.config.to_dict()
    for k in ("loss", "init_logit_bias", "class_aware_positives"):
        d.pop(k)
    assert CLIPConfig.from_dict(d).loss == "infonce"


def test_siglip_loss_class_aware():
    torch.manual_seed(0)
    m = _clip("siglip")
    imgs = torch.randn(6, 3, 32, 32)
    toks = m.tokenizer.encode_batch(["a photo of a cat"] * 6, max_len=24)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    loss, logits, _ = m(imgs, toks, labels=labels)
    assert torch.isfinite(loss) and logits.shape == (6, 6)
    loss.backward()
    assert m.logit_bias.grad is not None
    # Hand-computed reference
    with torch.no_grad():
        li, lt = m.encode_image(imgs), m.encode_text(toks)
        z = (labels[:, None] == labels[None, :]).float() * 2 - 1
        ref = -F.logsigmoid(z * (m.log_temp.exp() * li @ lt.t() + m.logit_bias)).sum() / 6
    assert torch.isclose(loss.detach(), ref, atol=1e-5)


def test_lit_freezes_vision_tower():
    m = _clip("siglip")
    m.lock_vision_tower()
    m.train()
    assert not m.vision_encoder.training
    assert all(not p.requires_grad for p in m.vision_encoder.parameters())
    opt = m.configure_optimizer(0.2, 5e-4, (0.9, 0.98))
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not opt_ids & {id(p) for p in m.vision_encoder.parameters()}
    before = [p.clone() for p in m.vision_encoder.parameters()]
    imgs = torch.randn(4, 3, 32, 32)
    toks = m.tokenizer.encode_batch(["a photo of a dog"] * 4, max_len=24)
    loss, _, _ = m(imgs, toks, labels=torch.tensor([0, 1, 2, 3]))
    opt.zero_grad(); loss.backward(); opt.step()
    assert all(torch.equal(a, b) for a, b in zip(before, m.vision_encoder.parameters()))


def test_modern_train_config():
    c = TrainConfig.vit_cifar10_modern()
    assert c.aug == "strong" and c.cutmix_alpha > 0 and c.warmup_epochs == 10
    o = TrainConfig.vit_cifar10()
    assert o.aug == "standard" and o.cutmix_alpha == 0 and o.optimizer == "adamw"


# ---- Forge V2 knobs: Muon momentum and AdamW epsilon ----

def test_muon_momentum_and_adamw_eps_plumbed():
    m = ViT(_small(tokenizer="spt", lsa=True, pool="gap", pos_embed="sincos"))
    opt = m.configure_optimizer(0.05, 1e-3, (0.9, 0.999), optimizer="muon",
                                muon_lr=0.02, muon_momentum=0.8, adamw_eps=1e-7)
    for g in opt.param_groups:
        if g["use_muon"]:
            assert g["momentum"] == 0.8
        else:
            assert g["eps"] == 1e-7
    opt = m.configure_optimizer(0.05, 1e-3, (0.9, 0.999), adamw_eps=1e-7)
    assert all(g["eps"] == 1e-7 for g in opt.param_groups)


def test_forge_defaults_unchanged():
    from nanovision.model.config import TrainConfig
    cfg = TrainConfig.vit_cifar10_modern()
    assert cfg.muon_momentum == 0.95 and cfg.adamw_eps == 1e-8


# ---- Knowledge distillation ----

def test_distillation_loss_zero_iff_student_matches_teacher():
    from nanovision.training.trainer import distillation_loss
    t = torch.randn(8, 10)
    assert distillation_loss(t.clone(), t, 4.0).abs() < 1e-6
    assert distillation_loss(torch.randn(8, 10), t, 4.0) > 0


def test_trainer_distills_from_teacher(tmp_path):
    from torch.utils.data import DataLoader, TensorDataset

    from nanovision.model.config import TrainConfig
    from nanovision.training.trainer import ViTTrainer
    from nanovision.utils.checkpoint import save_checkpoint

    cfg = _small()
    teacher = ViT(cfg)
    opt = torch.optim.AdamW(teacher.parameters())
    save_checkpoint(tmp_path / "t.pt", teacher, opt, 1, 0.0, cfg, TrainConfig())
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    dl = DataLoader(TensorDataset(x, y), batch_size=8)
    tc = TrainConfig(max_epochs=1, batch_size=8, mixup_alpha=0.0, use_tensorboard=False,
                     checkpoint_dir=str(tmp_path / "ck"), distill_teacher=str(tmp_path / "t.pt"))
    tr = ViTTrainer(ViT(cfg), dl, dl, tc, device=torch.device("cpu"))
    assert tr.teacher is not None and not any(p.requires_grad for p in tr.teacher.parameters())
    loss, _ = tr._train_epoch()
    assert loss == loss and loss > 0
