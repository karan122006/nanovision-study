"""
Run configs, experiment tracking and atomic checkpointing.

`tests/fixtures/vit_run_configs.json` holds the model and training configs
stored inside each seed-42 checkpoint (minus machine-specific fields). The
first test checks that every `configs/vit/*.yaml` rebuilds exactly those
settings, so the YAML files are a faithful record of what was trained; it
runs in CI without the checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import train_vit
from nanovision.utils.checkpoint import save_checkpoint
from nanovision.utils.run_config import load_yaml
from nanovision.utils.tracking import RunTracker, read_metrics

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = json.loads((ROOT / "tests/fixtures/vit_run_configs.json").read_text())
MACHINE_FIELDS = {"checkpoint_dir", "log_dir", "num_workers"}
# Fields added after some runs were trained; older checkpoints lack them and
# trained with these values.
LATER_DEFAULTS = {"muon_momentum": 0.95, "adamw_eps": 1e-8,
                  "distill_teacher": None, "distill_alpha": 0.5, "distill_temp": 4.0,
                  "dataset": "cifar10", "shortcut": None}


def _build(config: Path, *extra: str):
    args = train_vit.parse_args(["--config", str(config), *extra])
    return args, *train_vit.build_configs(args)


@pytest.mark.parametrize("name", sorted(FIXTURE))
def test_config_reproduces_trained_run(name):
    expected = FIXTURE[name]
    _, model_cfg, train_cfg = _build(ROOT / "configs/vit" / f"{name}.yaml")
    assert model_cfg.to_dict() == expected["model_config"]
    got = {k: v for k, v in train_cfg.to_dict().items() if k not in MACHINE_FIELDS}
    want = {**LATER_DEFAULTS, **expected["train_config"]}
    assert got == want


def test_every_trained_run_has_a_config():
    names = {p.stem for p in (ROOT / "configs/vit").glob("*.yaml")}
    assert set(FIXTURE) <= names


@pytest.mark.parametrize("path", sorted((ROOT / "configs/vit").glob("*.yaml")), ids=lambda p: p.stem)
def test_every_vit_config_builds(path):
    _, model_cfg, train_cfg = _build(path)
    assert train_cfg.checkpoint_dir == load_yaml(path)["checkpoint_dir"]


@pytest.mark.parametrize("path", sorted((ROOT / "configs/clip").glob("*.yaml")), ids=lambda p: p.stem)
def test_clip_configs_parse(path):
    import train_clip
    args = train_clip.parse_args(["--config", str(path)])
    assert args.checkpoint_dir == load_yaml(path)["checkpoint_dir"]


def test_command_line_overrides_config():
    args, _, train_cfg = _build(ROOT / "configs/vit/modern_muon.yaml", "--seed", "0",
                                "--muon_momentum", "0.8")
    assert args.seed == 0 and train_cfg.muon_momentum == 0.8 and train_cfg.optimizer == "muon"


def test_unknown_or_invalid_keys_fail(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("recipe: modern\nlearning_rate: 0.1\n")
    with pytest.raises(SystemExit, match="unknown option"):
        train_vit.parse_args(["--config", str(bad)])
    bad.write_text("pool: max\n")
    with pytest.raises(SystemExit, match="not in"):
        train_vit.parse_args(["--config", str(bad)])


def test_tracker_writes_manifest_and_metrics(tmp_path):
    args, model_cfg, train_cfg = _build(ROOT / "configs/vit/original.yaml")
    run = tmp_path / "run"
    t = RunTracker(run)
    t.log_run(args, model=model_cfg, train=train_cfg)
    t.log_metrics(1, top1=50.0, val_loss=1.2)
    t.log_metrics(2, top1=60.0, val_loss=1.0)
    t.log_metrics(2, top1=61.0, val_loss=0.9)      # resumed run repeats epoch 2
    manifest = json.loads((run / "run.json").read_text())
    assert manifest["configs"]["model"]["pool"] == "cls"
    assert manifest["args"]["recipe"] == "original"
    assert "torch" in manifest["versions"]
    assert [r["top1"] for r in read_metrics(run)] == [50.0, 61.0]
    t.log_summary(best_top1=61.0)
    assert json.loads((run / "summary.json").read_text())["best_top1"] == 61.0
    assert [r["epoch"] for r in read_metrics(run)] == [1, 2]
    RunTracker(run).log_run(args, model=model_cfg, train=train_cfg)   # resume
    assert len(json.loads((run / "run.json").read_text())["starts"]) == 2


def test_tracker_none_writes_nothing(tmp_path):
    t = RunTracker(tmp_path / "run", backend="none")
    t.log_run(None)
    t.log_metrics(1, top1=1.0)
    assert not (tmp_path / "run").exists()


def test_checkpoint_save_is_atomic(tmp_path):
    from nanovision.model.config import TrainConfig, ViTConfig
    from nanovision.model.vit import ViT
    cfg = ViTConfig(n_layers=1, d_model=32, n_heads=2)
    model = ViT(cfg)
    opt = torch.optim.AdamW(model.parameters())
    path = tmp_path / "ckpt" / "vit_best.pt"
    save_checkpoint(path, model, opt, 1, 50.0, cfg, TrainConfig())
    save_checkpoint(path, model, opt, 2, 60.0, cfg, TrainConfig())
    assert torch.load(path, weights_only=False)["epoch"] == 2
    assert [p.name for p in path.parent.iterdir()] == ["vit_best.pt"]
