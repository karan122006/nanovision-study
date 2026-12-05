# Run configs

Each YAML file is one experiment: CLI argument names and values for
`train_vit.py` (`configs/vit/`) or `train_clip.py` (`configs/clip/`).

```powershell
python train_vit.py --config configs/vit/modern_muon.yaml
python train_vit.py --config configs/vit/modern_muon.yaml --seed 0 --checkpoint_dir checkpoints/muon_s0
```

Flags on the command line override the file. Unknown keys are an error.

Every run writes `run.json` (arguments, resolved configs, git commit, versions,
GPU), `metrics.jsonl` (one line per evaluation) and, when it finishes,
`summary.json` (best accuracy) into its `checkpoint_dir`.
Add `--tracker mlflow` to also log to MLflow (`pip install mlflow`, then `mlflow ui`).

`tests/test_configs.py` checks that every ViT config here rebuilds exactly the
model and training settings stored in the matching seed-42 checkpoint, so the
configs are the record of what was actually run.

| Config | Result it reproduces |
|---|---|
| `vit/original.yaml` | Original 2021 recipe baseline |
| `vit/orig_gap.yaml`, `orig_sincos.yaml`, `orig_sptlsa.yaml`, `orig_dp.yaml` | Single-factor architecture ablations |
| `vit/arch_only.yaml` | Modern architecture, old augmentation |
| `vit/modern_adamw.yaml`, `modern_adamw_250ep.yaml`, `modern_muon.yaml` | Optimizer comparison (100 epochs, and AdamW at matched wall-clock) |
| `vit/forge_*.yaml` | Forge V2 sweep: Muon momentum and AdamW epsilon |
| `clip/original.yaml` | Original CLIP baseline |
| `clip/siglip_lit_muon.yaml` | SigLIP + LiT + Muon |
