# When do faithful SAE features appear during training?
#
# Runs the SAE study on the saved 10-epoch checkpoints (epochs 10..100) of the
# original model and the modern-architecture model (old augmentation), at seeds
# 42, 0 and 1. No new training: ~60 SAE runs, about 40 s each on an RTX 4050.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_faithfulness_over_training.ps1
#
# Then: python plot_faithfulness_over_training.py reports/interp_over_training

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$Runs = [ordered]@{
    # The first original run (seed 42) saved its epoch checkpoints directly in checkpoints/
    "original"  = @{ 42 = "checkpoints"; 0 = "checkpoints/original_s0"; 1 = "checkpoints/original_s1" }
    "arch_only" = @{ 42 = "checkpoints/modernarch_oldaug_s42"; 0 = "checkpoints/arch_only_s0"; 1 = "checkpoints/arch_only_s1" }
}
$out = "reports/interp_over_training_holdout"   # features selected / ablations measured on disjoint test halves
foreach ($model in $Runs.Keys) {
    foreach ($seed in @(42, 0, 1)) {
        $dir = $Runs[$model][$seed]
        $C = @(); $L = @()
        foreach ($e in 10, 20, 30, 40, 50, 60, 70, 80, 90, 100) {
            $f = "$dir/vit_epoch_{0:d4}.pt" -f $e
            $label = "{0}_e{1:d3}_s{2}" -f $model, $e, $seed
            if ((Test-Path $f) -and -not (Test-Path "$out/$label/metrics.json")) { $C += $f; $L += $label }
        }
        if ($C.Count -eq 0) { Write-Host "[skip] $model seed $seed (done or no checkpoints)"; continue }
        Write-Host "[run] $model seed $seed : $($C.Count) checkpoints"
        # one folder per label (<out>/<label>/metrics.json); finished labels are skipped on rerun
        python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir $out --grid_features 0 --holdout --n_eval 10000
    }
}
python plot_faithfulness_over_training.py $out
Write-Host "`nDone. See $out\over_training.md and over_training.png"
