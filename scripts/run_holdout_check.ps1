# Rerun the main SAE results without any test-set reuse (no training, ~20 min on an RTX 4050):
#  - final epoch-100 checkpoints, not vit_best.pt (which the test set selected);
#  - --holdout: features are labelled and selected on half of the 10,000 test images
#    and their ablations measured on the other half.
# Covers the 6 CIFAR-10 architecture models and the 2 CIFAR-100 models, 3 seeds each.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_holdout_check.ps1

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Final($dir) { if ($dir -eq "checkpoints/original_s42") { "checkpoints/vit_epoch_0100.pt" } else { "$dir/vit_epoch_0100.pt" } }

$seed42 = @{ "original" = "original_s42"; "orig_gap" = "orig_gap_s42"; "orig_sincos" = "orig_sincos_s42";
             "orig_sptlsa" = "orig_sptlsa_s42"; "orig_dp" = "orig_dp_s42"; "arch_only" = "modernarch_oldaug_s42" }
$C = @(); $L = @()
foreach ($name in $seed42.Keys) {
    foreach ($seed in @(42, 0, 1)) {
        $dir = if ($seed -eq 42) { "checkpoints/$($seed42[$name])" } else { "checkpoints/${name}_s$seed" }
        $f = Final $dir
        if (Test-Path $f) { $C += $f; $L += "${name}_s$seed" } else { Write-Host "[missing] $f" }
    }
}
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_seeds_holdout --holdout --n_eval 10000 --grid_features 0
python aggregate_interp.py reports/interp_seeds_holdout

$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    foreach ($model in @("original", "arch_only")) {
        $f = "checkpoints/c100_${model}_s$seed/vit_epoch_0100.pt"
        if (Test-Path $f) { $C += $f; $L += "${model}_s$seed" } else { Write-Host "[missing] $f" }
    }
}
if ($C.Count -gt 0) {
    python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_cifar100_holdout --holdout --n_eval 10000 --grid_features 0
    python aggregate_interp.py reports/interp_cifar100_holdout
}
python faithfulness_classfree.py reports/interp_seeds_holdout reports/interp_cifar100_holdout
Write-Host "`nCompare with the originals:"
Write-Host "  reports\interp_seeds_holdout\aggregate.md   vs reports\interp_seeds\aggregate.md"
Write-Host "  reports\interp_seeds_holdout\classfree.md   (rank measure, CIFAR-10 and CIFAR-100)"
