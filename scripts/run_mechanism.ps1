# Test the redundancy hypothesis (paper Section 5) on existing final checkpoints:
# original, modern (all four), drop-path only and SPT + LSA only, seeds 42, 0, 1.
# No training; about 1-2 minutes per model on an RTX 4050 (12 models).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_mechanism.ps1
#
# Prediction if the hypothesis holds: the modern, drop-path-only and SPT+LSA-only models
# need FEWER class features removed to halve a class's accuracy (lower m50) and show
# LESS compensation by later blocks than the original.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$dirs = [ordered]@{
    "original"    = @{ 42 = "checkpoints";                       0 = "checkpoints/original_s0";    1 = "checkpoints/original_s1" }
    "arch_only"   = @{ 42 = "checkpoints/modernarch_oldaug_s42"; 0 = "checkpoints/arch_only_s0";   1 = "checkpoints/arch_only_s1" }
    "droppath_only" = @{ 42 = "checkpoints/orig_dp_s42";          0 = "checkpoints/orig_dp_s0";     1 = "checkpoints/orig_dp_s1" }
    "sptlsa_only" = @{ 42 = "checkpoints/orig_sptlsa_s42";       0 = "checkpoints/orig_sptlsa_s0"; 1 = "checkpoints/orig_sptlsa_s1" }
}
$C = @(); $L = @()
foreach ($name in $dirs.Keys) {
    foreach ($seed in @(42, 0, 1)) {
        $f = "$($dirs[$name][$seed])/vit_epoch_0100.pt"
        $label = "${name}_s$seed"
        if (Test-Path $f) { $C += $f; $L += $label } else { Write-Host "[missing] $f" }
    }
}
python mechanism_analysis.py --ckpt $C --labels $L --device cuda --out_dir reports/mechanism
Write-Host "`nDone. See reports\mechanism\mechanism.md"
