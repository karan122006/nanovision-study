# Is faithfulness a property of the model or of one SAE? (paper claim C3)
#
# Reruns the SAE study on the original and modern-architecture models (seeds 42, 0, 1;
# final epoch-100 checkpoints; features selected and ablations measured on disjoint test
# halves, --holdout), varying one SAE setting at a time around the default
# (k=16, 8x width, layer -2, SAE seed 0):
# k = 8, 32; width = 4x, 16x; layers 0-5; SAE seeds 1, 2. No training; ~66 SAE runs (~45 min).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_sae_sensitivity.ps1

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    $orig = if ($seed -eq 42) { "checkpoints/vit_epoch_0100.pt" } else { "checkpoints/original_s$seed/vit_epoch_0100.pt" }
    $mod = if ($seed -eq 42) { "checkpoints/modernarch_oldaug_s42/vit_epoch_0100.pt" } else { "checkpoints/arch_only_s$seed/vit_epoch_0100.pt" }
    $C += @($orig, $mod); $L += @("original_s$seed", "arch_only_s$seed")
}
$variants = [ordered]@{
    "k8"      = @("--k", "8");          "k32"     = @("--k", "32")
    "width4"  = @("--expansion", "4");  "width16" = @("--expansion", "16")
    "layer0"  = @("--layer", "0");      "layer1"  = @("--layer", "1");  "layer2" = @("--layer", "2")
    "layer3"  = @("--layer", "3");      "layer5"  = @("--layer", "5")
    "saeseed1" = @("--seed", "1");      "saeseed2" = @("--seed", "2")
}
foreach ($v in $variants.Keys) {
    $out = "reports/sae_sensitivity_holdout/$v"
    if (Test-Path "$out/aggregate.json") { Write-Host "[skip] $v"; continue }
    Write-Host "[run] $v"
    python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir $out --grid_features 0 --holdout --n_eval 10000 @($variants[$v])
    python aggregate_interp.py $out
}
python summarize_sensitivity.py reports/sae_sensitivity_holdout reports/interp_seeds_holdout
Write-Host "`nDone. See reports\sae_sensitivity_holdout\sensitivity.md"
