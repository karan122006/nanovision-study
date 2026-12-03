# Seed replication for the single-factor architecture ablations.
#
# Trains 6 models x 2 seeds (0, 1) with the old augmentation, then runs the
# SAE study and the robustness eval over all 18 checkpoints (seeds 0, 1, 42).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_seeds.ps1
#
# Safe to stop and rerun: finished runs are skipped, interrupted runs resume
# from their latest 10-epoch checkpoint. Logs go to logs\seeds\.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\seeds | Out-Null

# name -> extra train_vit.py arguments (all on top of --recipe original)
$Models = [ordered]@{
    "original"   = @()
    "orig_gap"   = @("--pool", "gap")
    "orig_sincos"= @("--pos_embed", "sincos")
    "orig_sptlsa"= @("--tokenizer", "spt", "--lsa", "on")
    "orig_dp"    = @("--drop_path", "0.1")
    "arch_only"  = @()      # special-cased below: modern architecture, old augmentation
}
$Seeds = @(0, 1)

foreach ($seed in $Seeds) {
    foreach ($name in $Models.Keys) {
        $dir = "checkpoints/${name}_s$seed"
        if (Test-Path "$dir/vit_epoch_0100.pt") {
            Write-Host "[skip] $name seed $seed (finished)"; continue
        }
        if ($name -eq "arch_only") {
            # --amp to match the seed-42 arch_only run; the single-change runs were fp32
            $trainArgs = @("--recipe", "modern", "--aug", "standard", "--mixup_alpha", "0.2", "--cutmix_alpha", "0", "--amp")
        } else {
            $trainArgs = @("--recipe", "original") + $Models[$name]
        }
        $trainArgs += @("--num_workers", "6", "--device", "cuda", "--seed", "$seed", "--checkpoint_dir", $dir)
        $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
        if ($last) { $trainArgs += @("--resume", $last.FullName); Write-Host "[resume] $name seed $seed from $($last.Name)" }
        else       { Write-Host "[train] $name seed $seed" }
        python -u train_vit.py @trainArgs *>&1 | Tee-Object -Append "logs\seeds\${name}_s$seed.txt"
        if (-not (Test-Path "$dir/vit_epoch_0100.pt")) {
            Write-Host "[warn] $name seed $seed did not finish; rerun this script to resume."
        }
    }
}

# ---- Analyses over every finished checkpoint (seeds 0, 1 and the original seed 42) ----
$seed42 = @{ "original" = "original_s42"; "orig_gap" = "orig_gap_s42"; "orig_sincos" = "orig_sincos_s42";
             "orig_sptlsa" = "orig_sptlsa_s42"; "orig_dp" = "orig_dp_s42"; "arch_only" = "modernarch_oldaug_s42" }
$C = @(); $L = @()
foreach ($name in $Models.Keys) {
    $dirs = @("checkpoints/$($seed42[$name])") + ($Seeds | ForEach-Object { "checkpoints/${name}_s$_" })
    foreach ($d in $dirs) {
        if (Test-Path "$d/vit_best.pt") {
            $C += "$d/vit_best.pt"
            $L += "${name}_s" + ($d -replace '.*_s(\d+)$', '$1')
        }
    }
}
Write-Host "`nAnalysing $($C.Count) checkpoints"
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_seeds
python aggregate_interp.py reports/interp_seeds
$Lgroup = $L | ForEach-Object { $_ -replace '_s\d+$', '' }
python evaluate_robustness.py --ckpt $C --labels $Lgroup --device cuda --calibrate --out_dir reports/robustness_seeds
Write-Host "`nDone. See reports\interp_seeds\aggregate.md and reports\robustness_seeds\robustness.md"
