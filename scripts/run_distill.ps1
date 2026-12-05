# Distillation experiment: does a faithful teacher make an original-architecture
# student's SAE features faithful?
#
# Trains the original-recipe ViT with the best modern ViT (muon_m090_s42) as a
# frozen teacher, at seeds 42, 0 and 1, then runs the SAE study and the
# robustness eval against the undistilled original runs (same seeds) and the teacher.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_distill.ps1
#
# Safe to stop and rerun: finished runs are skipped, interrupted runs resume.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\distill | Out-Null

foreach ($seed in @(42, 0, 1)) {
    $cfg = "configs/vit/distill_original_s$seed.yaml"
    $dir = "checkpoints/distill_original_s$seed"
    if (Test-Path "$dir/vit_epoch_0100.pt") { Write-Host "[skip] seed $seed (finished)"; continue }
    $trainArgs = @("--config", $cfg)
    $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    if ($last) { $trainArgs += @("--resume", $last.FullName); Write-Host "[resume] seed $seed from $($last.Name)" }
    else       { Write-Host "[train] seed $seed" }
    python -u train_vit.py @trainArgs *>&1 | Tee-Object -Append "logs\distill\distill_original_s$seed.txt"
}

$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    foreach ($pair in @(@("original", "checkpoints/original_s$seed"), @("distilled", "checkpoints/distill_original_s$seed"))) {
        if (Test-Path "$($pair[1])/vit_best.pt") { $C += "$($pair[1])/vit_best.pt"; $L += "$($pair[0])_s$seed" }
    }
}
$C += "checkpoints/muon_m090_s42/vit_best.pt"; $L += "teacher_s42"
Write-Host "`nAnalysing $($C.Count) checkpoints"
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_distill
python aggregate_interp.py reports/interp_distill
$Lgroup = $L | ForEach-Object { $_ -replace '_s\d+$', '' }
python evaluate_robustness.py --ckpt $C --labels $Lgroup --device cuda --calibrate --out_dir reports/robustness_distill
Write-Host "`nDone. See reports\interp_distill\aggregate.md and reports\robustness_distill\robustness.md"
