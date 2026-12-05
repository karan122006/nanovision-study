# Forge V2 optimizer recipes on the modern recipe + Muon (seed 42).
#
# Baseline is the existing checkpoints/muon_s42 run (momentum 0.95, AdamW eps 1e-8).
# Trains 4 variants, then runs the SAE study and the robustness eval on all 5.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_forge_sweep.ps1
#
# Safe to stop and rerun: finished runs are skipped, interrupted runs resume
# from their latest 10-epoch checkpoint. Logs go to logs\forge\.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\forge | Out-Null

$Runs = [ordered]@{
    "muon_m080"   = @("--muon_momentum", "0.80")
    "muon_m090"   = @("--muon_momentum", "0.90")
    "muon_eps1e7" = @("--adamw_eps", "1e-7")
    "muon_forge"  = @("--muon_momentum", "0.80", "--adamw_eps", "1e-7")
}

foreach ($name in $Runs.Keys) {
    $dir = "checkpoints/${name}_s42"
    if (Test-Path "$dir/vit_epoch_0100.pt") { Write-Host "[skip] $name (finished)"; continue }
    $trainArgs = @("--recipe", "modern", "--optimizer", "muon", "--amp", "--num_workers", "6",
                   "--device", "cuda", "--seed", "42", "--checkpoint_dir", $dir) + $Runs[$name]
    $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    if ($last) { $trainArgs += @("--resume", $last.FullName); Write-Host "[resume] $name from $($last.Name)" }
    else       { Write-Host "[train] $name" }
    python -u train_vit.py @trainArgs *>&1 | Tee-Object -Append "logs\forge\$name.txt"
    if (-not (Test-Path "$dir/vit_epoch_0100.pt")) { Write-Host "[warn] $name did not finish; rerun to resume." }
}

$C = @("checkpoints/muon_s42/vit_best.pt"); $L = @("muon_m095")
foreach ($name in $Runs.Keys) {
    if (Test-Path "checkpoints/${name}_s42/vit_best.pt") { $C += "checkpoints/${name}_s42/vit_best.pt"; $L += $name }
}
Write-Host "`nAnalysing $($C.Count) checkpoints"
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_forge
python evaluate_robustness.py --ckpt $C --labels $L --device cuda --calibrate --out_dir reports/robustness_forge
Write-Host "`nDone. See reports\interp_forge\comparison.md and reports\robustness_forge\robustness.md"
