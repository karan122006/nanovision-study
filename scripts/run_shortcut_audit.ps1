# Shortcut audit (paper claim C5): can an SAE find and remove a planted shortcut,
# and does the architecture decide that?
#
# Trains the original and the modern architecture (same old augmentation) with a
# magenta 4x4 square on 95% of airplane training images, seeds 42, 0, 1
# (6 runs, ~40 min each on an RTX 4050), then audits every model.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_shortcut_audit.ps1
#
# Safe to stop and rerun: finished runs are skipped, interrupted runs resume.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\shortcut | Out-Null

$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    foreach ($model in @("original", "arch_only")) {
        $name = "shortcut_${model}_s$seed"
        $dir = "checkpoints/sc_${model}_s$seed"
        if (-not (Test-Path "$dir/vit_epoch_0100.pt")) {
            $trainArgs = @("--config", "configs/vit/$name.yaml")
            $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
            if ($last) { $trainArgs += @("--resume", $last.FullName); Write-Host "[resume] $name from $($last.Name)" }
            else       { Write-Host "[train] $name" }
            python -u train_vit.py @trainArgs *>&1 | Tee-Object -Append "logs\shortcut\$name.txt"
        } else { Write-Host "[skip] $name (finished)" }
        if (Test-Path "$dir/vit_best.pt") { $C += "$dir/vit_best.pt"; $L += "${model}_s$seed" }
    }
}
python audit_shortcut.py --ckpt $C --labels $L --device cuda --out_dir reports/shortcut_audit
Write-Host "`nDone. See reports\shortcut_audit\audit.md"
