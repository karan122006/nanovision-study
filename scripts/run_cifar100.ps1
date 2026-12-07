# CIFAR-100 replication of the core comparison (phase 4, paper claim C6):
# original vs modern architecture, same old augmentation, seeds 42, 0, 1
# (6 runs, ~40 min each), then the SAE study and the robustness eval.
#
#   python prepare_data.py --dataset cifar100
#   powershell -ExecutionPolicy Bypass -File scripts\run_cifar100.ps1
#
# The SAE study uses all 10,000 test images (100 per class), so one image is one
# percentage point of a class's accuracy.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\cifar100 | Out-Null
if (-not (Test-Path "data/cifar-100-python/train")) {
    Write-Host "CIFAR-100 is not in data\cifar-100-python. Run: python prepare_data.py --dataset cifar100"
    exit 1
}
$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    foreach ($model in @("original", "arch_only")) {
        $name = "c100_${model}_s$seed"
        $dir = "checkpoints/$name"
        if (-not (Test-Path "$dir/vit_epoch_0100.pt")) {
            $trainArgs = @("--config", "configs/vit/$name.yaml")
            $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
            if ($last) { $trainArgs += @("--resume", $last.FullName); Write-Host "[resume] $name" } else { Write-Host "[train] $name" }
            python -u train_vit.py @trainArgs *>&1 | Tee-Object -Append "logs\cifar100\$name.txt"
        } else { Write-Host "[skip] $name (finished)" }
        if (Test-Path "$dir/vit_best.pt") { $C += "$dir/vit_best.pt"; $L += "${model}_s$seed" }
    }
}
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_cifar100 --n_eval 10000
python aggregate_interp.py reports/interp_cifar100
$Lgroup = $L | ForEach-Object { $_ -replace '_s\d+$', '' }
python evaluate_robustness.py --ckpt $C --labels $Lgroup --device cuda --calibrate --out_dir reports/robustness_cifar100
Write-Host "`nDone. See reports\interp_cifar100\aggregate.md"
