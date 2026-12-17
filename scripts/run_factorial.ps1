# Full 2^4 factorial of the four architecture changes (paper claims C1, C2), all on
# the original recipe: pooling (cls/gap), positions (learned/sincos),
# tokenizer+attention (patch/SPT+LSA), drop-path (0/0.1). Seeds 42, 0, 1.
#
# Labels are fact_<pool><pos><spt><dp> with 1 = modern choice, e.g. fact_1111 = all four.
# Five corners already exist from the single-change study and are reused
# (original = 0000, orig_gap = 1000, orig_sincos = 0100, orig_sptlsa = 0010,
# orig_dp = 0001), so this trains 11 configs x 3 seeds = 33 runs (~22 h on an
# RTX 4050). Safe to stop and rerun: finished runs are skipped, interrupted ones resume.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_factorial.ps1

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\factorial | Out-Null
$existing = @{ "0000" = "original"; "1000" = "orig_gap"; "0100" = "orig_sincos"; "0010" = "orig_sptlsa"; "0001" = "orig_dp" }

$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    foreach ($i in 0..15) {
        $bits = [Convert]::ToString($i, 2).PadLeft(4, "0")
        if ($existing.ContainsKey($bits)) {
            $dir = "checkpoints/$($existing[$bits])_s$seed"
        } else {
            $dir = "checkpoints/fact_${bits}_s$seed"
            $flags = @("--recipe", "original")
            if ($bits[0] -eq "1") { $flags += @("--pool", "gap") }
            if ($bits[1] -eq "1") { $flags += @("--pos_embed", "sincos") }
            if ($bits[2] -eq "1") { $flags += @("--tokenizer", "spt", "--lsa", "on") }
            if ($bits[3] -eq "1") { $flags += @("--drop_path", "0.1") }
            if (-not (Test-Path "$dir/vit_epoch_0100.pt")) {
                $trainArgs = $flags + @("--num_workers", "6", "--device", "cuda", "--seed", "$seed", "--checkpoint_dir", $dir)
                $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
                if ($last) { $trainArgs += @("--resume", $last.FullName); Write-Host "[resume] $bits seed $seed" }
                else       { Write-Host "[train] $bits seed $seed" }
                python -u train_vit.py @trainArgs *>&1 | Tee-Object -Append "logs\factorial\fact_${bits}_s$seed.txt"
            }
        }
        $final = if ($dir -eq "checkpoints/original_s42") { "checkpoints/vit_epoch_0100.pt" } else { "$dir/vit_epoch_0100.pt" }
        if (Test-Path $final) { $C += $final; $L += "fact_${bits}_s$seed" }
    }
}
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_factorial --grid_features 0 --holdout --n_eval 10000
python aggregate_interp.py reports/interp_factorial
python analyze_factorial.py reports/interp_factorial
Write-Host "`nDone. See reports\interp_factorial\factorial.md"
