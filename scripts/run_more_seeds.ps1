# More seeds where the paper is weakest (run overnight, ~7 h on an RTX 4050):
#  1. Shortcut audit: original and modern at seeds 2 and 3 (4 runs).
#  2. Pooling hypothesis: the original with only average pooling added, trained with the
#     same shortcut at seeds 42, 0, 1 (3 runs). If pooling explains the modern model's
#     lower shortcut reliance, its ASR should drop well below the original's ~99%.
#  3. Headline: clean original and modern at seeds 2 and 3 (4 runs).
# Then reruns the shortcut audit over all seeds and the held-out SAE study over 5 seeds.
# Safe to stop and rerun: finished runs are skipped, interrupted runs resume.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_more_seeds.ps1

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs\more_seeds | Out-Null
$SC = "target=0,frac=0.95,size=4,color=255-0-255,corner=br"
$ORIG = @("--recipe", "original")
$MOD = @("--recipe", "original", "--pool", "gap", "--pos_embed", "sincos", "--tokenizer", "spt", "--lsa", "on", "--drop_path", "0.1")
$POOL = @("--recipe", "original", "--pool", "gap")
# The existing modern shortcut runs (sc_arch_only_s*) used the arch_only settings; match them
$MODSC = @("--recipe", "modern", "--aug", "standard", "--mixup_alpha", "0.2", "--cutmix_alpha", "0", "--amp")

function Train($dir, $seed, $flags) {
    if (Test-Path "$dir/vit_epoch_0100.pt") { Write-Host "[skip] $dir"; return }
    $a = $flags + @("--num_workers", "6", "--device", "cuda", "--seed", "$seed", "--checkpoint_dir", $dir)
    $last = Get-ChildItem "$dir/vit_epoch_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    if ($last) { $a += @("--resume", $last.FullName) }
    Write-Host "[train] $dir"
    python -u train_vit.py @a *>&1 | Tee-Object -Append ("logs\more_seeds\" + (Split-Path $dir -Leaf) + ".txt")
}

foreach ($seed in @(2, 3)) {
    Train "checkpoints/sc_original_s$seed" $seed ($ORIG + @("--shortcut", $SC))
    Train "checkpoints/sc_modern_s$seed" $seed ($MODSC + @("--shortcut", $SC))
}
foreach ($seed in @(42, 0, 1)) { Train "checkpoints/sc_poolonly_s$seed" $seed ($POOL + @("--shortcut", $SC)) }
foreach ($seed in @(2, 3)) {
    Train "checkpoints/original_s$seed" $seed $ORIG
    Train "checkpoints/modern_s$seed" $seed $MOD
}

# Shortcut audit: final checkpoints, all seeds
$C = @(); $L = @()
foreach ($seed in @(42, 0, 1)) {
    $C += "checkpoints/sc_original_s$seed/vit_epoch_0100.pt"; $L += "original_s$seed"
    $C += "checkpoints/sc_arch_only_s$seed/vit_epoch_0100.pt"; $L += "modern_s$seed"
    $C += "checkpoints/sc_poolonly_s$seed/vit_epoch_0100.pt"; $L += "poolonly_s$seed"
}
foreach ($seed in @(2, 3)) {
    $C += "checkpoints/sc_original_s$seed/vit_epoch_0100.pt"; $L += "original_s$seed"
    $C += "checkpoints/sc_modern_s$seed/vit_epoch_0100.pt"; $L += "modern_s$seed"
}
$keep = @(); $keepL = @()
for ($i = 0; $i -lt $C.Count; $i++) { if (Test-Path $C[$i]) { $keep += $C[$i]; $keepL += $L[$i] } else { Write-Host "[missing] $($C[$i])" } }
python audit_shortcut.py --ckpt $keep --labels $keepL --device cuda --out_dir reports/shortcut_audit_5seeds

# Held-out headline over 5 seeds (seed 42's original epoch files live in checkpoints/)
$C = @("checkpoints/vit_epoch_0100.pt", "checkpoints/original_s0/vit_epoch_0100.pt", "checkpoints/original_s1/vit_epoch_0100.pt",
       "checkpoints/original_s2/vit_epoch_0100.pt", "checkpoints/original_s3/vit_epoch_0100.pt",
       "checkpoints/fact_1111_s42/vit_epoch_0100.pt", "checkpoints/fact_1111_s0/vit_epoch_0100.pt", "checkpoints/fact_1111_s1/vit_epoch_0100.pt",
       "checkpoints/modern_s2/vit_epoch_0100.pt", "checkpoints/modern_s3/vit_epoch_0100.pt")
$L = @("original_s42", "original_s0", "original_s1", "original_s2", "original_s3",
       "arch_only_s42", "arch_only_s0", "arch_only_s1", "arch_only_s2", "arch_only_s3")
python interp_sae.py --ckpt $C --labels $L --device cuda --out_dir reports/interp_5seeds_holdout --holdout --n_eval 10000 --grid_features 0
python aggregate_interp.py reports/interp_5seeds_holdout
python seed_level_stats.py reports/interp_5seeds_holdout
Write-Host "`nDone. See reports\shortcut_audit_5seeds\audit.md and reports\interp_5seeds_holdout\seed_level.md"
