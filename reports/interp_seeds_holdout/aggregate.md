# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| orig_sincos | 42, 0, 1 | 84.84 ± 0.55 | 18/34 (53%) | 37%-69% | 6/12, 6/12, 6/10 | 2/144 |
| orig_gap | 42, 0, 1 | 84.18 ± 0.14 | 27/60 (45%) | 33%-58% | 9/16, 10/26, 8/18 | 1/144 |
| orig_sptlsa | 42, 0, 1 | 87.37 ± 0.08 | 18/23 (78%) | 58%-90% | 6/8, 8/10, 4/5 | 0/144 |
| arch_only | 42, 0, 1 | 90.35 ± 0.31 | 42/48 (88%) | 75%-94% | 16/18, 13/16, 13/14 | 2/144 |
| original | 42, 0, 1 | 79.08 ± 0.20 | 18/45 (40%) | 27%-55% | 6/12, 6/16, 6/17 | 1/144 |
| orig_dp | 42, 0, 1 | 78.10 ± 1.28 | 22/27 (81%) | 63%-92% | 6/8, 6/8, 10/11 | 1/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
