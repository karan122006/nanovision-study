# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 80.37 ± 0.06 | 17/39 (44%) | 29%-59% | 5/15, 7/12, 5/12 | 3/144 |
| orig_gap | 42, 0, 1 | 85.07 ± 0.34 | 26/70 (37%) | 27%-49% | 12/27, 8/23, 6/20 | 6/144 |
| orig_sincos | 42, 0, 1 | 85.65 ± 0.29 | 22/34 (65%) | 48%-79% | 7/11, 7/11, 8/12 | 3/144 |
| orig_sptlsa | 42, 0, 1 | 87.91 ± 0.20 | 19/30 (63%) | 46%-78% | 6/9, 7/11, 6/10 | 0/144 |
| orig_dp | 42, 0, 1 | 79.21 ± 1.15 | 21/28 (75%) | 57%-87% | 5/7, 9/11, 7/10 | 2/144 |
| arch_only | 42, 0, 1 | 90.36 ± 0.37 | 39/43 (91%) | 78%-96% | 16/17, 11/14, 12/12 | 0/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
