# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 79.08 ± 0.20 | 18/27 (67%) | 48%-81% | 6/10, 7/8, 5/9 | 5/144 |
| arch_only | 42, 0, 1 | 90.35 ± 0.31 | 37/38 (97%) | 87%-100% | 16/16, 10/11, 11/11 | 0/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
