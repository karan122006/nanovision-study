# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 79.80 ± 0.47 | 23/39 (59%) | 43%-73% | 6/12, 10/17, 7/10 | 0/144 |
| arch_only | 42, 0, 1 | 90.25 ± 0.14 | 45/46 (98%) | 89%-100% | 19/19, 14/15, 12/12 | 2/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
