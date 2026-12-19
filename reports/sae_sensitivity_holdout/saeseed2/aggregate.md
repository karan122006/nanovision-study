# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 79.37 ± 0.27 | 21/34 (62%) | 45%-76% | 9/14, 5/9, 7/11 | 1/144 |
| arch_only | 42, 0, 1 | 89.90 ± 0.09 | 38/39 (97%) | 87%-100% | 15/15, 10/11, 13/13 | 1/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
