# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 80.37 ± 0.06 | 29/89 (33%) | 24%-43% | 9/34, 11/25, 9/30 | 4/144 |
| arch_only | 42, 0, 1 | 90.36 ± 0.37 | 13/39 (33%) | 21%-49% | 5/12, 6/18, 2/9 | 3/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
