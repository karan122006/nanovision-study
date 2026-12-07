# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 80.37 ± 0.06 | 23/57 (40%) | 29%-53% | 7/22, 11/20, 5/15 | 3/144 |
| arch_only | 42, 0, 1 | 90.36 ± 0.37 | 20/27 (74%) | 55%-87% | 5/6, 7/12, 8/9 | 4/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
