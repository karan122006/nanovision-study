# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 79.83 ± 0.27 | 19/36 (53%) | 37%-68% | 7/12, 7/12, 5/12 | 2/144 |
| arch_only | 42, 0, 1 | 90.65 ± 0.18 | 40/42 (95%) | 84%-99% | 15/16, 13/14, 12/12 | 0/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
