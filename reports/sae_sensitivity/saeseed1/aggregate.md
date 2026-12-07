# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 79.47 ± 0.22 | 22/43 (51%) | 37%-65% | 9/17, 7/12, 6/14 | 0/144 |
| arch_only | 42, 0, 1 | 89.95 ± 0.04 | 40/46 (87%) | 74%-94% | 15/17, 14/18, 11/11 | 0/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
