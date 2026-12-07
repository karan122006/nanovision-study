# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 54.10 ± 0.47 | 5/144 (3%) | 1%-8% | 3/48, 0/48, 2/48 | 117/144 |
| arch_only | 42, 0, 1 | 68.03 ± 0.87 | 26/144 (18%) | 13%-25% | 9/48, 10/48, 7/48 | 126/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
