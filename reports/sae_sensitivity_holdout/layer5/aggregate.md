# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 79.08 ± 0.20 | 31/34 (91%) | 77%-97% | 12/12, 9/10, 10/12 | 0/144 |
| arch_only | 42, 0, 1 | 90.35 ± 0.31 | 50/59 (85%) | 73%-92% | 16/17, 18/24, 16/18 | 0/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
