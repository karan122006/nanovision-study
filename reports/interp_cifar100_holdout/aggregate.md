# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | 42, 0, 1 | 53.66 ± 0.73 | 4/142 (3%) | 1%-7% | 1/48, 1/47, 2/47 | 88/144 |
| arch_only | 42, 0, 1 | 67.40 ± 0.95 | 14/143 (10%) | 6%-16% | 5/48, 5/47, 4/48 | 107/144 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
