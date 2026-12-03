# SAE faithfulness pooled across seeds

Per model: clean accuracy on the SAE eval images (mean ± std over seeds) and, pooled over seeds, the most-used features whose ablation hurts some class by >= 1 point and how many of those hurt their preferred class.

| Model | Seeds | Clean acc (%) | Hurt class = preferred class | 95% CI (Wilson) | Per seed | Random features hurting a class |
| --- | --- | --- | --- | --- | --- | --- |
| original | ? | 80.34 | 5/15 (33%) | 15%-58% | 5/15 | 2/48 |
| orig+dp | ? | 78.64 | 5/7 (71%) | 36%-92% | 5/7 | 1/48 |
| orig+gap | ? | 85.40 | 12/27 (44%) | 28%-63% | 12/27 | 3/48 |
| orig+sincos | ? | 85.96 | 7/11 (64%) | 35%-85% | 7/11 | 3/48 |
| orig+spt_lsa | ? | 87.80 | 6/9 (67%) | 35%-88% | 6/9 | 0/48 |
| arch_only | ? | 89.96 | 16/17 (94%) | 73%-99% | 16/17 | 0/48 |

Intervals pool features across seeds, treating them as independent; seed-to-seed spread is shown in the Per seed column.
