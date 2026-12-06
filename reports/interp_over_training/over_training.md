# SAE faithfulness over training

Most-used features whose ablation hurts some class by >= 1 point, and the share of those that hurt their own preferred class, pooled over seeds at each saved epoch (95% Wilson interval). Accuracy is on the SAE evaluation images, mean over seeds.

## arch_only

| Epoch | Seeds | Clean acc (%) | Hurt class = preferred | 95% CI |
|---|---|---|---|---|
| 10 | 3 | 62.26 | 63/102 (62%) | 52%-71% |
| 20 | 3 | 75.72 | 52/81 (64%) | 53%-74% |
| 30 | 3 | 80.27 | 49/64 (77%) | 65%-85% |
| 40 | 3 | 83.27 | 47/61 (77%) | 65%-86% |
| 50 | 3 | 86.17 | 50/57 (88%) | 77%-94% |
| 60 | 3 | 87.55 | 45/53 (85%) | 73%-92% |
| 70 | 3 | 88.85 | 36/40 (90%) | 77%-96% |
| 80 | 3 | 89.93 | 46/53 (87%) | 75%-93% |
| 90 | 3 | 90.27 | 41/46 (89%) | 77%-95% |
| 100 | 3 | 90.33 | 39/42 (93%) | 81%-98% |

## original

| Epoch | Seeds | Clean acc (%) | Hurt class = preferred | 95% CI |
|---|---|---|---|---|
| 10 | 2 | 54.51 | 35/63 (56%) | 43%-67% |
| 20 | 2 | 63.19 | 36/57 (63%) | 50%-74% |
| 30 | 2 | 65.61 | 32/44 (73%) | 58%-84% |
| 40 | 2 | 70.46 | 24/35 (69%) | 52%-81% |
| 50 | 2 | 72.67 | 21/30 (70%) | 52%-83% |
| 60 | 2 | 76.06 | 20/28 (71%) | 53%-85% |
| 70 | 2 | 77.44 | 24/33 (73%) | 56%-85% |
| 80 | 2 | 79.05 | 8/24 (33%) | 18%-53% |
| 90 | 2 | 79.74 | 10/21 (48%) | 28%-68% |
| 100 | 2 | 80.41 | 9/23 (39%) | 22%-59% |
