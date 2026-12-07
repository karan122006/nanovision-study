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
| 10 | 3 | 54.27 | 50/94 (53%) | 43%-63% |
| 20 | 3 | 62.89 | 56/91 (62%) | 51%-71% |
| 30 | 3 | 65.38 | 39/68 (57%) | 46%-68% |
| 40 | 3 | 70.28 | 30/54 (56%) | 42%-68% |
| 50 | 3 | 72.68 | 30/43 (70%) | 55%-81% |
| 60 | 3 | 75.73 | 30/42 (71%) | 56%-83% |
| 70 | 3 | 77.28 | 28/47 (60%) | 45%-72% |
| 80 | 3 | 79.04 | 15/36 (42%) | 27%-58% |
| 90 | 3 | 79.56 | 17/30 (57%) | 39%-73% |
| 100 | 3 | 80.27 | 16/33 (48%) | 33%-65% |
