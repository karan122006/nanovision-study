# SAE faithfulness over training

Most-used features whose ablation hurts some class by >= 1 point, and the share of those that hurt their own preferred class, pooled over seeds at each saved epoch (95% Wilson interval). Accuracy is on the SAE evaluation images, mean over seeds.

## arch_only

| Epoch | Seeds | Clean acc (%) | Hurt class = preferred | 95% CI |
|---|---|---|---|---|
| 10 | 3 | 61.96 | 58/98 (59%) | 49%-68% |
| 20 | 3 | 74.96 | 59/82 (72%) | 61%-81% |
| 30 | 3 | 79.73 | 51/66 (77%) | 66%-86% |
| 40 | 3 | 83.17 | 52/66 (79%) | 67%-87% |
| 50 | 3 | 85.62 | 46/49 (94%) | 83%-98% |
| 60 | 3 | 87.28 | 44/49 (90%) | 78%-96% |
| 70 | 3 | 88.75 | 38/40 (95%) | 83%-99% |
| 80 | 3 | 89.77 | 52/56 (93%) | 83%-97% |
| 90 | 3 | 90.22 | 41/47 (87%) | 75%-94% |
| 100 | 3 | 90.35 | 42/48 (88%) | 75%-94% |

## original

| Epoch | Seeds | Clean acc (%) | Hurt class = preferred | 95% CI |
|---|---|---|---|---|
| 10 | 3 | 53.68 | 49/89 (55%) | 45%-65% |
| 20 | 3 | 61.63 | 60/98 (61%) | 51%-70% |
| 30 | 3 | 64.46 | 40/68 (59%) | 47%-70% |
| 40 | 3 | 69.21 | 32/55 (58%) | 45%-70% |
| 50 | 3 | 71.80 | 25/49 (51%) | 37%-64% |
| 60 | 3 | 74.59 | 27/45 (60%) | 45%-73% |
| 70 | 3 | 76.28 | 31/45 (69%) | 54%-80% |
| 80 | 3 | 77.99 | 21/40 (52%) | 37%-67% |
| 90 | 3 | 78.74 | 14/34 (41%) | 26%-58% |
| 100 | 3 | 79.08 | 18/45 (40%) | 27%-55% |
