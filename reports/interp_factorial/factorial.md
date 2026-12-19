# Architecture factorial

48 runs in 16 cells. Bits: avg pooling, sin-cos positions, SPT + LSA, drop-path (1 = on).

| Cell | Changes on | Seeds | Accuracy (%) | Faithful features | Share |
|---|---|---|---|---|---|
| 0000 | none (original) | 3 | 79.08 | 18/45 | 40% |
| 0001 | drop-path | 3 | 78.10 | 22/27 | 81% |
| 0010 | SPT + LSA | 3 | 87.37 | 18/23 | 78% |
| 0100 | sin-cos positions | 3 | 84.84 | 18/34 | 53% |
| 1000 | avg pooling | 3 | 84.18 | 27/60 | 45% |
| 0011 | SPT + LSA, drop-path | 3 | 87.85 | 21/25 | 84% |
| 0101 | sin-cos positions, drop-path | 3 | 85.39 | 17/22 | 77% |
| 0110 | sin-cos positions, SPT + LSA | 3 | 88.99 | 20/26 | 77% |
| 1001 | avg pooling, drop-path | 3 | 84.37 | 51/68 | 75% |
| 1010 | avg pooling, SPT + LSA | 3 | 88.54 | 31/43 | 72% |
| 1100 | avg pooling, sin-cos positions | 3 | 85.36 | 37/61 | 61% |
| 0111 | sin-cos positions, SPT + LSA, drop-path | 3 | 89.37 | 26/28 | 93% |
| 1011 | avg pooling, SPT + LSA, drop-path | 3 | 89.01 | 46/52 | 88% |
| 1101 | avg pooling, sin-cos positions, drop-path | 3 | 86.06 | 56/71 | 79% |
| 1110 | avg pooling, sin-cos positions, SPT + LSA | 3 | 89.80 | 34/36 | 94% |
| 1111 | avg pooling, sin-cos positions, SPT + LSA, drop-path | 3 | 90.16 | 40/44 | 91% |

## Effects on faithfulness

Percentage points of faithful share when the factor is switched on (averaged over the other factors); 95% bootstrap interval over seeds.

| Term | Effect (pp) | 95% CI |
|---|---|---|
| avg pooling | +2.8 | -2.3 to +7.8 |
| sin-cos positions | +7.7 * | +2.7 to +12.8 |
| SPT + LSA | +20.9 * | +16.0 to +26.9 |
| drop-path | +18.9 * | +13.0 to +23.9 |
| avg pooling x sin-cos positions | +3.0 | -2.3 to +7.8 |
| avg pooling x SPT + LSA | +0.7 | -4.9 to +6.1 |
| avg pooling x drop-path | -3.6 | -9.1 to +1.8 |
| sin-cos positions x SPT + LSA | +0.6 | -5.1 to +6.0 |
| sin-cos positions x drop-path | -5.9 * | -11.2 to -0.7 |
| SPT + LSA x drop-path | -9.4 * | -15.3 to -3.9 |

## Effects with accuracy as a covariate (confound check)

Percentage points of faithful share when the factor is switched on (averaged over the other factors); 95% bootstrap interval over seeds.

| Term | Effect (pp) | 95% CI |
|---|---|---|
| avg pooling | +3.5 | -7.4 to +12.5 |
| sin-cos positions | +8.6 | -3.6 to +19.2 |
| SPT + LSA | +22.7 | -0.1 to +46.6 |
| drop-path | +19.0 * | +13.4 to +23.7 |
| avg pooling x sin-cos positions | +2.5 | -5.6 to +10.5 |
| avg pooling x SPT + LSA | +0.3 | -6.7 to +6.7 |
| avg pooling x drop-path | -3.5 | -9.1 to +2.1 |
| sin-cos positions x SPT + LSA | +0.3 | -7.1 to +6.5 |
| sin-cos positions x drop-path | -5.8 * | -11.2 to -0.7 |
| SPT + LSA x drop-path | -9.4 * | -15.1 to -3.8 |
| accuracy (per 10 points) | -3.4 | -39.7 to +38.2 |

Rank correlation between cell accuracy and cell faithfulness: Spearman ρ = 0.72 over 16 cells. `*` = interval excludes zero.
