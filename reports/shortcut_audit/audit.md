# Shortcut audit

Cue: `target=0,frac=0.95,size=4,color=255-0-255,corner=br`. ASR = % of other-class test images classified as the shortcut class once the cue is stamped on. Features are ranked on a separate discovery sample, then removed at the SAE's layer on held-out images. Mean ± std over seeds.

| Model | Seeds | Clean acc (%) | ASR (%) | Best feature AUROC | ASR, remove top 1 | ASR, remove top 4 | ASR, remove top 16 | Clean acc, remove top 4 | ASR, remove 4 random | P(target) (%) | P(target), remove top 4 | P(target), remove top 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 3 | 77.7 ± 0.8 | 99.5 ± 0.6 | 1.000 | 99.0 ± 1.5 | 92.2 ± 7.0 | 32.9 ± 15.3 | 77.6 ± 0.8 | 99.5 ± 0.6 | 95.5 ± 3.0 | 70.6 ± 6.3 | 25.7 ± 10.6 |
| arch_only | 3 | 89.4 ± 0.6 | 76.3 ± 4.4 | 1.000 | 66.3 ± 2.7 | 15.7 ± 14.5 | 0.2 ± 0.1 | 89.1 ± 0.6 | 76.5 ± 4.3 | 65.1 ± 2.5 | 19.9 ± 13.7 | 1.7 ± 0.3 |
