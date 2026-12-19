# External zero-shot evaluation of the Plutchik primary head

Run: 2026-09-15 19:32:41 — model: `model`

### GoEmotions — strict (6 identically named primaries)

N = 554; gold labels = anger, disgust, fear, joy, sadness, surprise

| Setting | Acc | Macro-F1 | Weighted-F1 | Macro-P | Macro-R | Acc 95% CI |
|---|---:|---:|---:|---:|---:|---|
| all_eight_outputs | 0.3899 | 0.4445 | 0.4404 | 0.5952 | 0.3910 | [0.3538, 0.4278] |
| restricted_to_target_labels | 0.5108 | 0.5150 | 0.5106 | 0.5547 | 0.5100 | [0.4711, 0.5505] |
| baseline: majority (anger) | 0.2365 | 0.0637 | 0.0904 | | | |
| baseline: uniform random | 0.1661 | 0.1650 | 0.1663 | | | |

Per-class F1 (all_eight_outputs): anger=0.466 (n=131), disgust=0.457 (n=76), fear=0.614 (n=65), joy=0.422 (n=93), sadness=0.497 (n=102), surprise=0.211 (n=87)

### GoEmotions — extended (strict6 + intensity variants mapped to primaries; 7 primaries)

N = 1098; gold labels = anger, disgust, fear, joy, sadness, surprise, trust

| Setting | Acc | Macro-F1 | Weighted-F1 | Macro-P | Macro-R | Acc 95% CI |
|---|---:|---:|---:|---:|---:|---|
| all_eight_outputs | 0.4727 | 0.4324 | 0.4950 | 0.4759 | 0.4229 | [0.4444, 0.5000] |
| restricted_to_target_labels | 0.5082 | 0.4483 | 0.5105 | 0.4617 | 0.4600 | [0.4809, 0.5355] |
| baseline: majority (trust) | 0.3169 | 0.0688 | 0.1526 | | | |
| baseline: uniform random | 0.1375 | 0.1219 | 0.1535 | | | |

Per-class F1 (all_eight_outputs): anger=0.553 (n=325), disgust=0.357 (n=76), fear=0.569 (n=65), joy=0.307 (n=93), sadness=0.460 (n=104), surprise=0.186 (n=87), trust=0.595 (n=348)

Intensity variants (all_eight_outputs): admiration→trust: acc=0.580 (n=348); annoyance→anger: acc=0.510 (n=194); grief→sadness: acc=1.000 (n=2)

### GoEmotions — Plutchik dyads (lenient: predicted primary ∈ dyad components; chance = 0.25)

| Dyad | Components | N | Hit rate |
|---|---|---:|---:|
| disapproval | surprise+sadness | 195 | 0.0769 |
| love | joy+trust | 159 | 0.5723 |
| optimism | anticipation+joy | 107 | 0.2804 |
| remorse | sadness+disgust | 44 | 0.2273 |
| **overall** | | 505 | 0.2891 |

### XED (English) — 8 Plutchik primaries

N = 13653; gold labels = anger, anticipation, disgust, fear, joy, sadness, surprise, trust

| Setting | Acc | Macro-F1 | Weighted-F1 | Macro-P | Macro-R | Acc 95% CI |
|---|---:|---:|---:|---:|---:|---|
| all_eight_outputs | 0.3403 | 0.3096 | 0.3206 | 0.3875 | 0.3227 | [0.3328, 0.3475] |
| baseline: majority (anger) | 0.1751 | 0.0372 | 0.0522 | | | |
| baseline: uniform random | 0.1285 | 0.1276 | 0.1295 | | | |

Per-class F1 (all_eight_outputs): anger=0.416 (n=2390), anticipation=0.403 (n=2028), disgust=0.263 (n=1413), fear=0.305 (n=1529), joy=0.232 (n=1721), sadness=0.376 (n=1527), surprise=0.128 (n=1428), trust=0.354 (n=1617)
