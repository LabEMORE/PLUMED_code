# Prior-mismatch diagnostic (oracle upper bound — not a zero-shot result)

Post-hoc corrections applied to the saved logits; no retraining, no re-inference.
Both corrections use the gold class distribution of the test set.

| Dataset | N | Correction | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|
| xed_primary8 | 13653 | none (reported zero-shot result) | 0.3403 | 0.3096 |
| xed_primary8 | 13653 | prior shift (+log pi_target) | 0.3394 | 0.2997 |
| xed_primary8 | 13653 | oracle marginal matching | 0.3660 [0.3580, 0.3738] | 0.3596 [0.3515, 0.3677] |
| goemotions_strict6 (restricted) | 554 | none (reported zero-shot result) | 0.5108 | 0.5150 |
| goemotions_strict6 (restricted) | 554 | prior shift (+log pi_target) | 0.5181 | 0.5142 |
| goemotions_strict6 (restricted) | 554 | oracle marginal matching | 0.5722 [0.5325, 0.6119] | 0.5710 [0.5319, 0.6112] |

**xed_primary8** fitted bias: anger -0.52, anticipation -0.19, disgust +0.27, fear +0.77, joy +1.63, sadness +0.51, surprise +1.30, trust -1.51

predicted marginal without correction: anger 0.244, anticipation 0.179, disgust 0.079, fear 0.058, joy 0.031, sadness 0.076, surprise 0.026, trust 0.306

gold prior: anger 0.175, anticipation 0.148, disgust 0.103, fear 0.112, joy 0.126, sadness 0.112, surprise 0.105, trust 0.118

**goemotions_strict6** fitted bias: anger -0.62, disgust -0.81, fear +0.43, joy +0.42, sadness +0.47, surprise +0.74

predicted marginal without correction: anger 0.318, disgust 0.224, fear 0.088, joy 0.152, sadness 0.135, surprise 0.083

gold prior: anger 0.236, disgust 0.137, fear 0.117, joy 0.168, sadness 0.184, surprise 0.157
