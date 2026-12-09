# XAI quality evaluation

80 held-out synthetic flows, seed 7, detector macro-F1 0.876.

| Method | k | Deletion drop | Random-deletion drop | Faithful? | Insertion gain | Sparsity |
|---|---|---|---|---|---|---|
| occlusion | 1 | 0.350 | 0.047 | yes | 0.069 | 0.33 |
| occlusion | 3 | 0.513 | 0.204 | yes | 0.192 | 0.33 |
| occlusion | 5 | 0.465 | 0.275 | yes | 0.294 | 0.33 |
| random (control) | 1 | 0.082 | 0.047 | yes | 0.004 | 0.54 |
| random (control) | 3 | 0.159 | 0.204 | no | 0.008 | 0.54 |
| random (control) | 5 | 0.252 | 0.275 | no | 0.008 | 0.54 |

**Stability** (mean Spearman rank correlation across bootstrap-retrained detectors): 0.721

faithfulness = drop in predicted-class probability when the top-k attributed features are removed (higher than the random deletion of k features means the explanation points at features the model really uses); stability = mean rank correlation of attributions across detectors retrained on bootstrap resamples; sparsity = share of features needed for 80 % of the total attribution (lower = more concise). Text groundedness and citation precision per model are in LLM_EVAL.md.

Data: synthetic flows (simulator), not real traffic. SHAP installed: False (install `shap` to add its row; the built-in occlusion method needs no extra dependency).
