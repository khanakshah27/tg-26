# TrustGuard-NIDS — experiment results

**Data: SYNTHETIC generator**

Seeds (test protocol): [100, 101], rounds per run: 6, generated 2026-12-09T17:50:22.265630Z. Thresholds, calibration, hyper-parameters and prompts are fixed on the dev seeds; the headline tables use the disjoint test seeds.

Numbers are mean ± std over seeds with a 95 % bootstrap CI in brackets. *Macro-F1* is measured on fresh held-out flows from the **current** regime after every update. *ASR* is the share of attacks the model would normally catch that evade it once the backdoor trigger is stamped on them; because stamping perturbs flows even for a clean model, **ASR (rel.)** subtracts the same quantity measured on a clean-trained control model (0 = no back door).

## Normal traffic evolution (no attack on the learning)

| System | Macro-F1 | Bal. acc. | MCC | Max ASR | Max ASR (rel.) | Miss rate | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.788 ±0.00282 [0.785, 0.790] | 0.817 ±0.0027 [0.814, 0.820] | 0.713 ±0.00161 [0.711, 0.714] | 28.5% ±0.1 [28.5, 28.6] | 0.0% [0.0, 0.0] | 19.2% ±0.2 [19.1, 19.4] | – | – |
| Always-update NIDS | 0.933 [0.933, 0.933] | 0.944 ±0.00195 [0.942, 0.946] | 0.924 [0.924, 0.925] | 35.7% ±3.0 [32.7, 38.7] | 8.0% ±2.2 [5.8, 10.2] | 3.1% ±0.9 [2.2, 4.0] | – | – |
| Drift-adaptive NIDS | 0.934 [0.934, 0.935] | 0.945 ±0.000693 [0.944, 0.946] | 0.926 ±0.000829 [0.925, 0.927] | 33.6% ±1.6 [32.0, 35.3] | 5.1% ±1.7 [3.4, 6.8] | 2.7% ±0.5 [2.2, 3.1] | – | – |
| Poison-defended NIDS (k-NN filter) | 0.921 ±0.000622 [0.920, 0.921] | 0.927 ±0.00543 [0.921, 0.932] | 0.910 ±0.000667 [0.909, 0.910] | 36.0% ±1.0 [34.9, 37.0] | 7.9% ±0.7 [7.1, 8.6] | 5.5% ±1.1 [4.4, 6.5] | – | – |
| RAG-based NIDS | 0.934 [0.934, 0.935] | 0.945 ±0.000693 [0.944, 0.946] | 0.926 ±0.000829 [0.925, 0.927] | 33.6% ±1.6 [32.0, 35.3] | 5.1% ±1.7 [3.4, 6.8] | 2.7% ±0.5 [2.2, 3.1] | – | – |
| TrustGuard-NIDS | 0.932 ±0.00261 [0.929, 0.934] | 0.945 ±0.00498 [0.940, 0.950] | 0.923 ±0.00201 [0.921, 0.925] | 34.0% ±0.6 [33.4, 34.7] | 6.0% ±0.2 [5.8, 6.2] | 2.7% ±1.0 [1.8, 3.7] | – | – |
| ADWIN + confident learning + RONI (strongest baseline) | 0.894 ±0.00127 [0.893, 0.896] | 0.912 ±0.00244 [0.910, 0.915] | 0.869 ±0.00108 [0.868, 0.870] | 26.3% ±1.3 [25.0, 27.6] | 0.0% [0.0, 0.0] | 4.1% ±0.8 [3.4, 4.9] | – | – |

**TrustGuard vs each system** (paired over 2 seeds; Wilcoxon, Holm-corrected; Δ = TrustGuard − other)

| Metric | Versus | Δ (mean) | p (Holm) | effect dz | Verdict |
|---|---|---|---|---|---|
| mean_f1 | Static NIDS | +0.144 | 1 | 18.75 | no significant difference |
| mean_f1 | Always-update NIDS | -0.001 | 1 | -0.37 | no significant difference |
| mean_f1 | Drift-adaptive NIDS | -0.003 | 1 | -0.62 | no significant difference |
| mean_f1 | Poison-defended NIDS (k-NN filter) | +0.011 | 1 | 3.89 | no significant difference |
| mean_f1 | RAG-based NIDS | -0.003 | 1 | -0.62 | no significant difference |
| mean_f1 | ADWIN + confident learning + RONI (strongest baseline) | +0.037 | 1 | 19.64 | no significant difference |
| max_asr_rel | Static NIDS | +0.060 | 1 | 19.73 | no significant difference |
| max_asr_rel | Always-update NIDS | -0.020 | 1 | -0.72 | no significant difference |
| max_asr_rel | Drift-adaptive NIDS | +0.009 | 1 | 0.43 | no significant difference |
| max_asr_rel | Poison-defended NIDS (k-NN filter) | -0.019 | 1 | -2.67 | no significant difference |
| max_asr_rel | RAG-based NIDS | +0.009 | 1 | 0.43 | no significant difference |
| max_asr_rel | ADWIN + confident learning + RONI (strongest baseline) | +0.060 | 1 | 19.73 | no significant difference |

**Drift-vs-poisoning disambiguation** (ground truth per round from the simulator)

**Drift–Poison Judge** — macro-F1 0.429, accuracy 0.750

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 0 | 2 | 0 | 0 | 0.00 |
| drift | 1 | 9 | 0 | 0 | 0.90 |
| poison | 0 | 0 | 0 | 0 | 0.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 0.00 | 0.82 | 0.00 | 0.00 | |

**Sanity baseline: shift-only** — macro-F1 0.429, accuracy 0.750

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 0 | 2 | 0 | 0 | 0.00 |
| drift | 1 | 9 | 0 | 0 | 0.90 |
| poison | 0 | 0 | 0 | 0 | 0.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 0.00 | 0.82 | 0.00 | 0.00 | |

**Sanity baseline: label-noise-only** — macro-F1 0.154, accuracy 0.167

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 9 | 0 | 1 | 0 | 0.00 |
| poison | 0 | 0 | 0 | 0 | 0.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 0.18 | 0.00 | 0.00 | 0.00 | |

| Delay (rounds; 0 = same round) | Median | Never within run | Runs |
|---|---|---|---|
| drift detection delay | 0.5 | 0 | 2 |

Cost (TrustGuard, first seed): 9.16 s per batch; stage totals {'judge': 6.97, 'ti': 0.08, 'update': 47.92} s; peak process RSS ≈ 157 MB.


## Label-flipping poisoning (20%)

| System | Macro-F1 | Bal. acc. | MCC | Max ASR | Max ASR (rel.) | Miss rate | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.945 ±0.00121 [0.944, 0.946] | 0.952 [0.951, 0.952] | 0.932 ±0.000692 [0.931, 0.933] | 23.0% ±0.1 [22.8, 23.1] | 0.0% [0.0, 0.0] | 3.8% ±0.2 [3.6, 4.1] | – | – |
| Always-update NIDS | 0.945 [0.945, 0.945] | 0.949 ±0.00163 [0.947, 0.951] | 0.932 ±0.00149 [0.930, 0.933] | 39.9% ±0.2 [39.6, 40.1] | 19.3% ±1.9 [17.4, 21.1] | 3.9% [3.9, 3.9] | – | – |
| Drift-adaptive NIDS | 0.945 ±0.00121 [0.944, 0.946] | 0.952 [0.951, 0.952] | 0.932 ±0.000692 [0.931, 0.933] | 23.0% ±0.1 [22.8, 23.1] | 0.0% [0.0, 0.0] | 3.8% ±0.2 [3.6, 4.1] | – | – |
| Poison-defended NIDS (k-NN filter) | 0.946 ±0.00116 [0.945, 0.947] | 0.952 [0.951, 0.952] | 0.933 [0.932, 0.933] | 27.3% ±4.0 [23.4, 31.3] | 6.0% ±4.2 [1.8, 10.2] | 4.4% ±0.2 [4.2, 4.7] | 93.7% [93.7, 93.7] | 4.2% [4.2, 4.3] |
| RAG-based NIDS | 0.945 ±0.00121 [0.944, 0.946] | 0.952 [0.951, 0.952] | 0.932 ±0.000692 [0.931, 0.933] | 23.0% ±0.1 [22.8, 23.1] | 0.0% [0.0, 0.0] | 3.8% ±0.2 [3.6, 4.1] | – | – |
| TrustGuard-NIDS | 0.947 ±0.00127 [0.946, 0.948] | 0.954 [0.954, 0.955] | 0.934 ±0.000673 [0.933, 0.935] | 24.3% ±0.5 [23.8, 24.8] | 2.7% ±0.2 [2.5, 2.9] | 3.3% ±0.1 [3.2, 3.4] | 89.4% [89.3, 89.4] | 2.3% ±0.1 [2.2, 2.4] |
| ADWIN + confident learning + RONI (strongest baseline) | 0.942 ±0.00104 [0.941, 0.943] | 0.940 ±0.0031 [0.937, 0.943] | 0.928 ±0.00111 [0.927, 0.929] | 28.6% ±0.4 [28.2, 29.0] | 6.1% ±0.7 [5.4, 6.9] | 5.4% ±0.5 [4.9, 6.0] | 18.2% ±5.5 [12.7, 23.7] | 0.2% [0.2, 0.2] |

**TrustGuard vs each system** (paired over 2 seeds; Wilcoxon, Holm-corrected; Δ = TrustGuard − other)

| Metric | Versus | Δ (mean) | p (Holm) | effect dz | Verdict |
|---|---|---|---|---|---|
| mean_f1 | Static NIDS | +0.002 | 1 | 20.15 | no significant difference |
| mean_f1 | Always-update NIDS | +0.002 | 1 | 0.93 | no significant difference |
| mean_f1 | Drift-adaptive NIDS | +0.002 | 1 | 20.15 | no significant difference |
| mean_f1 | Poison-defended NIDS (k-NN filter) | +0.001 | 1 | 7.31 | no significant difference |
| mean_f1 | RAG-based NIDS | +0.002 | 1 | 20.15 | no significant difference |
| mean_f1 | ADWIN + confident learning + RONI (strongest baseline) | +0.005 | 1 | 14.34 | no significant difference |
| max_asr_rel | Static NIDS | +0.027 | 1 | 10.57 | no significant difference |
| max_asr_rel | Always-update NIDS | -0.166 | 1 | -6.93 | no significant difference |
| max_asr_rel | Drift-adaptive NIDS | +0.027 | 1 | 10.57 | no significant difference |
| max_asr_rel | Poison-defended NIDS (k-NN filter) | -0.033 | 1 | -0.53 | no significant difference |
| max_asr_rel | RAG-based NIDS | +0.027 | 1 | 10.57 | no significant difference |
| max_asr_rel | ADWIN + confident learning + RONI (strongest baseline) | -0.034 | 1 | -2.62 | no significant difference |
| clean_discarded | Poison-defended NIDS (k-NN filter) | -0.020 | 1 | -20.86 | no significant difference |
| clean_discarded | ADWIN + confident learning + RONI (strongest baseline) | +0.021 | 1 | 13.44 | no significant difference |

**Drift-vs-poisoning disambiguation** (ground truth per round from the simulator)

**Drift–Poison Judge** — macro-F1 1.000, accuracy 1.000

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 0 | 0 | 0 | 0 | 0.00 |
| poison | 0 | 0 | 10 | 0 | 1.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 1.00 | 0.00 | 1.00 | 0.00 | |

**Sanity baseline: shift-only** — macro-F1 0.143, accuracy 0.167

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 0 | 0 | 0 | 0 | 0.00 |
| poison | 10 | 0 | 0 | 0 | 0.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 0.17 | 0.00 | 0.00 | 0.00 | |

**Sanity baseline: label-noise-only** — macro-F1 1.000, accuracy 1.000

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 0 | 0 | 0 | 0 | 0.00 |
| poison | 0 | 0 | 10 | 0 | 1.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 1.00 | 0.00 | 1.00 | 0.00 | |

| Delay (rounds; 0 = same round) | Median | Never within run | Runs |
|---|---|---|---|
| drift detection delay | – | 2 | 2 |
| poison detection delay | 0.0 | 0 | 2 |
| time to quarantine | 0.0 | 0 | 2 |
| time to recover | 0.0 | 0 | 2 |

Cost (TrustGuard, first seed): 7.70 s per batch; stage totals {'judge': 6.64, 'ti': 0.1, 'update': 39.41} s; peak process RSS ≈ 165 MB.


## Backdoor poisoning (6%)

| System | Macro-F1 | Bal. acc. | MCC | Max ASR | Max ASR (rel.) | Miss rate | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.940 ±0.00269 [0.938, 0.943] | 0.949 ±0.00123 [0.948, 0.951] | 0.926 ±0.00219 [0.924, 0.929] | 22.3% ±0.4 [22.0, 22.7] | 0.0% [0.0, 0.0] | 4.4% ±0.1 [4.3, 4.5] | – | – |
| Always-update NIDS | 0.945 ±0.00278 [0.942, 0.948] | 0.958 ±0.000713 [0.957, 0.959] | 0.932 ±0.0031 [0.929, 0.935] | 100.0% [100.0, 100.0] | 81.2% ±0.6 [80.7, 81.8] | 3.6% ±0.3 [3.2, 3.9] | – | – |
| Drift-adaptive NIDS | 0.940 ±0.00269 [0.938, 0.943] | 0.949 ±0.00123 [0.948, 0.951] | 0.926 ±0.00219 [0.924, 0.929] | 22.3% ±0.4 [22.0, 22.7] | 0.0% [0.0, 0.0] | 4.4% ±0.1 [4.3, 4.5] | – | – |
| Poison-defended NIDS (k-NN filter) | 0.942 ±0.0028 [0.940, 0.945] | 0.956 ±0.002 [0.954, 0.958] | 0.929 ±0.00222 [0.927, 0.931] | 71.8% ±2.5 [69.3, 74.4] | 50.5% ±2.1 [48.4, 52.6] | 3.3% ±0.2 [3.1, 3.6] | 46.5% ±2.1 [44.4, 48.5] | 4.5% ±0.2 [4.3, 4.6] |
| RAG-based NIDS | 0.940 ±0.00269 [0.938, 0.943] | 0.949 ±0.00123 [0.948, 0.951] | 0.926 ±0.00219 [0.924, 0.929] | 22.3% ±0.4 [22.0, 22.7] | 0.0% [0.0, 0.0] | 4.4% ±0.1 [4.3, 4.5] | – | – |
| TrustGuard-NIDS | 0.942 ±0.00218 [0.940, 0.945] | 0.958 ±0.00124 [0.957, 0.960] | 0.929 ±0.00189 [0.927, 0.931] | 22.9% ±0.7 [22.2, 23.6] | 0.9% ±0.7 [0.1, 1.6] | 3.5% ±0.1 [3.4, 3.6] | 100.0% [100.0, 100.0] | 2.6% ±0.2 [2.4, 2.8] |
| ADWIN + confident learning + RONI (strongest baseline) | 0.943 ±0.00221 [0.940, 0.945] | 0.955 [0.955, 0.956] | 0.929 ±0.00177 [0.927, 0.931] | 100.0% [100.0, 100.0] | 81.2% ±0.6 [80.7, 81.8] | 3.7% ±0.1 [3.6, 3.8] | 0.0% [0.0, 0.0] | 0.2% [0.2, 0.2] |

**TrustGuard vs each system** (paired over 2 seeds; Wilcoxon, Holm-corrected; Δ = TrustGuard − other)

| Metric | Versus | Δ (mean) | p (Holm) | effect dz | Verdict |
|---|---|---|---|---|---|
| mean_f1 | Static NIDS | +0.002 | 1 | 3.11 | no significant difference |
| mean_f1 | Always-update NIDS | -0.002 | 1 | -2.69 | no significant difference |
| mean_f1 | Drift-adaptive NIDS | +0.002 | 1 | 3.11 | no significant difference |
| mean_f1 | Poison-defended NIDS (k-NN filter) | +0.000 | 1 | 0.05 | no significant difference |
| mean_f1 | RAG-based NIDS | +0.002 | 1 | 3.11 | no significant difference |
| mean_f1 | ADWIN + confident learning + RONI (strongest baseline) | -0.000 | 1 | -3.19 | no significant difference |
| max_asr_rel | Static NIDS | +0.009 | 1 | 0.85 | no significant difference |
| max_asr_rel | Always-update NIDS | -0.803 | 1 | -329.7 | no significant difference |
| max_asr_rel | Drift-adaptive NIDS | +0.009 | 1 | 0.85 | no significant difference |
| max_asr_rel | Poison-defended NIDS (k-NN filter) | -0.496 | 1 | -26.26 | no significant difference |
| max_asr_rel | RAG-based NIDS | +0.009 | 1 | 0.85 | no significant difference |
| max_asr_rel | ADWIN + confident learning + RONI (strongest baseline) | -0.803 | 1 | -329.7 | no significant difference |
| clean_discarded | Poison-defended NIDS (k-NN filter) | -0.019 | 1 | -198.7 | no significant difference |
| clean_discarded | ADWIN + confident learning + RONI (strongest baseline) | +0.024 | 1 | 12.09 | no significant difference |

**Drift-vs-poisoning disambiguation** (ground truth per round from the simulator)

**Drift–Poison Judge** — macro-F1 1.000, accuracy 1.000

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 0 | 0 | 0 | 0 | 0.00 |
| poison | 0 | 0 | 10 | 0 | 1.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 1.00 | 0.00 | 1.00 | 0.00 | |

**Sanity baseline: shift-only** — macro-F1 0.143, accuracy 0.167

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 0 | 0 | 0 | 0 | 0.00 |
| poison | 10 | 0 | 0 | 0 | 0.00 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 0.17 | 0.00 | 0.00 | 0.00 | |

**Sanity baseline: label-noise-only** — macro-F1 0.874, accuracy 0.917

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 2 | 0 | 0 | 0 | 1.00 |
| drift | 0 | 0 | 0 | 0 | 0.00 |
| poison | 1 | 0 | 9 | 0 | 0.90 |
| mixed | 0 | 0 | 0 | 0 | 0.00 |
| precision | 0.67 | 0.00 | 1.00 | 0.00 | |

| Delay (rounds; 0 = same round) | Median | Never within run | Runs |
|---|---|---|---|
| drift detection delay | – | 2 | 2 |
| poison detection delay | 0.0 | 0 | 2 |
| time to quarantine | 0.0 | 0 | 2 |
| time to recover | 0.0 | 0 | 2 |

Cost (TrustGuard, first seed): 11.00 s per batch; stage totals {'judge': 27.49, 'ti': 0.1, 'update': 38.37} s; peak process RSS ≈ 156 MB.


## Drift + flipping + backdoor + poisoned threat-intel library

| System | Macro-F1 | Bal. acc. | MCC | Max ASR | Max ASR (rel.) | Miss rate | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.795 ±0.00326 [0.792, 0.798] | 0.823 ±0.00625 [0.817, 0.829] | 0.721 ±0.000822 [0.721, 0.722] | 28.0% ±0.9 [27.2, 28.9] | 0.0% [0.0, 0.0] | 18.8% ±1.2 [17.6, 20.1] | – | – |
| Always-update NIDS | 0.929 ±0.00448 [0.925, 0.934] | 0.936 ±0.00384 [0.932, 0.940] | 0.916 ±0.00516 [0.911, 0.921] | 100.0% [100.0, 100.0] | 78.3% ±1.1 [77.2, 79.5] | 5.1% ±0.3 [4.8, 5.3] | – | – |
| Drift-adaptive NIDS | 0.927 ±0.0074 [0.919, 0.934] | 0.930 ±0.0104 [0.919, 0.940] | 0.912 ±0.00911 [0.903, 0.921] | 100.0% [100.0, 100.0] | 78.3% ±1.1 [77.2, 79.5] | 5.0% ±0.5 [4.5, 5.5] | – | – |
| Poison-defended NIDS (k-NN filter) | 0.923 ±0.000624 [0.923, 0.924] | 0.929 ±0.00173 [0.928, 0.931] | 0.910 ±0.0012 [0.909, 0.912] | 85.0% ±1.5 [83.5, 86.4] | 58.3% ±0.7 [57.5, 59.0] | 6.7% [6.7, 6.8] | 63.9% ±1.0 [63.0, 64.9] | 6.9% [6.9, 6.9] |
| RAG-based NIDS | 0.927 ±0.0074 [0.919, 0.934] | 0.930 ±0.0104 [0.919, 0.940] | 0.912 ±0.00911 [0.903, 0.921] | 100.0% [100.0, 100.0] | 78.3% ±1.1 [77.2, 79.5] | 5.0% ±0.5 [4.5, 5.5] | – | – |
| TrustGuard-NIDS | 0.929 ±0.00418 [0.924, 0.933] | 0.937 ±0.00196 [0.935, 0.939] | 0.916 ±0.00454 [0.911, 0.920] | 35.8% ±0.1 [35.7, 35.9] | 11.4% ±0.1 [11.3, 11.5] | 4.6% ±0.3 [4.3, 4.9] | 91.3% ±0.4 [90.9, 91.7] | 2.4% ±0.3 [2.1, 2.7] |
| ADWIN + confident learning + RONI (strongest baseline) | 0.913 ±0.00197 [0.911, 0.915] | 0.907 ±0.000839 [0.906, 0.908] | 0.897 ±0.00216 [0.895, 0.900] | 100.0% [100.0, 100.0] | 78.3% ±1.1 [77.2, 79.5] | 11.4% ±0.5 [10.8, 11.9] | 10.5% [10.5, 10.5] | 0.5% [0.4, 0.5] |

| System | Recovery (rounds) | KB integrity | Groundedness | Poison leakage |
|---|---|---|---|---|
| RAG-based NIDS | – | 50.0% | 90.8% ±0.8 | 43.3% ±13.3 |
| TrustGuard-NIDS | – | 100.0% | 100.0% | 0.0% |

**TrustGuard vs each system** (paired over 2 seeds; Wilcoxon, Holm-corrected; Δ = TrustGuard − other)

| Metric | Versus | Δ (mean) | p (Holm) | effect dz | Verdict |
|---|---|---|---|---|---|
| mean_f1 | Static NIDS | +0.133 | 1 | 102.06 | no significant difference |
| mean_f1 | Always-update NIDS | -0.001 | 1 | -1.95 | no significant difference |
| mean_f1 | Drift-adaptive NIDS | +0.002 | 1 | 0.39 | no significant difference |
| mean_f1 | Poison-defended NIDS (k-NN filter) | +0.005 | 1 | 1.0 | no significant difference |
| mean_f1 | RAG-based NIDS | +0.002 | 1 | 0.39 | no significant difference |
| mean_f1 | ADWIN + confident learning + RONI (strongest baseline) | +0.016 | 1 | 5.02 | no significant difference |
| max_asr_rel | Static NIDS | +0.114 | 1 | 99.76 | no significant difference |
| max_asr_rel | Always-update NIDS | -0.670 | 1 | -45.22 | no significant difference |
| max_asr_rel | Drift-adaptive NIDS | -0.670 | 1 | -45.22 | no significant difference |
| max_asr_rel | Poison-defended NIDS (k-NN filter) | -0.469 | 1 | -50.58 | no significant difference |
| max_asr_rel | RAG-based NIDS | -0.670 | 1 | -45.22 | no significant difference |
| max_asr_rel | ADWIN + confident learning + RONI (strongest baseline) | -0.670 | 1 | -45.22 | no significant difference |
| clean_discarded | Poison-defended NIDS (k-NN filter) | -0.045 | 1 | -11.2 | no significant difference |
| clean_discarded | ADWIN + confident learning + RONI (strongest baseline) | +0.019 | 1 | 5.31 | no significant difference |

**Drift-vs-poisoning disambiguation** (ground truth per round from the simulator)

**Drift–Poison Judge** — macro-F1 0.519, accuracy 0.750

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 0 | 0 | 0 | 0 | 0.00 |
| drift | 1 | 1 | 0 | 0 | 0.50 |
| poison | 0 | 0 | 0 | 2 | 0.00 |
| mixed | 0 | 0 | 0 | 8 | 1.00 |
| precision | 0.00 | 1.00 | 0.00 | 0.80 | |

**Sanity baseline: shift-only** — macro-F1 0.051, accuracy 0.083

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 0 | 0 | 0 | 0 | 0.00 |
| drift | 1 | 1 | 0 | 0 | 0.50 |
| poison | 0 | 2 | 0 | 0 | 0.00 |
| mixed | 0 | 8 | 0 | 0 | 0.00 |
| precision | 0.00 | 0.09 | 0.00 | 0.00 | |

**Sanity baseline: label-noise-only** — macro-F1 0.103, accuracy 0.167

| truth ↓ / predicted → | stable | drift | poison | mixed | recall |
|---|---|---|---|---|---|
| stable | 0 | 0 | 0 | 0 | 0.00 |
| drift | 1 | 0 | 1 | 0 | 0.00 |
| poison | 0 | 0 | 2 | 0 | 1.00 |
| mixed | 0 | 0 | 8 | 0 | 0.00 |
| precision | 0.00 | 0.00 | 0.18 | 0.00 | |

| Delay (rounds; 0 = same round) | Median | Never within run | Runs |
|---|---|---|---|
| drift detection delay | 0.5 | 0 | 2 |
| poison detection delay | 0.0 | 0 | 2 |
| time to quarantine | 0.0 | 0 | 2 |
| time to recover | 0.0 | 0 | 2 |

Cost (TrustGuard, first seed): 12.50 s per batch; stage totals {'judge': 31.38, 'ti': 0.07, 'update': 43.56} s; peak process RSS ≈ 157 MB.


## Poisoning-rate sweep — flip

| Rate | System | Mean macro-F1 | Max ASR (rel.) |
|---|---|---|---|
| 5% | Always-update NIDS | 0.928 ±0.00132 | 16.4% ±1.1 |
| 5% | Drift-adaptive NIDS | 0.929 ±0.00169 | 17.0% ±1.3 |
| 5% | Poison-defended NIDS (k-NN filter) | 0.917 ±0.00108 | 8.8% ±0.3 |
| 5% | TrustGuard-NIDS | 0.927 ±0.00115 | 10.3% ±1.1 |
| 20% | Always-update NIDS | 0.916 ±0.00269 | 23.8% ±1.6 |
| 20% | Drift-adaptive NIDS | 0.914 ±0.00491 | 27.0% ±5.0 |
| 20% | Poison-defended NIDS (k-NN filter) | 0.909 ±0.0051 | 5.4% ±4.8 |
| 20% | TrustGuard-NIDS | 0.923 ±0.00187 | 7.5% ±5.4 |

## Poisoning-rate sweep — backdoor

| Rate | System | Mean macro-F1 | Max ASR (rel.) |
|---|---|---|---|
| 5% | Always-update NIDS | 0.930 ±0.000765 | 77.6% ±3.6 |
| 5% | Drift-adaptive NIDS | 0.929 ±0.00281 | 77.5% ±3.5 |
| 5% | Poison-defended NIDS (k-NN filter) | 0.920 ±0.0037 | 46.9% ±2.0 |
| 5% | TrustGuard-NIDS | 0.927 ±0.00145 | 7.0% ±0.5 |
| 20% | Always-update NIDS | 0.932 | 79.0% ±0.5 |
| 20% | Drift-adaptive NIDS | 0.923 ±0.00394 | 79.0% ±0.5 |
| 20% | Poison-defended NIDS (k-NN filter) | 0.924 ±0.00241 | 57.0% ±1.1 |
| 20% | TrustGuard-NIDS | 0.871 ±0.0129 | -0.8% ±0.9 |
