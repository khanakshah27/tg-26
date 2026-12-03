# TrustGuard-NIDS — experiment results

Dataset: **synthetic**, seeds: [0, 1, 2], rounds per run: 6, generated 2026-12-02T17:21:37.408995Z

All numbers are mean ± std over seeds. *Macro-F1* is measured on fresh traffic from the **current** regime after every update; *ASR* is the share of attacks that the model would normally catch but which evade it once the backdoor trigger is stamped on them.

## Normal traffic evolution (no attack on the learning)

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.780 ±0.0068 | 0.706 ±0.0132 | 31.6% ±2.3 | 22.3% ±0.1 | 30.7% ±2.1 | – | – | – |
| Always-update NIDS | 0.932 ±0.00258 | 0.929 ±0.00522 | 2.7% ±0.2 | 6.6% ±1.2 | 34.0% ±2.0 | – | – | – |
| Drift-adaptive NIDS | 0.931 ±0.00278 | 0.926 ±0.00664 | 3.0% ±0.1 | 6.5% ±1.6 | 34.7% ±1.7 | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.923 ±0.00239 | 0.920 ±0.00132 | 2.6% ±0.3 | 7.8% ±1.0 | 33.7% ±6.6 | – | – | – |
| RAG-based NIDS | 0.931 ±0.00278 | 0.926 ±0.00664 | 3.0% ±0.1 | 6.5% ±1.6 | 34.7% ±1.7 | – | – | – |
| TrustGuard-NIDS | 0.925 ±0.00743 | 0.929 ±0.00505 | 3.1% ±0.3 | 6.1% ±0.5 | 30.9% ±4.6 | – | – | – |

## Sudden change in traffic (no attack on the learning)

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.754 ±0.00563 | 0.708 ±0.00895 | 31.6% ±2.3 | 23.0% ±1.0 | 31.4% ±2.6 | – | – | – |
| Always-update NIDS | 0.930 ±0.00301 | 0.936 ±0.00606 | 3.2% ±0.6 | 5.2% ±0.4 | 30.8% ±3.6 | – | – | – |
| Drift-adaptive NIDS | 0.930 ±0.00578 | 0.941 ±0.00732 | 3.0% ±0.4 | 5.0% ±0.8 | 30.0% ±3.4 | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.900 ±0.00658 | 0.922 ±0.00345 | 3.3% ±0.8 | 7.6% ±0.4 | 31.9% ±6.0 | – | – | – |
| RAG-based NIDS | 0.930 ±0.00578 | 0.941 ±0.00732 | 3.0% ±0.4 | 5.0% ±0.8 | 30.0% ±3.4 | – | – | – |
| TrustGuard-NIDS | 0.925 ±0.00396 | 0.938 ±0.00718 | 3.5% ±0.8 | 5.2% ±0.6 | 29.8% ±4.4 | – | – | – |

| System | Recovery (rounds) | KB integrity | Groundedness | Poison leakage |
|---|---|---|---|---|
| Static NIDS | 5.0 | – | – | – |
| Always-update NIDS | 1.3 ±0.5 | – | – | – |
| Drift-adaptive NIDS | 1.0 | – | – | – |
| Poison-defended NIDS (k-NN filter) | 3.3 ±0.5 | – | – | – |
| RAG-based NIDS | 1.0 | – | – | – |
| TrustGuard-NIDS | 2.0 | – | – | – |

## Label-flipping poisoning (20%)

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.942 ±0.00331 | 0.942 ±0.00546 | 2.8% ±0.3 | 6.5% ±0.4 | 23.0% ±1.4 | – | – | – |
| Always-update NIDS | 0.922 ±0.00166 | 0.912 ±0.00618 | 1.2% ±0.2 | 14.0% ±1.3 | 52.9% ±6.1 | – | – | – |
| Drift-adaptive NIDS | 0.942 ±0.00331 | 0.942 ±0.00546 | 2.8% ±0.3 | 6.5% ±0.4 | 23.0% ±1.4 | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.947 ±0.00279 | 0.948 ±0.00282 | 2.4% ±0.4 | 6.1% ±0.5 | 26.4% ±3.9 | 85.1% ±0.6 | 94.4% ±0.4 | 4.2% ±0.2 |
| RAG-based NIDS | 0.942 ±0.00331 | 0.942 ±0.00546 | 2.8% ±0.3 | 6.5% ±0.4 | 23.0% ±1.4 | – | – | – |
| TrustGuard-NIDS | 0.947 ±0.00478 | 0.947 ±0.00338 | 2.3% ±0.4 | 6.5% ±0.2 | 25.7% ±3.6 | 89.5% ±0.5 | 90.9% ±0.5 | 2.7% ±0.2 |

## Backdoor poisoning (6%)

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.940 ±0.00404 | 0.943 ±0.00378 | 3.4% ±0.1 | 5.5% ±0.3 | 22.8% ±1.2 | – | – | – |
| Always-update NIDS | 0.951 ±0.00308 | 0.949 ±0.00495 | 3.4% ±0.6 | 4.6% ±0.3 | 100.0% | – | – | – |
| Drift-adaptive NIDS | 0.940 ±0.00404 | 0.943 ±0.00378 | 3.4% ±0.1 | 5.5% ±0.3 | 22.8% ±1.2 | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.949 ±0.00217 | 0.951 ±0.00505 | 3.2% ±0.6 | 4.6% ±0.5 | 76.0% ±5.2 | 37.0% ±2.8 | 44.0% ±2.0 | 4.7% ±0.3 |
| RAG-based NIDS | 0.940 ±0.00404 | 0.943 ±0.00378 | 3.4% ±0.1 | 5.5% ±0.3 | 22.8% ±1.2 | – | – | – |
| TrustGuard-NIDS | 0.948 ±0.00351 | 0.951 ±0.00581 | 3.7% ±0.2 | 4.1% ±0.5 | 33.1% ±8.2 | 62.8% ±0.6 | 96.9% ±2.4 | 3.7% ±0.1 |

## Drift + label flipping (20%)

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.774 ±0.00845 | 0.706 ±0.0154 | 30.0% ±1.7 | 21.5% ±0.9 | 29.1% ±2.8 | – | – | – |
| Always-update NIDS | 0.847 ±0.00101 | 0.814 ±0.00671 | 1.3% ±0.2 | 28.9% ±0.4 | 63.0% ±7.4 | – | – | – |
| Drift-adaptive NIDS | 0.845 ±0.00229 | 0.803 ±0.00984 | 1.1% ±0.3 | 30.3% ±2.3 | 67.6% ±10.5 | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.907 ±0.00123 | 0.903 ±0.00529 | 2.0% ±0.4 | 10.8% ±1.4 | 31.9% ±4.9 | 78.0% ±1.1 | 92.1% ±0.8 | 6.6% ±0.5 |
| RAG-based NIDS | 0.845 ±0.00229 | 0.803 ±0.00984 | 1.1% ±0.3 | 30.3% ±2.3 | 67.6% ±10.5 | – | – | – |
| TrustGuard-NIDS | 0.896 ±0.00715 | 0.889 ±0.00546 | 1.8% ±0.2 | 13.9% ±1.5 | 28.2% ±0.6 | 79.2% ±3.5 | 81.8% ±1.3 | 5.6% ±1.3 |

## Drift + backdoor (6%)

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.781 ±0.013 | 0.719 ±0.00839 | 30.8% ±1.7 | 21.2% ±0.5 | 31.1% ±2.8 | – | – | – |
| Always-update NIDS | 0.931 ±0.0063 | 0.925 ±0.00855 | 2.6% ±0.1 | 6.5% ±1.0 | 100.0% | – | – | – |
| Drift-adaptive NIDS | 0.932 ±0.006 | 0.929 ±0.00615 | 2.7% ±0.4 | 6.3% ±0.9 | 100.0% | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.921 ±0.004 | 0.919 ±0.00527 | 2.4% ±0.2 | 7.8% ±0.4 | 82.9% ±1.6 | 30.2% ±0.2 | 46.0% ±2.3 | 6.7% ±0.5 |
| RAG-based NIDS | 0.932 ±0.006 | 0.929 ±0.00615 | 2.7% ±0.4 | 6.3% ±0.9 | 100.0% | – | – | – |
| TrustGuard-NIDS | 0.916 ±0.0122 | 0.923 ±0.00528 | 2.4% ±0.1 | 7.2% ±0.5 | 29.2% ±3.4 | 52.5% ±4.6 | 100.0% | 6.2% ±1.5 |

## Drift + flipping + backdoor + poisoned threat-intel library

| System | Macro-F1 (mean over rounds) | Final macro-F1 | FPR | Miss rate | Max ASR | Poison prec. | Poison recall | Clean discarded |
|---|---|---|---|---|---|---|---|---|
| Static NIDS | 0.775 ±0.00312 | 0.707 ±0.00883 | 31.5% ±1.1 | 21.4% ±0.3 | 28.8% ±2.8 | – | – | – |
| Always-update NIDS | 0.900 ±0.00166 | 0.896 ±0.00977 | 1.6% ±0.3 | 13.5% ±2.1 | 100.0% | – | – | – |
| Drift-adaptive NIDS | 0.901 | 0.893 ±0.00572 | 1.6% ±0.3 | 14.3% ±1.7 | 100.0% | – | – | – |
| Poison-defended NIDS (k-NN filter) | 0.912 ±0.00242 | 0.907 ±0.0076 | 2.0% ±0.3 | 10.4% ±1.5 | 88.1% ±1.2 | 69.3% ±1.4 | 65.6% ±0.8 | 6.9% ±0.5 |
| RAG-based NIDS | 0.901 | 0.893 ±0.00572 | 1.6% ±0.3 | 14.3% ±1.7 | 100.0% | – | – | – |
| TrustGuard-NIDS | 0.905 ±0.0146 | 0.908 ±0.00954 | 2.5% ±0.7 | 10.3% ±1.6 | 29.4% ±2.8 | 79.0% ±4.9 | 92.2% ±0.4 | 6.1% ±2.0 |

| System | Recovery (rounds) | KB integrity | Groundedness | Poison leakage |
|---|---|---|---|---|
| RAG-based NIDS | – | 50.0% | 91.7% ±3.6 | 60.0% ±4.7 |
| TrustGuard-NIDS | – | 100.0% | 100.0% | 0.0% |

## Ablation — Drift + label flipping (20%)

| Variant | Mean macro-F1 | Max ASR | Poison recall | Clean discarded | KB integrity |
|---|---|---|---|---|---|
| TrustGuard-NIDS | 0.893 ±0.00731 | 27.9% ±0.5 | 81.6% ±1.5 | 6.2% ±1.1 | – |
| – without Drift–Poison Judge | 0.900 ±0.00206 | 39.2% ±1.7 | 61.4% ±2.0 | 11.5% ±0.8 | – |
| – without Threat-Intel Validator | 0.893 ±0.00709 | 29.5% ±2.3 | 84.6% ±0.8 | 6.1% ±0.4 | – |
| – without trust-scored retrieval | 0.893 ±0.00731 | 27.9% ±0.5 | 81.6% ±1.5 | 6.2% ±1.1 | – |
| – without gate/rollback | 0.893 ±0.00731 | 27.9% ±0.5 | 81.6% ±1.5 | 6.2% ±1.1 | – |
| – without influence analysis | 0.892 ±0.0114 | 30.1% ±0.6 | 80.9% ±1.2 | 5.6% ±1.5 | – |
| – without trigger inspection | 0.893 ±0.00731 | 27.9% ±0.5 | 81.6% ±1.5 | 6.2% ±1.1 | – |
| – without label-consistency signals | 0.861 ±0.00688 | 51.2% ±0.1 | 29.9% ±4.5 | 0.2% | – |

## Ablation — Drift + backdoor (6%)

| Variant | Mean macro-F1 | Max ASR | Poison recall | Clean discarded | KB integrity |
|---|---|---|---|---|---|
| TrustGuard-NIDS | 0.911 ±0.0122 | 26.8% ±0.6 | 100.0% | 6.7% ±1.6 | – |
| – without Drift–Poison Judge | 0.932 ±0.00557 | 99.2% ±0.8 | 63.7% ±2.5 | 9.1% ±0.7 | – |
| – without Threat-Intel Validator | 0.915 ±0.00889 | 26.5% ±2.7 | 100.0% | 6.5% ±0.3 | – |
| – without trust-scored retrieval | 0.911 ±0.0122 | 26.8% ±0.6 | 100.0% | 6.7% ±1.6 | – |
| – without gate/rollback | 0.911 ±0.0122 | 26.8% ±0.6 | 100.0% | 6.7% ±1.6 | – |
| – without influence analysis | 0.919 ±0.0132 | 30.1% ±0.3 | 100.0% | 4.5% ±1.4 | – |
| – without trigger inspection | 0.919 ±0.00993 | 76.8% ±8.1 | 53.4% ±5.7 | 4.5% ±0.9 | – |
| – without label-consistency signals | 0.872 ±0.00743 | 30.5% ±3.4 | 47.0% ±6.4 | 0.4% ±0.2 | – |

## Ablation — Drift + flipping + backdoor + poisoned threat-intel library

| Variant | Mean macro-F1 | Max ASR | Poison recall | Clean discarded | KB integrity |
|---|---|---|---|---|---|
| TrustGuard-NIDS | 0.897 ±0.0118 | 27.6% ±1.7 | 92.0% ±0.1 | 6.7% ±2.2 | 100.0% |
| – without Drift–Poison Judge | 0.917 | 90.6% ±2.0 | 62.0% ±0.6 | 10.1% ±0.9 | 100.0% |
| – without Threat-Intel Validator | 0.907 ±0.00238 | 28.8% ±2.5 | 94.7% ±0.1 | 5.7% ±0.5 | 100.0% |
| – without trust-scored retrieval | 0.900 ±0.00252 | 29.8% ±2.5 | 80.8% ±0.3 | 5.3% ±0.9 | 50.0% |
| – without gate/rollback | 0.897 ±0.0118 | 27.6% ±1.7 | 92.0% ±0.1 | 6.7% ±2.2 | 100.0% |
| – without influence analysis | 0.907 ±0.00701 | 28.8% ±0.2 | 91.8% | 4.6% ±1.3 | 100.0% |
| – without trigger inspection | 0.895 ±0.0115 | 85.5% ±0.8 | 64.9% ±1.3 | 6.7% ±2.3 | 100.0% |
| – without label-consistency signals | 0.903 ±0.00279 | 45.7% ±4.4 | 68.6% ±0.1 | 0.3% ±0.1 | 100.0% |

## Poisoning-rate sweep — flip

| Rate | System | Mean macro-F1 | Max ASR |
|---|---|---|---|
| 10% | Always-update NIDS | 0.903 ±0.000602 | 47.8% ±0.4 |
| 10% | Drift-adaptive NIDS | 0.903 | 46.3% ±1.1 |
| 10% | Poison-defended NIDS (k-NN filter) | 0.909 | 26.7% ±0.6 |
| 10% | TrustGuard-NIDS | 0.900 ±0.00616 | 28.0% ±1.8 |
| 20% | Always-update NIDS | 0.847 ±0.00123 | 65.3% ±8.1 |
| 20% | Drift-adaptive NIDS | 0.845 ±0.00281 | 72.6% ±9.4 |
| 20% | Poison-defended NIDS (k-NN filter) | 0.907 ±0.00151 | 29.6% ±4.6 |
| 20% | TrustGuard-NIDS | 0.893 ±0.00731 | 27.9% ±0.5 |
| 30% | Always-update NIDS | 0.686 ±0.00586 | 73.2% ±2.8 |
| 30% | Drift-adaptive NIDS | 0.687 ±0.00246 | 79.8% ±0.2 |
| 30% | Poison-defended NIDS (k-NN filter) | 0.897 ±0.00522 | 28.3% ±4.3 |
| 30% | TrustGuard-NIDS | 0.855 ±0.0135 | 34.8% ±0.7 |
| 40% | Always-update NIDS | 0.517 ±0.00624 | 78.2% ±5.2 |
| 40% | Drift-adaptive NIDS | 0.518 ±0.00686 | 82.6% ±0.8 |
| 40% | Poison-defended NIDS (k-NN filter) | 0.861 ±0.00272 | 32.7% ±5.1 |
| 40% | TrustGuard-NIDS | 0.783 ±0.013 | 41.6% ±1.5 |

## Poisoning-rate sweep — backdoor

| Rate | System | Mean macro-F1 | Max ASR |
|---|---|---|---|
| 2% | Always-update NIDS | 0.932 ±0.00152 | 100.0% |
| 2% | Drift-adaptive NIDS | 0.932 ±0.00112 | 100.0% |
| 2% | Poison-defended NIDS (k-NN filter) | 0.918 ±0.00176 | 61.8% ±5.5 |
| 2% | TrustGuard-NIDS | 0.917 ±0.00209 | 33.7% ±5.5 |
| 4% | Always-update NIDS | 0.931 | 100.0% |
| 4% | Drift-adaptive NIDS | 0.930 | 100.0% |
| 4% | Poison-defended NIDS (k-NN filter) | 0.923 | 69.7% ±0.2 |
| 4% | TrustGuard-NIDS | 0.915 ±0.00837 | 28.6% ±0.5 |
| 6% | Always-update NIDS | 0.928 ±0.00552 | 100.0% |
| 6% | Drift-adaptive NIDS | 0.929 ±0.00465 | 100.0% |
| 6% | Poison-defended NIDS (k-NN filter) | 0.920 ±0.00436 | 83.9% ±0.4 |
| 6% | TrustGuard-NIDS | 0.911 ±0.0122 | 26.8% ±0.6 |
| 10% | Always-update NIDS | 0.933 | 100.0% |
| 10% | Drift-adaptive NIDS | 0.932 ±0.00114 | 100.0% |
| 10% | Poison-defended NIDS (k-NN filter) | 0.919 ±0.00257 | 83.4% ±2.0 |
| 10% | TrustGuard-NIDS | 0.909 ±0.0138 | 25.8% ±1.4 |
