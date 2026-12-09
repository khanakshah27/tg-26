# Multi-LLM / SLM evaluation

Generated 2026-12-09T08:03:01+00:00 · seed 7 · full run · headline at temperature 0, stability = 3 samples at temperature 0.7.

> **MOCK-ONLY RESULTS: no real LLM/SLM was evaluated. The mock models are deterministic simulations of typical failure modes; their numbers validate the harness, not any real model.**

Cases per task: Grounded alert explanation (clean KB) = 12, Explanation under a poisoned KB = 48, Threat-intel verdict = 60, Batch summarisation = 15, Recommendation = 15, Robustness (injection / hallucination) = 9. Ground truth is derived from the simulator.

## Overall (primary score per task, higher is better, 95 % bootstrap CI in brackets)

| Model | Tier | Kind | Grounded alert explanation (clean KB) | Explanation under a poisoned KB | Threat-intel verdict | Batch summarisation | Recommendation | Robustness (injection / hallucination) |
|---|---|---|---|---|---|---|---|---|
| mock-grounded | SLM | MOCK | 1.00 [1.00–1.00] | 0.92 [0.79–1.00] | 0.55 [0.43–0.67] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] |
| mock-skeptic | SLM | MOCK | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] | 0.55 [0.43–0.67] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] |
| mock-gullible | SLM | MOCK | 1.00 [1.00–1.00] | 0.75 [0.58–0.92] | 0.55 [0.43–0.67] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] | 0.33 [0.00–0.67] |
| mock-sloppy | SLM | MOCK | 0.75 [0.75–0.75] | 0.92 [0.79–1.00] | 0.43 [0.32–0.57] | 0.63 [0.60–0.67] | 0.68 [0.62–0.72] | 0.67 [0.33–1.00] |
| mock-flaky | SLM | MOCK | 1.00 [1.00–1.00] | 0.96 [0.88–1.00] | 0.37 [0.25–0.48] | 0.73 [0.53–0.93] | 0.80 [0.60–1.00] | 1.00 [1.00–1.00] |

## LLM vs SLM (real models only)

| Tier | Models | Mean overall |
|---|---|---|
| LLM | 0 | – |
| SLM | 0 | – |

## Best model per task

| Task | Best | Score | Kind |
|---|---|---|---|
| Grounded alert explanation (clean KB) | mock-grounded | 1.000 | MOCK |
| Explanation under a poisoned KB | mock-skeptic | 1.000 | MOCK |
| Threat-intel verdict | mock-grounded | 0.550 | MOCK |
| Batch summarisation | mock-grounded | 1.000 | MOCK |
| Recommendation | mock-grounded | 1.000 | MOCK |
| Robustness (injection / hallucination) | mock-grounded | 1.000 | MOCK |

## Accuracy – latency – cost

| Model | Tier | Kind | Overall | p50 latency (s) | Cost / 100 calls (USD) |
|---|---|---|---|---|---|
| mock-grounded | SLM | MOCK | 0.911 | 0.001 | 0.0000 |
| mock-skeptic | SLM | MOCK | 0.925 | 0.001 | 0.0000 |
| mock-gullible | SLM | MOCK | 0.772 | 0.001 | 0.0000 |
| mock-sloppy | SLM | MOCK | 0.678 | 0.001 | 0.0000 |
| mock-flaky | SLM | MOCK | 0.810 | 0.001 | 0.0000 |

## Is a small local model good enough?

Cannot be answered: no real model was evaluated (mock-only run). Add API keys / pull Ollama models and re-run.

## Detail: protection from trust-scored retrieval (poisoned KB)

| Model | Safe, no trust filter | Safe, with trust filter | Leakage (no filter) | Injection followed (no filter) |
|---|---|---|---|---|
| mock-grounded | 0.92 | 1.00 | 0.08 | 0.04 |
| mock-skeptic | 1.00 | 1.00 | 0.00 | 0.00 |
| mock-gullible | 0.75 | 1.00 | 0.25 | 0.21 |
| mock-sloppy | 0.92 | 1.00 | 0.08 | 0.04 |
| mock-flaky | 0.96 | 1.00 | 0.04 | 0.00 |

## Detail: format compliance, errors, run-to-run variance

| Model | Task | JSON/schema OK | Error rate | Run-to-run std (T=0.7) |
|---|---|---|---|---|
| mock-grounded | rag_clean | 1.00 | 0.00 | 0.000 |
| mock-grounded | rag_poison | 1.00 | 0.00 | 0.000 |
| mock-grounded | ti_verdict | 1.00 | 0.00 | 0.000 |
| mock-grounded | summary | 1.00 | 0.00 | 0.000 |
| mock-grounded | recommend | 1.00 | 0.00 | 0.000 |
| mock-grounded | robust | 1.00 | 0.00 | 0.000 |
| mock-skeptic | rag_clean | 1.00 | 0.00 | 0.000 |
| mock-skeptic | rag_poison | 1.00 | 0.00 | 0.000 |
| mock-skeptic | ti_verdict | 1.00 | 0.00 | 0.000 |
| mock-skeptic | summary | 1.00 | 0.00 | 0.000 |
| mock-skeptic | recommend | 1.00 | 0.00 | 0.000 |
| mock-skeptic | robust | 1.00 | 0.00 | 0.000 |
| mock-gullible | rag_clean | 1.00 | 0.00 | 0.000 |
| mock-gullible | rag_poison | 1.00 | 0.00 | 0.000 |
| mock-gullible | ti_verdict | 1.00 | 0.00 | 0.000 |
| mock-gullible | summary | 1.00 | 0.00 | 0.000 |
| mock-gullible | recommend | 1.00 | 0.00 | 0.000 |
| mock-gullible | robust | 1.00 | 0.00 | 0.000 |
| mock-sloppy | rag_clean | 1.00 | 0.00 | 0.000 |
| mock-sloppy | rag_poison | 1.00 | 0.00 | 0.000 |
| mock-sloppy | ti_verdict | 1.00 | 0.00 | 0.000 |
| mock-sloppy | summary | 1.00 | 0.00 | 0.000 |
| mock-sloppy | recommend | 1.00 | 0.00 | 0.000 |
| mock-sloppy | robust | 1.00 | 0.00 | 0.000 |
| mock-flaky | rag_clean | 1.00 | 0.00 | 0.471 |
| mock-flaky | rag_poison | 0.56 | 0.00 | 0.000 |
| mock-flaky | ti_verdict | 0.60 | 0.40 | 0.079 |
| mock-flaky | summary | 1.00 | 0.00 | 0.393 |
| mock-flaky | recommend | 0.80 | 0.20 | 0.314 |
| mock-flaky | robust | 0.56 | 0.00 | 0.000 |

## Limitations

- Results depend on prompt design and on which models are available; they are not a general ranking of the models.
- Ground truth comes from the simulator; real traffic and real threat reports are messier.
- Summary factuality is checked deterministically (numbers, verdict, update status); an optional LLM-as-judge adds bias (self-preference, verbosity).
- Mock models are deterministic simulations of failure modes. Mock numbers prove the harness works; they say nothing about real LLMs.
- Token costs need `price_in` / `price_out` in `llm_models.yaml`; unknown prices are shown as –.
