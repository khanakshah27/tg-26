# Architecture

TrustGuard-NIDS is a **meta-cognitive control layer** around a continually learning intrusion detector: the system
monitors and governs its own learning. A deterministic, trusted core decides what the model may learn; language models
sit *around* that core to explain, summarise and suggest. **The LLM is never the sole gate for a model update.**

```
                               ┌──────────────── Coordinator (agents/coordinator.py) ────────────────┐
 new batch ─► Detector ─► Drift–Poison Judge ─► Threat-Intel Validator ─► Trust Auditor ─► Safe Updater ─► (versions, quarantine)
                │               │                     │   ▲                    │               │
                │ XAI           │ XAI                 │   └ LLM second opinion │ XAI           │ XAI
                ▼               ▼                     ▼     (advisory)         ▼               ▼
            ─────────────────────── typed AgentMessage { sender, receiver, kind, content, explanation } ───────────────────────
                                                          │
                              Explainer (RAG + LLM, validated) ─► Summariser (LLM, fact-checked) ─► Recommender (LLM, fixed catalogue)
                                                                                                           │
                                                                                          suggestions for a human; never executed
```

## Layers

| Layer | Package | Deterministic? | What it does |
|---|---|---|---|
| Detector | `models/`, `agents/detection.py` | yes | RF + HistGB soft vote on 13 universal flow features |
| Judge | `agents/disambiguator.py` | yes | drift vs poisoning: shift, label conflict, k-NN, influence, trigger inspection |
| TI validator | `agents/ti_validator.py` | yes (+ optional LLM vote) | indicators → trust-scored retrieval → SUPPORTED / INCONCLUSIVE / CONTRADICTED |
| Trust scoring | `intel/` | yes | provenance (HMAC), consistency, temporal, poisoning indicators; entries < 0.45 never retrieved |
| Safe updater | `agents/adaptation.py` | yes | validation gate, trigger-evasion gate, versions, rollback, quarantine |
| LLM layer | `llm/` | – | Ollama, OpenAI-compatible, Gemini, Anthropic (stdlib HTTP only), offline mock, disk cache, retries |
| GenAI | `genai/` | validators are | RAG explainer, summariser, recommender, TI second opinion |
| XAI | `xai/` | yes | one `Explanation` schema, per-phase explainers, quality metrics |
| Red-team lab | `redteam/` | yes | guardrails, mock lab, capture import, KB import, lab dataset stream |

## Guardrails around every LLM output

* **RAG explanation.** Only trust-eligible entries reach the prompt (and `enforce_trust` re-checks even in un-hardened mode). Evidence is passed as JSON inside an
  `evidence_untrusted` block with `<`/`>` escaped so retrieved text cannot close the block; the system prompt says to ignore instructions inside it.
  Output must be JSON `{claims[{text, evidence_ids[]}], recommendation, confidence, uncertainty}`. Every claim must cite retrieved IDs *and* be
  textually supported by them; unsupported claims are dropped; structural failure or zero surviving claims falls back to the template.
  Recorded: `groundedness`, `citation_precision/recall`, `hallucinated_id_rate`, `leakage`, `injection_followed`.
* **TI second opinion.** `llm_vote = off | advisory | ensemble`. Advisory (default when enabled) never changes the verdict, only logs disagreements.
  Ensemble downgrades any disagreement to INCONCLUSIVE (neither side can rescue or condemn alone).
* **Summaries.** Input is only the structured `process_batch` record; every number, verdict and update status is checked against it, else the template summary is used.
* **Recommendations.** Actions come from a fixed catalogue (`REVIEW_QUARANTINE`, `ROLLBACK_TO_VERSION`, `BLOCK_SOURCE_REVIEW`, `RETRAIN_ON_NEW_DRIFT`,
  `REFRESH_THREAT_FEED`, `QUARANTINE_KB_ENTRY`, `NO_ACTION`) and are validated against live state (e.g. no rollback to a non-existent version). They are never executed.

## XAI in every phase

All explainers return the same `Explanation(phase, decision, summary, top_factors[{name, contribution, direction}], evidence_ids, counterfactual?, faithfulness?)`.

| Phase | Explanation | Code |
|---|---|---|
| Detector | per-alert feature attribution (SHAP TreeExplainer if installed, else occlusion), plain-language names, global importance | `xai/attribution.py` |
| Judge | contribution of shift / label-flip / conflict / influence / trigger; shifted features; per-sample "why held"; trigger evidence | `xai/phases.py` |
| TI validator | indicators → entries, relevance × trust, why supported / contradicted | `xai/phases.py` |
| Trust scoring | provenance / consistency / temporal / integrity contributions with reasons | `xai/phases.py` |
| Adaptation gate | validation delta, trigger-evasion delta, counterfactual (proxy: depth-limited random forest refit with vs without the held samples) | `xai/phases.py` |
| GenAI output | claim → evidence-ID citation map; claims removed by validation | `xai/phases.py`, `genai/validate.py` |

Quality metrics (`scripts/run_xai_eval.py`, `results/XAI_EVAL.md`): **faithfulness** (deletion / insertion test against random deletion), **stability**
(rank correlation across bootstrap-retrained detectors), **sparsity**, and **groundedness** for text (in `LLM_EVAL.md`).

## Message flow per batch

1 Detector → Judge (`batch_scored`) · 2 Judge → TI Validator (`verdict`) · 3 TI Validator → Trust Auditor (`label_checks`) · 4 Trust Auditor → Safe Updater (`kb_integrity`) ·
5 Safe Updater → Explainer (`update_decision`) · 6 Explainer → Summariser (`alert_explained`) · 7 Summariser → Recommender (`summary`) · 8 Recommender → analyst (`recommendations`).
Each message is written to the audit log (`agent → receiver: kind`) and shown in the UI under *Safety log → Agent conversation*.

## Evaluation architecture

```
data/            synthetic generator ─┐
                 real CSVs ─ cleaning ─ time-ordered blocks (train pool | embargo | test pool) ─ RealStream ─┤  sample(...)  = adaptation batches
redteam/         lab captures / mock ───────────────────────────────────────────────────────────────────────┘  sample_test() = held-out evaluation flows
evaluation/
  experiments.py   World (schedule, poison, stamper) → run_one(system) → per-round metrics → finalize (CIs, paired tests, disambiguation, delays)
  runner.py        (scenario, system, seed, rounds, rate, dataset, params) tasks, joblib-parallel, cached in results/cache/ (--resume)
  metrics.py       detector metrics, relative ASR, verdict confusion, delays      stats.py  bootstrap, Wilcoxon, Holm, effect sizes
  baselines.py     Static, Always-update, Drift-adaptive, ADWIN, Replay, k-NN, Confident learning, RONI, Spectral, Combined, RAG, Oracle
  retrieval_eval / detector_eval / cross_dataset / xai_eval / ti_effect / llm_eval / human_review     the individual studies
```

**Seed discipline.** Anything that is tuned (detector parameters, baseline grids, the Judge operating point, prompts) uses `DEV_SEEDS`; headline tables use `TEST_SEEDS`.
`run_task` is deterministic in its arguments, so a cached task is exactly reproducible, and the cache key includes a protocol version that must be bumped when the experiment code changes results.

**Leakage control.** `RealStream` keeps train and test pools disjoint (time-ordered with an embargo); the synthetic generator is memoryless so independent draws are disjoint by construction. The harness always evaluates on `sample_test` flows.
