# TrustGuard-NIDS

**An agentic framework for disambiguating concept drift and data poisoning in continually adaptive network intrusion detection systems.**

Network traffic changes over time, so an intrusion detector has to keep learning. But a detector that learns from whatever it is fed can be poisoned: an attacker relabels attacks as "normal", or plants a hidden trigger so later attacks slip past. TrustGuard-NIDS decides whether a change in the data is *natural drift* or *sabotage* before it lets the model learn from it.

Everything here runs locally with plain Python. **No Docker, no Streamlit.** Optional extras (language models, a lab capture) are never required: everything falls back to an offline mock so tests and demos always work.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                                          # opens http://127.0.0.1:8000
```

The first start trains the models and calibrates the Judge (about 20–40 s; the page shows progress). Python 3.10+ is required.

### What's in the app

| Page | What it shows |
|---|---|
| **Start here** | Plain-English story, the four guards, glossary. |
| **Live demo** | Pick a situation (natural change, label tampering, hidden back door, all at once) and watch an ordinary adaptive system and TrustGuard receive the *same* data side by side. |
| **Traffic monitor** | Sample connections, classified by the current model. Click one for a cited explanation, the trusted evidence and which properties drove the call. |
| **Threat library** | Attack the library yourself, then compare an ordinary search with the trust-scored one. Every entry shows its trust breakdown. |
| **Safety log** | Model versions with one-click rollback, quarantine inbox (release/discard), the **agent conversation** (every agent message with its “why”), activity log. |
| **AI assistant** | A language model writes a plain-language report on the latest batch and suggests actions from a fixed list. Model dropdown, “show evidence” toggle. Suggestions only. |
| **Red-team lab** | Labelled lab traffic (mock by default, or your own pcap/CSV capture) fed through the pipeline, optionally poisoned. Guardrails enforced in code. |
| **AI evaluation** | Same tasks run across many LLMs and small language models; accuracy, safety under a poisoned library, speed and cost. |
| **Results** | Precomputed experiments: baselines, ablations, sweeps. |

Every page has plain-language **Why?** buttons that open the explanation for that decision.
| **How it works** | Plain and technical explanation, plus limitations. |

---

## Architecture

TrustGuard is a **meta-cognitive control layer**: it monitors and governs its own learning. A deterministic, trusted core decides what the model may learn; language models sit around it to explain, summarise and suggest. **The LLM is never the sole gate for a model update**; the Judge, fact-checker, trust scoring and validation gate stay authoritative. Details and the XAI-per-phase table: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
 lab captures / synthetic ─► Detector ─► Judge ─► TI Validator ─► Trust Auditor ─► Safe Updater ─► versions + quarantine
 (redteam/, data/)             │ XAI       │ XAI      │ (+ optional LLM vote)  │ XAI          │ XAI
                               └──────── typed agent messages, each with an Explanation (agents/coordinator.py) ───────┘
                                              │
                    RAG Explainer ─► Summariser ─► Recommender        ← LLM layer (llm/): Ollama · OpenAI-compatible · Gemini · Anthropic · offline mock
                    (trusted, cited)  (fact-checked)  (fixed catalogue)    validated by deterministic checks; suggestions are never executed
```

The original four-agent pipeline:

```
new batch ──► Drift–Poison Disambiguation Agent ──► Threat-Intel Validation Agent ──► Gated Adaptation & Recovery Agent ──► updated detector
                  │ shift tests                        │ behaviour → query               │ replay buffer + accepted samples
                  │ label consistency                  │ Trust-Scored Retrieval          │ validation gate (macro-F1, trigger ASR)
                  │ influence functions                │   (MITRE / NVD / CISA KEV)      │ versioned checkpoints, rollback
                  └ trigger inspection                 └ SUPPORTED / INCONCLUSIVE /      └ quarantine store
                                                          CONTRADICTED                       
```

* **Drift–Poison Disambiguation Agent** (`trustguard/agents/disambiguator.py`). Distribution shift via a domain-classifier AUC and FDR-corrected KS tests. Label evidence via confident model/label conflicts and k-NN label agreement. Sample influence via influence functions on a softmax surrogate. Trigger inspection finds constant rare feature values shared by suspicious flows and confirms them with a shadow-model probe. Signals are z-scored against a null calibrated on clean held-out batches, and the verdict is `STABLE`, `BENIGN_DRIFT`, `POISONING_SUSPECTED` or `MIXED`.
* **Threat-Intel Validation Agent** (`agents/ti_validator.py`). Turns a flow into behavioural indicators, retrieves from the trusted library and returns `SUPPORTED`, `INCONCLUSIVE` or `CONTRADICTED`. Only a *benign* label can be contradicted; absence of evidence never condemns an attack label.
* **Trust-Scored Retrieval** (`intel/`). BM25 over a signed knowledge base. Each entry has a trust score from **provenance** (HMAC-signed ingestion manifest × source authority), **cross-source consistency**, **temporal validity** (decay, revocation) and **poisoning indicators** (injected instructions, keyword stuffing, contradicting experts). Entries below 0.45 are never retrieved.
* **Gated Adaptation & Recovery Agent** (`agents/adaptation.py`). Retrains a candidate from accepted samples and a replay buffer. A candidate is rejected if it loses more than 2.5 macro-F1 points on a trusted validation set, or if the evasion rate under any previously discovered trigger rises. Every accepted model is a numbered version that can be rolled back. Held samples go to a quarantine store.
* **Explainer** (`genai/rag.py`, with `intel/explain.py` as the deterministic fallback). A language model writes structured, cited claims from trust-filtered evidence; every claim is validated against the retrieved set, and failures fall back to the evidence-only template.

## Real datasets (cleaning, leakage control, richer features)

By default the app uses a built-in **synthetic flow generator** (13 universal flow features, 7 classes) with a controllable drift knob, because the real datasets are far too large to bundle. The pipeline for the real ones is implemented and unit-tested on small fabricated frames, but **no real-dataset numbers are included in this repository**: they must be produced by you, on files you download, with the commands below.

1. Download the official files (this project never downloads them): **CIC-IDS2017** "MachineLearningCSV" from https://www.unb.ca/cic/datasets/ids-2017.html, **UNSW-NB15** training/testing-set CSVs from https://research.unsw.edu.au/projects/unsw-nb15-dataset.
2. Clean, split and cap them, and write a dataset card:
   ```bash
   python scripts/prepare_datasets.py --dataset cic-ids2017 --raw /path/to/MachineLearningCSV            # add --cic-corrections for the data-only published fixes
   python scripts/prepare_datasets.py --dataset unsw-nb15  --raw /path/to/UNSW-NB15-sets
   ```
   Output goes to `data/processed/<dataset>/` with `CARD.md` (rows before/after per class, duplicates, NaN/inf, impossible values, dropped columns, per-block train/test counts, selected features), `manifest.json` (the split, recorded in every results JSON) and `selected_features.json`.
3. Use it: `python scripts/run_experiments.py --dataset cic-ids2017 --jobs 4`, `TRUSTGUARD_DATASET=cic-ids2017 python run.py`, `python scripts/run_detector_eval.py --processed data/processed/cic-ids2017` (universal 13 features vs the richer set), `python scripts/run_xai_eval.py --dataset cic-ids2017`.

What the pipeline does (`trustguard/data/cleaning.py`, `splits.py`, `features_rich.py`): normalises column names and label spellings; ±inf → NaN and **drops** those rows (imputing rate features would invent values; `--impute` is available); drops impossible negatives and exact duplicates; drops constant columns; logs every step. **Splits are time-ordered**: whole capture days are blocks, inside a block earlier rows are the train pool and later rows the test pool with an embargo gap, so train and test never share flows from the same burst; class caps apply to train pools only, while test pools keep the natural class imbalance. UNSW-NB15 uses the official train/test partitions. Drift on real data comes from the temporal order of the blocks. The richer feature set (~36 columns by mutual information on the **training split only**; no IPs, ports, ids or timestamps) is used for the detector study; the full pipeline (Judge, trigger inspection, explanations) runs on the 13 universal features. Only the data-only subset of the published CIC-IDS2017 corrections (Engelen et al. 2021) is implemented; the label corrections need the authors' re-processed files.

Cross-dataset generalisation (train on CIC-IDS2017, test on UNSW-NB15 and back, 13 universal features) is `trustguard.evaluation.cross_dataset.run_cross_dataset`.

Classes: Benign, DoS, DDoS, PortScan, BruteForce, WebExploit, Botnet.

## Real threat feeds

```bash
python scripts/fetch_threat_feeds.py            # MITRE ATT&CK + CISA KEV  (add --nvd 200 for NVD)
```

This writes signed entries to `data/kb/feeds.json`. Experiments and the app now use **seed + feeds** as the default library when the file exists (every result records which library was used and its size); otherwise the curated 60-entry seed is used and the result says so.

## Evaluation protocol (what makes the numbers credible)

* **Dev vs test seeds.** Thresholds (Judge operating point), calibration, detector and baseline hyper-parameters, prompts and the choice of scenarios for tuning are fixed on **dev seeds 0–4** (`scripts/tune_detector.py`, `tune_dev.py`, `operating_point.py`; grids and rules in the scripts, outputs in `results/`). Headline tables use **disjoint test seeds 100–119**. Never tune on the test seeds; `--protocol dev` exists for development runs and the results file records which protocol was used.
* **≥ 10 seeds, 12 rounds**, mean ± std, 95 % bootstrap CIs, **paired Wilcoxon tests with Holm correction** of TrustGuard against every system per scenario, effect sizes (Cohen's dz), win rates.
* **The headline task is scored directly**: the Judge's drift-vs-poisoning verdict per round against simulator ground truth (confusion matrix, per-class F1, macro-F1) next to one-signal sanity baselines, plus drift-detection delay, time to quarantine and time to recover.
* **Back-door metric.** ASR is reported absolutely and **relative to a clean-trained control** (stamping a trigger disturbs some flows even for a clean model, so ≈0.3 was the "floor" in earlier versions), plus the trigger-induced misclassification rate on held-out clean flows.
* **Baselines get equal treatment**: same detector, buffer and one retrain per round, a small documented grid tuned on dev seeds with the same objective. Systems: Static, Always-update, Drift-adaptive, ADWIN, Replay (reservoir / window), Poison-defended (k-NN), Confident-learning, RONI, Spectral-signature, **Combined (ADWIN + confident learning + RONI)**, RAG-NIDS, TrustGuard (and a non-deployable Oracle trained on clean data, used to define "recovered").
* **Scenarios**: label flip, class-pair flips, random noise, 70 % hostile batches, constant / **varying** / **two-part distributed** / **clean-label** backdoors, gradual / abrupt / **recurring** / **new-family** drift, **adaptive attackers** (thin poison under thresholds; trigger made of natural-drift values), poisoned and **lured** threat libraries. Poison-rate sweeps at 1, 2, 5, 10, 20, 30 %; sensitivity curves for the Judge threshold, trust threshold, gate tolerance, buffer size and batch size (`scripts/run_sensitivity.py`).
* **Cost**: wall-clock per batch and per agent stage, peak RSS (`results/RESULTS.md`, `scripts/profile_batch.py`).

## Reproducing the experiments

```bash
make reproduce-quick        # < 10 min smoke profile (2 test seeds, 6 rounds, 4 scenarios); JOBS=8 make reproduce-quick
make reproduce              # everything: tuning on dev seeds, headline experiments on test seeds, all studies (hours; JOBS=8)
python scripts/run_experiments.py --jobs 8 --resume     # just the headline experiments, resumable (cache in results/cache/)
python scripts/update_readme_results.py                 # regenerate the results section below from results/experiments.json
python -m pytest -q                                      # about 5 minutes
```

Studies and their outputs: `run_experiments.py` → `results/experiments.json`, `RESULTS.md`; `tune_detector.py`, `tune_dev.py`, `operating_point.py` → `detector_params`/`tuned_params`, `tuning_dev.json`, `operating_point.json`; `run_sensitivity.py` → `sensitivity.json`; `run_detector_eval.py` → `detector_eval.json`; `run_retrieval_eval.py` → `RETRIEVAL_EVAL.md`; `run_xai_eval.py` → `XAI_EVAL.md`; `run_ti_effect.py` → `ti_effect.json`; `run_llm_eval.py` → `LLM_EVAL.md`; `export_human_review.py` → `llm_human_review.csv`.

## Results at a glance

<!-- RESULTS:START -->

**Data: SYNTHETIC generator** · protocol **test** · seeds 100–101 (2 seeds) · 6 rounds · generated 2026-12-09.
These are TEST-seed results: thresholds, calibration and hyper-parameters were fixed on dev seeds 0-4 (see `results/tuning_dev.json`, `results/operating_point.json`). **Quick profile (2 seeds, 6 rounds, 4 scenarios): too few seeds for significance; the full protocol was not run for this README.**

"Best baseline" = best of the adaptive baselines (the Static model never learns, so it has no evasion and poor accuracy under drift; see RESULTS.md for it). With 2 seeds the smallest possible Wilcoxon p-value is 0.5, so nothing can be significant. ASR (rel.) = backdoor evasion minus the same quantity for a clean-trained control model (0 = no back door). Δ = TrustGuard − best baseline for that measure; p = paired Wilcoxon, Holm-corrected.

| Scenario | Macro-F1: TrustGuard | best baseline | Δ (p) | ASR rel.: TrustGuard | best baseline | Δ (p) | Good data discarded |
|---|---|---|---|---|---|---|---|
| Normal traffic evolution | 0.932 | 0.934 (Drift-adaptive NIDS) | -0.003 (p=1) | 0.060 | 0.000 (ADWIN + confident learning + RONI (strongest baseline)) | +0.060 (p=1) | – |
| Label-flipping poisoning | 0.947 | 0.946 (Poison-defended NIDS (k-NN filter)) | +0.001 (p=1) | 0.027 | 0.000 (Drift-adaptive NIDS) | +0.027 (p=1) | 2.3% |
| Backdoor poisoning | 0.942 | 0.945 (Always-update NIDS) | -0.002 (p=1) | 0.009 | 0.000 (Drift-adaptive NIDS) | +0.009 (p=1) | 2.6% |
| Drift + flipping + backdoor + poisoned threat-intel library | 0.929 | 0.929 (Always-update NIDS) | -0.001 (p=1) | 0.114 | 0.583 (Poison-defended NIDS (k-NN filter)) | -0.469 (p=1) | 2.4% |

**Significantly better than the strongest baseline (0):** none

**NOT significantly different (8):** Normal traffic evolution — accuracy vs Drift-adaptive NIDS (-0.003, p=1); Normal traffic evolution — evasion vs ADWIN + confident learning + RONI (strongest baseline) (+0.060, p=1); Label-flipping poisoning — accuracy vs Poison-defended NIDS (k-NN filter) (+0.001, p=1); Label-flipping poisoning — evasion vs Drift-adaptive NIDS (+0.027, p=1); Backdoor poisoning — accuracy vs Always-update NIDS (-0.002, p=1); Backdoor poisoning — evasion vs Drift-adaptive NIDS (+0.009, p=1); Drift + flipping + backdoor + poisoned threat-intel library — accuracy vs Always-update NIDS (-0.001, p=1); Drift + flipping + backdoor + poisoned threat-intel library — evasion vs Poison-defended NIDS (k-NN filter) (-0.469, p=1)

**Significantly WORSE (0):** none

**Drift vs poisoning (Judge macro-F1 against one-signal sanity checks):** Normal traffic evolution: Judge 0.43 vs shift-only 0.43 / label-noise-only 0.15; Label-flipping poisoning: Judge 1.00 vs shift-only 0.14 / label-noise-only 1.00; Backdoor poisoning: Judge 1.00 vs shift-only 0.14 / label-noise-only 0.87; Drift + flipping + backdoor + poisoned threat-intel library: Judge 0.52 vs shift-only 0.05 / label-noise-only 0.10

Full tables, confusion matrices, delays, ablations, sweeps: `results/RESULTS.md` and the app's Results page.

<!-- RESULTS:END -->

## AI layer: language models, RAG and explainability

**Out of the box the AI model is an offline mock** (clearly labelled "not a real LLM" in the UI, JSON and reports). It is deterministic, so tests and demos work with no setup. To use real models, edit [`llm_models.yaml`](llm_models.yaml) (the model names in it are *examples*; set them to what you actually have) and pick one in the **AI assistant** page or with `TRUSTGUARD_LLM_MODEL=<id>`.

| Provider | Setup |
|---|---|
| Ollama (local, SLMs) | install Ollama, `ollama pull llama3.2:3b` (etc.), keep it running on `localhost:11434` |
| OpenAI | `export OPENAI_API_KEY=...` |
| Any OpenAI-compatible server (LM Studio, vLLM, llama.cpp server) | add an entry with `provider: openai` and `base_url: http://localhost:1234/v1` |
| Gemini | `export GEMINI_API_KEY=...` |
| Anthropic | `export ANTHROPIC_API_KEY=...` |

Keys are read **only** from the environment (see `.env.example`), never logged, stored or returned by the API. No vendor SDKs are used (plain HTTP). Responses are cached in `.cache/llm/` (resumable, reproducible; `--no-cache` to disable).

How the LLM is kept honest (details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)): the retriever excludes low-trust entries before anything reaches the model; retrieved text is delimited as untrusted data; output must be JSON with cited evidence IDs; every claim is validated against the retrieved set and dropped if unsupported; failures fall back to the deterministic template; recommendations come from a fixed catalogue, are checked against live state and are never executed.

### Evaluating many LLMs and SLMs

```bash
python scripts/run_llm_eval.py --mock-only --quick        # harness smoke test, no network
python scripts/run_llm_eval.py                            # every enabled model in llm_models.yaml
python scripts/run_llm_eval.py --models ollama-llama3.2-3b,anthropic-sonnet --tasks rag_poison,summary --resume
python scripts/run_xai_eval.py                            # explanation faithfulness / stability / sparsity
```

Six frozen tasks (grounded explanation, explanation under every kind of poisoned library with and without trust filtering, TI verdict, summarisation, recommendation, robustness to prompt injection and hallucination) with simulator-derived ground truth; bootstrap 95 % CIs; run-to-run variance at temperature 0.7; latency p50/p95, tokens, cost; unreachable models reported as `skipped (reason)`. Output: `results/llm_eval.json`, `results/LLM_EVAL.md`, and the **AI evaluation** page.

> **The real comparison needs your own API keys and local models.** The results committed in this repository are **mock-model results** (they validate the harness; they say nothing about real LLMs) and are labelled as such everywhere. Results depend on prompt design and on the models you have; LLM-as-judge (optional `--judge`) has known biases.

## Red-team lab (defensive, lab-only)

TrustGuard does **not** launch attacks and does not drive Metasploit. You can bring labelled traffic you captured in an isolated lab you own (flow CSV or classic pcap) and feed it through the pipeline, with guardrails enforced in code: private addresses only, an explicit `redteam_allowlist.yaml`, and `TRUSTGUARD_REDTEAM_I_OWN_THESE_TARGETS=yes`. Tool-module metadata can be imported into the signed knowledge base as a deliberately low-authority source. Without a capture a **mock lab** (synthetic flows tagged `mock-metasploit`) is used and labelled as mock. Guide: [docs/METASPLOIT_LAB.md](docs/METASPLOIT_LAB.md). `python scripts/run_experiments.py --dataset metasploit` runs the experiments on lab captures (or the mock fixtures, and says which).

## What is and is not claimed

**Claimed (and measured, with the caveats in the protocol above):** a Drift–Poison Judge plus a gated updater reduces back-door evasion and label-poisoning damage compared with the baselines on the simulator's attacks; the system reports where it fails (adaptive attackers, library poisoning kinds that evade the trust scorer); the pipeline is explainable at every phase; the GenAI layer is guard-railed and measured.

**Not claimed:** performance on real traffic (no real-dataset result is committed; you must run it); robustness against attackers who know the defence; that any component is necessary where the ablation shows no effect (the README's auto-generated results section and `results/RESULTS.md` state this per scenario); anything about real LLMs (committed LLM results are **mock-model** results); that lab traffic represents production traffic. Synthetic, real-dataset, mock-LLM and real-LLM results are always labelled separately; results that do not support a claim stay in the tables.

## Limitations

* Headline experiments use **synthetic** flows; the CIC-IDS2017 / UNSW-NB15 pipeline is implemented and tested on fabricated fixtures only. Real-dataset behaviour is unknown until you run it.
* The synthetic generator, the behavioural-indicator vocabulary and the seed library were co-designed; the held-out retrieval queries reduce but do not remove that bias. Real feeds change retrieval quality and must be re-evaluated.
* Attackers: the new scenarios include adaptive variants (thin poisoning, drift-mimicking trigger, trust-maximising and lure library entries) but not a fully adaptive, defence-aware optimiser. The trust scorer does **not** stop the `lure` and `trust_maximiser` library attacks (see `results/RETRIEVAL_EVAL.md`).
* The Judge's trigger inspection is built for constant feature values; varying and distributed triggers are measured, not solved.
* Temperature calibration fitted on in-distribution validation data does not hold under drift (measured in `results/detector_eval.json`).
* The MLP detector member and class-weighting are kept only if they help on the dev split; the dev-split gains were small.
* Counterfactuals and the update-gate "what if" are search/proxy explanations, labelled as such.
* LLM evaluations depend on prompt design and the models available; mock-model numbers are not real-model results; LLM-as-judge has bias; the real providers have not been exercised against live services in this repository's test environment.
* Lab traffic (from any attack tool) has different statistics from production traffic; mock lab data is synthetic.
* This is a research prototype, not a production IDS.

## Layout

```
run.py                     start the web app
trustguard/
  config.py features.py    schema, constants, frozen standardiser
  data/                    synthetic generator, real loaders, poisoning attacks
  models/detector.py       RF + HistGradientBoosting soft-vote detector
  intel/                   KB, signing, trust scoring, retriever, KB poisoning, template explainer
  llm/                     provider-agnostic LLM clients, cache, registry, offline mock
  genai/                   RAG explainer + validators, summariser, recommender, TI second opinion
  xai/                     Explanation schema, attribution, per-phase explainers, quality metrics
  redteam/                 guardrails, mock lab, pcap/CSV import, KB import, lab dataset stream
  agents/                  disambiguator, TI validator, detector, adaptation, orchestrator, coordinator
  evaluation/              baselines, experiments, runner, metrics, stats, retrieval/detector/LLM/XAI studies, report
  api/                     FastAPI server + lab session
  web/                     index.html, style.css, app.js  (hand-written SPA, no build step)
scripts/                   prepare_datasets, run_experiments, tune_*, operating_point, run_sensitivity, run_*_eval, reproduce_all.sh, ...
llm_models.yaml  redteam_allowlist.yaml  .env.example  docs/  CONTRIBUTING.md  Makefile
tests/  results/  data/
```
