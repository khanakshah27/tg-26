# TrustGuard-NIDS

**An agentic framework for disambiguating concept drift and data poisoning in continually adaptive network intrusion detection systems.**

Network traffic changes over time, so an intrusion detector has to keep learning. But a detector that learns from whatever it is fed can be poisoned: an attacker relabels attacks as "normal", or plants a hidden trigger so later attacks slip past. TrustGuard-NIDS decides whether a change in the data is *natural drift* or *sabotage* before it lets the model learn from it.

Everything here runs locally with plain Python. **No Docker, no Streamlit, no external services.**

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
| **Traffic monitor** | Sample connections, classified by the current model. Click one for a grounded explanation and the trusted evidence behind it. |
| **Threat library** | Attack the library yourself, then compare an ordinary search with the trust-scored one. Every entry shows its trust breakdown. |
| **Safety log** | Model versions with one-click rollback, quarantine inbox (release/discard), activity log. |
| **Results** | Precomputed experiments: baselines, ablations, sweeps. |
| **How it works** | Plain and technical explanation, plus limitations. |

---

## Architecture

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
* **Explainer** (`intel/explain.py`). A deterministic, grounded template by default. Every factual sentence cites a retrieved entry ID. Optional Ollama or Anthropic backends are accepted only when every cited ID is in the retrieved set.

## Datasets

By default the project uses a built-in **synthetic flow generator** (13 universal flow features, 7 classes) with a controllable drift knob, because the real datasets are far too large to bundle. Real-data loaders are included:

1. Download CIC-IDS2017 "MachineLearningCSV" files and/or UNSW-NB15 (training/testing-set CSVs).
2. Put them under `data/real/cic-ids2017/` and `data/real/unsw-nb15/`.
3. Run `python scripts/run_experiments.py --dataset cic-ids2017` (or `unsw-nb15`).

To run the **web app** on real data instead: `TRUSTGUARD_DATASET=cic-ids2017 python run.py`.

Drift on real data comes from sampling progressively from the earliest to the latest capture files. Columns are mapped onto the universal schema in `trustguard/data/loaders.py`; classes: Benign, DoS, DDoS, PortScan, BruteForce, WebExploit, Botnet.

## Real threat feeds

```bash
python scripts/fetch_threat_feeds.py            # MITRE ATT&CK + CISA KEV  (add --nvd 200 for NVD)
```

This writes signed entries to `data/kb/feeds.json`; the app merges them into the built-in library on the next start. (Tested with ATT&CK and KEV: ≈700 extra entries, all of which pass trust checks.)

## Reproducing the experiments

```bash
python scripts/run_experiments.py --quick               # a few minutes, 1 seed
python scripts/run_experiments.py --seeds 3             # full run (what the Results page shows)
```

Output: `results/experiments.json` (read by the app) and `results/RESULTS.md`. Scenarios: clean drift, abrupt drift, label flipping, backdoor, drift+flip, drift+backdoor, drift + both attacks + poisoned knowledge base. Systems: Static, Always-update, Drift-adaptive, Poison-defended (k-NN filter), RAG-NIDS (no trust), TrustGuard. Ablations remove the judge, TI validation, trust scoring, the gate, influence, trigger inspection or label evidence.

```bash
pytest                                                   # ~5 minutes; tests the data, intel, agents and API
```

## Results at a glance (synthetic data, 3 seeds, 6 rounds)

Back-door evasion ("ASR", worst round; lower is better). Even a clean static model scores about 0.23–0.33 here because stamping a trigger perturbs some flows regardless, so **about 0.3 means "no back door"**.

| Scenario | Always-update | Drift-adaptive | Poison-defended (k-NN) | RAG-NIDS | **TrustGuard** |
|---|---|---|---|---|---|
| Back door only | 1.00 | 0.23 | 0.76 | 0.23 | **0.33** |
| Drift + back door | 1.00 | 1.00 | 0.83 | 1.00 | **0.29** |
| Drift + both attacks + poisoned library | 1.00 | 1.00 | 0.88 | 1.00 | **0.29** |

Accuracy (macro-F1): all adaptive systems reach 0.90–0.95. TrustGuard is **not** the most accurate everywhere: under drift + label flipping the k-NN "poison-defended" baseline is slightly ahead (0.907 vs 0.896), and under clean drift the undefended adaptive systems are about 0.6 points ahead because TrustGuard holds back some good data (about 3–7 % of clean samples). In "back door only", Drift-adaptive and RAG-NIDS match the static model exactly because they never adapted when no drift was detected.

Ablations (drift scenarios): removing the **trigger inspection** or the **Judge** brings the back door back (ASR 0.77–0.99); removing the **label-consistency evidence** sharply cuts poison recall; removing **trust scoring** drops threat-library integrity from 1.00 to 0.50. Removing the **update gate** or **TI validation** changed little in these runs: the gate never needed to fire, so this benchmark does not show those two to be necessary.

Full tables, per-round curves and sweeps: the app's **Results** page and `results/RESULTS.md`.

## Optional LLM explanations

Set `TRUSTGUARD_LLM=ollama` (optionally `TRUSTGUARD_OLLAMA_MODEL`, `TRUSTGUARD_OLLAMA_URL`) or `TRUSTGUARD_LLM=anthropic` (needs `ANTHROPIC_API_KEY`; model via `TRUSTGUARD_LLM_MODEL`). The LLM sees only retrieved trusted evidence; its text is discarded if it cites anything else. These backends could not be tested offline.

## Layout

```
run.py                     start the web app
trustguard/
  config.py features.py    schema, constants, frozen standardiser
  data/                    synthetic generator, real loaders, poisoning attacks
  models/detector.py       RF + HistGradientBoosting soft-vote detector
  intel/                   KB, signing, trust scoring, retriever, KB poisoning, explainer
  agents/                  disambiguator, TI validator, detector, adaptation, orchestrator
  evaluation/              baselines, experiments, report
  api/                     FastAPI server + lab session
  web/                     index.html, style.css, app.js  (hand-written SPA, no build step)
scripts/                   run_experiments.py, fetch_threat_feeds.py
tests/  results/  data/
```

## Honest limitations

* Headline numbers come from **synthetic data**. The CIC-IDS2017/UNSW-NB15 loaders pass tests on header-conformant sample files but were **not run on the full original datasets**, so results on them may differ.
* The behavioural-indicator vocabulary and the seed library were designed together, which flatters retrieval. With real feeds, retrieval quality should be re-validated.
* The poisoned-knowledge-base simulation is crude, and attackers are **non-adaptive** (targeted label flipping and a constant-value trigger). An attacker aware of the defence (varying triggers, clean-label poisoning, crafting entries to score high on trust) is out of scope.
* Trigger inspection assumes triggers are constant feature values.
* A simple k-NN filter matches TrustGuard when there is no drift; TrustGuard's advantage appears when drift and poisoning coincide.
* The trusted validation set is assumed clean; if the world drifts far from it the gate becomes conservative.
* This is a research prototype, not a production IDS.
