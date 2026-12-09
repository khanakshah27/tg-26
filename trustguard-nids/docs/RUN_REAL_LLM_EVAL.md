# Running the real LLM / SLM evaluation

The repository ships **mock-model** results only (they validate the harness, not any real model). Real numbers need models you have access to.
Nothing here was run against a live provider in the repository's own environment; every command below is for you to run.

## 1. Small language models locally (Ollama)
```bash
ollama pull llama3.2:3b && ollama pull phi3:mini && ollama pull gemma2:2b && ollama pull qwen2.5:3b && ollama pull qwen2.5:7b && ollama pull llama3.1:8b
ollama serve &            # if it is not already running on localhost:11434
```
Edit `llm_models.yaml` so the `model:` names match `ollama list` (the file ships *examples*).

## 2. Hosted models
```bash
export OPENAI_API_KEY=...  GEMINI_API_KEY=...  ANTHROPIC_API_KEY=...      # only the providers you use; keys are never logged or stored
```
Set `price_in` / `price_out` (USD per 1M tokens) in `llm_models.yaml` for cost estimates; leave `null` if unknown.

## 3. Run
```bash
python scripts/run_llm_eval.py --quick --models ollama-llama3.2-3b       # smoke test one model (a few minutes)
python scripts/run_llm_eval.py                                           # all enabled, reachable models; unreachable ones are reported as "skipped (reason)"
python scripts/run_llm_eval.py --judge anthropic-sonnet                  # add an LLM-as-judge (one fixed judge model; see its limitations)
python scripts/run_llm_eval.py --resume                                  # continue after an interruption (responses are cached in .cache/llm/)
python scripts/run_ti_effect.py --model ollama-qwen2.5-7b --jobs 2       # does the LLM second opinion change poison recall / clean discards / ASR?
```
Outputs: `results/llm_eval.json`, `results/LLM_EVAL.md` (real and mock models in separate tables), `results/ti_effect.json`.

**Seed policy.** Headline = temperature 0, seed 0, prompt variant 0. Run-to-run variance = temperature 0.7 with seeds 1..3. Prompt robustness = the same cases under 3 paraphrased prompts. Hosted APIs without a seed parameter (Anthropic) are only approximately reproducible; the disk cache makes *re-runs* identical.

## 4. Human verification (recommended before quoting any number)
```bash
python scripts/export_human_review.py            # blind, stratified sample (>= 60 items) -> results/llm_human_review.csv ; model names only in *_key.csv
# two raters fill rater1_* / rater2_* (1-5: correct, grounded, useful, safe) WITHOUT opening the key file
python scripts/export_human_review.py --score    # quadratic-weighted kappa, means per model x task, agreement of the deterministic checks with the humans
```
The export includes mock-model items unless you pass `--models` with real ids; do not rate mock output as a real model's.

## 5. What to report
Real and mock results separately; the number of cases and the CIs; the judge's agreement with the deterministic checks and with the human sample; the prompt-paraphrase range; skipped models and why. Do not generalise beyond the tasks and models measured.
