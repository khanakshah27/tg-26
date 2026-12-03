"""Turn experiments.json into a readable markdown report."""
from __future__ import annotations

from pathlib import Path


def _f(v, pct=False, d=3):
    if v is None:
        return "–"
    m, s = v
    return f"{m * 100:.1f}%" + (f" ±{s * 100:.1f}" if s >= 0.0005 else "") if pct else f"{m:.{d}f}" + (f" ±{s:.{d}}" if s >= 0.0005 else "")


def write_markdown(res: dict, path: Path) -> None:
    L = res.get("labels", {})
    out = ["# TrustGuard-NIDS — experiment results", "",
           f"Dataset: **{res.get('dataset')}**, seeds: {res.get('seeds')}, rounds per run: {res.get('rounds')}, "
           f"generated {res.get('generated', '')}", "",
           "All numbers are mean ± std over seeds. *Macro-F1* is measured on fresh traffic from the **current** regime after every update; "
           "*ASR* is the share of attacks that the model would normally catch but which evade it once the backdoor trigger is stamped on them.", ""]
    cols = [("mean_f1", "Macro-F1 (mean over rounds)", False), ("final_f1", "Final macro-F1", False), ("final_fpr", "FPR", True),
            ("final_miss", "Miss rate", True), ("max_asr", "Max ASR", True), ("poison_precision", "Poison prec.", True),
            ("poison_recall", "Poison recall", True), ("clean_discarded", "Clean discarded", True)]
    for sc, r in res.get("scenarios", {}).items():
        out += [f"## {r['title']}", "", "| System | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for s, row in r["summary"].items():
            out.append(f"| {L.get(s, s)} | " + " | ".join(_f(row.get(k), pct) for k, _, pct in cols) + " |")
        extra = [(s, row) for s, row in r["summary"].items() if "recovery_rounds" in row or "groundedness" in row]
        if extra:
            out += ["", "| System | Recovery (rounds) | KB integrity | Groundedness | Poison leakage |", "|---|---|---|---|---|"]
            for s, row in extra:
                out.append(f"| {L.get(s, s)} | {_f(row.get('recovery_rounds'), d=1)} | {_f(row.get('kb_integrity'), True)} | {_f(row.get('groundedness'), True)} | {_f(row.get('leakage'), True)} |")
        out.append("")
    for sc, r in res.get("ablations", {}).items():
        out += [f"## Ablation — {r['title']}", "", "| Variant | Mean macro-F1 | Max ASR | Poison recall | Clean discarded | KB integrity |", "|---|---|---|---|---|---|"]
        for s, row in r["summary"].items():
            out.append(f"| {L.get(s, s)} | {_f(row.get('mean_f1'))} | {_f(row.get('max_asr'), True)} | {_f(row.get('poison_recall'), True)} | {_f(row.get('clean_discarded'), True)} | {_f(row.get('kb_integrity'), True)} |")
        out.append("")
    for kind, d in res.get("sweeps", {}).items():
        if not d:
            continue
        out += [f"## Poisoning-rate sweep — {kind}", "", "| Rate | System | Mean macro-F1 | Max ASR |", "|---|---|---|---|"]
        for rate, summ in d.items():
            for s, row in summ.items():
                out.append(f"| {float(rate):.0%} | {L.get(s, s)} | {_f(row.get('mean_f1'))} | {_f(row.get('max_asr'), True)} |")
        out.append("")
    Path(path).write_text("\n".join(out))
