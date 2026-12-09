"""Turn experiments.json into a readable markdown report (tables, significance, disambiguation, timing)."""
from __future__ import annotations

from pathlib import Path


def _f(v, pct=False, d=3):
    if v is None:
        return "–"
    m, s = v
    return f"{m * 100:.1f}%" + (f" ±{s * 100:.1f}" if s >= 0.0005 else "") if pct else f"{m:.{d}f}" + (f" ±{s:.{d}}" if s >= 0.0005 else "")


def _ci(r, s, k, pct=False):
    c = (r.get("ci") or {}).get(s, {}).get(k)
    if not c or c[0] != c[0]:
        return ""
    return f" [{c[0] * 100:.1f}, {c[1] * 100:.1f}]" if pct else f" [{c[0]:.3f}, {c[1]:.3f}]"


def badge(res: dict) -> str:
    p = res.get("provenance", {})
    name = {"synthetic": "SYNTHETIC generator", "cic-ids2017": "CIC-IDS2017", "unsw-nb15": "UNSW-NB15"}.get(res.get("dataset"), str(res.get("dataset")).upper())
    extra = " (processed, leakage-controlled splits)" if p.get("processed") else " (raw CSVs cleaned in memory)" if p.get("files") else ""
    return f"**Data: {name}**{extra}"


def confusion_md(d: dict, title: str) -> list[str]:
    cls = d["classes"]
    short = {"STABLE": "stable", "BENIGN_DRIFT": "drift", "POISONING_SUSPECTED": "poison", "MIXED": "mixed"}
    L = [f"**{title}** — macro-F1 {d['macro_f1']:.3f}, accuracy {d['accuracy']:.3f}", "",
         "| truth ↓ / predicted → | " + " | ".join(short[c] for c in cls) + " | recall |", "|---|" + "---|" * (len(cls) + 1)]
    for i, c in enumerate(cls):
        L.append(f"| {short[c]} | " + " | ".join(str(x) for x in d["matrix"][i]) + f" | {d['per_class'][c]['recall']:.2f} |")
    L.append("| precision | " + " | ".join(f"{d['per_class'][c]['precision']:.2f}" for c in cls) + " | |")
    return L + [""]


def write_markdown(res: dict, path: Path) -> None:
    L = res.get("labels", {})
    pr = res.get("protocol", {})
    out = ["# TrustGuard-NIDS — experiment results", "", badge(res), "",
           f"Seeds ({pr.get('name', '?')} protocol): {res.get('seeds')}, rounds per run: {res.get('rounds')}, generated {res.get('generated', '')}. "
           f"{pr.get('note', '')}", "",
           "Numbers are mean ± std over seeds with a 95 % bootstrap CI in brackets. *Macro-F1* is measured on fresh held-out flows from the **current** regime after every update. "
           "*ASR* is the share of attacks the model would normally catch that evade it once the backdoor trigger is stamped on them; because stamping perturbs flows even for a clean model, "
           "**ASR (rel.)** subtracts the same quantity measured on a clean-trained control model (0 = no back door).", ""]
    cols = [("mean_f1", "Macro-F1", False), ("mean_bal_acc", "Bal. acc.", False), ("mean_mcc", "MCC", False), ("max_asr", "Max ASR", True), ("max_asr_rel", "Max ASR (rel.)", True),
            ("final_miss", "Miss rate", True), ("poison_recall", "Poison recall", True), ("clean_discarded", "Clean discarded", True)]
    for sc, r in res.get("scenarios", {}).items():
        out += [f"## {r['title']}", "", "| System | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for s, row in r["summary"].items():
            out.append(f"| {L.get(s, s)} | " + " | ".join(_f(row.get(k), pct) + _ci(r, s, k, pct) if row.get(k) else "–" for k, _, pct in cols) + " |")
        extra = [(s, row) for s, row in r["summary"].items() if row.get("recovery_rounds") or row.get("groundedness")]
        if extra:
            out += ["", "| System | Recovery (rounds) | KB integrity | Groundedness | Poison leakage |", "|---|---|---|---|---|"]
            for s, row in extra:
                out.append(f"| {L.get(s, s)} | {_f(row.get('recovery_rounds'), d=1)} | {_f(row.get('kb_integrity'), True)} | {_f(row.get('groundedness'), True)} | {_f(row.get('leakage'), True)} |")
        sig = r.get("significance", {})
        if sig:
            out += ["", f"**TrustGuard vs each system** (paired over {len(r['per_seed']['trustguard']['mean_f1'])} seeds; Wilcoxon, Holm-corrected; Δ = TrustGuard − other)", "",
                    "| Metric | Versus | Δ (mean) | p (Holm) | effect dz | Verdict |", "|---|---|---|---|---|---|"]
            for k in ("mean_f1", "max_asr_rel", "clean_discarded"):
                for s, t in sig.get(k, {}).get("vs", {}).items():
                    if t["mean_diff"] is None:
                        continue
                    out.append(f"| {k} | {L.get(s, s)} | {t['mean_diff']:+.3f} | {t['p_holm']:.3g} | {t['dz'] if t['dz'] is None else round(t['dz'], 2)} | {t['verdict']} |")
        d = r.get("disambiguation")
        if d:
            out += ["", "**Drift-vs-poisoning disambiguation** (ground truth per round from the simulator)", ""]
            out += confusion_md(d["judge"], "Drift–Poison Judge")
            for k, b in d["baselines"].items():
                out += confusion_md(b, f"Sanity baseline: {k.replace('_', '-')}")
            if d.get("delays"):
                out += ["| Delay (rounds; 0 = same round) | Median | Never within run | Runs |", "|---|---|---|---|"]
                for k, v in d["delays"].items():
                    out.append(f"| {k.replace('_', ' ')} | {v['median'] if v['median'] is not None else '–'} | {v['never']} | {v['n']} |")
        tg = r["runs"].get("trustguard")
        if tg:
            tm = tg[0]["timing"]
            out += ["", f"Cost (TrustGuard, first seed): {tm['batch_s_mean']:.2f} s per batch; stage totals {tm['stage_s_total']} s; peak process RSS ≈ {tm['peak_rss_mb']:.0f} MB.", ""]
        out.append("")
    for sc, r in res.get("ablations", {}).items():
        out += [f"## Ablation — {r['title']}", "", "| Variant | Mean macro-F1 | Max ASR (rel.) | Poison recall | Clean discarded | KB integrity |", "|---|---|---|---|---|---|"]
        for s, row in r["summary"].items():
            out.append(f"| {L.get(s, s)} | {_f(row.get('mean_f1'))} | {_f(row.get('max_asr_rel'), True)} | {_f(row.get('poison_recall'), True)} | {_f(row.get('clean_discarded'), True)} | {_f(row.get('kb_integrity'), True)} |")
        out.append("")
    for kind, d in res.get("sweeps", {}).items():
        if not d:
            continue
        out += [f"## Poisoning-rate sweep — {kind}", "", "| Rate | System | Mean macro-F1 | Max ASR (rel.) |", "|---|---|---|---|"]
        for rate, summ in d.items():
            for s, row in summ.items():
                out.append(f"| {float(rate):.0%} | {L.get(s, s)} | {_f(row.get('mean_f1'))} | {_f(row.get('max_asr_rel'), True)} |")
        out.append("")
    Path(path).write_text("\n".join(out))
