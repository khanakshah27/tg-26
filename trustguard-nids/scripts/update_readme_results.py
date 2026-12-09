#!/usr/bin/env python3
"""Regenerate the 'Results at a glance' section of README.md from results/experiments.json (no hand-typed numbers).

The section lists, per scenario, TrustGuard against the strongest baseline on accuracy, evasion above the clean control and good data
discarded, with Holm-corrected paired tests, and then states automatically where TrustGuard is NOT significantly better or is worse.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
BASELINES = ["always-update", "drift-adaptive", "poison-defended", "rag-nids", "adwin", "replay-reservoir", "replay-window", "cleanlab", "roni", "spectral", "combined"]


def mean(row, k):
    v = row.get(k)
    return v[0] if v else None


def section(res: dict) -> str:
    L = res.get("labels", {})
    p = res.get("protocol", {})
    prov = res.get("provenance", {})
    data = {"synthetic": "SYNTHETIC generator", "cic-ids2017": "CIC-IDS2017", "unsw-nb15": "UNSW-NB15"}.get(res["dataset"], res["dataset"])
    out = [START, "", f"**Data: {data}** · protocol **{p.get('name', '?')}** · seeds {res['seeds'][0]}–{res['seeds'][-1]} ({len(res['seeds'])} seeds) · {res['rounds']} rounds · generated {res.get('generated', '')[:10]}.",
           ("These are TEST-seed results: thresholds, calibration and hyper-parameters were fixed on dev seeds 0-4 (see `results/tuning_dev.json`, `results/operating_point.json`)."
            if p.get("name") == "test" else "**These are DEV-seed results; do not quote them as headline numbers.**") + (" **Quick profile (2 seeds, 6 rounds, 4 scenarios): too few seeds for significance; the full protocol was not run for this README.**" if p.get("quick") else ""), "",
           "\"Best baseline\" = best of the adaptive baselines (the Static model never learns, so it has no evasion and poor accuracy under drift; see RESULTS.md for it). With 2 seeds the smallest possible Wilcoxon p-value is 0.5, so nothing can be significant. ASR (rel.) = backdoor evasion minus the same quantity for a clean-trained control model (0 = no back door). Δ = TrustGuard − best baseline for that measure; p = paired Wilcoxon, Holm-corrected.", "",
           "| Scenario | Macro-F1: TrustGuard | best baseline | Δ (p) | ASR rel.: TrustGuard | best baseline | Δ (p) | Good data discarded |", "|---|---|---|---|---|---|---|---|"]
    notes_worse, notes_ns, notes_better = [], [], []
    for sc, r in res["scenarios"].items():
        sm, sig = r["summary"], r.get("significance", {})
        tg = sm.get("trustguard")
        if not tg:
            continue
        cells = [r["title"].split(" (")[0]]
        for k, hib in (("mean_f1", True), ("max_asr_rel", False)):
            cands = {s: mean(sm[s], k) for s in BASELINES if s in sm and mean(sm[s], k) is not None}
            if not cands or mean(tg, k) is None:
                cells += ["–", "–", "–"]
                continue
            best = (max if hib else min)(cands, key=cands.get)
            t = (sig.get(k, {}).get("vs", {}) or {}).get(best)
            ps = f"{t['p_holm']:.3g}" if t and t.get("p_holm") is not None else "n/a"
            d = mean(tg, k) - cands[best]
            cells += [f"{mean(tg, k):.3f}", f"{cands[best]:.3f} ({L.get(best, best)})", f"{d:+.3f} (p={ps})"]
            if t:
                good = (d > 0) == hib
                tag = f"{r['title'].split(' (')[0]} — {k.replace('max_asr_rel', 'evasion').replace('mean_f1', 'accuracy')} vs {L.get(best, best)} ({d:+.3f}, p={ps})"
                (notes_better if (t["p_holm"] is not None and t["p_holm"] < 0.05 and good) else notes_worse if (t["p_holm"] is not None and t["p_holm"] < 0.05) else notes_ns).append(tag)
        cd = mean(tg, "clean_discarded")
        cells.append("–" if cd is None else f"{cd:.1%}")
        out.append("| " + " | ".join(cells) + " |")
    out += ["", f"**Significantly better than the strongest baseline ({len(notes_better)}):** " + ("; ".join(notes_better) if notes_better else "none"), "",
            f"**NOT significantly different ({len(notes_ns)}):** " + ("; ".join(notes_ns) if notes_ns else "none"), "",
            f"**Significantly WORSE ({len(notes_worse)}):** " + ("; ".join(notes_worse) if notes_worse else "none"), ""]
    ds = [(sc, r["disambiguation"]) for sc, r in res["scenarios"].items() if r.get("disambiguation")]
    if ds:
        out += ["**Drift vs poisoning (Judge macro-F1 against one-signal sanity checks):** " + "; ".join(
            f"{res['scenarios'][sc]['title'].split(' (')[0]}: Judge {d['judge']['macro_f1']:.2f} vs shift-only {d['baselines']['shift_only']['macro_f1']:.2f} / label-noise-only {d['baselines']['label_noise_only']['macro_f1']:.2f}" for sc, d in ds), ""]
    out += ["Full tables, confusion matrices, delays, ablations, sweeps: `results/RESULTS.md` and the app's Results page.", "", END]
    return "\n".join(out)


def main() -> None:
    res = json.loads((ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "experiments.json")).read_text())
    new = section(res)
    p = ROOT / "README.md"
    s = p.read_text()
    if START in s:
        a, b = s.index(START), s.index(END) + len(END)
        s = s[:a] + new + s[b:]
    else:
        key = "## Results at a glance"
        a = s.index(key)
        b = s.index("\n## ", a + 5)
        s = s[:a] + f"## Results at a glance\n\n{new}\n" + s[b:]
    p.write_text(s)
    print("README results section updated from results/experiments.json")


if __name__ == "__main__":
    main()
