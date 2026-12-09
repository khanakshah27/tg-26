#!/usr/bin/env python3
"""Clean, split and cap a raw dataset you downloaded yourself, and write a dataset card.

    python scripts/prepare_datasets.py --dataset cic-ids2017 --raw /path/to/MachineLearningCSV
    python scripts/prepare_datasets.py --dataset unsw-nb15  --raw /path/to/UNSW-NB15-sets

Official download pages (this script never downloads anything):
  CIC-IDS2017  https://www.unb.ca/cic/datasets/ids-2017.html   (the "MachineLearningCSV" files)
  UNSW-NB15    https://research.unsw.edu.au/projects/unsw-nb15-dataset   (the training / testing set CSVs)

Output: data/processed/<dataset>/  block_XX_<name>.train.csv / .test.csv, manifest.json, selected_features.json, CARD.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trustguard.config import CLASSES, DATA_DIR, FEATURES  # noqa: E402
from trustguard.data.cleaning import CleaningLog, clean_frame  # noqa: E402
from trustguard.data.features_rich import select_features  # noqa: E402
from trustguard.data.loaders import CIC_REQUIRED, UNSW_REQUIRED, map_cic_label, map_unsw_label  # noqa: E402
from trustguard.data.splits import SplitPlan, counts, order_by_day, split_block  # noqa: E402

DOWNLOAD = {"cic-ids2017": "https://www.unb.ca/cic/datasets/ids-2017.html", "unsw-nb15": "https://research.unsw.edu.au/projects/unsw-nb15-dataset"}


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, low_memory=False, encoding="latin-1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cic-ids2017", "unsw-nb15"])
    ap.add_argument("--raw", required=True, help="directory with the raw CSV files you downloaded")
    ap.add_argument("--out", default=str(DATA_DIR / "processed"))
    ap.add_argument("--cap-per-class", type=int, default=20000, help="max rows per class in each TRAIN pool")
    ap.add_argument("--test-cap", type=int, default=20000, help="max rows in each TEST pool (natural class imbalance kept)")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--embargo", type=float, default=0.02, help="fraction of rows dropped between train and test pools")
    ap.add_argument("--features", type=int, default=36, help="size of the richer feature set")
    ap.add_argument("--impute", action="store_true", help="median-impute NaN/inf instead of dropping those rows")
    ap.add_argument("--cic-corrections", action="store_true", help="apply the data-only subset of the published CIC-IDS2017 corrections")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cic = a.dataset == "cic-ids2017"
    mapper, label_col, protect = (map_cic_label, "label", CIC_REQUIRED) if cic else (map_unsw_label, "attack_cat", UNSW_REQUIRED)
    raw = Path(a.raw)
    files = sorted(raw.glob("*.csv"))
    if not files:
        sys.exit(f"no CSV files in {raw}. Download from {DOWNLOAD[a.dataset]} first.")
    rng = np.random.default_rng(a.seed)
    out = Path(a.out) / a.dataset
    out.mkdir(parents=True, exist_ok=True)

    total = CleaningLog(dataset=a.dataset, options={"impute": a.impute, "cic_corrections": a.cic_corrections})
    blocks: list[tuple[str, pd.DataFrame, pd.DataFrame | None]] = []
    if cic:
        for name in order_by_day([f.name for f in files]):
            df, log = clean_frame(read_csv(raw / name), mapper, dataset=a.dataset, label_col=label_col, impute=a.impute,
                                  cic_corrections=a.cic_corrections, protect=protect)
            total.merge(log)
            blocks.append((Path(name).stem, df, None))
        note = "blocks = capture files in weekday order; within each, earlier rows train / later rows test with an embargo gap"
    else:
        by = {f.name.lower(): f for f in files}
        tr_f = next((f for n, f in by.items() if "training" in n), None)
        te_f = next((f for n, f in by.items() if "testing" in n), None)
        if tr_f is None or te_f is None:
            sys.exit("expected UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv")
        tr, l1 = clean_frame(read_csv(tr_f), mapper, dataset=a.dataset, label_col=label_col, impute=a.impute, protect=protect)
        te, l2 = clean_frame(read_csv(te_f), mapper, dataset=a.dataset, label_col=label_col, impute=a.impute, protect=protect)
        total.merge(l1); total.merge(l2)
        h = len(tr) // 2
        blocks = [("train-early", tr.iloc[:h], te), ("train-late", tr.iloc[h:], te)]
        note = ("official partitions: the official TRAINING set (split in row order into an early and a late phase) feeds adaptation; the official TESTING "
                "set is the test pool for both. Row order of the official files is assumed to be capture order, which is not guaranteed.")

    plan = SplitPlan(a.dataset, [], a.test_frac, a.embargo, a.cap_per_class, a.test_cap, a.seed, note)
    manifest_blocks, train_frames = [], []
    for i, (name, df, official_test) in enumerate(blocks, 1):
        if official_test is None:
            trn, tst = split_block(df, rng, test_frac=a.test_frac, embargo_frac=a.embargo, cap=a.cap_per_class, test_cap=a.test_cap)
        else:
            from trustguard.data.splits import cap_per_class, cap_total
            trn, tst = cap_per_class(df, a.cap_per_class, rng), cap_total(official_test, a.test_cap, rng)
        ftr, fte = f"block_{i:02d}_{name}.train.csv", f"block_{i:02d}_{name}.test.csv"
        trn.to_csv(out / ftr, index=False); tst.to_csv(out / fte, index=False)
        train_frames.append(trn)
        manifest_blocks.append({"name": name, "train": ftr, "test": fte})
        plan.blocks.append({"name": name, "natural_rows": len(df), "train_rows": len(trn), "test_rows": len(tst),
                            "train_counts": counts(trn), "test_counts": counts(tst)})
    sel = select_features(pd.concat(train_frames, ignore_index=True), a.features, seed=a.seed)   # TRAIN pools only
    (out / "selected_features.json").write_text(json.dumps(sel, indent=1))
    (out / "manifest.json").write_text(json.dumps({"dataset": a.dataset, "blocks": manifest_blocks, "split": plan.to_dict(), "cleaning": total.to_dict()}, indent=1))
    (out / "CARD.md").write_text(card(a.dataset, total, plan, sel))
    print(f"wrote {out}/ ({len(manifest_blocks)} blocks, {total.rows_in} raw rows -> {total.rows_out} clean rows). See CARD.md.")


def card(ds: str, log: CleaningLog, plan: SplitPlan, sel: list[dict]) -> str:
    L = [f"# Dataset card: {ds}", "", f"Source: {DOWNLOAD[ds]} (downloaded by the user; this repository does not redistribute it).", "",
         f"Rows in: **{log.rows_in:,}** → rows out after cleaning: **{log.rows_out:,}**. Options: `{json.dumps(log.options)}`.", "",
         "## Cleaning steps", "", "| Step | Rows removed | Why |", "|---|---|---|"]
    L += [f"| {s['step']} | {s['rows_removed']:,} | {s['why']} |" for s in log.steps]
    L += ["", "## Columns dropped", ""] + ([f"* **{k}**: {', '.join(v)}" for k, v in log.columns_dropped.items()] or ["* none"])
    L += ["", "## Class distribution (7 families)", "", "| Class | Before cleaning (mapped labels) | After cleaning |", "|---|---|---|"]
    for c in CLASSES + ["(dropped label)"]:
        L.append(f"| {c} | {log.class_before.get(c, 0):,} | {log.class_after.get(c, 0):,} |")
    L += ["", "## Split (time-ordered, leakage-controlled)", "", plan.note, "",
          f"Train pools capped at {plan.cap_per_class:,} rows/class; test pools random subsample ≤ {plan.test_cap:,} rows with the **natural class imbalance kept**; "
          f"test fraction {plan.test_frac}, embargo {plan.embargo_frac}, seed {plan.seed}.", "",
          "| Block | Natural rows | Train rows | Test rows |", "|---|---|---|---|"]
    L += [f"| {b['name']} | {b['natural_rows']:,} | {b['train_rows']:,} | {b['test_rows']:,} |" for b in plan.blocks]
    L += ["", "## Test-pool class counts per block", ""] + [f"* {b['name']}: {json.dumps(b['test_counts'])}" for b in plan.blocks]
    L += ["", "## Features", "", f"Universal 13-feature schema: {', '.join(FEATURES)}.", "",
          f"Richer set ({len(sel)} features selected by mutual information on the TRAIN pools only; no identifiers, ports, timestamps or flow ids):", "",
          ", ".join(f"`{s['feature']}`" for s in sel) or "(none)", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
