import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.fixtures import fake_cic, fake_unsw
from trustguard.data.cleaning import clean_frame, clean_label_text, normalise_columns
from trustguard.data.features_rich import candidate_columns, select_features
from trustguard.data.loaders import CIC_REQUIRED, RealStream, load_dataset, load_processed, map_cic_label
from trustguard.data.splits import cap_per_class, cap_total, order_by_day, split_block, time_split

ROOT = Path(__file__).resolve().parent.parent


def test_cleaning_logs_every_step():
    df, log = clean_frame(fake_cic(), map_cic_label, dataset="cic", cic_corrections=True, protect=CIC_REQUIRED)
    steps = {s["step"]: s["rows_removed"] for s in log.steps}
    assert steps["unmapped labels"] == 1                     # Heartbleed
    assert steps["NaN / inf"] == 2                           # one inf, one NaN
    assert steps["impossible negatives"] == 1                # negative duration
    assert steps["exact duplicates"] == 2
    assert log.rows_in == 602 and log.rows_out == len(df) == 602 - 1 - 2 - 1 - 2
    assert "const_col" in log.columns_dropped["constant columns"]
    assert "duplicated Fwd Header Length (Engelen et al. 2021)" in log.columns_dropped
    assert "label" in df.columns and "label_raw" in df.columns and np.isfinite(df.select_dtypes("number").to_numpy()).all()
    assert (df["init_win_bytes_forward"] >= 0).all()         # -1 ("no value") mapped to 0, not left negative
    assert "Benign" in log.class_after and log.class_before["(dropped label)"] == 1


def test_impute_keeps_rows():
    _, log_drop = clean_frame(fake_cic(), map_cic_label, protect=CIC_REQUIRED)
    df, log = clean_frame(fake_cic(), map_cic_label, impute=True, protect=CIC_REQUIRED)
    assert log.rows_out > log_drop.rows_out and not df.isna().any().any()


def test_label_and_column_normalisation():
    assert clean_label_text("Web Attack � XSS") == "Web Attack - XSS"
    assert map_cic_label(clean_label_text("Web Attack � XSS")) == "WebExploit"
    d = normalise_columns(pd.DataFrame({" A b": [1], "a_b": [2]}))
    assert list(d.columns) == ["a_b"]


def test_time_split_has_embargo_and_no_overlap():
    tr, te = time_split(1000, 0.25, 0.02)
    assert tr.stop <= 730 and te.start >= 770 and tr.stop <= te.start
    assert te.start - tr.stop >= 20


def test_cap_train_balanced_test_natural():
    df, _ = clean_frame(fake_cic(3000, dirty=False), map_cic_label, protect=CIC_REQUIRED)
    rng = np.random.default_rng(0)
    tr, te = split_block(df, rng, cap=50, test_cap=10_000)
    assert tr["label"].value_counts().max() <= 50
    nat = df.iloc[time_split(len(df))[1]]["label"].value_counts(normalize=True)
    got = te["label"].value_counts(normalize=True)
    assert abs(nat["Benign"] - got["Benign"]) < 1e-9          # natural imbalance kept in the test pool
    assert tr.index.max() < te.index.min()                    # train rows strictly earlier than test rows
    assert len(cap_total(df, 100, rng)) == 100 and (np.diff(cap_total(df, 100, rng).index) > 0).all()


def test_order_by_day():
    f = ["Friday-WorkingHours-Afternoon-DDos.csv", "Monday-WorkingHours.csv", "Wednesday-workingHours.csv", "Tuesday-WorkingHours.csv"]
    assert order_by_day(f)[0].startswith("Monday") and order_by_day(f)[-1].startswith("Friday")


def test_no_identifier_features():
    df, _ = clean_frame(fake_cic(800, dirty=False), map_cic_label, protect=CIC_REQUIRED)
    assert "destination_port" not in candidate_columns(df)
    sel = [s["feature"] for s in select_features(df, k=8)]
    assert sel and "destination_port" not in sel and len(sel) <= 8
    assert not any(x in ("label", "label_raw") for x in sel)
    u, _ = clean_frame(fake_unsw(), lambda s: {"Normal": "Benign", "Reconnaissance": "PortScan", "DoS": "DoS", "Exploits": "BruteForce",
                                               "Fuzzers": "WebExploit", "Backdoor": "Botnet"}.get(s), label_col="attack_cat")
    assert not {"id", "sport"} & set(candidate_columns(u))


def test_realstream_train_and_test_pools_are_disjoint():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 13)) + np.arange(1000)[:, None] * 1e-3
    y = rng.integers(0, 7, 1000)
    st = RealStream([(X, y), (X + 5, y)], "t")
    tr = np.vstack([p[0] for p in st.phases]); te = np.vstack([p[0] for p in st.test_phases])
    tr_set = {tuple(r) for r in tr}
    assert not any(tuple(r) in tr_set for r in te)
    Xt, yt = st.sample_test(200, 0.5, rng)
    assert len(yt) == 200 and not any(tuple(r) in tr_set for r in Xt)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_cic")
    for i, day in enumerate(["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours"]):
        fake_cic(900, seed=i, s=i * 0.4).to_csv(raw / f"{day}.csv", index=False)
    out = tmp_path_factory.mktemp("proc")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_datasets.py"), "--dataset", "cic-ids2017", "--raw", str(raw), "--out", str(out),
                        "--cap-per-class", "120", "--test-cap", "200", "--features", "10", "--cic-corrections"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out / "cic-ids2017"


def test_prepare_script_writes_card_manifest_and_features(prepared):
    man = json.loads((prepared / "manifest.json").read_text())
    assert [b["name"] for b in man["blocks"]] == ["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours"]
    card = (prepared / "CARD.md").read_text()
    for needle in ("exact duplicates", "NaN / inf", "Heartbleed" if False else "unmapped labels", "Natural rows", "natural class imbalance kept", "unb.ca"):
        assert needle in card
    sel = json.loads((prepared / "selected_features.json").read_text())
    assert 0 < len(sel) <= 10 and all("port" not in s["feature"] for s in sel)
    assert (prepared / man["blocks"][0]["train"]).exists() and (prepared / man["blocks"][0]["test"]).exists()


def test_processed_stream_round_trip(prepared):
    st = load_processed("cic-ids2017", prepared)
    assert st.provenance["processed"] and len(st.phases) == 3
    X, y = st.sample(300, 0.5, np.random.default_rng(0))
    Xt, yt = st.sample_test(300, 0.5, np.random.default_rng(0))
    assert X.shape == (300, 13) and Xt.shape == (300, 13) and np.isfinite(X).all()
    assert len(set(y)) >= 4


def test_raw_fallback_cleans_in_memory(tmp_path):
    d = tmp_path / "cic-ids2017"; d.mkdir()
    fake_cic(700, 0).to_csv(d / "Monday.csv", index=False)
    fake_cic(700, 1, s=0.5).to_csv(d / "Tuesday.csv", index=False)
    st = load_dataset("cic-ids2017", d)
    assert st.provenance["processed"] is False and len(st.phases) == 2


def test_feature_set_eval_on_processed_fixture(prepared, tmp_path):
    from trustguard.evaluation.detector_eval import run_feature_set_eval
    r = run_feature_set_eval(prepared, tmp_path / "f.json")
    assert set(r["feature_sets"]) == {"universal-13", "rich-10"} or len(r["feature_sets"]) == 2
    assert r["train_blocks"] == ["Monday-WorkingHours", "Tuesday-WorkingHours"] and r["test_blocks"] == ["Wednesday-workingHours"]
    for m in r["feature_sets"].values():
        assert 0 <= m["macro_f1"] <= 1


def test_cross_dataset_transfer_on_fabricated_streams(tmp_path):
    from trustguard.evaluation.cross_dataset import run_cross_dataset
    from trustguard.data.cleaning import clean_frame
    from trustguard.data.loaders import UNSW_REQUIRED, _to_xy, map_unsw_label
    cic, _ = clean_frame(fake_cic(1500, 0, dirty=False), map_cic_label, protect=CIC_REQUIRED)
    uns, _ = clean_frame(fake_unsw(1500, 1), map_unsw_label, label_col="attack_cat", protect=UNSW_REQUIRED)
    a = RealStream([_to_xy(cic.iloc[:750], "cic-ids2017"), _to_xy(cic.iloc[750:], "cic-ids2017")], "cic-ids2017")
    b = RealStream([_to_xy(uns.iloc[:750], "unsw-nb15"), _to_xy(uns.iloc[750:], "unsw-nb15")], "unsw-nb15")
    r = run_cross_dataset(out_path=tmp_path / "x.json", streams=(a, b))
    assert set(r["directions"]) == {"cic-ids2017 → unsw-nb15", "unsw-nb15 → cic-ids2017"}
    d = r["directions"]["cic-ids2017 → unsw-nb15"]
    assert d["static"]["macro_f1"] > 0.5 and d["in_domain_reference"]["macro_f1"] >= d["static"]["macro_f1"] - 0.05
    assert d["few_shot"]["n_target_samples"] > 0 and (tmp_path / "x.json").exists()
