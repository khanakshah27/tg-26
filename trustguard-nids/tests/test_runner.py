import numpy as np

from trustguard.evaluation import experiments as E, runner


def test_task_key_changes_with_every_parameter():
    base = ("backdoor", "trustguard", 100, 6, None, "synthetic")
    keys = {runner.task_key(base)}
    for i, v in enumerate(["x", "static", 101, 7, 0.1, "cic-ids2017"]):
        t = list(base); t[i] = v
        keys.add(runner.task_key(tuple(t)))
    assert len(keys) == 7


def test_seed_protocol_is_disjoint():
    assert not set(E.DEV_SEEDS) & set(E.TEST_SEEDS) and len(E.TEST_SEEDS) >= 20


def test_runner_caches_and_resumes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "_run", lambda t: (calls.append(t), {"seconds": 0.0, "t": list(t)})[1])
    tasks = [("a", "s", 1, 6, None, "synthetic"), ("a", "s", 2, 6, None, "synthetic")]
    runner.run_tasks(tasks, cache=True, cache_dir=tmp_path)
    assert len(calls) == 2
    r = runner.run_tasks(tasks, cache=True, cache_dir=tmp_path)           # --resume: nothing recomputed
    assert len(calls) == 2 and r[0]["t"][2] == 1
    runner.run_tasks(tasks, cache=False, cache_dir=tmp_path)              # no --resume: recompute
    assert len(calls) == 4


def test_end_to_end_small_scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path)
    res = E.run_scenario("backdoor", ["static", "always-update", "trustguard"], [100, 101], rounds=3, cache=False)
    assert {"summary", "ci", "per_seed", "significance", "disambiguation", "oracle_f1"} <= set(res)
    s = res["summary"]
    assert s["always-update"]["max_asr_rel"][0] > s["static"]["max_asr_rel"][0] - 1e-9        # poisoning raises relative ASR
    assert abs(s["static"]["max_asr_rel"][0]) < 1e-9                                           # static model == its own control
    d = res["disambiguation"]
    assert d["judge"]["classes"][0] == "STABLE" and sum(map(sum, d["judge"]["matrix"])) == 6
    assert "shift_only" in d["baselines"] and "time_to_quarantine" in d["delays"]
    assert res["runs"]["trustguard"][0]["timing"]["stage_s_total"]["judge"] > 0
    assert "mean_f1" in res["significance"] and "always-update" in res["significance"]["mean_f1"]["vs"]
