"""scripts/replan_headroom.py with CPU fakes (not a simulator experiment)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from flow_residual_rl import pipeline
from flow_residual_rl.budget import StepCounter
from flow_residual_rl.config import derive_seed
from flow_residual_rl.providers.gr00t import Proposal, model_to_env

from fakes import FakeTask
from test_continuation import _load
from test_review_regressions import pilot_cfg

C, CAP, POINTS = 8, 64, [12, 36]


class SeedProvider:
    """Plan depends on the seed only; the y-walk decides success (with FakeTask(y_gate=...))."""

    def __init__(self):
        self.counter, self.seeds = None, []

    def metadata(self):
        return {"C": C, "fake": "seed-provider"}

    def propose(self, observation, task, seed):
        self.seeds.append(int(seed))
        rng = np.random.default_rng(seed)
        raw = np.zeros((16, 7), np.float32)
        raw[:, 0] = 0.9
        raw[:, 1] = 0.9 * np.sign(rng.standard_normal())  # one chunk can move y across the gate
        raw[:, 6] = 0.9
        return Proposal(a0_env=model_to_env(raw[:C]), context=rng.standard_normal(16).astype(np.float32),
                        proprio=np.zeros(8, np.float32), base_seed=int(seed), metadata={}, raw_chunk=raw)


def _setup(tmp_path, monkeypatch, n_states=12, goal=0.6, restore_bias=0.0, ckpt="ckpt"):
    holder = {"manifests": 0}
    prov = SeedProvider()

    def make_task(cfg, tid, counter, p):
        t = FakeTask(counter, episode_cap=CAP, goal=goal, task_id=tid, y_gate=0.0)
        t.restore_bias = restore_bias
        holder["task"] = t
        return t

    monkeypatch.setattr(pipeline, "make_provider", lambda cfg, counter: prov)
    monkeypatch.setattr(pipeline, "make_task", make_task)
    n_tr = max(n_states - 3, 1)
    monkeypatch.setattr(pipeline, "task_splits", lambda cfg, t: {"train": list(range(n_tr)),
                                                                 "validation": list(range(n_tr, n_states)),
                                                                 "evaluation": [99]})
    monkeypatch.setattr(pipeline, "write_manifest", lambda *a, **k: holder.__setitem__("manifests", holder["manifests"] + 1))
    ck = tmp_path / ckpt
    ck.mkdir(exist_ok=True)
    (ck / "model.safetensors").write_bytes(ckpt.encode() * 8)
    cfg = pilot_cfg(tmp_path, checkpoint_dir=str(ck), execution_horizon=C, episode_cap=CAP, restore_mode="snapshot")
    args = SimpleNamespace(task_id=8, points=POINTS, splits=["train", "validation"], episodes=n_states,
                           repro_episodes=2, repro_tol=1e-12, min_rescues=1, step_limit=10**6)
    return cfg, args, prov, holder


def _recs(out):
    return [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines()]


def test_headroom_run_labels_and_reproduction(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, prov, _ = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    assert rh.collect(cfg, a, out) == 0
    recs = _recs(out)
    assert [r["init_state_id"] for r in recs] == list(range(12)) and 99 not in [r["init_state_id"] for r in recs]
    repro = json.loads((out / "reproduction.json").read_text())
    assert len(repro["checks"]) >= 2 and all(c["ok"] and c["max_state_diff"] == 0.0 for c in repro["checks"])
    labels = []
    for r in recs:
        for p, v in r["points"].items():
            if r["nominal"]["length"] <= int(p):  # ended before the point: nothing to branch
                assert not v["reached"] and r["nominal"]["success"]
                continue
            assert v["reached"] and v["j"] == int(p) % C
            assert v["label"] == int(v["replan"]["success"]) - int(r["nominal"]["success"])
            labels.append(v["label"])
    assert 1 in labels and 0 in labels  # harms (-1) are covered by test_analysis_counts_union_and_timing_gain
    res = rh.analyze(out)
    assert res["valid"] and res["decision"] == "continue" and res["n_episodes"] == 12
    assert res["rescued_any_point"] == len({i for p in res["per_point"].values() for i in p["rescued_ids"]})
    f = np.load(out / "features" / f"start{recs[0]['init_state_id']:03d}.npz")
    reached = [p for p, v in recs[0]["points"].items() if v["reached"]]
    for p in reached:
        assert f[f"p{p}_rest"].shape == (C - int(p) % C, 7) and f[f"p{p}_new_plan"].shape == (C, 7)


def test_regular_calls_use_the_physical_step_key_and_one_extra_key(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, prov, holder = _setup(tmp_path, monkeypatch, n_states=1, goal=10.0)  # never succeeds: full cap
    a.repro_episodes = 0
    out = tmp_path / "out"
    out.mkdir()
    assert rh.collect(cfg, a, out) == 0
    key = "replan/8/0"
    regular = [derive_seed("base", key, k) for k in range(CAP // C)]
    # nominal, then per point: one extra call + the regular calls from the next boundary on
    expect = list(regular)
    for p in POINTS:
        expect += [derive_seed("replan-extra", key, p)] + regular[(p + C - 1) // C:]
    assert prov.seeds == expect
    r = _recs(out)[0]
    for p in POINTS:
        assert r["points"][str(p)]["replan"]["calls_after"] == 1 + len(regular[(p + C - 1) // C:])


def test_nominal_matches_chunk_env_seed_scheme(tmp_path):
    """The nominal rollout is the ChunkEnv episode with zero correction (same keys per chunk)."""
    rh = _load("replan_headroom")
    prov = SeedProvider()
    t = FakeTask(StepCounter(None), episode_cap=CAP, goal=0.6, y_gate=0.0)
    with t.counter.charge("diagnostic"):
        t.reset(3)
        r = rh.rollout(t, prov, "k", np.zeros((0, 7), np.float32), C)
        pos_a = t.pos.copy()
        t.reset(3)
        n = 0
        while True:
            a0 = prov.propose(t.policy_observation(), None, derive_seed("base", "k", n)).a0_env
            n += 1
            for x in a0:
                _, s = t.step(x)
                if s or t.horizon_left <= 0:
                    break
            if s or t.horizon_left <= 0:
                break
    assert (r["success"], r["length"], r["calls"]) == (s, t.elapsed, n) and np.array_equal(pos_a, t.pos)


def test_restore_mismatch_stops_with_exit_4(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, _, _ = _setup(tmp_path, monkeypatch, restore_bias=1e-3)
    out = tmp_path / "out"
    out.mkdir()
    assert rh.collect(cfg, a, out) == 4
    rep = json.loads((out / "reproduction.json").read_text())
    assert not rep["failed"]["ok"] and not (out / "episodes.jsonl").exists()
    r = rh.analyze(out)
    assert r["decision"] == "insufficient_data" and not r["repro_ok"]


def test_budget_stop_then_resume_gives_the_same_records(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, _, _ = _setup(tmp_path, monkeypatch)
    ref = tmp_path / "ref"
    ref.mkdir()
    assert rh.collect(cfg, a, ref) == 0
    out = tmp_path / "out"
    out.mkdir()
    a.step_limit = 300
    assert rh.collect(cfg, a, out) == 2
    n_partial = len(_recs(out))
    assert 0 < n_partial < 12
    assert not rh.analyze(out)["valid"]
    a.step_limit = 10**6
    assert rh.collect(cfg, a, out) == 0
    strip = lambda rs: [{k: v for k, v in r.items() if k != "points"} | {"points": {p: {kk: vv for kk, vv in x.items()
                        if kk != "replan"} for p, x in r["points"].items()}} for r in rs]
    assert strip(_recs(out)) == strip(_recs(ref))
    cost = json.loads((out / "cost.json").read_text())["steps"]
    assert cost["diagnostic"] == sum(r["steps"] for r in _recs(out)) and cost["aborted"] > 0
    assert rh.analyze(out)["valid"]


def test_settings_change_is_refused(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, _, _ = _setup(tmp_path, monkeypatch, n_states=3)
    out = tmp_path / "out"
    out.mkdir()
    assert rh.collect(cfg, a, out) == 0
    a.points = [12]
    assert rh.collect(cfg, a, out) == 3


def test_analysis_counts_union_and_timing_gain(tmp_path):
    rh = _load("replan_headroom")
    out = tmp_path / "out"
    out.mkdir()
    meta = {"task_id": 8, "points": [180, 420], "C": 8, "cap": 720, "splits": ["train"], "episodes": 5,
            "min_rescues": 2, "complete": True, "repro_episodes": 1,
            "planned_starts": [[i, "train"] for i in range(5)]}
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "reproduction.json").write_text(json.dumps({"checks": [{"ok": True, "init_state_id": 0}]}))

    def rec(sid, nom, l180, l420):
        pts = {}
        for p, lab in (("180", l180), ("420", l420)):
            pts[p] = {"reached": False} if lab is None else {
                "reached": True, "label": lab, "replan": {"success": bool(nom) + lab == 1, "extra_latency_s": 0.1}}
        length = 720 if l180 is not None else 100
        return {"init_state_id": sid, "nominal": {"success": nom, "length": length, "calls": 90}, "points": pts, "steps": 10}

    recs = [rec(0, False, 1, 0), rec(1, False, 0, 1), rec(2, False, 1, 1), rec(3, True, -1, 0), rec(4, True, None, None)]
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    r = rh.analyze(out)
    assert r["per_point"]["180"]["rescued"] == 2 and r["per_point"]["180"]["harmed"] == 1
    assert r["per_point"]["420"]["rescued"] == 2 and r["per_point"]["420"]["harmed"] == 0
    assert r["rescued_any_point"] == 3 and r["rescued_only_at"] == {"180": [0], "420": [1]}
    assert r["oracle_best_fixed_point_rescues"] == 2 and r["oracle_choice_of_point_adds"] == 1
    assert r["per_point"]["180"]["sr_always_replan"] == pytest.approx((2 + 2 - 1) / 5)
    assert r["decision"] == "continue" and r["valid"] and r["reasons"] == []


def test_step_ceiling_counts_aborted_steps_on_resume(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, _, _ = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    a.step_limit = 300
    assert rh.collect(cfg, a, out) == 2
    for _ in range(2):  # resuming with the same ceiling cannot spend more
        assert rh.collect(cfg, a, out) == 2
        st = json.loads((out / "cost.json").read_text())["steps"]
        assert st["diagnostic"] + st["aborted"] <= 300


def test_resume_with_another_checkpoint_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, _, holder = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    a.step_limit = 300
    assert rh.collect(cfg, a, out) == 2
    n_rec, meta0, manifests = len(_recs(out)), (out / "meta.json").read_text(), holder["manifests"]
    cfg2, a2, _, holder2 = _setup(tmp_path, monkeypatch, ckpt="other")
    cost0 = (out / "cost.json").read_text()
    assert rh.collect(cfg2, a2, out) == 3
    assert (out / "cost.json").read_text() == cost0  # refused before any re-booking
    assert len(_recs(out)) == n_rec and (out / "meta.json").read_text() == meta0 and holder2["manifests"] == 0
    assert manifests == 1


def test_incomplete_log_is_not_a_decision(tmp_path, monkeypatch):
    import sys

    import yaml

    rh = _load("replan_headroom")
    cfg, a, _, _ = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    assert rh.collect(cfg, a, out) == 0
    assert rh.analyze(out)["valid"]
    lines = (out / "episodes.jsonl").read_text().splitlines()
    (out / "episodes.jsonl").write_text(lines[0] + "\n")  # meta.json still says complete
    r = rh.analyze(out)
    assert not r["valid"] and r["decision"] == "insufficient_data" and any("missing" in w for w in r["reasons"])
    (out / "episodes.jsonl").write_text("\n".join([lines[0]] * 2 + lines[1:]) + "\n")  # duplicate record
    assert rh.analyze(out)["decision"] == "insufficient_data"
    rec = json.loads(lines[0])
    rec["points"].pop("36")
    (out / "episodes.jsonl").write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")  # a point without a record
    assert rh.analyze(out)["decision"] == "insufficient_data"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["replan_headroom.py", "--config", str(cfg_path), "--task-id", "8",
                                      "--out", str(out), "--analyze-only"])
    assert rh.main() == 2


def test_reproduction_must_cover_every_reached_point(tmp_path, monkeypatch):
    rh = _load("replan_headroom")
    cfg, a, _, _ = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    assert rh.collect(cfg, a, out) == 0 and rh.analyze(out)["valid"]
    rep = json.loads((out / "reproduction.json").read_text())
    sid = next(r["init_state_id"] for r in _recs(out) if r["repro"] and all(v["reached"] for v in r["points"].values()))
    rep["checks"] = [c for c in rep["checks"] if not (c["init_state_id"] == sid and c["point"] == POINTS[1])]
    (out / "reproduction.json").write_text(json.dumps(rep))
    r = rh.analyze(out)
    assert not r["valid"] and any("reproduction missing" in w and str(sid) in w for w in r["reasons"])
