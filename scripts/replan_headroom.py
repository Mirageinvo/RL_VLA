"""Headroom of ONE extra GR00T call per episode (before any controller is trained).

For each episode (train + validation starts of the task, one episode per start, no evaluation
starts) the nominal GR00T rollout is recorded, and at every pre-registered intervention point p
(mid-chunk, p % C != 0; default 180 and 420 with cap 720) that the nominal run reaches, one branch
is run from the saved state to the END of the episode:

  wait (nominal)   execute the remaining C - j commands of the current plan, then regular calls
  replan now       one extra GR00T call on the fresh observation at p, execute its first C - j
                   commands, then regular calls

Regular calls happen at elapsed % C == 0 in both branches, each on its own observation, with the
same generation key per PHYSICAL step: derive_seed("base", key, elapsed // C) (the ChunkEnv
scheme). The extra call has its own key: derive_seed("replan-extra", key, p).

Reproduction (before anything is trusted): on the first --repro-episodes episodes that reach a
point, the nominal branch is re-run from the snapshot and must match the recorded nominal run
(success, length, full sim state after every step, max |diff| <= --repro-tol); else exit 4.

Label per (episode, point): +1 replan rescues a nominal failure, -1 replan turns a success into a
failure, 0 same outcome. Decision features at p (BEFORE the extra call) are stored for a later
controller: proprio now / at chunk start, executed and remaining part of the current plan,
context of the last regular call; plus the extra plan itself.

Pre-registered: continue the line if the replan rescues >= --min-rescues DISTINCT nominal
failures at one point or the other (default 4 of 40). Also reported: rescued / harmed per point,
what choosing the point per episode adds over the best fixed point, calls and extra-call latency.

  python scripts/replan_headroom.py --config configs/pilot.yaml --task-id 8
  python scripts/replan_headroom.py --config configs/pilot.yaml --task-id 8 --analyze-only
Output: runs/diagnostics/replan_task<id>/ (exit 0 complete; 2 incomplete; 4 not reproduced)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from flow_residual_rl.config import base_parser, derive_seed, load_config, read_json, write_json


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def seed_regular(key, elapsed, C):
    return derive_seed("base", key, elapsed // C)


def seed_extra(key, elapsed):
    return derive_seed("replan-extra", key, elapsed)


def rollout(task, prov, key, plan, C, points=(), on_point=None, trace=None):
    """Execute the rows of `plan`, then regular GR00T calls at elapsed % C == 0, until success or the
    cap. on_point(task, plan, j, ctx) runs BEFORE the step at every elapsed in `points`."""
    calls, j = 0, 0
    ctx = {"last": None, "chunk_start_proprio": None, "calls": 0}
    while True:
        if j == len(plan):
            assert task.elapsed % C == 0, f"plan ended off the chunk grid at {task.elapsed}"
            ctx["last"] = prov.propose(task.policy_observation(), None, seed_regular(key, task.elapsed, C))
            ctx["chunk_start_proprio"] = task.proprio()
            plan, j = ctx["last"].a0_env, 0
            calls += 1
            ctx["calls"] = calls
        if on_point is not None and task.elapsed in points:
            on_point(task, plan, j, ctx)
        _, success = task.step(plan[j])
        j += 1
        if trace is not None:
            trace.append(np.array(task.state_vector(), np.float64))
        if success or task.horizon_left <= 0:
            return {"success": bool(success), "length": int(task.elapsed), "calls": calls}


def branch(task, prov, key, pt, C, restore, extra: bool, trace=None) -> dict:
    restore(task, pt["snap"])
    lat = None
    if extra:
        t0 = time.time()
        new = prov.propose(task.policy_observation(), None, seed_extra(key, task.elapsed))
        lat = time.time() - t0
        plan = new.a0_env[: len(pt["rest"])]
        pt["new_plan"] = new.a0_env.copy()
    else:
        plan = pt["rest"]
    r = rollout(task, prov, key, plan, C, trace=trace)
    return dict(r, calls_after=r.pop("calls") + int(extra), extra_latency_s=lat)


def label(nominal_success: bool, branch_success: bool) -> int:
    return int(branch_success) - int(nominal_success)


# ----------------------------------------------------------------------------- collection


def episode_list(sp, splits, n):
    out = [(int(s), name) for name in splits for s in sp[name]]
    if n > len(out):
        sys.exit(f"--episodes {n} > {len(out)} starts in {splits}")
    return out[:n]


def collect(cfg, a, out) -> int:
    from flow_residual_rl.budget import BudgetExceeded, StepCounter
    from flow_residual_rl.pipeline import make_provider, make_task, task_splits, write_manifest
    from flow_residual_rl.restore import restore_to

    C, cap = cfg["execution_horizon"], cfg["episode_cap"]
    P = sorted(set(a.points))
    bad = [p for p in P if p % C == 0 or not 0 < p < cap]
    if bad:
        sys.exit(f"points {bad}: must be mid-chunk (p % {C} != 0) and inside (0, {cap})")
    counter = StepCounter(out / "cost.json")
    ep_file = out / "episodes.jsonl"
    done = [json.loads(x) for x in ep_file.read_text().splitlines() if x.strip()] if ep_file.exists() else []
    d = counter.reconcile("diagnostic", sum(r["steps"] for r in done), "aborted",
                          "steps of an interrupted episode (not in episodes.jsonl)")
    if d:
        log(f"[cost] reconciled {d:+d} diagnostic steps with the committed episodes")
    counter.set_limit(("diagnostic",), a.step_limit)
    prov = make_provider(cfg, counter)
    task = make_task(cfg, a.task_id, counter, prov)
    write_manifest(cfg, out / "run_manifest.json", prov, {"args": vars(a)})
    meta = {"task_id": a.task_id, "points": P, "C": C, "cap": cap, "splits": a.splits, "episodes": a.episodes,
            "repro_episodes": a.repro_episodes, "repro_tol": a.repro_tol, "min_rescues": a.min_rescues,
            "seeds": {"regular": "derive_seed('base', key, elapsed // C)", "extra": "derive_seed('replan-extra', key, p)"}}
    old = read_json(out / "meta.json")
    if old is not None and {k: old.get(k) for k in meta} != meta:
        sys.exit(f"{out}/meta.json was written with different settings; use a new --out or --force")
    write_json(out / "meta.json", dict(meta, complete=False))
    eps = episode_list(task_splits(cfg, task), a.splits, a.episodes)
    done_ids = {r["init_state_id"] for r in done}
    n_repro = sum(1 for r in done if r.get("repro"))
    repro = read_json(out / "reproduction.json", {"checks": []})

    def restore(t, s):
        restore_to(t, s, cfg["restore_mode"], "diagnostic")

    try:
        with counter.charge("diagnostic"):
            for i, (sid, split) in enumerate(eps):
                if sid in done_ids:
                    continue
                key = f"replan/{a.task_id}/{sid}"
                s0 = counter.steps["diagnostic"]
                pts = {}

                def on_point(t, plan, j, ctx):
                    pts[t.elapsed] = {"snap": t.snapshot(), "rest": plan[j:].copy(), "done": plan[:j].copy(), "j": j,
                                      "proprio": t.proprio(), "chunk_start_proprio": ctx["chunk_start_proprio"],
                                      "context": ctx["last"].context.copy(), "calls_before": ctx["calls"]}

                do_repro = n_repro < a.repro_episodes
                trace = [] if do_repro else None
                task.reset(sid)
                nom = rollout(task, prov, key, np.zeros((0, 7), np.float32), C, P, on_point, trace)
                rec = {"i": i, "init_state_id": sid, "split": split, "key": key, "nominal": nom, "points": {}}
                for p in P:
                    if p not in pts:
                        rec["points"][str(p)] = {"reached": False}
                        continue
                    pt = pts[p]
                    if do_repro:
                        tr = []
                        r = branch(task, prov, key, pt, C, restore, extra=False, trace=tr)
                        ref = trace[p:]
                        dev = max((float(np.abs(x - y).max()) for x, y in zip(tr, ref)), default=0.0) if len(tr) == len(ref) else float("inf")
                        ok = (r["success"], r["length"]) == (nom["success"], nom["length"]) and dev <= a.repro_tol
                        chk = {"init_state_id": sid, "point": p, "ok": ok, "max_state_diff": dev,
                               "nominal": [nom["success"], nom["length"]], "rerun": [r["success"], r["length"]]}
                        repro["checks"].append(chk)
                        write_json(out / "reproduction.json", repro)
                        log(f"[repro] start {sid} p={p}: {'ok' if ok else 'FAILED'} max |state diff| {dev:.1e} "
                            f"nominal {nom['success']}/{nom['length']} rerun {r['success']}/{r['length']}")
                        if not ok:
                            write_json(out / "reproduction.json", dict(repro, failed=chk))
                            return 4
                    r = branch(task, prov, key, pt, C, restore, extra=True)
                    rec["points"][str(p)] = {"reached": True, "j": pt["j"], "calls_before": pt["calls_before"],
                                             "replan": r, "label": label(nom["success"], r["success"])}
                feats = out / "features"
                feats.mkdir(exist_ok=True)
                np.savez_compressed(feats / f"start{sid:03d}.npz", **{
                    f"p{p}_{k}": np.asarray(pts[p][k], np.float32) for p in pts
                    for k in ("proprio", "chunk_start_proprio", "done", "rest", "context", "new_plan")})
                rec["repro"] = do_repro and bool(pts)
                n_repro += int(rec["repro"])
                rec["steps"] = counter.steps["diagnostic"] - s0
                counter.save()
                with open(ep_file, "a") as f:  # commit point of the episode
                    f.write(json.dumps(rec) + "\n")
                lab = " ".join(f"p{p}:{'-' if not v['reached'] else ('+1' if v['label'] > 0 else str(v['label']))}"
                               for p, v in rec["points"].items())
                log(f"[ep {i + 1}/{len(eps)}] start {sid} ({split}) nominal "
                    f"{'success' if nom['success'] else 'FAIL'} len {nom['length']} | {lab} | "
                    f"steps {rec['steps']} total {counter.steps['diagnostic']}")
    except BudgetExceeded as e:
        log(f"[stop] {e}")
        return 2
    finally:
        counter.save()
        task.close()
    write_json(out / "meta.json", dict(meta, complete=True))
    return 0


# ----------------------------------------------------------------------------- analysis


def analyze(out: Path) -> dict:
    meta = read_json(out / "meta.json")
    recs = [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines() if x.strip()]
    repro = read_json(out / "reproduction.json", {"checks": []})
    P = [str(p) for p in meta["points"]]
    nom = np.array([r["nominal"]["success"] for r in recs], bool)
    fails = {r["init_state_id"] for r in recs if not r["nominal"]["success"]}
    per = {}
    for p in P:
        reached = [r for r in recs if r["points"][p]["reached"]]
        lab = [r["points"][p]["label"] for r in reached]
        resc = {r["init_state_id"] for r in reached if r["points"][p]["label"] > 0}
        harm = {r["init_state_id"] for r in reached if r["points"][p]["label"] < 0}
        lat = [r["points"][p]["replan"]["extra_latency_s"] for r in reached]
        per[p] = {"reached": len(reached), "reached_nominal_successes": int(sum(r["nominal"]["success"] for r in reached)),
                  "reached_nominal_failures": int(sum(not r["nominal"]["success"] for r in reached)),
                  "rescued": len(resc), "harmed": len(harm), "net_always_replan": len(resc) - len(harm),
                  "sr_always_replan": float((nom.sum() + len(resc) - len(harm)) / len(recs)) if recs else None,
                  "rescued_ids": sorted(resc), "harmed_ids": sorted(harm), "labels": lab,
                  "extra_latency_median_s": float(np.median(lat)) if lat else None}
    union = set().union(*(set(per[p]["rescued_ids"]) for p in P)) if P else set()
    unique = {p: sorted(set(per[p]["rescued_ids"]) - set().union(*(set(per[q]["rescued_ids"]) for q in P if q != p)))
              for p in P}
    best_fixed = max((per[p]["rescued"] for p in P), default=0)
    n = len(recs)
    sufficient = bool(meta.get("complete")) and all(c["ok"] for c in repro["checks"]) and len(repro["checks"]) > 0
    res = {"n_episodes": n, "nominal_sr": float(nom.mean()) if n else None, "nominal_failures": len(fails),
           "per_point": per, "rescued_any_point": len(union), "rescued_any_point_ids": sorted(union),
           "rescued_only_at": unique, "oracle_best_fixed_point_rescues": best_fixed,
           "oracle_choice_of_point_adds": len(union) - best_fixed,
           "calls_nominal_mean": float(np.mean([r["nominal"]["calls"] for r in recs])) if n else None,
           "repro_checks": len(repro["checks"]), "repro_ok": all(c["ok"] for c in repro["checks"]),
           "complete": bool(meta.get("complete")), "valid": sufficient,
           "steps": int(sum(r["steps"] for r in recs)), "min_rescues": meta["min_rescues"]}
    res["decision"] = ("insufficient_data" if not sufficient else
                       "continue" if len(union) >= meta["min_rescues"] else "stop_no_headroom")
    write_json(out / "decision.json", res)
    (out / "analysis.md").write_text(render(res, meta))
    return res


def render(r, meta) -> str:
    L = [f"# One extra GR00T call: headroom, task {meta['task_id']}", "",
         f"episodes {r['n_episodes']} ({' + '.join(meta['splits'])} starts), nominal SR {r['nominal_sr']:.3f} "
         f"({r['nominal_failures']} failures), points {meta['points']} (C={meta['C']}, cap {meta['cap']}), "
         f"sim steps {r['steps']}", "",
         f"reproduction of the nominal branch: {r['repro_checks']} checks, {'all ok' if r['repro_ok'] else 'FAILED'}; "
         f"run {'complete' if r['complete'] else 'INCOMPLETE'}", "",
         "| point | reached (succ / fail) | rescued | harmed | net if always replanning | SR if always | extra call latency |",
         "|---|---|---|---|---|---|---|"]
    for p, v in r["per_point"].items():
        L.append(f"| {p} | {v['reached']} ({v['reached_nominal_successes']} / {v['reached_nominal_failures']}) | "
                 f"{v['rescued']} {v['rescued_ids']} | {v['harmed']} {v['harmed_ids']} | {v['net_always_replan']:+d} | "
                 f"{v['sr_always_replan']:.3f} | {v['extra_latency_median_s'] or 0:.2f} s |")
    L += ["", f"distinct nominal failures rescued at one point or the other: **{r['rescued_any_point']}** "
              f"{r['rescued_any_point_ids']} (threshold {r['min_rescues']})",
          f"rescued only at: {r['rescued_only_at']}",
          f"oracle at the best fixed point (replan only where it rescues): {r['oracle_best_fixed_point_rescues']}; "
          f"choosing the point per episode adds {r['oracle_choice_of_point_adds']}", "",
          f"mean regular calls per nominal episode {r['calls_nominal_mean']:.1f}; a branch adds exactly 1 extra call", "",
          f"**decision: {r['decision']}**", ""]
    return "\n".join(L)


def main():
    p = base_parser(__doc__)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--points", type=int, nargs="+", default=[180, 420])
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--repro-episodes", type=int, default=5)
    p.add_argument("--repro-tol", type=float, default=1e-9)
    p.add_argument("--min-rescues", type=int, default=4)
    p.add_argument("--step-limit", type=int, default=70000)
    p.add_argument("--out", default=None)
    p.add_argument("--force", action="store_true", help="delete previous results in --out")
    p.add_argument("--analyze-only", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    from flow_residual_rl.pipeline import runs_dir

    out = Path(a.out) if a.out else runs_dir(cfg) / "diagnostics" / f"replan_task{a.task_id}"
    if a.force and out.exists() and not a.analyze_only:
        import shutil

        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    code = 0 if a.analyze_only else collect(cfg, a, out)
    if (out / "episodes.jsonl").exists() and read_json(out / "meta.json") is not None:
        analyze(out)
        print((out / "analysis.md").read_text())
    if code == 0 and not read_json(out / "meta.json", {}).get("complete"):
        code = 2
    return code


if __name__ == "__main__":
    sys.exit(main())
