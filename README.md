# flow_residual_rl — outcome-supervised correction subspace for residual SAC on frozen GR00T N1.7

Frozen GR00T N1.7 (LIBERO-10 checkpoint) proposes an 8-step action chunk; a small SB3 SAC policy
outputs `u ∈ [-1,1]^d`, mapped through a fixed basis `B ∈ R^{48×d}` to a bounded arm correction
(`RMS ≤ ε = 0.10` for every rank). Arms: `outcome12` (B learned from paired-intervention outcomes),
`random12`, `dct12`, `pca12`, `full48`. Full spec: the agent plan (sec. 1–20).

**Status:** implemented; contract tested on CPU with fakes only (`pytest`, 35 tests + 1 that needs LIBERO and runs only in the container).
**Nothing has run on the simulator or with GR00T yet**; the first real result is `scripts/smoke.py` on the cluster.

## Cluster setup (V100, Docker)

Prerequisites
* HF token with access to `nvidia/GR00T-N1.7-LIBERO` **and** `nvidia/Cosmos-Reason2-2B`
  (the backbone is fetched from HF at model construction, `gr00t/model/modules/qwen3_backbone.py`; it may be gated — accept the license on HF).
* NVIDIA driver able to run CUDA 12.6 user-space (torch 2.9.0 **cu126**: the cu128/cu130 wheels dropped sm_70).

```bash
git clone git@github.com:Mirageinvo/RL_VLA.git ~/code/RL_VLA && cd ~/code/RL_VLA
bash docker/build.sh                 # image x86_64/rlvla:latest (GR00T @1e50c01, LIBERO @8f1084e, SB3 2.7.0, no flash-attn)
bash docker/start.sh && bash docker/into.sh
# inside the container (cwd = repo; $HOME mounted at the same path):
export HF_TOKEN=...   HF_HOME=~/.cache/huggingface
hf download nvidia/GR00T-N1.7-LIBERO --include "libero_10/*" --local-dir checkpoints/GR00T-N1.7-LIBERO
python -m pytest -q                  # CPU contract tests (fakes; not an experiment)
```

## Run order (each step resumes / skips finished work)

```bash
python scripts/smoke.py --config configs/pilot.yaml               # 5 checks on the real sim, ≤1500 env steps
python scripts/eval_base.py --config configs/pilot.yaml --task-id 0   # base VLA, 25 held-out episodes
python scripts/collect_bank.py --config configs/pilot.yaml --task-id 0  # ≤30k env steps (+1 rescue ≤50k)
python scripts/train_basis.py --config configs/pilot.yaml --task-id 0   # outcome12 + pca12, CPU, exit 3 = insufficient signal
python scripts/run_pilot.py --config configs/pilot.yaml --stage A --resume
python -m flow_residual_rl.report --runs runs/ --output reports/pilot/  # table, curves, cost, Stage-A decision
python scripts/run_pilot.py --config configs/pilot.yaml --stage B --resume  # only if decision == continue
```
(`run_pilot` also builds a missing bank/basis itself.) Long runs: inside `tmux`; overrides via `--set key=value`.
Use `PYTHONPATH=src` or `pip install -e .` for `python -m flow_residual_rl.report`.

Smoke results → `runs/smoke/smoke_report.json` (`overall_pass`); **the script exits 1 if any check fails**,
so chain it: `python scripts/smoke.py ... && python scripts/eval_base.py ...`. If check 3 (restore) fails,
inspect the anchors, then rerun the **full** smoke with `--set restore_mode=replay` (no `--only`: the
fingerprint covers `restore_mode`, so every check must pass under it; checks 1 and 3 then go through prefix
replay, the same `restore.restore_to` path the bank uses) — do not loosen `restore_atol/rtol`.
Put the verified `restore_mode` into `configs/pilot.yaml` **before** collecting the bank.

Safety rails (bf3fe64 review):
* every cached/resumable artefact (smoke check, bank, basis, base_eval, cell) stores `fingerprint.json`
  (config contract, checkpoint hashes, code of the contract modules, basis/normaliser/split hashes).
  A mismatch stops with `ContractMismatch` instead of silently resuming: use a new `runs_dir`.
  Online targets, block sizes, eval counts and wall ceilings may change freely.
* `cost.json` is flushed every 200 steps and in `finally`; interrupted work is re-booked to
  `aborted_bank/online/eval` on the next start and still counts (the bank hard limit includes `aborted_bank`).
  A hard kill (SIGKILL/OOM) can lose at most 199 uncommitted steps.
* a SAC block stops after the last transition is stored; model/replay are committed as one generation
  (`gens/gen_<steps>`), evals load the policy checkpoint taken when the cell first crossed the eval step.
* the bank drops groups whose zero branch does not reproduce the pool continuation and aborts after
  `bank_max_restore_failures` such groups.
* the checkpoint part of the fingerprint includes the sha256 of every weight file (computed once, cached in
  `runs/shared/weights_sha256_cache.json` by size+mtime; the first launch hashes the full checkpoint), the HF
  revision of the backbone snapshot (`nvidia/Cosmos-Reason2-2B`, from the hub cache) and the hash of the
  context-projection matrix actually in use.
* training-episode records of a crashed block are cut back to the committed position (`episodes_logged`
  in `status.json`), so the training curve never counts an episode twice.
* if several evals exist at one step (e.g. n50 and later n100), the report uses the largest one (same
  checkpoint, schedule extending the smaller one).
* wall time is one project ledger (`runs/wall/`, one file per command, heartbeat every 60 s): smoke,
  eval_base, collect_bank, train_basis and run_pilot all count; a killed command counts up to its last
  heartbeat. Stage A stops at `stage_a_gpu_hours` of project time, Stage B at `project_gpu_hours`.
* the Stage-A report returns `partial` (and Stage B will not start) unless all `stage_a_arms` have the
  endpoint eval with the required episode count on the same schedule.

## After Stage A (v1): latent map fix and diagnostics

Stage A v1 (`latent_map: radial`, the plan-v1 map `w = u / max(1, ||u||)`) saturated: `rms_actual = epsilon`
in every evaluation after warmup, i.e. the actor could only choose a direction, never a magnitude.
`latent_map: linear` (now the default in `configs/pilot.yaml`) uses `w = clip(u) / sqrt(d)`: same bound
RMS <= epsilon, magnitude proportional to u, rank-invariant; warmup draws `r * (random sign vector)` so the
physical RMS is still `r * epsilon` for every arm. `latent_map` is part of the fingerprint: the v1 artefacts
in `runs/` cannot be resumed under it (archive them; start the next RL series in a fresh `runs_dir`).

No new bank / RL before these two diagnostics:
```bash
python scripts/jacobian_diag.py --config configs/pilot.yaml --task-id 0   # ~26k env steps, real sim
python scripts/jacobian_diag.py --config configs/pilot.yaml --task-id 0 --analyze-only   # re-run the analysis offline
python scripts/profile_sac.py  --config configs/pilot.yaml                 # SAC update cost vs torch threads, no sim
python scripts/jac_followup.py                                         # offline: energy / drift profiles, J*delta check
python scripts/continuation_diag.py --config configs/pilot.yaml --task-id 0   # fixed vs re-planned continuation, ~6k steps
python scripts/tail_diag.py --config configs/pilot.yaml --task-id 0          # tail OER vs fixed bases, both protocols, ~8k steps
python scripts/tail_knn.py                                            # offline: tail basis from 3 nearest fit anchors
python scripts/eval_base.py --config configs/pilot.yaml --task-id 3 --split validation   # task selection
python scripts/run_fixed_pilot.py --config configs/pilot.yaml --task-id 3   # dct12 vs tail12 RL pilot, no bank
python scripts/replan_headroom.py --config configs/pilot.yaml --task-id 8  # one extra GR00T call: rescue headroom at fixed points
```
`jacobian_diag` measures central-difference Jacobians of the physical effect (eef pose via relative rotations,
gripper, every object pose) after s = 1..8 steps on phase-stratified anchors, compares integrator / fixed-lag /
global models on held-out episodes, and validates DCT / model / local-oracle shape subspaces with real
interventions plus one GR00T continuation chunk, overall and per interaction phase. Restore is checked against
the original pool execution; finite differences are symmetric (one-sided only at a bound, flagged); validation
directions are one common random vector projected onto each method's subspace. Raw effects, actions, context and
proprio are kept. Output: `runs/diagnostics/jacobian_task<id>/analysis.md`; exit code 2 = validation incomplete,
3 = complete but no comparable interventions (the report then says so and is not a result).

## Decisions taken from the actual sources (recorded in the resolved config / manifest)

| Item | Value | Source |
|---|---|---|
| episode cap | **720** (plan default 520 applied only if the recipe had none) | `gr00t/eval/rollout_policy.py` `DEFAULT_MAX_EPISODE_STEPS=720`, README `--max-episode-steps 720` |
| C | 8 | recipe `--n-action-steps 8` |
| settling | 0 steps | GR00T LIBERO path does none |
| obs / gripper convention | images flipped `[::-1, ::-1]`, state xyz + axis-angle + gripper qpos; gripper `-sign(2g-1)` | `gr00t/eval/sim/LIBERO/libero_env.py` |
| arm bound | clip to Box[-1,1] (= robosuite OSC input clip) | — |
| context hook | `model.backbone` output `backbone_features` [B,L,D], masked mean over `backbone_attention_mask` → fixed Gaussian projection to 128 | `gr00t_n1d7.py` |
| base noise | `torch.randn` inside the action head → seeded per call via `torch.random.fork_rng` | `Gr00tN1d7ActionHead.get_action_with_features` |
| model dtype on V100 | `auto` → float32 (no native bf16); identical for all arms | `Gr00tPolicy` hard-codes bf16 |
| init states | LIBERO benchmark init states (50/task) → 30/10/10 train/val/eval, `split_seed=61` | official GR00T eval uses `env.reset(seed)` instead |
| restore | MuJoCo `mjSTATE_INTEGRATION` + python-side robot/controller/gripper state (`gripper.current_action` is not in the MuJoCo state) | verified by smoke check 3 |
| bank train/val | pool episodes from train init states → bank train; every 4th from validation init states → bank val | split by root episode |

Budget note: with cap 720 the worst-case evaluation bound in plan sec. 14 scales by 720/520.

## Layout
```
configs/pilot.yaml                     single config
src/flow_residual_rl/
  basis.py            bases + fixed u→Δ map (ResidualMap, latent_map radial|linear)
  effects.py          physical-effect Jacobians, integrator/lag/global models, OER bases
  outcome_predictor.py  QR basis + MLP predictor, BCE + pairwise loss
  providers/gr00t.py  frozen GR00T provider (propose → a0_env, context, proprio)
  envs/libero_task.py LIBERO task, obs, snapshot/restore/replay
  envs/chunk_env.py   Gymnasium chunk env (one SAC step = one chunk)
  bank.py             pool, anchors, paired branches
  train_sac.py        SB3 SAC (zero-mean init, equal-RMS warmup, block resume)
  evaluate.py         paired held-out evaluation
  stages.py           bank / basis / eval / cell logic shared by scripts
  budget.py           env-step accounting (cost.json, hard limits)
  report.py           tables, curves, cost, Stage-A decision
scripts/{smoke,eval_base,collect_bank,train_basis,run_pilot,jacobian_diag,jac_followup,continuation_diag,tail_diag,tail_knn,run_fixed_pilot,replan_headroom,profile_sac}.py
docker/               V100 image (cu126 torch, no flash-attn)
runs/<suite>_task<id>/{splits.json, bank/, basis/, base_eval/, cells/<arm>_seed<s>/}
```
