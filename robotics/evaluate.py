"""Resumable evaluation through LeRobot's own eval code (lerobot.scripts.lerobot_eval.run_one).

LeRobot's eval_policy_all evaluates each (group, task_id) independently with start_seed=seed
for that task, so evaluating task by task and skipping finished tasks gives the same rollouts
as one uninterrupted lerobot-eval call. Per-task results are saved atomically; a stop request
abandons only the task in progress.

Deviation, recorded in eval_info.json: before each task we call set_seed(seed), which only
matters for stochastic (flow-head) policies; lerobot-eval seeds once per process.

Meta-World note: lerobot's metaworld_config.json gives push-back-v3 and push-v3 the same
description ("Push the puck to a goal"), so a task-string lookup sends push-back to push's
task ID. The training dataset has the correct distinct string for push-back. The headline pass
uses the STOCK env (unmodified, as every other entry run through LeRobot v0.6.1 sees it). A
second pass re-runs push-back-v3 alone with the dataset's string, and eval_info.json reports
both tier averages ("tier_average" = stock, "patched.tier_average") and their delta.

LIBERO: `task` may be a comma-separated list of suites; envs are built one (suite, task) at a
time (the unit's MemoryMax is 8 GB; all 4 suites at once need ~15 GB).
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np

from robotics.common import Control, Yield, atomic_write_json, gpu_hours_add, log, read_json

PUSH_BACK_STRING = "Push the puck back toward the robot to the goal"
LIBERO_N_TASKS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}
# The vendored checkout carries TWO local commits on top of k1000dai/MINERVA @64c3cc8, both touching only
# policies/tinyflow: 143e904 (fovea view, image_obs_steps, state_aux; docs/V6-FOVEA.md) and e49d711 (pretrained ViT
# vision backbone, three views; docs/V7-PRETRAINED.md). All of it is off by default, and a policy without those
# fields runs the original code (tests/test_v6_units.py::test_tinyflow_default_path_unchanged for the first,
# tests/test_v7_units.py::test_v6d_policy_unchanged_by_the_backbone_patch for the second).
# envs/ and scripts/lerobot_eval.py are untouched. Every eval_info.json also records the commit it ran with.
LEROBOT_FORK = ("k1000dai/MINERVA @64c3cc8 + local tinyflow-policy patches 143e904 (fovea view) and e49d711 (pretrained "
                "vision backbone), both off by default; a lerobot 0.6.1 fork; envs/ and scripts/lerobot_eval.py match upstream v0.6.1")


def vendor_head() -> str | None:
    """The commit the vendored lerobot checkout is actually at, recorded with every eval."""
    try:
        import subprocess

        import lerobot

        repo = Path(lerobot.__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=10)
        return (out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")) or None
    except Exception:
        return None


def libero_order(task: str, task_ids=None) -> list[tuple[str, int]]:
    """(suite, task_id) pairs for a comma-separated suite list; CPU-only, no env is built."""
    suites = [x.strip() for x in str(task).split(",") if x.strip()]
    return [(su, int(t)) for su in suites for t in (task_ids if task_ids is not None else range(LIBERO_N_TASKS[su]))]


def harness_info() -> dict:
    import importlib.metadata as md

    out = {"lerobot_fork": LEROBOT_FORK, "lerobot_fork_head": vendor_head()}
    for p in ("lerobot", "metaworld", "mujoco", "torch"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    return out
LIBERO_ASSETS_REV = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"


def ensure_libero() -> None:
    """LIBERO prompts with input() on first import when its config is missing, and downloads its
    422 MB of assets into ~/.cache (which a cache cleaner may evict). Keep both under $ROBOTICS_ROOT:
    config at $LIBERO_CONFIG_PATH, assets in data/libero-assets linked as the package's local
    assets dir (which LIBERO checks first)."""
    import importlib.util

    import yaml
    from huggingface_hub import snapshot_download

    from robotics.common import DATA, ROOT

    cfg_dir = Path(os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".libero")))
    pkg = Path(importlib.util.find_spec("libero").submodule_search_locations[0]) / "libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_dir / "config.yaml"
    if not cfg.exists():
        cfg.write_text(yaml.dump({"benchmark_root": str(pkg), "bddl_files": str(pkg / "bddl_files"),
                                  "init_states": str(pkg / "init_files"), "datasets": str(pkg.parent / "datasets"),
                                  "assets": str(pkg / "assets")}))
    assets = DATA / "libero-assets"
    if not (assets / ".complete").exists():
        snapshot_download("lerobot/libero-assets", repo_type="dataset", revision=LIBERO_ASSETS_REV, local_dir=assets)
        (assets / ".complete").write_text(LIBERO_ASSETS_REV)
    link = pkg / "assets"
    if not link.exists():
        link.symlink_to(assets)


def _load_policy_cfg(policy_path: Path, overrides: dict, device: str):
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    cfg.pretrained_path = Path(policy_path)
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    cfg.device = device
    return cfg


def evaluate(policy_path: Path | list[Path], env_type: str, task: str, n_episodes: int, batch_size: int, seed: int,
             out_dir: Path, overrides: dict | None = None, device: str = "cuda", env_kwargs: dict | None = None,
             run_dir: Path | None = None, role: str = "test", patched_pass: bool = True,
             rename_map: dict | None = None) -> dict:
    """`policy_path` is one exported policy, or a list of them: a seed ensemble (robotics/ensemble.py) that
    averages the members' unnormalized actions, each member with its own pre/post-processor. Everything
    else (envs, seeds, batch size, action-execution overrides, the rollout) is the same code path."""
    import torch
    from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import run_one
    from lerobot.utils.random_utils import set_seed

    ctl = Control(gpu_job=True)
    if env_type == "libero":
        ensure_libero()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = out_dir / "tasks"
    tasks_dir.mkdir(exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    ensemble_paths = [Path(p) for p in policy_path] if isinstance(policy_path, (list, tuple)) else None
    if ensemble_paths is not None:
        from robotics.ensemble import check_compatible

        member_cfgs = [_load_policy_cfg(p, overrides or {}, device) for p in ensemble_paths]
        check_compatible(member_cfgs)
        pcfg = member_cfgs[0]  # members agree on everything the env side and the patched pass read
    else:
        pcfg = _load_policy_cfg(policy_path, overrides or {}, device)
    kw = dict(env_kwargs or {})
    condition = None
    if env_type == "libero":
        # One (suite, task)'s envs at a time: building all 10 tasks x batch envs up front needs
        # ~15 GB of RAM (MINERVA README) and the unit's MemoryMax is 8 GB.
        order = libero_order(task, kw.get("task_ids"))
        env_cfg = make_env_config(env_type, task=order[0][0], **kw)
        envs = None

        def get_env(g, tid):
            c = make_env_config(env_type, task=g, **{**kw, "task_ids": [tid]})
            e = make_env(c, n_envs=batch_size, use_async_envs=False)
            return next(iter(next(iter(e.values())).values()))
    else:
        if env_type == "metaworld":
            import lerobot.envs.metaworld as mw

            condition = (f"stock lerobot v0.6.1 descriptions (push-back-v3 gets push-v3's string "
                         f"{mw.TASK_DESCRIPTIONS.get('push-back-v3')!r})")
        env_cfg = make_env_config(env_type, task=task, **kw)
        envs = make_env(env_cfg, n_envs=batch_size, use_async_envs=False)
        order = [(g, tid) for g, m in envs.items() for tid in sorted(m)]

        def get_env(g, tid):
            return envs[g][tid]
    # A published checkpoint can name its camera differently from the env (lerobot_eval --rename_map).
    rename_map = dict(rename_map or {})
    if ensemble_paths is not None:
        from robotics.ensemble import SeedEnsemble, identity

        members, pres, posts = [], [], []
        for mc in member_cfgs:
            m = make_policy(cfg=mc, env_cfg=env_cfg, rename_map=rename_map or None)
            m.eval()
            mpre, mpost = make_pre_post_processors(
                policy_cfg=mc, pretrained_path=mc.pretrained_path,
                preprocessor_overrides={"device_processor": {"device": str(mc.device)}, "rename_observations_processor": {"rename_map": rename_map}},
            )
            members.append(m)
            pres.append(mpre)
            posts.append(mpost)
        policy = SeedEnsemble(members, pres, posts)
        policy.eval()
        pre, post = identity, identity  # each member normalizes and unnormalizes for itself
    else:
        policy = make_policy(cfg=pcfg, env_cfg=env_cfg, rename_map=rename_map or None)
        policy.eval()
        pre, post = make_pre_post_processors(
            policy_cfg=pcfg, pretrained_path=pcfg.pretrained_path,
            preprocessor_overrides={"device_processor": {"device": str(pcfg.device)}, "rename_observations_processor": {"rename_map": rename_map}},
        )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pcfg)
    n_params = sum(p.numel() for p in policy.parameters())

    # stop/pause hook inside rollouts: called once per policy step
    orig_select = policy.select_action

    def select_action(batch, **kw_):
        ctl.boundary(phase="eval")
        return orig_select(batch, **kw_)

    policy.select_action = select_action

    def task_name_of(g, tid):
        if env_type == "metaworld":
            return __import__("lerobot.envs.metaworld", fromlist=["x"]).DIFFICULTY_TO_TASKS.get(g, [g])[tid]
        return f"{g}/{tid}"

    active = [0.0]

    def run_task(g, tid, env, f, label_group=None):
        set_seed(seed)
        t0 = time.monotonic()
        with torch.no_grad():
            _, _, m = run_one(g, tid, env, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                              preprocessor=pre, postprocessor=post, n_episodes=n_episodes,
                              max_episodes_rendered=0, videos_dir=None, return_episode_data=False, start_seed=seed)
        dt = time.monotonic() - t0
        active[0] += dt
        env.close()
        rec = {"group": label_group or g, "task_id": tid, "task": task_name_of(label_group or g, tid), "n": len(m["successes"]),
               "successes": [bool(x) for x in m["successes"]], "pc_success": 100.0 * float(np.mean(m["successes"])),
               "sum_rewards": [float(x) for x in m["sum_rewards"]], "wall_s": round(dt, 1)}
        atomic_write_json(f, rec)
        log("eval task", group=rec["group"], task_id=tid, task=rec["task"], pc=rec["pc_success"], wall_s=rec["wall_s"], role=role)

    def drop_env(g, tid):
        # Meta-World builds the envs of every task up front (50 tasks x batch). A closed env still holds
        # its MuJoCo model, data and render buffers until its last reference goes, so drop it once its
        # task is done or was already on disk. 2026-11-15: a resumed job (validation and test results
        # mostly on disk) sat at 6.4 GB anon against the unit MemoryHigh=6G and crawled at 26 s per step
        # in the patched pass until the hang watchdog killed it, twice.
        if envs is not None:
            try:
                envs[g][tid].close()
            except Exception:
                pass
            envs[g][tid] = None

    patched_note = None
    try:
        for g, tid in order:
            f = tasks_dir / f"{g}__{tid:02d}.json"
            if f.exists():
                drop_env(g, tid)
                continue
            run_task(g, tid, get_env(g, tid), f)
            drop_env(g, tid)
        gc.collect()
        if env_type == "metaworld" and patched_pass:
            import lerobot.envs.metaworld as mw

            t2i = getattr(pcfg, "task_to_index", None)
            pb = [(g, tid) for g, tid in order if task_name_of(g, tid) == "push-back-v3"]
            if pb and (t2i is None or PUSH_BACK_STRING in t2i):
                pdir = out_dir / "tasks_patched"
                pdir.mkdir(exist_ok=True)
                stock = mw.TASK_DESCRIPTIONS["push-back-v3"]
                for g, tid in pb:
                    f = pdir / f"{g}__{tid:02d}.json"
                    if f.exists():
                        continue
                    mw.TASK_DESCRIPTIONS["push-back-v3"] = PUSH_BACK_STRING  # read by MetaworldEnv.__init__
                    try:
                        e = make_env(make_env_config(env_type, task="push-back-v3", **kw), n_envs=batch_size, use_async_envs=False)
                        run_task("push-back-v3", 0, e["push-back-v3"][0], f, label_group=g)
                        # run_one labels by its own (group, id): store the record under the hard-group slot
                        rec = read_json(f)
                        rec.update({"group": g, "task_id": tid, "task": "push-back-v3"})
                        atomic_write_json(f, rec)
                    finally:
                        mw.TASK_DESCRIPTIONS["push-back-v3"] = stock
                patched_note = f"push-back-v3 re-run with the dataset string {PUSH_BACK_STRING!r}"
    except Yield:
        if run_dir is not None:
            gpu_hours_add(run_dir, active[0], "eval")
        raise
    if run_dir is not None:
        gpu_hours_add(run_dir, active[0], "eval")
    for e in (envs or {}).values():
        for x in e.values():
            try:
                x.close()
            except Exception:
                pass
    # the next evaluate() in this process (validation, then test) builds its own envs and policy
    envs = None
    policy.select_action = orig_select
    del policy, pre, post, env_pre, env_post
    gc.collect()
    torch.cuda.empty_cache()
    extra = {}
    if ensemble_paths is not None:
        from robotics.ensemble import COMBINE

        extra = {"ensemble": {"members": [str(p) for p in ensemble_paths], "combine": COMBINE,
                              "params_note": "params = sum of the members' parameters"}}
    return aggregate(out_dir, meta={**extra, "policy_path": ([str(p) for p in ensemble_paths] if ensemble_paths is not None else str(policy_path)),
                                     "env_type": env_type, "task": task, "role": role,
                                     "n_episodes_per_task": n_episodes, "batch_size": batch_size, "seed": seed,
                                     "seeds": f"{seed}..{seed + n_episodes - 1} per task (LeRobot start_seed; per-reset object/goal positions)",
                                     "overrides": overrides or {}, "params": n_params, "task_string_condition": condition,
                                     "patched_pass": patched_note, "set_seed_per_task": True, "harness": harness_info(),
                                     "mujoco": __import__("mujoco").__version__})


def _summ_recs(recs: list[dict]) -> dict:
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(r["group"], []).extend(r["successes"])
    per_group = {g: {"pc_success": 100.0 * float(np.mean(s)), "n_episodes": len(s)} for g, s in groups.items()}
    allsucc = [x for s in groups.values() for x in s]
    overall = 100.0 * float(np.mean(allsucc)) if allsucc else float("nan")
    tier = float(np.mean([v["pc_success"] for v in per_group.values()])) if per_group else float("nan")
    n = len(allsucc)
    p = overall / 100.0 if n else 0.0
    return {"per_group": per_group, "tier_average": tier,
            "overall": {"pc_success": overall, "n_episodes": n, "ci95_pts": 196.0 * float(np.sqrt(max(p * (1 - p), 1e-12) / max(n, 1)))}}


def aggregate(out_dir: Path, meta: dict) -> dict:
    recs = [read_json(p) for p in sorted((out_dir / "tasks").glob("*.json"))]
    info = {**meta, "per_task": [{k: r[k] for k in ("group", "task_id", "task", "pc_success", "n", "wall_s")} for r in recs],
            **_summ_recs(recs)}
    pdir = out_dir / "tasks_patched"
    patched = {(r["group"], r["task_id"]): r for r in (read_json(p) for p in sorted(pdir.glob("*.json")))} if pdir.exists() else {}
    if patched:
        rp = [patched.get((r["group"], r["task_id"]), r) for r in recs]
        ps = _summ_recs(rp)
        info["patched"] = {**ps, "description": PUSH_BACK_STRING,
                           "tasks": [{k: r[k] for k in ("group", "task_id", "task", "pc_success", "n")} for r in patched.values()],
                           "tier_delta_vs_stock": ps["tier_average"] - info["tier_average"]}
    info["eval_wall_s"] = float(sum(r["wall_s"] for r in recs) + sum(r["wall_s"] for r in patched.values()))
    info["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(out_dir / "eval_info.json", info)
    return info
