"""Two CPU-only audits of the Meta-World MT50 evaluation, run as queue jobs (run_job.py).

audit_init_overlap  Where do the evaluation's reset seeds put the objects and goals, and does any of those
                    layouts coincide with the start of a demonstration in the public dataset? Writes
                    runs/<job id>/audit.json.
eval_expert         What do Meta-World's own scripted policies (the demonstrator behind every demo used here)
                    score on the evaluation's reset seeds, under the evaluation's episode limits? Writes
                    runs/<job id>/eval/eval_info.json in the shape of a policy evaluation.

Both build each task's env the way evaluate.py does (LeRobot's MetaworldEnv with the gym kwargs of
make_env_config("metaworld")) and reset it with the calls of MetaworldEnv.reset(seed): seed(seed), then
reset(seed=seed) on the Meta-World env. They step that inner env directly, so nothing is rendered (the wrapper
renders a 480x480 frame for every observation it returns) and no GPU or GL context is needed.

Where the dataset's start layouts come from: the converter (mt50_convert.py) dropped the 39-D
observation.environment_state; the fovea sidecars (mt50_fovea_convert.py) kept it only as the state_aux
targets, (object 1, object 2, goal) - hand in metres x 10, float32, with a mask per group. A first frame's
positions are rebuilt here as observation.state[:3] + aux / 10 (float32 rounding: well under 0.01 mm).

Both jobs are cooperative (Control.boundary once per reset or episode: pause, stop, heartbeat), resumable (one
file per finished task) and bounded: a launch that has run for params.max_wall_s stops before its next task
and exits EXIT_BLOCKED, which the queue retries half an hour later from the finished tasks (every launch
finishes at least one task, so the job always ends).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from robotics.common import DATA, EXIT_BLOCKED, Control, atomic_write_json, log, read_json
from robotics.mt50_expert import expert_action, seeded_reset

GROUPS = ("obj1", "obj2", "goal")
# raw 39-D Meta-World observation: hand 0:3, gripper 3, first object 4:7 (quaternion 7:11), second object 11:14,
# the previous step's copy of those 18 numbers at 18:36, goal 36:39
OBS = {"hand": slice(0, 3), "obj1": slice(4, 7), "obj2": slice(11, 14), "goal": slice(36, 39)}
ALL_TASKS = "easy,medium,hard,very_hard"
EXPERT_TRACK = "scripted expert (privileged state; reference only)"
EXPERT_LOOP = (
    "Same resets and limits as the policy evaluation, different plumbing: (1) the expert reads the simulator's 39-D "
    "observation (object and goal positions), a policy reads a 480 px frame and the 4-D hand state; (2) the Meta-World "
    "env is stepped directly, one episode at a time on one env per task, with no LeRobot wrapper around the step (no "
    "rendering, no vector env, no batch of 5 envs taking every 5th seed; a seeded reset does not depend on what the "
    "env did before, checked by audit_init_overlap); (3) the expert's raw float32 command goes to the env, which clips "
    "xyz to [-1, 1] itself, with no pre/post-processor and no noise; (4) an episode ends at its first success or at the "
    "env's 500-step limit, and success is info['success'] at any step, as MetaworldEnv.step reports it; sum_rewards "
    "covers exactly the episode's steps (LeRobot's mask adds one step after the end); (5) no task string is involved, "
    "so there is no stock/patched push-back distinction."
)


def eval_task_order(task: str, difficulty_to_tasks: dict) -> list[tuple[str, int, str]]:
    """(group, task_id, task name) in the order evaluate.py runs them: the comma-separated groups in turn, each
    group's tasks in config order; a name that is not a difficulty group is a single task (as LeRobot treats it)."""
    out = []
    for g in [t.strip() for t in str(task).split(",") if t.strip()]:
        out += [(g, tid, name) for tid, name in enumerate(difficulty_to_tasks.get(g, [g]))]
    return out


def make_eval_env(name: str):
    """One task's env as the evaluation builds it, with the Meta-World env inside created (what the first reset
    does). Creating it renders nothing."""
    import lerobot.envs.metaworld as mw
    from lerobot.envs.factory import make_env_config

    env = mw.MetaworldEnv(task=name, **make_env_config("metaworld", task=name).gym_kwargs)
    env._ensure_env()
    return env


# ---------------------------------------------------------------------------------------
# positions
# ---------------------------------------------------------------------------------------
def obs_positions(obs: np.ndarray) -> dict:
    """(n, 39) raw observations -> {"hand": (n, 3), "obj1" | "obj2" | "goal": (n, 3) or None}. A group is None
    unless every row has it: Meta-World pads a missing second object, and a hidden goal, with zeros (the rule
    fovea.aux_targets masks by)."""
    obs = np.asarray(obs, dtype=np.float64).reshape(-1, 39)
    out = {"hand": obs[:, OBS["hand"]].copy()}
    for k in GROUPS:
        v = obs[:, OBS[k]]
        out[k] = v.copy() if len(v) and np.isfinite(v).all() and (v != 0.0).any(axis=1).all() else None
    return out


def dataset_first_frames(store: Path) -> dict[int, dict]:
    """The first frame of every episode of a converted store, by Meta-World task id: episode ids, the 4-D state,
    the action stored with it, and the object and goal positions rebuilt from the fovea sidecar (rows of NaN
    where the sidecar masks a group)."""
    from robotics.fovea import AUX_SCALE, SIDECAR_META

    if not (read_json(store / "fovea" / SIDECAR_META) or {}).get("complete"):
        raise FileNotFoundError(f"{store}/fovea is not complete: the start layouts are read from the fovea sidecars")
    rows: dict[int, dict] = {}
    for npz in sorted((store / "shards").glob("*.npz")):
        z, f = np.load(npz), np.load(store / "fovea" / npz.name)
        if not np.array_equal(z["index"], f["index"]):
            raise ValueError(f"{store}/fovea/{npz.name} does not cover the frames of its shard")
        for i in np.nonzero(z["frame_index"] == 0)[0]:
            d = rows.setdefault(int(z["task_id"][i]), {"episode": [], "state": [], "action": [], **{k: [] for k in GROUPS}})
            hand = z["state"][i, :3].astype(np.float64)
            d["episode"].append(int(z["episode_index"][i]))
            d["state"].append(z["state"][i].astype(np.float64))
            d["action"].append(z["action"][i].astype(np.float64))
            for j, k in enumerate(GROUPS):
                rel = f["aux"][i, 3 * j : 3 * j + 3].astype(np.float64) / AUX_SCALE
                d[k].append(hand + rel if f["aux_mask"][i, j] else np.full(3, np.nan))
    out = {}
    for t, d in rows.items():
        order = np.argsort(d["episode"])
        out[t] = {k: np.asarray(v)[order] for k, v in d.items()}
    return out


def span(points: np.ndarray) -> list[float]:
    """Per-axis extent (max - min) of (n, 3) positions, in metres."""
    return [round(float(x), 6) for x in (points.max(0) - points.min(0))]


def layout_overlap(ds: dict, ev: dict, seeds: list[int], tol: float) -> dict:
    """How close the evaluation's layouts come to the dataset's.

    ds[k]: (n_episodes, 3) dataset positions of group k (NaN rows where an episode has none), ds["episode"] their
    ids; ev[k]: (n_seeds, 3) or None. A layout is the positions of every group both sides have for all their
    rows, side by side; the distance between two layouts is the largest coordinate difference (L-infinity)."""
    groups = [k for k in GROUPS if ev.get(k) is not None and len(ds[k]) and np.isfinite(ds[k]).all()]
    out = {"compared": groups, "dataset_episodes": int(len(ds["episode"])), "seeds": len(seeds), "tolerance_m": tol}
    if not groups or not len(seeds):
        return {**out, "min_linf_m": None, "nn_linf_m": None, "within_tol": None, "within_tol_seeds": None, "nearest": None}
    d_all = np.concatenate([ds[k] for k in groups], axis=1)
    e_all = np.concatenate([ev[k] for k in groups], axis=1)
    dist = np.abs(d_all[:, None, :] - e_all[None, :, :]).max(-1)  # (episodes, seeds)
    nn = dist.min(0)  # each seed's nearest dataset episode
    i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return {**out, "min_linf_m": round(float(dist.min()), 6),
            "nn_linf_m": {"min": round(float(nn.min()), 6), "median": round(float(np.median(nn)), 6), "max": round(float(nn.max()), 6)},
            "within_tol": int((nn <= tol).sum()), "within_tol_seeds": [int(seeds[k]) for k in np.nonzero(nn <= tol)[0]],
            "nearest": {"seed": int(seeds[j]), "episode": int(ds["episode"][i])}}


def env_layouts(env, seeds: list[int], boundary=None) -> dict:
    """For each reset seed: the raw observation of the reset ("reset") and the one after the expert's first
    step ("step1"). A dataset whose rows hold the observation that FOLLOWS their action shows "step1" in its first
    frame (the objects have settled about a millimetre by then), so that is the like-for-like side to compare."""
    inner = env._env
    reset, step1 = [], []
    for s in seeds:
        if boundary is not None:
            boundary()
        raw = seeded_reset(inner, s)
        reset.append(np.array(raw, dtype=np.float64))
        step1.append(np.array(inner.step(expert_action(env, raw))[0], dtype=np.float64))
    return {"reset": np.stack(reset), "step1": np.stack(step1)}


def audit_task(env, name: str, group: str, first: dict | None, cfg: dict, boundary=None) -> dict:
    """One task's record of audit.json (see run_init_overlap)."""
    inner = env._env
    tol = float(cfg["tolerance_m"])
    rec: dict = {"task": name, "group": group, "config": cfg}
    obs0 = None
    for split in ("test", "validation"):
        s0, n = cfg["seeds"][split]
        seeds = list(range(int(s0), int(s0) + int(n)))
        lay = env_layouts(env, seeds, boundary)
        p_reset, p_step1 = obs_positions(lay["reset"]), obs_positions(lay["step1"])
        if obs0 is None and len(seeds):
            obs0 = (seeds[0], lay["reset"][0].copy())
            rec["env"] = {"groups": [k for k in GROUPS if p_reset[k] is not None],
                          "hand_reset": [round(float(x), 6) for x in p_reset["hand"][0]]}
        rec[split] = {"seeds": [seeds[0], seeds[-1]] if seeds else [], "n": len(seeds),
                      # where the reset itself puts things: does the task randomize over these seeds at all?
                      "span_m": {k: span(p_reset[k]) for k in GROUPS if p_reset[k] is not None},
                      "hand_reset_span_m": span(p_reset["hand"]) if seeds else None}
        if first is not None:
            rec[split]["vs_dataset"] = layout_overlap(first, p_step1, seeds, tol)  # like for like (see env_layouts)
            rec[split]["vs_dataset_reset_obs"] = layout_overlap(first, p_reset, seeds, tol)
    # the three numbers asked of every task, flat
    for split in ("test", "validation"):
        o = rec[split].get("vs_dataset") or {}
        rec[f"{split}_min_linf_m"], rec[f"{split}_within_tol"] = o.get("min_linf_m"), o.get("within_tol")
    rec["test_span_m"] = rec["test"]["span_m"]
    rec["randomizes_on_test_seeds"] = any(max(v) > 1e-6 for v in rec["test_span_m"].values())
    if first is not None:
        hand0 = np.asarray(rec["env"]["hand_reset"]) if obs0 is not None else None
        rec["dataset"] = {"episodes": int(len(first["episode"])),
                          "groups": [k for k in GROUPS if np.isfinite(first[k]).all()],
                          "span_m": {k: span(first[k]) for k in GROUPS if np.isfinite(first[k]).all()}}
        if hand0 is not None:
            off = np.abs(first["state"][:, :3] - hand0).max(1)
            rec["dataset"]["first_frame_hand_minus_reset_hand_linf_m"] = {"min": round(float(off.min()), 6), "max": round(float(off.max()), 6)}
            # Is a dataset first frame the reset observation, or the one after its own action? The hand's first
            # step depends on the command alone, so replay it: reset, send the episode's stored first action, and
            # compare the 4-D state that follows with the state the dataset stored beside that action.
            k = min(int(cfg.get("replay_first_steps", 5)), len(first["episode"]))
            diffs = []
            for e in range(k):
                if boundary is not None:
                    boundary()
                seeded_reset(inner, obs0[0])
                nxt = np.asarray(inner.step(first["action"][e].astype(np.float32))[0], dtype=np.float64)
                diffs.append(float(np.abs(nxt[:4] - first["state"][e]).max()))
            rec["dataset"]["first_step_replay"] = {"episodes": k, "max_abs_diff": round(max(diffs), 6) if diffs else None}
            rec["dataset"]["first_frame_is"] = (
                "the reset observation" if off.max() <= 1e-5 else
                "the observation after its own action (one step after the reset)" if diffs and max(diffs) <= 1e-4 else "neither (unexplained)")
    else:
        rec["dataset"] = None
    if obs0 is not None:  # a seeded reset must not depend on what the env did before
        again = np.asarray(seeded_reset(inner, obs0[0]), dtype=np.float64)
        rec["env"]["reset_repeat_max_abs_diff"] = float(np.abs(again - obs0[1]).max())
    return rec


def summarize(tasks: dict) -> dict:
    """The audit in a few numbers (tasks: name -> audit_task record)."""
    have = {n: r for n, r in tasks.items() if r.get("test_min_linf_m") is not None}
    closest = min(have, key=lambda n: have[n]["test_min_linf_m"]) if have else None
    first_is: dict[str, int] = {}
    for r in tasks.values():
        w = (r.get("dataset") or {}).get("first_frame_is")
        if w:
            first_is[w] = first_is.get(w, 0) + 1
    return {
        "tasks": len(tasks),
        "test_seeds_within_tol": sum(r.get("test_within_tol") or 0 for r in tasks.values()),
        "test_seeds_total": sum(r["test"]["n"] for r in tasks.values()),
        "validation_seeds_within_tol": sum(r.get("validation_within_tol") or 0 for r in tasks.values()),
        "validation_seeds_total": sum(r["validation"]["n"] for r in tasks.values()),
        "tasks_with_a_test_seed_within_tol": sorted(n for n, r in tasks.items() if r.get("test_within_tol")),
        "tasks_with_a_validation_seed_within_tol": sorted(n for n, r in tasks.items() if r.get("validation_within_tol")),
        "closest_test_layout": {"task": closest, "min_linf_m": have[closest]["test_min_linf_m"]} if closest else None,
        "tasks_not_randomized_on_test_seeds": sorted(n for n, r in tasks.items() if not r["randomizes_on_test_seeds"]),
        "tasks_without_dataset_episodes": sorted(n for n, r in tasks.items() if r.get("dataset") is None),
        "tasks_where_a_repeated_reset_differs": sorted(n for n, r in tasks.items() if (r.get("env") or {}).get("reset_repeat_max_abs_diff")),
        "dataset_first_frame_is": first_is,
    }


def run_init_overlap(job: dict, rd: Path) -> dict | int:
    """The audit_init_overlap job. params (all optional): store ("mt50_144"), task (the four difficulty groups),
    test_seed / test_n (1000 / 50), val_seed / val_n (500000 / 30), tol_m (0.001), replay_first_steps (5),
    max_wall_s (1800). Returns audit.json's content, or EXIT_BLOCKED when the wall limit ended this launch.

    audit.json, per task: test_min_linf_m and validation_min_linf_m (smallest L-infinity distance between any
    dataset start layout and any seed's), test_within_tol and validation_within_tol (seeds whose layout is
    within tol_m of some dataset episode's), test_span_m (per-axis extent of each object's and the goal's reset
    position over the test seeds), and the detail behind them under "test", "validation", "dataset", "env"."""
    import lerobot.envs.metaworld as mw

    from robotics.evaluate import harness_info

    p = job.get("params") or {}
    store = p.get("store", "mt50_144")
    cfg = {"store": store, "tolerance_m": float(p.get("tol_m", 0.001)), "replay_first_steps": int(p.get("replay_first_steps", 5)),
           "seeds": {"test": [int(p.get("test_seed", 1000)), int(p.get("test_n", 50))],
                     "validation": [int(p.get("val_seed", 500000)), int(p.get("val_n", 30))]}}
    max_wall_s = float(p.get("max_wall_s", 1800))
    ctl = Control(gpu_job=False)
    t0 = time.monotonic()
    tdir = rd / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    first = dataset_first_frames(DATA / store)
    order = eval_task_order(p.get("task", ALL_TASKS), mw.DIFFICULTY_TO_TASKS)
    ran = 0
    for g, _, name in order:
        f = tdir / f"{name}.json"
        if (read_json(f) or {}).get("config") == cfg:
            continue
        if ran and time.monotonic() - t0 > max_wall_s:  # (every launch finishes at least one task)
            log("audit paused at its wall limit", max_wall_s=max_wall_s, tasks_done=len(list(tdir.glob("*.json"))), tasks=len(order))
            return EXIT_BLOCKED
        t1 = time.monotonic()
        env = make_eval_env(name)
        try:
            rec = audit_task(env, name, g, first.get(int(mw.TASK_NAME_TO_ID[name])), cfg,
                             boundary=lambda name=name: ctl.boundary(phase="audit_init_overlap", task=name))
        finally:
            env.close()
        rec["wall_s"] = round(time.monotonic() - t1, 1)
        atomic_write_json(f, rec)
        ran += 1
        log("audit task", task=name, test_min_linf_m=rec["test_min_linf_m"], test_within_tol=rec["test_within_tol"],
            validation_within_tol=rec["validation_within_tol"], wall_s=rec["wall_s"])
    tasks = {name: read_json(tdir / f"{name}.json") for _, _, name in order}
    out = {
        "id": job["id"], "kind": "audit_init_overlap", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": cfg,
        "how": {
            "env": "LeRobot MetaworldEnv built with make_env_config('metaworld').gym_kwargs; per seed the calls of "
                   "MetaworldEnv.reset(seed): seed(seed), reset(seed=seed) on the Meta-World env; nothing rendered",
            "env_positions": "raw observation: object 1 = obs[4:7], object 2 = obs[11:14], goal = obs[36:39] (a group of zeros is absent)",
            "dataset_positions": "first frame of each episode: observation.state[:3] + fovea sidecar aux / 10 (the converter kept "
                                 "observation.environment_state only as these hand-relative float32 positions)",
            "distance": "L-infinity over the concatenated positions of the groups both sides have",
            "vs_dataset": "the env one expert step after the reset against the dataset's first frame (like for like when the dataset "
                          "stores the observation that follows each action; see dataset.first_frame_is)",
            "vs_dataset_reset_obs": "the env's reset observation against the dataset's first frame",
            "span_m": "per-axis max - min of the reset positions over the seeds",
        },
        "harness": harness_info(), "summary": summarize(tasks), "tasks": tasks,
    }
    atomic_write_json(rd / "audit.json", out)
    log("audit finished", **{k: v for k, v in out["summary"].items() if not isinstance(v, (list, dict))})
    return out


# ---------------------------------------------------------------------------------------
# the scripted expert on evaluation seeds
# ---------------------------------------------------------------------------------------
def expert_episode(env, seed: int) -> dict:
    """One evaluation episode driven by the task's scripted expert with no noise: the evaluation's seeded reset,
    then the expert's own command for every observation (mt50_expert.expert_action, as the demo generator sends
    it) until the first success, the env's own end, or the evaluation's limit of env._max_episode_steps steps."""
    inner = env._env
    raw = seeded_reset(inner, seed)
    ok, total, steps = False, 0.0, 0
    for _ in range(int(env._max_episode_steps)):
        raw, reward, done, truncated, info = inner.step(expert_action(env, raw))
        steps += 1
        total += float(reward)
        if bool(info.get("success", 0)):  # MetaworldEnv.step: terminated = done or is_success
            ok = True
            break
        if done or truncated:
            break
    return {"seed": int(seed), "success": ok, "steps": steps, "sum_reward": total}


def run_eval_expert(job: dict, rd: Path) -> dict | int:
    """The eval_expert job. params (all optional): seed (1000), n_episodes (50), task (the four difficulty
    groups), role ("test"), max_wall_s (3600). Returns eval_info.json's content (evaluate.aggregate: per_task,
    per_group, tier_average, overall, n_episodes_per_task, seed), or EXIT_BLOCKED at the wall limit."""
    import lerobot.envs.metaworld as mw

    from robotics.evaluate import aggregate, harness_info

    p = job.get("params") or {}
    seed, n, task = int(p.get("seed", 1000)), int(p.get("n_episodes", 50)), p.get("task", ALL_TASKS)
    cfg = {"seed": seed, "n_episodes": n}
    max_wall_s = float(p.get("max_wall_s", 3600))
    ctl = Control(gpu_job=False)
    t0 = time.monotonic()
    out = rd / "eval"
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    order = eval_task_order(task, mw.DIFFICULTY_TO_TASKS)
    ran = 0
    for g, tid, name in order:
        f = out / "tasks" / f"{g}__{tid:02d}.json"
        if (read_json(f) or {}).get("config") == cfg:
            continue
        if ran and time.monotonic() - t0 > max_wall_s:  # (every launch finishes at least one task)
            log("expert eval paused at its wall limit", max_wall_s=max_wall_s, tasks_done=len(list((out / "tasks").glob("*.json"))), tasks=len(order))
            return EXIT_BLOCKED
        t1 = time.monotonic()
        env = make_eval_env(name)
        eps = []
        try:
            for s in range(seed, seed + n):
                ctl.boundary(phase="eval_expert", task=name, episode=len(eps))
                eps.append(expert_episode(env, s))
        finally:
            env.close()
        rec = {"group": g, "task_id": tid, "task": name, "n": len(eps), "successes": [e["success"] for e in eps],
               "pc_success": 100.0 * float(np.mean([e["success"] for e in eps])), "sum_rewards": [e["sum_reward"] for e in eps],
               "steps": [e["steps"] for e in eps], "seeds": [seed, seed + n - 1], "wall_s": round(time.monotonic() - t1, 1), "config": cfg}
        atomic_write_json(f, rec)
        ran += 1
        log("expert eval task", group=g, task_id=tid, task=name, pc=rec["pc_success"], wall_s=rec["wall_s"])
    return aggregate(out, meta={
        "policy": "Meta-World scripted expert (lerobot.envs.metaworld TASK_POLICY_MAPPING), no noise", "policy_path": None,
        "env_type": "metaworld", "task": task, "role": p.get("role", "test"), "n_episodes_per_task": n, "batch_size": 1, "seed": seed,
        "seeds": f"{seed}..{seed + n - 1} per task (the calls of LeRobot's MetaworldEnv.reset(seed); nothing rendered)",
        "overrides": None, "params": None, "task_string_condition": None, "patched_pass": None, "loop": EXPERT_LOOP,
        "harness": harness_info(), "mujoco": __import__("mujoco").__version__})
