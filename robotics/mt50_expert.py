"""Generate extra Meta-World demos with the env's own scripted experts at RANDOMIZED positions.

Why: more demonstrations. lerobot/metaworld_mt50 has 50 demos per task, and LeRobot v0.6.1's
eval randomizes object and goal positions per reset seed, so 50 layouts per task is thin cover.
(A note here used to say the dataset had one fixed position per task, from a std-0 reading on
shard 0. The images contradict it: the start frames of all 2,500 episodes were compared on
2026-11-09 and objects and goals sit at different places from episode to episode.)
This job records the bundled Meta-World expert (MetaworldEnv.expert_policy, the same class
mapping LeRobot ships) through LeRobot's MetaworldEnv wrapper (corner2 camera, the same image
flip as eval), keeping successful episodes only, on seeds 200000+ (disjoint from eval seeds
1000-1009).

Labels follow the dataset's convention: the expert's raw action, unclipped (the dataset's xyz
actions reach about +-25; Meta-World clips xyz to [-1, 1] inside set_xyz_action, so the motion
is the same either way), and each episode ends on its first success frame, which is the one
frame with next_success set.

Runs trained with this data are a separate, disclosed track ("dataset + scripted demos"); they
are not compared one-to-one with entries trained on the dataset alone.

Output: data/mt50_144_expert/shards/<task>.{bin,npz} + meta.json, the same format as
mt50_convert.py, with episode_index >= 100000 and global index >= 10,000,000.

Execution-noise variant (2026-11-16, run(noise=...), its own store, seeds 300000+, episode_index
>= 200000, index >= 20,000,000). Why: the policies trained on clean demos fail by never correcting.
On reach-v3 validation seeds the hand passed within 2 to 7 cm of the goal on 5 of 7 failed episodes
and then drifted off; on handle-pull-side and push-back the gripper closed about 1 cm off the
object. Every clean demo is one straight approach that ends on its first success frame, so the
data never shows a hand that is slightly off and what to do about it. Here the hand is pushed off
course while the expert drives: each step executes the expert's clipped xyz command plus Gaussian
noise, and now and then a short constant shove; the LABEL stays the expert's own command for the
state it is in (DART, Laskey et al. 2017). Only episodes that still succeed are kept.

Recovery variant (2026-11-19, noise={"mix": [[weight, level], ...]}): each episode draws one noise
level, and a level may also open the gripper for a few steps now and then ("grip_p", "grip_len"), so
the data shows a dropped or half-held object being picked up again. Why: validation rollouts of the
v2aug policy (.tmp/diag/diag_fail.py) fail on the first slip and then idle or oscillate for the other
400 of the 500 allowed steps (handle-pull-side: the handle is pressed down 1 to 3 cm and never
approached again). The label is still the expert's own command. Precedent for noise-injected scripted
Meta-World data: RoboTron-Mani (500 demos per task, N(0, 0.1) on every action), listed as a standard
entry on Evo-SOTA.io.

Fovea sidecars (2026-11-19, fovea=True; docs/V6-FOVEA.md, robotics/fovea.py): next to shards/<task>.{npz,bin}
the store gets fovea/<task>.{npz,bin}: one 144x144 native-pixel JPEG per frame, cut from the 480x480 frame
around the projected end effector, plus training-only auxiliary targets (aux, aux_mask: where the objects
and the goal are relative to the hand, from the simulator's own state). fovea/fovea.json holds the
projection and is marked complete last. sidecar_only=True writes only the sidecars of an EXISTING store by
replaying its seeds, and refuses to write anything unless the replayed states, episode ids and frame
indices equal the stored ones bit for bit. shards/ of an existing store is never touched.

Slices (2026-11-19, only=[task names]): one run writes only those tasks of the store, and the store is
marked complete by whichever run finds every task's shard in place. Why: the queue admits a big-write job
against the disk pacing rule with its whole size, and the 6.5 GB recovery store in one piece would almost
never be admitted (it needs a 6-hour fall of free space under 2 GiB); five slices of about 1.3 GB each are.
`tasks` is different: it names the store's whole task set (the smoke store has two tasks).
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np

from robotics.common import DATA, Control, atomic_write_bytes, atomic_write_json, disk_free_gib, log, read_json

OUT = Path(os.environ.get("ROBOTICS_EXPERT_OUT", str(DATA / "mt50_144_expert")))  # override only for tests
SEED_BASE = 200000
PUSH_BACK_STRING = "Push the puck back toward the robot to the goal"


def _resize_jpeg(img: np.ndarray) -> bytes:
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image

    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
    y = TF.resize(x, [144, 144], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    u8 = y.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    b = io.BytesIO()
    Image.fromarray(u8).save(b, "JPEG", quality=95, subsampling=0)
    return b.getvalue()


def seeded_reset(inner, seed: int) -> np.ndarray:
    """Reset a Meta-World env the way LeRobot's MetaworldEnv.reset(seed) does (seed(seed), then reset(seed=seed)),
    without the render that builds its pixel observation. Returns the raw 39-D observation. Shared with the
    evaluation audits (mt50_audit.py), which must start episodes exactly as the evaluation does."""
    inner.seed(seed)
    raw, _ = inner.reset(seed=seed)
    return raw


def expert_action(env, raw) -> np.ndarray:
    """The scripted expert's own command for raw observation `raw`: float32 and unclipped (Meta-World clips xyz
    to [-1, 1] itself when it steps). `env` is LeRobot's MetaworldEnv, which carries the task's expert."""
    return np.asarray(env.expert_policy.get_action(raw), dtype=np.float32)


def _level(noise: dict, rng: np.random.Generator) -> dict:
    """The noise level for one episode: `noise` itself, or one entry of noise["mix"] drawn by weight."""
    mix = noise.get("mix")
    if not mix:
        return noise
    w = np.asarray([float(m[0]) for m in mix], dtype=np.float64)
    return mix[int(rng.choice(len(mix), p=w / w.sum()))][1]


def _disturb(a: np.ndarray, rng: np.random.Generator, noise: dict, st: dict) -> np.ndarray:
    """The command actually sent to the env for expert command `a`: clipped xyz + noise (+ a shove),
    and during a gripper burst the gripper forced open."""
    x = np.clip(a[:3].astype(np.float64), -1.0, 1.0) + rng.normal(0.0, float(noise.get("sigma", 0.0)), 3)
    if st["left"] > 0:
        x += st["vec"]
        st["left"] -= 1
    elif rng.random() < float(noise.get("shove_p", 0.0)):
        v = rng.normal(0.0, 1.0, 3)
        st["vec"] = v / (np.linalg.norm(v) + 1e-9) * float(noise.get("shove_mag", 0.0))
        st["left"] = int(noise.get("shove_len", 0))
    out = np.array(a, dtype=np.float32)
    out[:3] = np.clip(x, -1.0, 1.0)
    if float(noise.get("grip_p", 0.0)) > 0.0:
        if st.get("grip_left", 0) > 0:
            out[3] = -1.0
            st["grip_left"] -= 1
        elif rng.random() < float(noise["grip_p"]):
            st["grip_left"] = int(noise.get("grip_len", 0))
    return out


def _fovea_meta(out_dir: Path) -> dict | None:
    from robotics.fovea import SIDECAR_META

    return read_json(out_dir / "fovea" / SIDECAR_META)


def run(eps_per_task: int = 30, max_tries_factor: int = 3, out: str | None = None, seed_base: int = SEED_BASE,
        ep_base: int = 100000, index_base: int = 10_000_000, noise: dict | None = None,
        max_steps: int | None = None, fovea: bool = False, sidecar_only: bool = False,
        tasks: list[str] | None = None, only: list[str] | None = None, admit_check: bool = True) -> int | None:
    import lerobot.envs.metaworld as mw

    OUT = DATA / out if out else globals()["OUT"]  # noqa: N806 (shadows the default store on purpose)
    ctl = Control(gpu_job=True)
    base_meta = read_json(DATA / "mt50_144" / "meta.json")
    if not base_meta:
        raise FileNotFoundError("run convert_mt50 first (task map and stats come from the dataset)")
    tasks_map = base_meta["tasks"]
    names = sorted({t for ts in mw.DIFFICULTY_TO_TASKS.values() for t in ts})
    if os.environ.get("ROBOTICS_EXPERT_MAX_TASKS"):  # tests only
        names = names[: int(os.environ["ROBOTICS_EXPERT_MAX_TASKS"])]
    todo = list(enumerate(names))  # ti stays a task's rank among all tasks: seeds and ids do not move
    if tasks is not None:  # the store's whole task set
        todo = [(ti, n) for ti, n in todo if n in set(tasks)]
    universe = [n for _, n in todo]
    if only is not None:  # this run's slice of it
        unknown = sorted(set(only) - set(universe))
        if unknown:
            raise ValueError(f"only= names tasks the store does not have: {unknown}")
        todo = [(ti, n) for ti, n in todo if n in set(only)]
    if sidecar_only:
        if not fovea:
            raise ValueError("sidecar_only needs fovea=True")
        own = read_json(OUT / "meta.json") or {}
        if not own.get("complete"):
            raise FileNotFoundError(f"{OUT} is not a complete store: nothing to add sidecars to")
        # replay exactly what the store was generated with
        noise, max_steps = own.get("execution_noise"), own.get("max_steps")
        seed_base, eps_per_task = int(own.get("seed_base", seed_base)), int(own.get("eps_per_task", eps_per_task))
    (OUT / "shards").mkdir(parents=True, exist_ok=True)
    p_store = None
    if fovea:
        from robotics import fovea as fv

        (OUT / "fovea").mkdir(parents=True, exist_ok=True)
        p_store = (_fovea_meta(OUT) or {}).get("P")
    floor = float(os.environ.get("ROBOTICS_DOWNLOAD_FLOOR_GIB", "35"))
    for ti, name in todo:
        npz = OUT / "shards" / f"{name}.npz"
        side = OUT / "fovea" / f"{name}.npz"
        if sidecar_only:
            if side.exists():
                continue
            if not npz.exists():
                raise FileNotFoundError(f"{npz} missing: the store has no shard for {name}")
        elif npz.exists():
            continue
        if disk_free_gib("/") < floor:
            log("blocked: disk", free=disk_free_gib("/"))
            return 76
        from robotics.disk_budget import admit

        # ~26 MB per task at 30 clean episodes; disturbed episodes run about 1.5x longer, and a fovea
        # crop costs about as much as the frame itself
        est_gb = 0.03 * eps_per_task / 30 * (1.5 if noise else 1.0) * ((1.0 if sidecar_only else 2.0) if fovea else 1.0)
        # admit_check=False: a throwaway store of a few MB (the v6 smoke test); the disk floor above still holds
        if admit_check and not admit(est_gb, f"expert {name}"):
            return 76
        desc = PUSH_BACK_STRING if name == "push-back-v3" else mw.TASK_DESCRIPTIONS[name]
        task_index = tasks_map[desc]
        env = mw.MetaworldEnv(task=name, obs_type="pixels_agent_pos")
        env._ensure_env()
        inner = env._env
        p_env = None
        if fovea:
            p_env = fv.projection_from_env(inner)
            if p_store is None:
                p_store = [float(x) for x in p_env.reshape(-1)]
                if not (OUT / "fovea" / fv.SIDECAR_META).exists():
                    atomic_write_json(OUT / "fovea" / fv.SIDECAR_META, {"K": fv.K, "frame": fv.FRAME, "P": p_store, "complete": False})
            elif not fv.same_projection(p_store, p_env):
                raise RuntimeError(f"camera projection of {name} differs from the store's: {p_env.reshape(-1).tolist()} vs {p_store}")
        cols = {k: [] for k in ("state", "action", "episode_index", "frame_index", "timestamp", "next_success")}
        jpgs: list[bytes] = []
        fovs: list[bytes] = []
        auxs: list[np.ndarray] = []
        aux_masks: list[np.ndarray] = []
        kept = tries = 0
        while kept < eps_per_task and tries < eps_per_task * max_tries_factor:
            seed = seed_base + ti * 1000 + tries
            rng, shove = np.random.default_rng(seed), {"left": 0, "vec": np.zeros(3)}
            level = _level(noise, rng) if noise else None
            tries += 1
            raw = seeded_reset(inner, seed)
            ep = {"img": [], "state": [], "action": [], "fov": [], "aux": [], "aux_mask": []}
            ok = False
            # max_steps: give up on an attempt earlier than the env's 500 steps (a disturbed episode that has
            # not succeeded by then is dropped anyway, and every step of it is rendered)
            for t in range(int(max_steps or env._max_episode_steps)):
                ctl.boundary(phase="expert", task=name, kept=kept)
                img = np.flip(inner.render(), (0, 1))  # corner2 flip, as MetaworldEnv does for eval
                # raw, like the dataset's labels; the env clips xyz itself when it steps
                a = expert_action(env, raw)
                state = np.asarray(raw[:4], dtype=np.float32)
                if not sidecar_only:
                    ep["img"].append(_resize_jpeg(img))
                if fovea:
                    # centered on the stored (float32) state, the number the policy sees at evaluation
                    ep["fov"].append(fv.fovea_jpeg(img, p_env, state[:3]))
                    x, m = fv.aux_targets(raw[:3], raw[4:7], raw[11:14], getattr(inner, "_target_pos", None))
                    ep["aux"].append(x)
                    ep["aux_mask"].append(m)
                ep["state"].append(state)
                ep["action"].append(a)
                raw, _, done, trunc, info = inner.step(_disturb(a, rng, level, shove) if level else a)
                if info.get("success"):
                    ok = True
                    break
                if done or trunc:
                    break
            if not ok:
                continue
            n = len(ep["state"])
            epi = ep_base + ti * 1000 + kept
            jpgs.extend(ep["img"])
            fovs.extend(ep["fov"])
            auxs.extend(ep["aux"])
            aux_masks.extend(ep["aux_mask"])
            cols["state"].extend(ep["state"])
            cols["action"].extend(ep["action"])
            cols["episode_index"].extend([epi] * n)
            cols["frame_index"].extend(range(n))
            cols["timestamp"].extend(np.arange(n, dtype=np.float32) / 80.0)
            cols["next_success"].extend([False] * (n - 1) + [True])
            kept += 1
        env.close()
        n_frames = len(cols["state"])
        base_index = index_base + ti * 100_000
        index = base_index + np.arange(n_frames, dtype=np.int64)
        states = np.stack(cols["state"]).astype(np.float32)
        ep_ids = np.asarray(cols["episode_index"], dtype=np.int64)
        fr_ids = np.asarray(cols["frame_index"], dtype=np.int64)
        if sidecar_only:
            z = np.load(npz)
            same = (len(z["index"]) == n_frames and np.array_equal(z["state"], states) and np.array_equal(z["index"], index)
                    and np.array_equal(z["episode_index"], ep_ids) and np.array_equal(z["frame_index"], fr_ids))
            if not same:
                raise RuntimeError(f"replay of {name} does not reproduce the stored episodes (stored {len(z['index'])} frames, "
                                   f"replayed {n_frames}): no sidecar written")
        if fovea:
            foff = np.zeros(n_frames + 1, dtype=np.int64)
            foff[1:] = np.cumsum([len(j) for j in fovs])
            atomic_write_bytes(OUT / "fovea" / f"{name}.bin", b"".join(fovs))
            buf = io.BytesIO()
            np.savez(buf, offsets=foff, index=index, aux=np.stack(auxs).astype(np.float32), aux_mask=np.stack(aux_masks).astype(bool))
            if sidecar_only:
                atomic_write_bytes(side, buf.getvalue())  # the sidecar .npz is this mode's completion marker
                log("expert task fovea sidecar", task=name, frames=n_frames, fovea_mb=round(foff[-1] / 1e6, 2))
                continue
            atomic_write_bytes(side, buf.getvalue())  # before the shard's own .npz, which marks the task done
        offsets = np.zeros(len(jpgs) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(j) for j in jpgs])
        table = {
            "offsets": offsets,
            "state": states,
            "action": np.stack(cols["action"]).astype(np.float32),
            "episode_index": ep_ids,
            "frame_index": fr_ids,
            "index": index,
            "task_index": np.full(len(jpgs), task_index, dtype=np.int64),
            "task_id": np.full(len(jpgs), mw.TASK_NAME_TO_ID[name], dtype=np.int64),
            "timestamp": np.asarray(cols["timestamp"], dtype=np.float32),
            "next_success": np.asarray(cols["next_success"], dtype=bool),
        }
        atomic_write_bytes(OUT / "shards" / f"{name}.bin", b"".join(jpgs))
        buf = io.BytesIO()
        np.savez(buf, **table)
        atomic_write_bytes(npz, buf.getvalue())
        log("expert task", task=name, kept=kept, tries=tries, frames=len(jpgs),
            **({"fovea_mb": round(foff[-1] / 1e6, 2), "jpeg_mb": round(offsets[-1] / 1e6, 2)} if fovea else {}))
    if sidecar_only:
        _finish_fovea(OUT, p_store)  # marks complete only when every shard has its sidecar
        return None
    missing = [n for n in universe if not (OUT / "shards" / f"{n}.npz").exists()]
    if missing:  # a slice (only=...): the store is finished by the run that writes its last task
        log("expert store slice done", store=str(OUT), tasks_done=len(universe) - len(missing), tasks_missing=len(missing))
        return None
    if fovea:
        _finish_fovea(OUT, p_store)
    # episodes table for the sampler
    ep_i, ep_f, ep_t = [], [], []
    for npz in sorted((OUT / "shards").glob("*.npz")):
        z = np.load(npz)
        for e in np.unique(z["episode_index"]):
            m = z["episode_index"] == e
            ep_i.append(int(e))
            ep_f.append(int(z["index"][m].min()))
            ep_t.append(int(z["index"][m].max()) + 1)
    meta = {"source": "Meta-World scripted experts via lerobot MetaworldEnv, randomized positions",
            "seed_base": seed_base, "eps_per_task": eps_per_task, "image_size": 144, "jpeg_quality": 95,
            "execution_noise": noise, "max_steps": max_steps, "fovea_sidecar": bool(fovea), "labels": "the expert's own command for the state it is in (never the disturbed one)",
            "tasks": tasks_map, "stats": base_meta["stats"], "complete": True,
            "episodes": {"episode_index": ep_i, "from": ep_f, "to": ep_t}}
    atomic_write_json(OUT / "meta.json", meta)
    return None


def _finish_fovea(out_dir: Path, p_store) -> None:
    """Mark the store's fovea sidecars complete once every shard has one whose frame index matches."""
    from robotics import fovea as fv

    shards = sorted((out_dir / "shards").glob("*.npz"))
    n = 0
    for npz in shards:
        side = out_dir / "fovea" / npz.name
        if not side.exists():
            log("fovea sidecars incomplete", store=str(out_dir), missing=npz.stem)
            return
        z, f = np.load(npz), np.load(side)
        if not np.array_equal(z["index"], f["index"]) or len(f["offsets"]) != len(f["index"]) + 1:
            raise RuntimeError(f"fovea sidecar {side} does not match its shard")
        n += len(f["index"])
    if p_store is None or not shards:
        return
    atomic_write_json(out_dir / "fovea" / fv.SIDECAR_META, {
        "K": fv.K, "frame": fv.FRAME, "camera": fv.CAMERA, "P": [float(x) for x in p_store], "jpeg_quality": 95,
        "aux": "obj1 - hand, obj2 - hand, goal - hand (metres x 10); aux_mask marks which of the three groups exist",
        "n_frames": int(n), "complete": True})
    log("fovea sidecars complete", store=str(out_dir), frames=n)
