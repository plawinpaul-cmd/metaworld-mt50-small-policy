"""Fovea sidecars for the converted lerobot/metaworld_mt50 store (docs/V6-FOVEA.md).

The 144x144 store kept no full-resolution frames, so this job streams the dataset again, one parquet
shard at a time (the same pinned revision as mt50_convert.py; each raw shard is deleted after use), and
writes next to data/mt50_144/shards/<stem>.{npz,bin}:
  data/mt50_144/fovea/<stem>.bin   one 144x144 native-pixel JPEG per frame (quality 95, 4:4:4), cut from
                                   the 480x480 frame around the projected end effector (robotics/fovea.py)
  data/mt50_144/fovea/<stem>.npz   offsets, index (must equal the shard's), aux (n, 9), aux_mask (n, 3)
  data/mt50_144/fovea/fovea.json   the projection; "complete": true is written last
The existing store is only read: a shard's frame indices and states must match the stream bit for bit.

Auxiliary targets (training only) come from the dataset's privileged observation.environment_state
(39-D Meta-World observation: hand 0:3, first object 4:7, second object 11:14, goal 36:39, which
Meta-World zeroes when the goal is hidden). A group that is all zeros is masked. If the column is
missing, or its hand position disagrees with observation.state, every group of that shard is masked.

Resumable: a shard whose sidecar .npz exists is skipped. The disk floor, the new-block budget and the
pacing rule are checked before every download, like the first conversion.
"""
from __future__ import annotations

import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robotics import fovea as fv  # noqa: E402
from robotics.common import (  # noqa: E402
    DATA,
    EXIT_BLOCKED,
    Control,
    Yield,
    atomic_write_bytes,
    atomic_write_json,
    disk_free_gib,
    log,
    read_json,
)
from robotics.mt50_convert import RAW, REPO, REVISION, SHARD_TRANSIENT_GB, BlockedDisk, _init_worker  # noqa: E402

OUT = DATA / "mt50_144"
FOV = OUT / "fovea"
ENV_STATE = "observation.environment_state"
DEBUG_DIR = DATA.parent / ".tmp" / "diag" / "v6-smoke"


def _crop_one(job: tuple[bytes, int, int]) -> bytes:
    from PIL import Image

    png, cu, cv = job
    arr = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    if arr.shape[0] != fv.FRAME or arr.shape[1] != fv.FRAME:
        raise ValueError(f"frame is {arr.shape[:2]}, expected {fv.FRAME}x{fv.FRAME}")
    return fv.jpeg(fv.crop_u8(arr, cu, cv, fv.K))


def aux_from_env_state(env_state: np.ndarray | None, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """(n, 9) targets, (n, 3) mask and a one-word verdict for a shard."""
    n = len(state)
    aux = np.zeros((n, fv.AUX_DIM), dtype=np.float32)
    mask = np.zeros((n, 3), dtype=bool)
    if env_state is None:
        return aux, mask, "no-column"
    es = np.asarray(env_state, dtype=np.float64)
    if es.ndim != 2 or es.shape[1] < 39 or len(es) != n:
        return aux, mask, f"bad-shape{tuple(es.shape)}"
    if not np.allclose(es[:, :3], state[:, :3].astype(np.float64), atol=1e-4):
        return aux, mask, "hand-mismatch"
    for i in range(n):
        aux[i], mask[i] = fv.aux_targets(es[i, 0:3], es[i, 4:7], es[i, 11:14], es[i, 36:39])
    return aux, mask, "ok"


def camera_projection() -> list[float]:
    """P from the eval env itself (no rendering: only the model and one forward pass)."""
    import lerobot.envs.metaworld as mw

    env = mw.MetaworldEnv(task="reach-v3", obs_type="pixels_agent_pos")
    env._ensure_env()
    p = fv.projection_from_env(env._env)
    env.close()
    return [float(x) for x in p.reshape(-1)]


def convert_shard(rel: str, pool, ctl: Control, p_mat: list[float], debug_dir: Path | None = None) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    name = Path(rel).stem
    side = FOV / f"{name}.npz"
    if side.exists():
        return {"shard": name, "skipped": True}
    main_p = OUT / "shards" / f"{name}.npz"
    if not main_p.exists():
        raise FileNotFoundError(f"{main_p} missing: the converted store has no shard {name}")
    main = np.load(main_p)
    floor = float(os.environ.get("ROBOTICS_DOWNLOAD_FLOOR_GIB", "35"))
    free = disk_free_gib("/")
    if free < floor:
        raise BlockedDisk(f"free {free:.1f} GiB < floor {floor} GiB")
    from robotics.disk_budget import admit

    if not admit(SHARD_TRANSIENT_GB, f"mt50 fovea shard {name}"):
        raise BlockedDisk("disk budget / download pacing")
    t0 = time.time()
    local = Path(hf_hub_download(REPO, rel, repo_type="dataset", revision=REVISION, local_dir=RAW))
    t_dl = time.time() - t0
    have = set(pq.read_schema(local).names)
    cols = ["observation.image", "observation.state", "index"] + ([ENV_STATE] if ENV_STATE in have else [])
    df = pd.read_parquet(local, columns=cols)
    index = df["index"].to_numpy(np.int64)
    state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    if not np.array_equal(index, main["index"]) or not np.array_equal(state, main["state"]):
        raise RuntimeError(f"shard {name}: the stream does not match the converted store (index or state differs)")
    uv = fv.project(np.asarray(p_mat).reshape(3, 4), state[:, :3].astype(np.float64))
    cu = np.floor(uv[:, 0] + 0.5).astype(np.int64)
    cv = np.floor(uv[:, 1] + 0.5).astype(np.int64)
    aux, mask, verdict = aux_from_env_state(np.stack(df[ENV_STATE].to_numpy()) if ENV_STATE in have else None, state)
    pngs = [x["bytes"] for x in df["observation.image"]]
    if debug_dir is not None:  # for a human: is the window on the gripper in the DATASET's frames too?
        from PIL import Image

        for i in np.linspace(0, len(pngs) - 1, 4).astype(int):
            arr = np.asarray(Image.open(io.BytesIO(pngs[i])).convert("RGB"))
            fv.debug_pair_png(arr, fv.crop_u8(arr, int(cu[i]), int(cv[i])), int(cu[i]), int(cv[i]),
                              debug_dir / f"dataset-{name}-frame{int(index[i])}.png")
    jobs = list(zip(pngs, cu.tolist(), cv.tolist()))
    jpgs: list[bytes] = []
    for i in range(0, len(jobs), 64):  # chunks so a stop request is honoured within ~1 s
        ctl.boundary(phase="fovea", shard=name)
        jpgs.extend(pool.map(_crop_one, jobs[i : i + 64], timeout=600))
    offsets = np.zeros(len(jpgs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(j) for j in jpgs])
    atomic_write_bytes(FOV / f"{name}.bin", b"".join(jpgs))
    buf = io.BytesIO()
    np.savez(buf, offsets=offsets, index=index, aux=aux, aux_mask=mask)
    atomic_write_bytes(side, buf.getvalue())  # the sidecar .npz is the completion marker, written last
    local.unlink(missing_ok=True)
    inside = float(np.mean((cu >= 0) & (cu < fv.FRAME) & (cv >= 0) & (cv < fv.FRAME)))
    return {"shard": name, "frames": len(jpgs), "fovea_mb": round(offsets[-1] / 1e6, 2), "aux": verdict,
            "aux_groups": [round(float(mask[:, j].mean()), 3) for j in range(3)], "center_in_frame": round(inside, 4),
            "dl_s": round(t_dl, 1), "total_s": round(time.time() - t0, 1)}


def finalize(p_mat: list[float]) -> dict:
    meta = read_json(OUT / "meta.json") or {}
    n, aux_frames = 0, np.zeros(3)
    for npz in sorted((OUT / "shards").glob("*.npz")):
        side = FOV / npz.name
        if not side.exists():
            raise RuntimeError(f"fovea sidecar missing for {npz.stem}")
        f = np.load(side)
        if not np.array_equal(f["index"], np.load(npz)["index"]):
            raise RuntimeError(f"fovea sidecar {side} does not match its shard")
        n += len(f["index"])
        aux_frames += f["aux_mask"].sum(0)
    if n != int(meta.get("n_frames", -1)):
        raise RuntimeError(f"fovea sidecars cover {n} frames, the store has {meta.get('n_frames')}")
    out = {"K": fv.K, "frame": fv.FRAME, "camera": fv.CAMERA, "P": p_mat, "jpeg_quality": 95,
           "aux": "obj1 - hand, obj2 - hand, goal - hand (metres x 10); aux_mask marks which of the three groups exist",
           "aux_frames": {"obj1": int(aux_frames[0]), "obj2": int(aux_frames[1]), "goal": int(aux_frames[2])},
           "repo": REPO, "revision": REVISION, "n_frames": int(n), "complete": True}
    atomic_write_json(FOV / fv.SIDECAR_META, out)
    return out


def run(max_shards: int | None = None) -> int | None:
    ctl = Control(gpu_job=False)
    meta = read_json(OUT / "meta.json")
    if not meta or not meta.get("complete"):
        raise FileNotFoundError("data/mt50_144 is not a complete store: run convert_mt50 first")
    fm = read_json(FOV / fv.SIDECAR_META) or {}
    if fm.get("complete"):
        log("mt50 fovea sidecars already complete", n_frames=fm.get("n_frames"))
        return None
    FOV.mkdir(parents=True, exist_ok=True)
    p_mat = camera_projection()
    if fm.get("P") and not fv.same_projection(fm["P"], p_mat):
        raise RuntimeError("the camera projection changed since this job started writing sidecars")
    for other in sorted(DATA.glob("*/fovea/" + fv.SIDECAR_META)):  # every store must share one camera
        op = (read_json(other) or {}).get("P")
        if op and not fv.same_projection(op, p_mat):
            raise RuntimeError(f"{other} was cut with a different camera projection")
    if not fm:
        atomic_write_json(FOV / fv.SIDECAR_META, {"K": fv.K, "frame": fv.FRAME, "P": p_mat, "complete": False})
    shards = read_json(OUT / "shard_list.json")
    if not shards:
        raise FileNotFoundError("data/mt50_144/shard_list.json missing")
    todo = [s for s in shards if not (FOV / f"{Path(s).stem}.npz").exists()]
    log("mt50 fovea conversion", total=len(shards), todo=len(todo))
    nw = int(os.environ.get("ROBOTICS_CONVERT_WORKERS", "3"))
    done = 0
    with ProcessPoolExecutor(max_workers=nw, mp_context=get_context("fork"), initializer=_init_worker) as pool:
        for rel in todo:
            if max_shards is not None and done >= max_shards:
                return None
            try:
                info = convert_shard(rel, pool, ctl, p_mat, debug_dir=(DEBUG_DIR if done == 0 else None))
            except BlockedDisk as e:
                log("blocked", reason=str(e))
                return EXIT_BLOCKED
            log("fovea shard", **info)
            done += 1
    out = finalize(p_mat)
    log("mt50 fovea conversion finished", n_frames=out["n_frames"], aux_frames=out["aux_frames"])
    import shutil

    shutil.rmtree(RAW, ignore_errors=True)  # the HF download cache of the streamed shards
    return None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int, default=None)
    a = ap.parse_args()
    try:
        rc = run(a.max_shards)
    except Yield as e:
        log("yield", reason=str(e))
        sys.exit(75)
    sys.exit(0 if rc is None else rc)
