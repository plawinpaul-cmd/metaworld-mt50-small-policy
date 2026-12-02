"""Stream-convert lerobot/metaworld_mt50 (45.9 GB of 480x480 PNG in parquet) to a compact
144x144 JPEG store, one parquet shard at a time, deleting each raw shard after conversion.

Output: data/mt50_144/shards/file-XXX.{bin,npz} + data/mt50_144/meta.json.
  .bin  concatenated JPEG bytes (quality 95, 4:4:4), memory-mapped at train time
  .npz  per-frame table: offsets, state, action, episode_index, frame_index, index,
        task_index, task_id, timestamp, next_success
The 39-D privileged observation.environment_state is dropped (not available at eval).

Resize: torchvision bilinear + antialias to 144x144 on float [0,1] images, the same op the
tinyflow encoder applies to 480x480 env frames at eval (Resize then CenterCrop 128), so the
offline resize matches eval up to uint8 rounding and JPEG error (MAE 1.17/255 measured).

Resumable: a shard whose .npz exists is skipped. Before every download the free disk must be
>= ROBOTICS_DOWNLOAD_FLOOR_GIB (default 35, the audit's floor); otherwise exit EXIT_BLOCKED.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robotics.common import (  # noqa: E402
    DATA,
    EXIT_BLOCKED,
    Control,
    Yield,
    atomic_write_bytes,
    atomic_write_json,
    disk_free_gib,
    ignore_stop_signals,
    log,
    read_json,
)

REPO = "lerobot/metaworld_mt50"
REVISION = os.environ.get("MT50_REVISION", "b46a1c185a2368660650a82ac5a5083a56722f48")
SHARD_TRANSIENT_GB = 0.11  # one raw parquet shard (~100 MB, deleted after conversion) + its ~4.4 MB output
RAW = DATA / "mt50_raw"
OUT = DATA / "mt50_144"
SIZE = 144
JPEG_Q = 95


def _init_worker():
    import torch

    ignore_stop_signals()  # a cgroup-wide TERM stops the main process, which then ends the pool
    torch.set_num_threads(1)


def _convert_one(png: bytes) -> bytes:
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image

    arr = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
    y = TF.resize(x, [SIZE, SIZE], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    u8 = y.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    b = io.BytesIO()
    Image.fromarray(u8).save(b, "JPEG", quality=JPEG_Q, subsampling=0)
    return b.getvalue()


def list_shards() -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    return sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))


def fetch_meta() -> dict:
    from huggingface_hub import hf_hub_download
    import pandas as pd

    for f in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet"):
        hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=RAW)
    tasks = pd.read_parquet(RAW / "meta/tasks.parquet")
    eps = pd.read_parquet(RAW / "meta/episodes/chunk-000/file-000.parquet")
    stats = json.loads((RAW / "meta/stats.json").read_text())
    keep = {k: v for k, v in stats.items() if k in ("observation.image", "observation.state", "action")}
    return {
        "repo": REPO,
        "revision": REVISION,
        "image_size": SIZE,
        "jpeg_quality": JPEG_Q,
        "fps": 80,
        "tasks": {str(name): int(row.task_index) for name, row in tasks.iterrows()},
        "episodes": {
            "episode_index": eps["episode_index"].astype(int).tolist(),
            "from": eps["dataset_from_index"].astype(int).tolist(),
            "to": eps["dataset_to_index"].astype(int).tolist(),
        },
        "stats": keep,
    }


def convert_shard(rel: str, pool, ctl: Control) -> dict:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    name = Path(rel).stem
    npz = OUT / "shards" / f"{name}.npz"
    if npz.exists():
        return {"shard": name, "skipped": True}
    floor = float(os.environ.get("ROBOTICS_DOWNLOAD_FLOOR_GIB", "35"))
    free = disk_free_gib("/")
    if free < floor:
        raise BlockedDisk(f"free {free:.1f} GiB < floor {floor} GiB")
    from robotics.disk_budget import admit

    if not admit(SHARD_TRANSIENT_GB, f"mt50 shard {name}"):  # disk_budget.py (a no-op in this release)
        raise BlockedDisk("disk budget / download pacing")
    t0 = time.time()
    local = Path(hf_hub_download(REPO, rel, repo_type="dataset", revision=REVISION, local_dir=RAW))
    t_dl = time.time() - t0
    cols = ["observation.image", "observation.state", "action", "episode_index", "frame_index", "index",
            "task_index", "task_id", "timestamp", "next.success"]
    df = pd.read_parquet(local, columns=cols)
    pngs = [x["bytes"] for x in df["observation.image"]]
    jpgs = []
    for i in range(0, len(pngs), 64):  # chunks so a stop request is honoured within ~1 s
        ctl.boundary(phase="convert", shard=name)
        # ProcessPoolExecutor raises BrokenProcessPool when a worker dies (a memory guard's SIGKILL);
        # multiprocessing.Pool.map would wait forever for the lost task.
        jpgs.extend(pool.map(_convert_one, pngs[i : i + 64], timeout=600))
    offsets = np.zeros(len(jpgs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(j) for j in jpgs])
    atomic_write_bytes(OUT / "shards" / f"{name}.bin", b"".join(jpgs))
    table = {
        "offsets": offsets,
        "state": np.stack(df["observation.state"].to_numpy()).astype(np.float32),
        "action": np.stack(df["action"].to_numpy()).astype(np.float32),
        "episode_index": df["episode_index"].to_numpy(np.int64),
        "frame_index": df["frame_index"].to_numpy(np.int64),
        "index": df["index"].to_numpy(np.int64),
        "task_index": df["task_index"].to_numpy(np.int64),
        "task_id": np.asarray(df["task_id"].to_numpy(), dtype=np.int64).reshape(-1),
        "timestamp": df["timestamp"].to_numpy(np.float32),
        "next_success": np.asarray(df["next.success"].to_numpy(), dtype=bool).reshape(-1),
    }
    buf = io.BytesIO()
    np.savez(buf, **table)
    atomic_write_bytes(npz, buf.getvalue())  # the .npz is the completion marker, written last
    local.unlink(missing_ok=True)
    return {"shard": name, "frames": len(jpgs), "jpeg_mb": offsets[-1] / 1e6, "dl_s": round(t_dl, 1),
            "total_s": round(time.time() - t0, 1)}


class BlockedDisk(Exception):
    pass


def finalize(meta: dict) -> dict:
    """Check that the shards cover every frame exactly once and record task-id mapping."""
    idx, task_pairs = [], set()
    for npz in sorted((OUT / "shards").glob("*.npz")):
        z = np.load(npz)
        idx.append(z["index"])
        task_pairs |= set(zip(z["task_index"].tolist(), z["task_id"].tolist()))
    allidx = np.sort(np.concatenate(idx))
    n = int(meta["episodes"]["to"][-1])
    ok = len(allidx) == n and np.array_equal(allidx, np.arange(n))
    meta["n_frames"] = int(len(allidx))
    meta["complete"] = bool(ok)
    meta["task_index_to_task_id"] = {int(a): int(b) for a, b in sorted(task_pairs)}
    return meta


def run(max_shards: int | None = None) -> int | None:
    ctl = Control(gpu_job=False)
    OUT.joinpath("shards").mkdir(parents=True, exist_ok=True)
    meta_p = OUT / "meta.json"
    meta = read_json(meta_p)
    if not meta:
        meta = fetch_meta()
        atomic_write_json(meta_p, meta)
    if meta.get("complete"):
        log("mt50 conversion already complete", n_frames=meta["n_frames"])
        return None
    shards = read_json(OUT / "shard_list.json")
    if not shards:
        shards = list_shards()
        atomic_write_json(OUT / "shard_list.json", shards)
    todo = [s for s in shards if not (OUT / "shards" / f"{Path(s).stem}.npz").exists()]
    log("mt50 conversion", total=len(shards), todo=len(todo))
    nw = int(os.environ.get("ROBOTICS_CONVERT_WORKERS", "3"))
    done = 0
    with ProcessPoolExecutor(max_workers=nw, mp_context=get_context("fork"), initializer=_init_worker) as pool:
        for rel in todo:
            if max_shards is not None and done >= max_shards:
                return None
            try:
                info = convert_shard(rel, pool, ctl)
            except BlockedDisk as e:
                log("blocked", reason=str(e))
                return EXIT_BLOCKED
            log("shard", **info)
            done += 1
    meta = finalize(meta)
    atomic_write_json(meta_p, meta)
    log("mt50 conversion finished", complete=meta["complete"], n_frames=meta["n_frames"])
    if not meta["complete"]:
        raise RuntimeError("conversion finished but frame coverage is incomplete")
    import shutil

    shutil.rmtree(RAW, ignore_errors=True)  # raw metadata + HF download cache: everything needed is in OUT/meta.json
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
