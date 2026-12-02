"""Train one seed from a spec file, on any machine (CUDA, Apple GPU through MPS, or CPU).

Reads $ROBOTICS_ROOT/seed-spec/<job>.json (a queue job's "spec": config, seed, optimizer and step count;
set dataset.decode to "cpu" off CUDA, since NVJPEG needs CUDA) and runs the trainer's own train(). The
exported model lands in runs/<job>/pretrained_model; evaluate it with an eval_run job (robotics/run_job.py).
v8 seeds 1000 and 2000 were trained this way on Macs; seeds 3000 and 4000 started this way and were
resumed from their checkpoints on the CUDA host (paper, hardware disclosure).

Env: ROBOTICS_ROOT, ROBOTICS_DEVICE (cpu|mps), ROBOTICS_TORCH_THREADS, ROBOTICS_NUM_WORKERS,
ROBOTICS_CKPT_EVERY_S. Stop: touch $ROBOTICS_ROOT/STOP, or SIGTERM. Exit 75 = stopped with a
checkpoint, 0 = finished and exported.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robotics.common import EXIT_YIELD, ROOT, RUNS, atomic_write_json, main_guard, read_json, setup_threads  # noqa: E402


def watch_parent() -> None:
    """A trainer started by a supervising process stops (with a checkpoint) when that process exits."""
    parent = os.getppid()

    def loop():
        while True:
            time.sleep(2.0)
            if os.getppid() != parent:
                os.kill(os.getpid(), signal.SIGTERM)  # Control turns this into a checkpoint and exit 75
                return

    threading.Thread(target=loop, daemon=True).start()


def run(job: str) -> int | None:
    if (RUNS / job / "pretrained_model" / "model.safetensors").exists():
        return None  # already exported; train() would start over, since the export drops the checkpoints
    if os.environ.get("ROBOTICS_WATCH_PARENT") == "1":
        watch_parent()
    setup_threads(int(os.environ.get("ROBOTICS_TORCH_THREADS", "4")))
    from robotics.train_loop import train

    spec = read_json(ROOT / "seed-spec" / f"{job}.json")
    if not spec:
        raise FileNotFoundError(f"{ROOT}/seed-spec/{job}.json missing")
    rd = RUNS / job
    rd.mkdir(parents=True, exist_ok=True)
    info = read_json(rd / "run.json", {}) or {}
    info.update(id=job, kind="train_eval", spec=spec, seed=spec["seed"], arch=spec.get("arch"), target=spec.get("target", "B"),
                trained_on=os.environ.get("ROBOTICS_TRAINED_ON", "unknown"), decode=spec["dataset"].get("decode"),
                device=os.environ.get("ROBOTICS_DEVICE", "cpu"))
    atomic_write_json(rd / "run.json", info)
    t0 = time.time()
    res = train(spec, rd)
    info = read_json(rd / "run.json", {}) or {}
    info.update(train=res, train_wall_s=info.get("train_wall_s", 0) + time.time() - t0)
    atomic_write_json(rd / "run.json", info)
    return None if res.get("done") else EXIT_YIELD


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    main_guard(lambda: run(args.job))
