"""Shared helpers for the robotics trainer.

Everything here exists so a job can be stopped at any step boundary by the scheduler
(any supervising process that writes the control files below; none is needed to run a job by hand) and resumed later without losing more than one checkpoint interval.

Control files live in $ROBOTICS_CTL (state/ctl by default) and are written ONLY by the
scheduler:
  pause        -> stop issuing GPU work, sleep at the step boundary until it disappears
  stop         -> checkpoint (unless no_ckpt) and exit with EXIT_YIELD
  no_ckpt      -> never write a new checkpoint (disk under the floor)
  throttle_ms  -> sleep this many milliseconds after every step (GPU temperature >= 78 C)
The job writes back:
  heartbeat    -> json {t, step, phase, paused}
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ROBOTICS_ROOT", "work")).resolve()
CTL = Path(os.environ.get("ROBOTICS_CTL", str(ROOT / "state" / "ctl")))
RUNS = ROOT / "runs"
DATA = ROOT / "data"
STATE = ROOT / "state"

EXIT_DONE = 0
EXIT_YIELD = 75  # stopped on request; resume later
EXIT_BLOCKED = 76  # a resource (disk, data) is not ready; retry later, not a failure

CLAIM_LOCK_PID = Path(os.environ.get("ROBOTICS_MUTEX_MARKER_DIR", "/tmp")) / ".robotics-train-active.lock" / "pid"
CLAIM_MARK = Path(os.environ.get("ROBOTICS_MUTEX_MARKER_DIR", "/tmp")) / ".robotics-train-active"


def setup_threads(n: int | None = None) -> None:
    """Keep runnable threads small so the trainer leaves CPU for other work on a shared machine."""
    n = n or int(os.environ.get("ROBOTICS_TORCH_THREADS", "2"))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(n))
    try:
        import torch

        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def log(msg: str, **kw) -> None:
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "msg": msg, **kw}
    # stderr: several commands answer on stdout (queue_tool next/describe, demand.py window) and
    # the scheduler parses that answer; job logs capture both streams.
    print(json.dumps(rec, default=str), file=sys.stderr, flush=True)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_bytes(path, (json.dumps(obj, indent=2, default=str) + "\n").encode())


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def disk_free_gib(path: str | Path = "/") -> float:
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 2**30


class Yield(Exception):
    """Raised inside a job when the scheduler asked it to stop."""


class Control:
    """Cooperative control channel to the scheduler. Cheap enough to call every step."""

    def __init__(self, gpu_job: bool):
        self.gpu_job = gpu_job
        self.sched_pid = os.environ.get("SCHED_PID", "")
        self._term = False
        self._last_claim_check = 0.0
        self._last_hb = 0.0
        self._t_ret = time.monotonic()
        CTL.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGTERM, self._on_term)
        signal.signal(signal.SIGINT, self._on_term)

    def _on_term(self, signum, frame):
        self._term = True

    # -- queries -------------------------------------------------------------------------
    @property
    def no_ckpt(self) -> bool:
        return (CTL / "no_ckpt").exists()

    def stop_requested(self) -> str | None:
        if self._term:
            return "SIGTERM"
        if (CTL / "stop").exists():
            try:
                return "stop:" + (CTL / "stop").read_text().strip()[:200]
            except Exception:
                return "stop"
        if (ROOT / "STOP").exists():
            return "kill-switch"
        now = time.monotonic()
        if self.sched_pid and now - self._last_claim_check > 2.0:
            self._last_claim_check = now
            # Only the scheduler applies the yield triggers (other GPU users,
            # temperature). If it died (SIGKILL, OOM, a crash), nobody watches them: stop at
            # this boundary instead of running unsupervised until the guard reaps the dead
            # claim (up to 10 min later).
            if not Path(f"/proc/{self.sched_pid}").exists():
                return f"scheduler-gone(pid={self.sched_pid})"
            if self.gpu_job:
                try:
                    owner = CLAIM_LOCK_PID.read_text().strip()
                except Exception:
                    owner = ""
                if owner != self.sched_pid or not CLAIM_MARK.exists():
                    return f"claim-lost(owner={owner or 'none'})"
        return None

    def throttle_s(self) -> float:
        try:
            return max(0.0, min(5.0, float((CTL / "throttle_ms").read_text().strip()) / 1000.0))
        except Exception:
            return 0.0

    def duty(self) -> float | None:
        """Fraction of wall time the job may run (thermal recovery); None = unlimited."""
        try:
            d = float((CTL / "duty").read_text().strip())
            return min(1.0, max(0.05, d))
        except Exception:
            return None

    def heartbeat(self, **kw) -> None:
        now = time.monotonic()
        if now - self._last_hb < 5.0 and not kw.get("force"):
            return
        self._last_hb = now
        kw.pop("force", None)
        try:
            atomic_write_json(CTL / "heartbeat", {"t": time.time(), "pid": os.getpid(), **kw})
        except Exception:
            pass

    # -- the step-boundary hook ----------------------------------------------------------
    def boundary(self, on_pause=None, **hb) -> None:
        """Call at every step boundary. Raises Yield when the scheduler wants the GPU back."""
        reason = self.stop_requested()
        if reason:
            raise Yield(reason)
        if (CTL / "pause").exists():
            if on_pause is not None:
                on_pause()
            self.heartbeat(paused=True, force=True, **hb)
            t0 = time.monotonic()
            while (CTL / "pause").exists():
                reason = self.stop_requested()
                if reason:
                    raise Yield(reason)
                time.sleep(1.0)
                self.heartbeat(paused=True, paused_s=round(time.monotonic() - t0), **hb)
            self._t_ret = time.monotonic()  # a pause is not work for the duty cycle
        t = self.throttle_s()
        d = self.duty()
        if d is not None and d < 1.0:
            # run `d` of the time: sleep busy*(1/d - 1), busy = work since the last boundary returned
            busy = time.monotonic() - self._t_ret
            t = max(t, busy * (1.0 / d - 1.0))
        if t > 0:
            time.sleep(min(5.0, t))
        self.heartbeat(paused=False, **hb)
        self._t_ret = time.monotonic()


def ignore_stop_signals(*_args) -> None:
    """worker_init_fn / Pool initializer: a helper process ignores SIGTERM/SIGINT, so a
    cgroup-wide TERM (a reboot, systemd's final kill pass) cannot kill it under the main process
    and turn a cooperative stop into a crash. The main process stops it when it exits."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def open_file_count() -> int:
    """Descriptors this process holds now (256 if the OS does not say)."""
    for d in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(d))
        except OSError:
            continue
    return 256


def ensure_open_files(need: int, margin: int = 1024) -> None:
    """Raise this process's soft limit on open files so `need` more descriptors fit.

    A memory map keeps one descriptor open for as long as the map lives (CPython's mmap duplicates
    it), and a store maps one file per shard. The dataset's 492 shards plus their 492 fovea
    sidecars passed the default soft limit of 1024: the first full-size fovea run died at start
    with "Too many open files" (2026-11-20; the smoke test's 2-task store has 4 files). The soft
    limit becomes what is open now + need + margin, where the margin leaves everything else (data
    workers, CUDA, checkpoints, the eval env) the whole 1024 it always had. Never above the hard
    limit; never lowered. Forked data workers inherit it."""
    import errno
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    inf = resource.RLIM_INFINITY
    have = open_file_count()
    if hard != inf and hard < have + need:
        raise OSError(errno.EMFILE, f"{need} more open files do not fit the hard limit of {hard} ({have} open now)")
    want = have + need + margin
    if hard != inf:
        want = min(want, hard)
    if soft != inf and soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        log("open-file limit raised", soft_was=soft, soft=want, hard=hard if hard != inf else "unlimited", open_now=have, need=need)


def cap_vram(reserve_gib: float = 1.0) -> None:
    """Keep at least `reserve_gib` of VRAM unallocated by this process (plus CUDA context)."""
    import torch

    if not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    # The context itself (~300 MB) sits outside the allocator, so reserve a little more.
    allow = max(256 * 2**20, free - int((reserve_gib + 0.25) * 2**30))
    frac = min(0.95, allow / total)
    torch.cuda.set_per_process_memory_fraction(frac)
    log("vram cap", free_mib=free // 2**20, total_mib=total // 2**20, cap_mib=int(frac * total) // 2**20)


def gpu_hours_add(run_dir: Path, seconds: float, kind: str) -> None:
    """Accumulate GPU wall time per run (seconds the job held the GPU, pauses excluded)."""
    p = run_dir / "gpu_time.json"
    d = read_json(p, {}) or {}
    d[kind] = d.get(kind, 0.0) + seconds
    atomic_write_json(p, d)


def main_guard(fn):
    """Run fn() and map Yield/blocked to the scheduler's exit codes."""
    try:
        rc = fn()
        sys.exit(EXIT_DONE if rc is None else rc)
    except Yield as e:
        log("yield", reason=str(e))
        sys.exit(EXIT_YIELD)
