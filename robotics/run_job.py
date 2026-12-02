"""Run one queue job (or the next stage of it): python -m robotics.run_job --job <id>, with the job read from
$ROBOTICS_ROOT/queue.json (configs/queue.json in this repository).

Exit codes: 0 job complete, 75 yielded (resume later), 76 blocked (resource), other = failure.
Stages of a train_eval job: train (resumable) -> export pretrained_model -> eval (resumable).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robotics.common import (  # noqa: E402
    EXIT_BLOCKED,
    EXIT_YIELD,
    ROOT,
    RUNS,
    Yield,
    atomic_write_json,
    disk_free_gib,
    log,
    read_json,
    setup_threads,
)

CKPT = ROOT / "ckpt"
EVAL_OVERRIDES_TE = {"temporal_ensemble_coeff": 0.01, "n_action_steps": 1}


def _eval_overrides(ev: dict) -> dict:
    """Action-execution setting for an eval. LIBERO keeps MINERVA's published recipe (temporal
    ensembling). MT50 uses the setting chosen on validation seeds once select_infer.py has
    recorded one (runs/select-infer-mt50/run.json); a job's own eval.overrides still win."""
    base = dict(EVAL_OVERRIDES_TE)
    if ev.get("env_type") == "metaworld":
        sel = (read_json(RUNS / "select-infer-mt50" / "run.json", {}) or {}).get("selected") or {}
        if sel.get("overrides"):
            base = dict(sel["overrides"])
    return {**base, **ev.get("overrides", {})}


def _run_dir(jid: str) -> Path:
    d = RUNS / jid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _update_run(rd: Path, **kw):
    r = read_json(rd / "run.json", {}) or {}
    r.update(kw)
    atomic_write_json(rd / "run.json", r)


def _download_floor_ok(extra_gib: float, what: str = "") -> bool:
    """A free-disk floor (ROBOTICS_DOWNLOAD_FLOOR_GIB, default 35) before a large download, plus
    robotics/disk_budget.py (a no-op in this release)."""
    from robotics.disk_budget import admit

    floor = float(os.environ.get("ROBOTICS_DOWNLOAD_FLOOR_GIB", "35"))
    free = disk_free_gib("/")
    if free - extra_gib < floor:
        log("blocked: disk", free_gib=round(free, 1), need_gib=extra_gib, floor_gib=floor)
        return False
    return admit(extra_gib, what)


def job_eval_published(job: dict) -> int | None:
    from huggingface_hub import snapshot_download

    from robotics.evaluate import evaluate

    p = job["params"]
    rd = _run_dir(job["id"])
    sub = p.get("subfolder") or ""
    repo_dir = CKPT / p["repo"].replace("/", "__")
    local = repo_dir / sub if sub else repo_dir
    if not (local / "config.json").exists():
        if not _download_floor_ok(float(job.get("est_new_gb", 0.2)), job["id"]):
            return EXIT_BLOCKED
        snapshot_download(p["repo"], revision=p["revision"], allow_patterns=[f"{sub}/*"] if sub else None, local_dir=repo_dir)
    _update_run(rd, id=job["id"], kind=job["kind"], published=p, policy_path=str(local), target=job.get("target"),
                track=job.get("track"), baseline_name=p.get("baseline_name"))
    info = evaluate(local, p["env_type"], p["task"], p["n_episodes"], p["batch_size"], p["seed"], rd / "eval",
                    overrides=p.get("overrides"), device=p.get("device", "cuda"), env_kwargs=p.get("env_kwargs"), run_dir=rd,
                    rename_map=p.get("rename_map"))
    _update_run(rd, eval=_summ(info), finished_utc=_now())
    if p.get("delete_after"):  # keep the disk budget: a baseline checkpoint is re-downloadable
        import shutil

        shutil.rmtree(repo_dir, ignore_errors=True)
        log("deleted baseline checkpoint after eval", path=str(repo_dir))
        for model in p.get("delete_hf_models", []):  # its base model is cached only for this eval
            hub = ROOT / "hf" / "hub" / ("models--" + model.replace("/", "--"))
            shutil.rmtree(hub, ignore_errors=True)
            log("deleted baseline base model after eval", path=str(hub))
    return None


def job_convert_mt50(job: dict) -> int | None:
    from robotics.mt50_convert import run

    return run(job.get("params", {}).get("max_shards"))


def job_download_lerobot(job: dict) -> int | None:
    p = job["params"]
    marker = ROOT / "data" / f"{p['repo_id'].replace('/', '__')}.ok"
    if marker.exists():
        return None
    if not _download_floor_ok(float(job.get("est_new_gb", p.get("size_gib", 2.0))), job["id"]):
        return EXIT_BLOCKED
    from lerobot.datasets import LeRobotDataset

    LeRobotDataset(p["repo_id"], revision=p.get("revision"), video_backend="torchcodec")
    marker.write_text(_now())
    return None


def job_download_hf(job: dict) -> int | None:
    from huggingface_hub import snapshot_download

    p = job["params"]
    if not _download_floor_ok(float(job.get("est_new_gb", p.get("size_gib", 0.2))), job["id"]):
        return EXIT_BLOCKED
    snapshot_download(p["repo"], revision=p["revision"], allow_patterns=p["allow"], local_dir=CKPT / p["repo"].replace("/", "__"))
    return None


def job_train_eval(job: dict) -> int | None:
    from robotics.evaluate import evaluate
    from robotics.train_loop import train

    spec = job["spec"]
    rd = _run_dir(job["id"])
    teacher = spec.get("policy", {}).get("distill_teacher_path")
    _update_run(rd, id=job["id"], kind=job["kind"], spec=spec, seed=spec["seed"], origin=job.get("origin"),
                target=job.get("target"), track=job.get("track"), arch=spec.get("arch"),
                distilled_from=(f"{teacher} (k1000dai/MINERVA rev {job.get('teacher_revision', '1b4fb17')}); teacher not counted in params"
                                if teacher else None))
    if teacher:
        spec["policy"]["distill_teacher_path"] = str(CKPT / teacher)
    pm = rd / "pretrained_model"
    if not (pm / "model.safetensors").exists():
        t0 = time.time()
        res = train(spec, rd)
        _update_run(rd, train=res, train_wall_s=(read_json(rd / "run.json", {}).get("train_wall_s", 0) + time.time() - t0))
        if not res.get("done"):
            return EXIT_YIELD
    ev = spec["eval"]
    vv = spec.get("val_eval")
    if vv:
        # Model selection reads this validation eval, on eval seeds disjoint from the reported test
        # seeds (and from the scripted-expert seeds 200000-249999), never the test eval below.
        vinfo = evaluate(pm, ev["env_type"], vv.get("task", ev["task"]), vv["n_episodes"], ev.get("batch_size", 5), vv["seed"],
                         rd / "val_eval", overrides=_eval_overrides(ev), env_kwargs=ev.get("env_kwargs"),
                         run_dir=rd, role="validation", patched_pass=False)
        _update_run(rd, val_eval=_summ(vinfo))
    info = evaluate(pm, ev["env_type"], ev["task"], ev["n_episodes"], ev.get("batch_size", 5), ev.get("seed", 1000),
                    rd / "eval", overrides=_eval_overrides(ev), env_kwargs=ev.get("env_kwargs"), run_dir=rd)
    _update_run(rd, eval=_summ(info), finished_utc=_now())
    return None


def job_measure_train(job: dict) -> int | None:
    """Short throughput/VRAM measurement on the (possibly partial) MT50 store; exports the model
    so a measure_eval job can time rollouts. Not a result."""
    from robotics.train_loop import train

    spec = job["spec"]
    rd = _run_dir(job["id"])
    _update_run(rd, id=job["id"], kind=job["kind"], spec=spec, seed=spec["seed"])
    res = train(spec, rd, allow_partial=True)
    _update_run(rd, train=res)
    return None if res.get("done") else EXIT_YIELD


def job_eval_run(job: dict) -> int | None:
    """Extra evaluation of a finished run (e.g. the tight 50-episode MT50 eval), or with params.members
    of a seed ensemble of finished runs (job_eval_ensemble)."""
    from robotics.evaluate import evaluate

    p = job["params"]
    if p.get("members"):
        return job_eval_ensemble(job)
    base = RUNS / p["run"]
    rd = _run_dir(job["id"])
    base_run = read_json(base / "run.json", {}) or {}
    base_spec = base_run.get("spec", {})
    ev = {**(base_spec.get("eval") or {}), **p.get("eval", {})}
    # carry the base run's identity so results group this eval with its config and track
    _update_run(rd, id=job["id"], kind=job["kind"], of_run=p["run"], role=p.get("role"), spec={"eval": ev, "arch": base_spec.get("arch")},
                arch=base_spec.get("arch"), seed=base_spec.get("seed"), target=job.get("target") or base_run.get("target"),
                track=job.get("track") or base_run.get("track"), params=base_run.get("params"),
                distilled_from=base_run.get("distilled_from"), sampling=base_run.get("sampling"))
    info = evaluate(base / "pretrained_model", ev["env_type"], ev["task"], ev["n_episodes"], ev.get("batch_size", 5),
                    ev.get("seed", 1000), rd / "eval", overrides=_eval_overrides(ev),
                    env_kwargs=ev.get("env_kwargs"), run_dir=rd, patched_pass=ev.get("patched_pass", True))
    _update_run(rd, eval=_summ(info), finished_utc=_now())
    return None


def job_eval_ensemble(job: dict) -> int | None:
    """eval_run with params.members = [run ids]: the members' exported policies act as one policy that
    averages their unnormalized actions (robotics/ensemble.py), through the same evaluate() call, env
    settings, seeds and action-execution setting as a single run. The eval settings are the members'
    shared spec.eval with the job's params.eval on top; members must share target, track, arch and
    spec.eval. Params = the sum of the members' params. The ensemble has no training seed of its own."""
    from robotics.evaluate import evaluate

    p = job["params"]
    ids = list(p["members"])
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate ensemble members: {ids}")
    runs = [read_json(RUNS / m / "run.json", {}) or {} for m in ids]
    specs = [r.get("spec", {}) for r in runs]
    for m, r, sp in zip(ids, runs, specs):
        if not (RUNS / m / "pretrained_model" / "model.safetensors").exists():
            raise FileNotFoundError(f"ensemble member {m} has no exported model")
        for k, a, b in (("arch", sp.get("arch"), specs[0].get("arch")), ("track", r.get("track"), runs[0].get("track")),
                        ("target", r.get("target"), runs[0].get("target")), ("spec.eval", sp.get("eval"), specs[0].get("eval"))):
            if a != b:
                raise ValueError(f"ensemble member {m} differs from {ids[0]} in {k}: {a!r} != {b!r}")
    ev = {**(specs[0].get("eval") or {}), **p.get("eval", {})}
    params = sum(int(r.get("params") or 0) for r in runs) if all(r.get("params") for r in runs) else None
    rd = _run_dir(job["id"])
    _update_run(rd, id=job["id"], kind=job["kind"], ensemble_of=ids, role=p.get("role"),
                spec={"eval": ev, "arch": specs[0].get("arch")}, arch=job.get("arch") or specs[0].get("arch"), seed=None,
                member_seeds=[sp.get("seed") for sp in specs], target=job.get("target") or runs[0].get("target"),
                track=job.get("track") or runs[0].get("track"), params=params)
    info = evaluate([RUNS / m / "pretrained_model" for m in ids], ev["env_type"], ev["task"], ev["n_episodes"],
                    ev.get("batch_size", 5), ev.get("seed", 1000), rd / "eval", overrides=_eval_overrides(ev),
                    env_kwargs=ev.get("env_kwargs"), run_dir=rd, role=p.get("role") or "test",
                    patched_pass=ev.get("patched_pass", True))
    _update_run(rd, eval=_summ(info), finished_utc=_now())
    return None


def job_gen_mt50_expert(job: dict) -> int | None:
    from robotics.mt50_expert import run

    p = job.get("params", {})
    return run(p.get("eps_per_task", 30), out=p.get("out"), seed_base=p.get("seed_base", 200000),
               ep_base=p.get("ep_base", 100000), index_base=p.get("index_base", 10_000_000), noise=p.get("noise"),
               max_steps=p.get("max_steps"), fovea=bool(p.get("fovea")), sidecar_only=bool(p.get("sidecar_only")),
               tasks=p.get("tasks"), only=p.get("only"))


def job_convert_mt50_fovea(job: dict) -> int | None:
    from robotics.mt50_fovea_convert import run

    return run(job.get("params", {}).get("max_shards"))










def job_audit_init_overlap(job: dict) -> int | None:
    """Evaluation reset layouts against the public dataset's episode starts: runs/<id>/audit.json (CPU only)."""
    from robotics.mt50_audit import run_init_overlap

    rd = _run_dir(job["id"])
    _update_run(rd, id=job["id"], kind=job["kind"], target=job.get("target"))
    out = run_init_overlap(job, rd)
    if isinstance(out, int):
        return out
    _update_run(rd, audit=out["summary"], finished_utc=_now())
    return None


def job_eval_expert(job: dict) -> int | None:
    """Meta-World's scripted policies on evaluation reset seeds: runs/<id>/eval/eval_info.json (CPU only)."""
    from robotics.mt50_audit import EXPERT_TRACK, run_eval_expert

    rd = _run_dir(job["id"])
    _update_run(rd, id=job["id"], kind=job["kind"], target=job.get("target"), track=job.get("track") or EXPERT_TRACK,
                role=(job.get("params") or {}).get("role", "test"))
    info = run_eval_expert(job, rd)
    if isinstance(info, int):
        return info
    _update_run(rd, eval=_summ(info), finished_utc=_now())
    return None


def _summ(info: dict) -> dict:
    return {k: info.get(k) for k in ("overall", "per_group", "tier_average", "patched", "eval_wall_s", "n_episodes_per_task", "seed",
                                     "seeds", "role", "params", "task_string_condition", "harness", "mujoco", "overrides", "finished_utc",
                                     "ensemble") if k in info or k != "ensemble"}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())




KINDS = {
    "eval_published": job_eval_published,
    "convert_mt50": job_convert_mt50,
    "download_lerobot": job_download_lerobot,
    "download_hf": job_download_hf,
    "train_eval": job_train_eval,
    "eval_run": job_eval_run,
    "measure_train": job_measure_train,
    "gen_mt50_expert": job_gen_mt50_expert,
    "convert_mt50_fovea": job_convert_mt50_fovea,
    "audit_init_overlap": job_audit_init_overlap,
    "eval_expert": job_eval_expert,
}


def main() -> int:
    import json

    jid = sys.argv[sys.argv.index("--job") + 1]
    q = json.loads((ROOT / "queue.json").read_text())
    job = next(j for j in q["jobs"] if j["id"] == jid)
    setup_threads()
    log("job start", id=jid, kind=job["kind"], pid=os.getpid())
    try:
        rc = KINDS[job["kind"]](job)
    except Yield as e:
        log("job yielded", id=jid, reason=str(e))
        return EXIT_YIELD
    rc = 0 if rc is None else rc
    log("job end", id=jid, rc=rc)
    return rc


if __name__ == "__main__":
    _rc = main()
    # Everything durable is on disk by now (atomic checkpoints, per-task eval files, run.json). Interpreter
    # teardown (DataLoader worker joins, CUDA and EGL contexts) took over 25 s on a loaded machine, so the
    # scheduler SIGKILLed clean yields (rc 77: 4 of 27 launches of mt50v2aug-l1-seed2000 by 2026-11-16,
    # capped at 20 per job). Leave at once instead.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
