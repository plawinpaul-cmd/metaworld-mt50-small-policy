"""Pausable, resumable tinyflow training loop (MINERVA's policy, our own loop).

Why not lerobot-train: it checkpoints by step count only and cannot pause at a step boundary.
The scheduler needs (a) a stop within seconds when another GPU user appears, (b) at most
10 minutes of lost work, (c) a cooperative pause (SIGSTOP is undone by a memory guard).
The math is lerobot-train's: same policy, preprocessor, optimizer preset (Adam, lr 1e-4,
betas .95/.999, wd 1e-6, grad clip 10), cosine-with-warmup(500) schedule, EpisodeAware
drop_n_last_frames sampling, LeRobot padding masks.

spec["sampling"] (optional; absent = the behaviour above, unchanged) changes which frames are drawn and what
the policy sees of the state: see sampling_settings().

Recipe v7 (docs/V7-PRETRAINED.md), all off unless the spec asks: policy.vision_backbone (a pretrained ViT
whose published weights are loaded once into a fresh policy; frozen parameters are outside the optimizer and
the EMA average, the trainable backbone parameters get their own learning rate), and spec["accum"] (one
optimizer step from `accum` micro-batches whose losses sum to the whole batch's loss).
"""
from __future__ import annotations

import glob
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from robotics.common import ROOT, Control, Yield, atomic_write_json, cap_vram, gpu_hours_add, ignore_stop_signals, log, read_json

CKPT_EVERY_S = float(os.environ.get("ROBOTICS_CKPT_EVERY_S", "420"))  # 7 min < the 10 min loss bound
KEEP_CKPTS = 2
# Published weights of each policy.vision_backbone, where a download_hf job puts them: ckpt/<repo with "/" as
# "__">/<file>. "sha256" (of the file, the hub's LFS object id) is checked before the weights are used.
# None = a backbone without published weights (the unit tests' toy ViT): random initialisation.
# A name missing here is an error, never a silent random start.
BACKBONE_WEIGHTS: dict[str, dict | None] = {
    # DINOv2 ViT-S/14 with registers, Meta, Apache-2.0, in timm's layout. Hub revision c04b5193082a8d5b0c4856c7937384a48136c5de
    # (the one to give the download_hf job), 88,245,200 bytes, 22,057,344 float32 parameters.
    "dinov2_vits14_reg": {"repo": "timm/vit_small_patch14_reg4_dinov2.lvd142m", "file": "model.safetensors",
                          "sha256": "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d"},
    "vit_tiny_test": None,
}


def device_name() -> str:
    """cuda by default. ROBOTICS_DEVICE picks cpu or mps for a seed trained on another box."""
    return os.environ.get("ROBOTICS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------
# config / features
# ---------------------------------------------------------------------------------------
def fovea_policy_fields(fovea: dict, stats: dict, images_identity: bool = False) -> dict:
    """The numbers the policy needs to cut its own fovea window at evaluation (docs/V6-FOVEA.md): the
    camera projection, the MIN_MAX stats that un-normalize observation.state[:3], and what a black pixel
    becomes after the image normalization ((0 - mean) / (std + 1e-8), in float32 like the normalizer).
    images_identity: the pre-processor leaves images in [0, 1] (a pretrained backbone normalizes them itself),
    so black stays 0."""
    img, st = stats["observation.image"], stats["observation.state"]
    mean = torch.as_tensor(np.asarray(img["mean"], dtype=np.float32)).reshape(3)
    std = torch.as_tensor(np.asarray(img["std"], dtype=np.float32)).reshape(3)
    pad = (torch.zeros(3, dtype=torch.float32) - mean) / (std + 1e-8)
    if images_identity:
        pad = torch.zeros(3, dtype=torch.float32)
    return {
        "fovea_size": int(fovea["K"]),
        "fovea_frame": int(fovea["frame"]),
        "fovea_proj": [float(x) for x in fovea["P"]],
        "fovea_state_min": [float(x) for x in np.asarray(st["min"], dtype=np.float64).reshape(-1)[:3]],
        "fovea_state_max": [float(x) for x in np.asarray(st["max"], dtype=np.float64).reshape(-1)[:3]],
        "fovea_pad": [float(x) for x in pad.tolist()],
    }


def build_config(spec: dict, image_keys: list[str], image_shape, state_dim: int, action_dim: int, num_tasks: int,
                 fovea: dict | None = None, stats: dict | None = None):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.tinyflow.configuration_tinyflow import TinyflowConfig

    pol = dict(spec["policy"])
    for k in ("cnn_widths", "upweight_task_indices"):
        if k in pol:
            pol[k] = tuple(pol[k])
    for k in ("image_resize_shape", "image_crop_shape", "fovea_crop_shape"):  # JSON lists
        if pol.get(k) is not None:
            pol[k] = tuple(pol[k])
    if pol.get("fovea"):
        if not fovea or stats is None:
            raise ValueError("policy.fovea needs dataset.fovea: stores with complete fovea sidecars")
        pol.update(fovea_policy_fields(fovea, stats, images_identity=bool(pol.get("vision_backbone"))))
    cfg = TinyflowConfig(num_tasks=num_tasks, device=device_name(), **pol)
    cfg.input_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=tuple(image_shape)) for k in image_keys}
    cfg.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))}
    return cfg


class _TasksMeta:
    """The minimal dataset_meta tinyflow reads: .tasks DataFrame indexed by task string."""

    def __init__(self, tasks: dict[str, int]):
        import pandas as pd

        self.tasks = pd.DataFrame({"task_index": list(tasks.values())}, index=list(tasks.keys()))


def _stats_to_tensors(stats: dict) -> dict:
    out = {}
    for k, d in stats.items():
        out[k] = {s: torch.as_tensor(np.asarray(v), dtype=torch.float32) for s, v in d.items() if s in ("mean", "std", "min", "max")}
    return out


def count_params(policy) -> int:
    return sum(p.numel() for p in policy.parameters())


def param_counts(policy) -> dict:
    """All parameters, and how many of them train (a frozen backbone part does not)."""
    total = count_params(policy)
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    return {"params": total, "params_trainable": trainable, "params_frozen": total - trainable}


def backbone_weights_file(name: str) -> Path | None:
    if name not in BACKBONE_WEIGHTS:
        raise KeyError(f"no published weights are registered for vision_backbone {name!r} (train_loop.BACKBONE_WEIGHTS)")
    w = BACKBONE_WEIGHTS[name]
    return None if w is None else ROOT / "ckpt" / w["repo"].replace("/", "__") / w["file"]


def load_backbone_weights(policy, name: str) -> dict | None:
    """Published weights into a FRESH policy's backbone (strict key and shape match). A resumed run takes
    them from its checkpoint and an exported model from its own state dict, so this is the only reader."""
    import hashlib

    path = backbone_weights_file(name)
    if path is None:
        log("vision backbone has no published weights: random initialisation", backbone=name)
        return None
    w = BACKBONE_WEIGHTS[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the download_hf job for {w['repo']} first")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if w.get("sha256") and h.hexdigest() != w["sha256"]:
        raise ValueError(f"{path} is not the published file: sha256 {h.hexdigest()}, expected {w['sha256']}")
    policy.observation_encoder.vision_encoder.load_pretrained_backbone(path)
    info = {"backbone": name, "repo": w["repo"], "file": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}
    log("vision backbone weights loaded", **info)
    return info


def micro_batches(batch: dict, accum: int, mask_padding: bool) -> list[dict]:
    """Split a pre-processed batch into `accum` equal micro-batches for gradient accumulation. Each carries
    "loss_scale": its share of every loss normalizer of the whole batch (valid action steps, samples, valid
    state_aux targets), which the policy multiplies into the matching loss term. The micro-batch losses then
    sum to the loss of the whole batch, so accumulated gradients equal the whole batch's (the model has no
    batch statistics: LayerNorm and GroupNorm only)."""
    n = len(batch["action"])
    if n % accum:
        raise ValueError(f"batch of {n} does not split into {accum} equal micro-batches")
    m = n // accum

    def share(mask, lo):
        return (mask[lo : lo + m].sum() / mask.sum().clamp_min(1)).float()

    def cut(v, lo):  # per-sample entries are split; anything else rides along whole
        if isinstance(v, torch.Tensor):
            return v[lo : lo + m] if v.dim() > 0 and v.shape[0] == n else v
        return v[lo : lo + m] if isinstance(v, (list, tuple)) and len(v) == n else v

    out = []
    for i in range(accum):
        lo = i * m
        part = {k: cut(v, lo) for k, v in batch.items()}
        scale = {"batch": 1.0 / accum}
        scale["action"] = share(~batch["action_is_pad"], lo) if (mask_padding and "action_is_pad" in batch) else 1.0 / accum
        if "state_aux_mask" in batch:
            scale["state_aux"] = share(batch["state_aux_mask"], lo)
        part["loss_scale"] = scale
        out.append(part)
    return out


# ---------------------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------------------
SAMPLING_KEYS = ("drop_last", "task_balanced", "state_noise", "success_only", "action_shift")
STATE_NOISE_KEYS = ("xyz_m", "grip")
STATE_NOISE_STREAM = 0x51A7E  # default_rng([seed, STATE_NOISE_STREAM, step]): one generator per training step


def sampling_settings(spec: dict, horizon: int, n_act: int, n_obs: int) -> dict:
    """The effective sampling settings of a run: spec["sampling"] over the defaults. Every key is optional and
    a spec without the dict trains exactly as before it existed.

      drop_last      how many of an episode's last frames are never the current frame. Default
                     horizon - n_action_steps - n_obs_steps + 1 (LeRobot's drop_n_last_frames; 7 for 16/8/2),
                     which never trains the frames where an evaluation that replans every few steps spends
                     the end of an episode. 0 = every frame; targets past the episode end are padded and
                     masked out of the loss (action_is_pad).
      task_balanced  true: draw the task uniformly, then one of its valid positions (with replacement),
                     instead of every valid position equally often (mt50_data.TaskBalancedSampler).
      state_noise    {"xyz_m": metres, "grip": gripper units}: Gaussian noise on the observation.state the
                     policy reads, training only (add_state_noise). Absent or all zeros = none.
      success_only   true: skip demonstrations that never reached success (no next_success frame).
      action_shift   k >= 0 (mt50_144 stores only): label each frame of the PUBLIC base store with the action k
                     rows later (MT50Store._realign_base). lerobot/metaworld_mt50 puts on row t the action that
                     led to row t's observation; 1 pairs each observation with the action computed from it, as
                     evaluation uses the policy and as the generated stores already hold. Default 0. It appears in
                     the returned settings only when non-zero, so the settings of every earlier run and
                     checkpoint are unchanged (and a resume across a change of it is refused like the others).
    """
    s = dict(spec.get("sampling") or {})
    unknown = sorted(set(s) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"unknown spec.sampling keys {unknown}; known: {list(SAMPLING_KEYS)}")
    default = horizon - n_act - n_obs + 1
    drop_last = default if s.get("drop_last") is None else int(s["drop_last"])
    if drop_last < 0:
        raise ValueError(f"sampling.drop_last must be >= 0, got {drop_last}")
    noise = None
    if s.get("state_noise"):
        bad = sorted(set(s["state_noise"]) - set(STATE_NOISE_KEYS))
        if bad:
            raise ValueError(f"unknown sampling.state_noise keys {bad}; known: {list(STATE_NOISE_KEYS)}")
        noise = {k: float(s["state_noise"].get(k, 0.0)) for k in STATE_NOISE_KEYS}
        if min(noise.values()) < 0:
            raise ValueError(f"sampling.state_noise must be >= 0, got {noise}")
        if not any(noise.values()):
            noise = None
    shift = int(s.get("action_shift") or 0)
    if shift < 0:
        raise ValueError(f"sampling.action_shift must be >= 0, got {shift}")
    out = {"drop_last": drop_last, "drop_last_default": default, "task_balanced": bool(s.get("task_balanced", False)),
           "state_noise": noise, "success_only": bool(s.get("success_only", False))}
    if shift:
        out["action_shift"] = shift
    return out


def state_noise_sigma(noise: dict, state_dim: int) -> torch.Tensor:
    """Per-dimension sigma for the 4-D Meta-World state [x, y, z, gripper], in the state's own units."""
    if state_dim != 4:
        raise ValueError(f"sampling.state_noise is defined for the 4-D Meta-World state (xyz + gripper), not a {state_dim}-D state")
    return torch.tensor([noise["xyz_m"]] * 3 + [noise["grip"]], dtype=torch.float32)


def add_state_noise(batch: dict, sigma: torch.Tensor, seed: int, step: int) -> None:
    """batch["observation.state"] += N(0, sigma), independent for every sample, observation step and dimension.

    Called on the raw batch, before the preprocessor: the noise is added in the state's physical units and the
    preprocessor's own normalization (MIN_MAX: x -> 2 (x - min) / (max - min) - 1) scales it with the state,
    so sigma metres become 2 sigma / (max - min) normalized units whatever the stats are. Only the policy's
    input changes: the action targets, the state_aux targets and the stored fovea window (cut around the true
    hand position) are other tensors. Nothing of this reaches the exported policy or its processors.
    The noise of training step `step` is a pure function of (seed, step), so a resumed run draws what an
    uninterrupted one would, and the global torch generator is left alone."""
    x = batch["observation.state"]
    rng = np.random.default_rng([seed, STATE_NOISE_STREAM, step])
    eps = torch.from_numpy(rng.standard_normal(tuple(x.shape), dtype=np.float32))
    batch["observation.state"] = x + eps * sigma.to(x.dtype)


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
def make_data(spec: dict, cfg_n_obs: int, horizon: int, drop_last: int, allow_partial: bool = False, success_only: bool = False,
              action_shift: int = 0):
    ds = spec["dataset"]
    if ds["type"] == "mt50_144":
        from robotics.mt50_data import MT50Dataset, MT50Store, collate

        more = {}
        if ds.get("root"):  # a store other than the converted dataset as the base (smoke tests)
            from robotics.common import DATA

            more["root"] = DATA / ds["root"]
        if ds.get("fovea"):
            more["fovea"] = True
        if ds.get("fovea_root"):  # the base store's fovea sidecars live in another store of the same frames
            from robotics.common import DATA

            more["fovea_root"] = DATA / ds["fovea_root"]
        store = MT50Store(allow_partial=allow_partial, extra=ds.get("extra"),
                          clip_action=bool(ds.get("clip_action")), merge_tasks=ds.get("merge_tasks"),
                          **({"action_shift": int(action_shift)} if action_shift else {}), **more)
        dset = MT50Dataset(store, cfg_n_obs, horizon, decode=ds.get("decode", "gpu"),
                           **({"image_obs_steps": int(spec["policy"]["image_obs_steps"])} if spec["policy"].get("image_obs_steps") else {}),
                           **({"fovea_obs_steps": int(spec["policy"]["fovea_obs_steps"])} if spec["policy"].get("fovea_obs_steps") else {}))
        positions = store.valid_positions(drop_last, success_only=success_only)
        return {
            "image_size": store.meta.get("image_size"),  # side of the stored global frames (144, or 212 for recipe v7)
            "fovea": store.fovea,
            "dataset": dset,
            "collate": collate,
            "positions": positions,
            "position_tasks": store.env_task[positions],
            "stats": store.meta["stats"],
            "tasks": store.meta["tasks"],
            "image_keys": ["observation.image"],
            "image_shape": (3, 480, 480),  # env frames; the encoder resizes to 144 then crops 128
            "state_dim": 4,
            "action_dim": 4,
            "num_tasks": 50,
            "decode": ds.get("decode", "gpu"),
        }
    if ds["type"] == "lerobot":
        if success_only:
            raise ValueError("sampling.success_only is implemented for dataset.type mt50_144 only")
        if action_shift:
            raise ValueError("sampling.action_shift is implemented for dataset.type mt50_144 only")
        from lerobot.datasets import LeRobotDataset

        meta_probe = LeRobotDataset(ds["repo_id"], revision=ds.get("revision"), video_backend="torchcodec")
        fps = meta_probe.meta.fps
        obs_d = [i / fps for i in range(1 - cfg_n_obs, 1)]
        act_d = [i / fps for i in range(1 - cfg_n_obs, 1 - cfg_n_obs + horizon)]
        cams = list(meta_probe.meta.camera_keys)
        delta = {k: obs_d for k in cams}
        delta["observation.state"] = obs_d
        delta["action"] = act_d
        dset = LeRobotDataset(ds["repo_id"], revision=ds.get("revision"), delta_timestamps=delta, video_backend="torchcodec")
        eps = dset.meta.episodes
        pos = []
        for a, b in zip(eps["dataset_from_index"], eps["dataset_to_index"]):
            pos.extend(range(int(a), int(b) - drop_last))
        tasks = {str(n): int(r.task_index) for n, r in dset.meta.tasks.iterrows()}
        shape = dset.meta.features[cams[0]]["shape"]
        return {
            "dataset": dset,
            "collate": None,
            "positions": np.asarray(pos),
            "position_tasks": None,  # task-balanced sampling is implemented for the mt50_144 stores only
            "stats": {k: dset.meta.stats[k] for k in cams + ["observation.state", "action"]},
            "tasks": tasks,
            "image_keys": cams,
            "image_shape": (shape[2], shape[0], shape[1]) if shape[-1] == 3 else tuple(shape),
            "state_dim": dset.meta.features["observation.state"]["shape"][0],
            "action_dim": dset.meta.features["action"]["shape"][0],
            "num_tasks": int(spec["policy"].get("num_tasks", len(tasks))),
            "decode": "none",
        }
    raise ValueError(f"unknown dataset type {ds['type']}")


# ---------------------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------------------
def _ckpts(run_dir: Path) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(run_dir / "ckpt" / "step_*.pt")))


def save_ckpt(run_dir: Path, policy, opt, sched, step: int, consumed: int, ctl: Control, ema=None, sampling: dict | None = None) -> bool:
    if ctl.no_ckpt:
        log("checkpoint skipped: no_ckpt (disk under floor)", step=step)
        return False
    d = run_dir / "ckpt"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"step_{step:08d}.pt"
    tmp = path.with_suffix(".tmp")
    state = {
        "policy": policy.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "step": step,
        "consumed": consumed,
        **({"ema": ema.state_dict()} if ema is not None else {}),
        **({"sampling": sampling} if sampling is not None else {}),
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    with open(tmp, "wb") as fh:
        torch.save(state, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    for old in _ckpts(run_dir)[:-KEEP_CKPTS]:
        old.unlink(missing_ok=True)
    log("checkpoint", step=step, path=str(path), mb=round(path.stat().st_size / 1e6, 2))
    return True


class WeightEMA:
    """Exponential moving average of the policy weights, the schedule of Diffusion Policy's EMAModel
    (Chi et al. 2023): decay = 1 - (1 + step) ** -power, capped at max_decay. The averaged copy is what
    gets exported and evaluated; training still steps the raw weights. Off unless spec["ema"] is set.

    The copy is the WHOLE policy, so it exports and evaluates like any policy. The average runs over the
    parameters that train (requires_grad); frozen ones (a pretrained backbone's lower blocks) never change, so
    the copy's are already the policy's and are left alone. With nothing frozen that is every parameter."""

    def __init__(self, policy, power: float = 0.75, max_decay: float = 0.9999):
        import copy

        self.model = copy.deepcopy(policy).eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.power, self.max_decay = float(power), float(max_decay)

    @torch.no_grad()
    def update(self, policy, step: int) -> None:
        d = min(self.max_decay, 1.0 - (1.0 + step) ** -self.power)
        pairs = [(a, q.detach()) for a, q in zip(self.model.parameters(), policy.parameters()) if q.requires_grad]
        src = [q for _, q in pairs]
        dst = [a for a, _ in pairs]
        torch._foreach_lerp_(dst, src, 1.0 - d)
        for b_dst, b_src in zip(self.model.buffers(), policy.buffers()):
            b_dst.copy_(b_src)

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd)


def load_latest(run_dir: Path):
    for p in reversed(_ckpts(run_dir)):
        try:
            return torch.load(p, map_location="cpu", weights_only=False), p
        except Exception as e:  # a torn file can only be the newest; fall back to the older one
            log("checkpoint unreadable, trying older", path=str(p), err=str(e))
    return None, None


def export_pretrained(run_dir: Path, policy, pre, post) -> Path:
    out = run_dir / "pretrained_model"
    tmp = run_dir / "pretrained_model.tmp"
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    policy.save_pretrained(tmp)
    pre.save_pretrained(tmp)
    post.save_pretrained(tmp)
    if out.exists():
        import shutil

        shutil.rmtree(out)
    os.replace(tmp, out)
    return out


def drop_ckpts(run_dir: Path) -> None:
    """After a successful export the training checkpoints are dead weight (the eval stage and
    any resume read pretrained_model): free them for the disk budget."""
    import shutil

    d = run_dir / "ckpt"
    if d.exists() and (run_dir / "pretrained_model" / "model.safetensors").exists():
        mb = sum(p.stat().st_size for p in d.glob("*")) / 1e6
        shutil.rmtree(d, ignore_errors=True)
        log("checkpoints removed after export", mb=round(mb, 1))


# ---------------------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------------------
def train(spec: dict, run_dir: Path, max_wall_s: float | None = None, allow_partial: bool = False,
          max_steps: int | None = None) -> dict:
    from lerobot.policies.tinyflow.modeling_tinyflow import TinyflowPolicy
    from lerobot.policies.tinyflow.processor_tinyflow import make_tinyflow_pre_post_processors

    ctl = Control(gpu_job=True)
    seed = int(spec["seed"])
    steps = int(spec["steps"])
    bs = int(spec["batch_size"])
    accum = 1 if spec.get("accum") is None else int(spec["accum"])  # micro-batches per optimizer step; batch_size stays the whole batch
    if accum < 1 or bs % accum:
        raise ValueError(f"spec.accum={accum} must divide batch_size={bs}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device(device_name())
    cap_vram(float(os.environ.get("ROBOTICS_VRAM_RESERVE_GIB", "1.0")))

    pol = spec["policy"]
    n_obs = int(pol.get("n_obs_steps", 2))
    horizon = int(pol.get("horizon", 16))
    n_act = int(pol.get("n_action_steps", 8))
    samp = sampling_settings(spec, horizon, n_act, n_obs)
    drop_last = samp["drop_last"]
    data = make_data(spec, n_obs, horizon, drop_last, allow_partial=allow_partial, success_only=samp["success_only"],
                     action_shift=samp.get("action_shift", 0))
    pos = data["positions"]
    if len(pos) == 0:
        raise ValueError(f"no valid training position (sampling {samp})")
    if samp["task_balanced"] and data.get("position_tasks") is None:
        raise ValueError("sampling.task_balanced is implemented for dataset.type mt50_144 only")
    noise_sigma = state_noise_sigma(samp["state_noise"], data["state_dim"]) if samp["state_noise"] else None
    fov_on = bool(data.get("fovea")) and bool(pol.get("fovea"))
    if bool(pol.get("fovea")) != bool(data.get("fovea")):
        raise ValueError("policy.fovea and dataset.fovea must be set together")
    cfg = build_config(spec, data["image_keys"], data["image_shape"], data["state_dim"], data["action_dim"], data["num_tasks"],
                       **({"fovea": data["fovea"], "stats": data["stats"]} if fov_on else {}))
    # Stored frames are never enlarged: a policy that resizes to more than the store holds was pointed at the
    # wrong store (e.g. the 212 px recipe at the 144 px store), and evaluation would see sharper images.
    resize_to = getattr(cfg, "image_resize_shape", None)
    if data.get("image_size") and resize_to is not None and max(resize_to) > int(data["image_size"]):
        raise ValueError(f"policy.image_resize_shape {tuple(resize_to)} is larger than the store's {data['image_size']} px frames")
    tasks_meta = _TasksMeta(data["tasks"])
    stats = _stats_to_tensors(data["stats"])
    pre, post = make_tinyflow_pre_post_processors(cfg, dataset_stats=stats, dataset_meta=tasks_meta)
    policy = TinyflowPolicy(cfg, dataset_meta=tasks_meta).to(device)
    # getattr: an extra seed's box may still hold the vendored policy from before this option existed
    backbone = getattr(cfg, "vision_backbone", None)
    ck, ck_path = load_latest(run_dir)
    weights_info = None
    if backbone and ck is None:  # before the EMA copy is made; a resumed run has them in its checkpoint
        weights_info = load_backbone_weights(policy, backbone)
    counts = param_counts(policy)
    n_params = counts["params"]
    opt_cfg = cfg.get_optimizer_preset()
    # all parameters in one group, or with a backbone: [the rest, the trainable backbone parameters at their
    # own learning rate]; frozen parameters are in no group
    opt = opt_cfg.build(policy.get_optim_params())
    sched = cfg.get_scheduler_preset().build(opt, num_training_steps=steps)

    ema_cfg = spec.get("ema")
    ema = WeightEMA(policy, **{k: v for k, v in ema_cfg.items() if k in ("power", "max_decay")}) if ema_cfg else None
    step, consumed = 0, 0
    if ck is not None:
        policy.load_state_dict(ck["policy"])
        if ema is not None:
            if "ema" not in ck:
                raise RuntimeError("spec asks for EMA but the checkpoint has none: refusing to mix recipes")
            ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        # `consumed` is an offset into one sampler's stream: it means nothing under other sampling settings.
        # A checkpoint from before spec["sampling"] existed was written under the defaults.
        ck_samp = ck.get("sampling") or sampling_settings({}, horizon, n_act, n_obs)
        if ck_samp != samp:
            raise RuntimeError(f"spec sampling {samp} differs from the checkpoint's {ck_samp}: refusing to mix recipes")
        step, consumed = int(ck["step"]), int(ck["consumed"])
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        if ck["rng"].get("mps") is not None and device.type == "mps":
            torch.mps.set_rng_state(ck["rng"]["mps"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        log("resumed", step=step, from_ckpt=str(ck_path))
    info = read_json(run_dir / "run.json", {}) or {}
    info.update({"params": n_params, "params_by_module": {n: sum(p.numel() for p in m.parameters()) for n, m in policy.named_children()}})
    # the sampling this run really trains with (defaults included), for results.py and the reports
    info["sampling"] = {**samp, "positions": int(len(pos))}
    if data.get("position_tasks") is not None:
        per_task = np.unique(data["position_tasks"], return_counts=True)[1]
        info["sampling"].update(tasks=int(len(per_task)), positions_per_task_min=int(per_task.min()), positions_per_task_max=int(per_task.max()))
    if backbone:
        info.update({"params_trainable": counts["params_trainable"], "params_frozen": counts["params_frozen"],
                     "optimizer_groups": [{"lr": g["lr"], "params": sum(p.numel() for p in g["params"])} for g in opt.param_groups]})
        if weights_info is not None:
            info["backbone_weights"] = weights_info
    atomic_write_json(run_dir / "run.json", info)
    if step >= steps:
        export_pretrained(run_dir, ema.model if ema is not None else policy, pre, post)
        drop_ckpts(run_dir)
        return {"step": step, **(counts if backbone else {"params": n_params}), "done": True}

    from robotics.mt50_data import ResumableSampler, gpu_decode

    if samp["task_balanced"]:
        from robotics.mt50_data import TaskBalancedSampler

        sampler = TaskBalancedSampler(pos, data["position_tasks"], seed, consumed=consumed)
    else:
        sampler = ResumableSampler(pos, seed, epoch=consumed // len(pos), offset=consumed % len(pos))
    nw = int(os.environ.get("ROBOTICS_NUM_WORKERS", "4"))
    dl = torch.utils.data.DataLoader(
        data["dataset"], batch_size=bs, sampler=sampler, num_workers=nw, collate_fn=data["collate"],
        pin_memory=torch.cuda.is_available(), drop_last=True, persistent_workers=False, prefetch_factor=4 if nw else None,
        # workers ignore SIGTERM: a cgroup-wide TERM must reach only the main process, whose
        # Control handler turns it into a checkpoint at the next step boundary
        worker_init_fn=ignore_stop_signals if nw else None,
    )
    it = iter(dl)
    metrics_f = open(run_dir / "metrics.jsonl", "a")
    t_last_ck = time.monotonic()
    t_start = time.monotonic()
    active_s = 0.0
    win_t, win_steps, win_data = time.monotonic(), 0, 0.0
    loss_acc, n_acc = 0.0, 0

    def on_pause():
        # Nothing to free: the tiny model holds ~1-2 GB; a pause is for compute/heat only.
        torch.cuda.synchronize() if torch.cuda.is_available() else None

    norm_image = None
    if fov_on:
        # the fovea is normalized by the very step that normalizes observation.image
        from lerobot.configs import FeatureType

        norm_step = next(s_ for s_ in pre.steps if type(s_).__name__ == "NormalizerProcessorStep")

        def norm_image(x):
            return norm_step._apply_transform(x, "observation.image", FeatureType.VISUAL)

    aux_acc, aux_n = 0.0, 0
    amp = spec.get("amp")  # None (fp32, MINERVA's setting) or "bf16"
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if amp == "bf16" else (lambda: torch.autocast("cuda", enabled=False))
    profile = os.environ.get("ROBOTICS_PROFILE") == "1"
    prof = {"decode_s": 0.0, "pre_s": 0.0, "fwd_bwd_opt_s": 0.0}
    policy.train()
    step0 = step
    try:
        while step < steps and (max_steps is None or step < max_steps):
            ctl.boundary(on_pause=on_pause, step=step, phase="train", run=run_dir.name)
            t0 = t_after_ctl = time.monotonic()  # pauses and throttle sleeps are not GPU time
            batch = next(it)
            t_data = time.monotonic() - t_after_ctl
            if noise_sigma is not None:
                add_state_noise(batch, noise_sigma, seed, step)
            img_keys = data["image_keys"]
            if profile:
                torch.cuda.synchronize()
                tp = time.monotonic()
            if data["decode"] == "gpu":
                k0 = img_keys[0]
                batch[k0] = gpu_decode(batch[k0], batch.pop(k0 + ".lengths"), int(batch.pop(k0 + ".n_obs")), device).float().div_(255.0)
                if fov_on:
                    kf = "observation.fovea"
                    batch[kf] = gpu_decode(batch[kf], batch.pop(kf + ".lengths"), int(batch.pop(kf + ".n_obs")), device).float().div_(255.0)
            else:
                for k in img_keys + (["observation.fovea"] if fov_on else []):
                    if k in batch and batch[k].dtype == torch.uint8:
                        batch[k] = batch[k].to(device, non_blocking=True).float().div_(255.0)
            extras = None
            if fov_on:
                # the processor pipeline keeps only the keys it knows: carry these around it
                extras = {k: batch.pop(k) for k in ("observation.fovea", "state_aux", "state_aux_mask")}
            if profile:
                torch.cuda.synchronize()
                prof["decode_s"] += time.monotonic() - tp
                tp = time.monotonic()
            batch = pre(batch)
            if extras is not None:
                batch["observation.fovea"] = norm_image(extras["observation.fovea"].to(device, non_blocking=True))
                batch["state_aux"] = extras["state_aux"].to(device, non_blocking=True)
                batch["state_aux_mask"] = extras["state_aux_mask"].to(device, non_blocking=True)
            if profile:
                torch.cuda.synchronize()
                prof["pre_s"] += time.monotonic() - tp
                tp = time.monotonic()
            if accum == 1:
                with amp_ctx():
                    loss, logd = policy.forward(batch)
                if logd is not None and "state_aux_loss" in logd:
                    aux_acc += float(logd["state_aux_loss"])
                    aux_n += 1
                loss.backward()
            else:
                # the micro-batch losses sum to the whole batch's loss (micro_batches), so the gradients
                # that pile up in .grad are the whole batch's
                loss = None
                for part in micro_batches(batch, accum, bool(getattr(cfg, "do_mask_loss_for_padding", True))):
                    with amp_ctx():
                        part_loss, logd = policy.forward(part)
                    if logd is not None and "state_aux_loss" in logd:
                        aux_acc += float(logd["state_aux_loss"])
                        aux_n += 1
                    part_loss.backward()
                    loss = part_loss.detach() if loss is None else loss + part_loss.detach()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), opt_cfg.grad_clip_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            if ema is not None:
                ema.update(policy, step)
            if profile:
                torch.cuda.synchronize()
                prof["fwd_bwd_opt_s"] += time.monotonic() - tp
            step += 1
            consumed += bs
            loss_acc += float(loss.detach())
            n_acc += 1
            win_steps += 1
            win_data += t_data
            active_s += time.monotonic() - t0
            if step % 200 == 0 or step == steps:
                now = time.monotonic()
                rec = {
                    "t": time.time(), "step": step, "loss": loss_acc / max(1, n_acc), "lr": sched.get_last_lr()[0],
                    "steps_per_s": win_steps / max(1e-6, now - win_t), "data_wait_frac": win_data / max(1e-6, now - win_t),
                    "peak_vram_mib": torch.cuda.max_memory_allocated() // 2**20 if torch.cuda.is_available() else 0,
                    "reserved_vram_mib": torch.cuda.max_memory_reserved() // 2**20 if torch.cuda.is_available() else 0,
                    "amp": amp,
                }
                if len(opt.param_groups) > 1:
                    rec["lr_backbone"] = sched.get_last_lr()[1]
                if accum > 1:
                    rec["accum"] = accum
                if aux_n:
                    rec["state_aux_loss"] = aux_acc / aux_n
                    aux_acc, aux_n = 0.0, 0
                if profile:
                    rec.update({k: round(v / max(1, win_steps), 4) for k, v in prof.items()})
                    prof = dict.fromkeys(prof, 0.0)
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                win_t, win_steps, win_data, loss_acc, n_acc = now, 0, 0.0, 0.0, 0
            if time.monotonic() - t_last_ck >= CKPT_EVERY_S:
                save_ckpt(run_dir, policy, opt, sched, step, consumed, ctl, ema, samp)
                t_last_ck = time.monotonic()
            if max_wall_s is not None and time.monotonic() - t_start > max_wall_s:
                break
    except Yield:
        save_ckpt(run_dir, policy, opt, sched, step, consumed, ctl, ema, samp)
        gpu_hours_add(run_dir, active_s, "train")
        raise
    finally:
        metrics_f.close()
    gpu_hours_add(run_dir, active_s, "train")
    save_ckpt(run_dir, policy, opt, sched, step, consumed, ctl, ema, samp)
    done = step >= steps
    if done:
        export_pretrained(run_dir, ema.model if ema is not None else policy, pre, post)
        drop_ckpts(run_dir)
    res = {"step": step, "params": n_params, "done": done, "active_s": active_s}
    if backbone:  # what a measure_train job is read for
        res.update({"params_trainable": counts["params_trainable"], "params_frozen": counts["params_frozen"],
                    "steps_per_s_active": (step - step0) / max(1e-6, active_s),
                    "peak_vram_mib": torch.cuda.max_memory_allocated() // 2**20 if torch.cuda.is_available() else 0,
                    "reserved_vram_mib": torch.cuda.max_memory_reserved() // 2**20 if torch.cuda.is_available() else 0})
    return res
