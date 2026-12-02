"""Training dataset over the converted Meta-World MT50 store (see mt50_convert.py).

Each item mirrors what LeRobotDataset gives tinyflow with delta_timestamps:
  observation.image  (n_obs, 3, 144, 144) uint8 (or raw JPEG bytes when decode='gpu')
  observation.state  (n_obs, 4) float32
  action             (horizon, 4) float32, frames i-(n_obs-1) .. i-(n_obs-1)+horizon-1
  action_is_pad      (horizon,) bool, True where the index fell outside the episode
  task_index, timestamp
Indices outside the episode are clamped to its first/last frame (LeRobot's padding rule).

With fovea=True (docs/V6-FOVEA.md) every store must carry complete fovea sidecars (<store>/fovea/), and
each item also has
  observation.fovea  (n_img, 3, 144, 144): the native-resolution window around the end effector
  state_aux          (9,) float32 and state_aux_mask (9,) bool: training-only auxiliary targets
where n_img = image_obs_steps (images of the most recent steps only; the state keeps n_obs steps).

Which frames can be the current frame, and how often each is drawn, is the trainer's spec["sampling"]
(train_loop.sampling_settings): MT50Store.valid_positions(drop_last, success_only) and the two samplers at
the end of this file.

fovea_obs_steps (recipe v7) serves the fovea for fewer steps than the image: the last k of the image steps.
action_shift (recipe v8, spec["sampling"]["action_shift"]) relabels the public base store so that each frame
carries the action computed from it, not the one that led to it (MT50Store._realign_base).

fovea_root (recipe v7) takes the base store's sidecars from another store of the same frames, e.g. the 212 px
store data/mt50_212 with the windows of data/mt50_144/fovea (each sidecar's index must equal its shard's).
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import torch

from robotics.common import DATA, ensure_open_files, read_json

STORE = DATA / "mt50_144"
PUBLIC_REPO = "lerobot/metaworld_mt50"  # the base stores converted from it (mt50_144, mt50_212) name it in meta.json
# mmap (default; CUDA host) or pread: a seed trained on a Mac reads each JPEG with pread and no page cache
# (F_NOCACHE), because the mapped pages of a 12 GB store pile up as active memory, and a memory guard
# on a shared 16 GB Mac counts them as used (available memory 60% -> 21% in 10 min, 2026-11-23).
STORE_IO = os.environ.get("ROBOTICS_STORE_IO", "mmap")


class PreadBlob:
    """The slice of np.memmap that MT50Store uses, as one pread per JPEG."""

    def __init__(self, path: Path):
        import fcntl

        self.fd = os.open(path, os.O_RDONLY)
        if hasattr(fcntl, "F_NOCACHE"):  # macOS
            fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)

    def __getitem__(self, sl: slice) -> np.ndarray:
        n = int(sl.stop) - int(sl.start)
        return np.frombuffer(os.pread(self.fd, n, int(sl.start)), dtype=np.uint8)


def _blob(path: Path):
    return PreadBlob(path) if STORE_IO == "pread" else np.memmap(path, dtype=np.uint8, mode="r")


class MT50Store:
    """One or more converted stores (the dataset, optionally plus scripted-expert demos)."""

    def __init__(self, root: Path = STORE, allow_partial: bool = False, extra: list[str] | None = None,
                 clip_action: bool = False, merge_tasks: dict[str, str] | None = None, fovea: bool = False,
                 fovea_root: Path | None = None, action_shift: int = 0):
        roots = [root] + [DATA / e for e in (extra or [])]
        action_shift = int(action_shift)
        if action_shift < 0:
            raise ValueError(f"action_shift must be >= 0, got {action_shift}")
        self.fovea = None  # {"K", "frame", "P"} when the fovea sidecars are loaded
        fov_blobs, fov_off, aux, aux_mask = [], [], [], []
        self.meta = read_json(root / "meta.json")
        if not self.meta:
            raise FileNotFoundError(f"{root}/meta.json missing: run the convert_mt50 job first")
        if not self.meta.get("complete") and not allow_partial:
            raise FileNotFoundError("MT50 conversion is not complete")
        if action_shift and self.meta.get("repo") != PUBLIC_REPO:
            raise ValueError(f"action_shift realigns the public {PUBLIC_REPO} store only; the base store {root} is "
                             f"{self.meta.get('repo')!r} (the generated stores already pair each action with the state it was computed from)")
        in_base: list[np.ndarray] = []
        base_eps: list[int] = []
        cols = {k: [] for k in ("state", "action", "episode_index", "frame_index", "index", "task_index", "timestamp", "next_success")}
        self.blobs, shard_of, off_in = [], [], []
        self.ep_from, self.ep_to = {}, {}
        # every shard (and every fovea sidecar) is mapped below and holds one descriptor each
        ensure_open_files(sum(len(list((r / "shards").glob("*.npz"))) for r in roots) * (2 if fovea else 1))
        for r in roots:
            m = read_json(r / "meta.json")
            if not m or (r != root and not m.get("complete")):
                raise FileNotFoundError(f"{r} is not a complete store")
            eps = m["episodes"]
            self.ep_from.update(zip(eps["episode_index"], eps["from"]))
            self.ep_to.update(zip(eps["episode_index"], eps["to"]))
            if r == root:
                base_eps = [int(e) for e in eps["episode_index"]]
            if fovea:
                from robotics.fovea import SIDECAR_META, same_projection

                # the base store may borrow the sidecars of another store of the same frames (fovea_root)
                fdir = (fovea_root if (fovea_root is not None and r == root) else r) / "fovea"
                fm = read_json(fdir / SIDECAR_META)
                if not fm or not fm.get("complete"):
                    raise FileNotFoundError(f"{fdir} is not complete: run that store's fovea job first")
                if self.fovea is None:
                    self.fovea = {"K": int(fm["K"]), "frame": int(fm["frame"]), "P": [float(x) for x in fm["P"]]}
                elif (int(fm["K"]), int(fm["frame"])) != (self.fovea["K"], self.fovea["frame"]) or not same_projection(fm["P"], self.fovea["P"]):
                    raise ValueError(f"{fdir} was cut with a different window or camera projection than the base store's fovea")
            for npz in sorted((r / "shards").glob("*.npz")):
                z = np.load(npz)
                for k in cols:
                    cols[k].append(z[k])
                si = len(self.blobs)
                self.blobs.append(_blob(npz.with_suffix(".bin")))
                shard_of.append(np.full(len(z["index"]), si, dtype=np.int32))
                in_base.append(np.full(len(z["index"]), r == root))
                off_in.append(np.stack([z["offsets"][:-1], z["offsets"][1:]], axis=1))
                if fovea:
                    side = fdir / npz.name
                    fz = np.load(side)
                    if not np.array_equal(fz["index"], z["index"]):
                        raise ValueError(f"{side} does not cover the frames of {npz}")
                    fov_blobs.append(_blob(side.with_suffix(".bin")))  # same position as self.blobs[si]
                    fov_off.append(np.stack([fz["offsets"][:-1], fz["offsets"][1:]], axis=1))
                    aux.append(fz["aux"].astype(np.float32))
                    aux_mask.append(fz["aux_mask"].astype(bool))
        order = np.argsort(np.concatenate(cols["index"]), kind="stable")
        self.cols = {k: np.concatenate(v)[order] for k, v in cols.items()}
        self.shard_of = np.concatenate(shard_of)[order]
        self.byte_range = np.concatenate(off_in)[order]
        if fovea:
            self.fov_blobs = fov_blobs
            self.fov_range = np.concatenate(fov_off)[order]
            self.aux = np.concatenate(aux)[order]
            self.aux_mask = np.concatenate(aux_mask)[order]
        self.action_shift = action_shift
        if action_shift:
            self._realign_base(np.concatenate(in_base)[order], base_eps, action_shift)
        self.n = len(self.cols["index"])
        self._idx = self.cols["index"]
        self.n_episodes = len(np.unique(self.cols["episode_index"]))
        self.meta = dict(self.meta)  # the two options below change this copy, never meta.json
        # Which of the benchmark's tasks a frame belongs to, for task-balanced sampling: the task index as the
        # stores wrote it. merge_tasks below changes only the index the policy is conditioned on.
        self.env_task = self.cols["task_index"].copy() if merge_tasks else self.cols["task_index"]
        if merge_tasks:
            # Train a task under another task's instruction string, e.g. push-back-v3 under the
            # string the stock LeRobot env gives it (push-v3's): both strings then map to one index.
            tasks = dict(self.meta["tasks"])
            ti = self.cols["task_index"]
            for src, dst in merge_tasks.items():
                ti[ti == tasks[src]] = tasks[dst]
                tasks[src] = tasks[dst]
            self.meta["tasks"] = tasks
        if clip_action:
            # The dataset stores the scripted expert's raw commands (xyz up to +-25); Meta-World
            # clips every action to [-1, 1]. Clip the targets the same way and recompute their stats.
            a = self.cols["action"]
            np.clip(a, -1.0, 1.0, out=a)
            stats = dict(self.meta["stats"])
            stats["action"] = {"min": a.min(0).tolist(), "max": a.max(0).tolist(),
                               "mean": a.mean(0, dtype=np.float64).tolist(), "std": a.std(0, dtype=np.float64).tolist(),
                               "count": [int(len(a))]}
            self.meta["stats"] = stats

    def _realign_base(self, base: np.ndarray, base_eps: list[int], k: int) -> None:
        """Pair each frame of the public dataset with the action computed FROM it (spec["sampling"]["action_shift"]).

        lerobot/metaworld_mt50 stores, on row t, the observation after the step together with the action that
        produced it: the scripted expert evaluated on the 39-D observation.environment_state of row t gives the
        action of row t+1, bit for bit, on every frame (1309 of 1309 frames of 20 episodes in 5 tasks, checked
        2026-11-26; row t's own action matches on 4% of them, all where the command is constant). Evaluation asks the
        policy for the action to take FROM the frame it sees, which is what the generated stores hold
        (mt50_expert.py records the state, then the expert's command for it). With k = 1 the base store's frame
        t gets row t+k's action and next_success as its label; the last k frames of each base episode have no
        such label and are dropped (the episode's ep_to moves back by k). Images, states and every other store
        are untouched. A frame whose successor is missing (a partially converted episode) keeps its row's label,
        but such an episode is never a current frame (valid_positions) and windows never leave their episode."""
        g, ep = self.cols["index"], self.cols["episode_index"]
        n = len(g)
        src = np.arange(n) + k
        ok = np.zeros(n, dtype=bool)
        inside = src < n
        ok[inside] = (ep[src[inside]] == ep[inside]) & (g[src[inside]] == g[inside] + k)
        take = base & ok
        for c in ("action", "next_success"):
            col = self.cols[c]
            col[take] = col[src[take]]  # the right side is a copy: rows read before any is written
        to = np.array([self.ep_to[int(e)] for e in ep], dtype=np.int64)
        keep = ~(base & (g >= to - k))
        self.cols = {c: v[keep] for c, v in self.cols.items()}
        self.shard_of, self.byte_range = self.shard_of[keep], self.byte_range[keep]
        if self.fovea is not None:
            self.fov_range, self.aux, self.aux_mask = self.fov_range[keep], self.aux[keep], self.aux_mask[keep]
        for e in base_eps:
            self.ep_to[e] = max(self.ep_from[e], self.ep_to[e] - k)

    def pos(self, global_index: int) -> int:
        return int(np.searchsorted(self._idx, global_index))

    def has(self, global_index: int) -> bool:
        p = np.searchsorted(self._idx, global_index)
        return p < self.n and self._idx[p] == global_index

    def jpeg(self, pos: int) -> np.ndarray:
        a, b = self.byte_range[pos]
        return np.asarray(self.blobs[self.shard_of[pos]][a:b])

    def fovea_jpeg(self, pos: int) -> np.ndarray:
        a, b = self.fov_range[pos]
        return np.asarray(self.fov_blobs[self.shard_of[pos]][a:b])

    def valid_positions(self, drop_last: int, success_only: bool = False) -> np.ndarray:
        """Positions usable as the 'current' frame (LeRobot EpisodeAwareSampler drop_n_last_frames).
        Episodes not fully present (partial conversion) are skipped. drop_last=0 keeps every frame up to an
        episode's last one, whose action targets past the episode end MT50Dataset pads and marks in
        action_is_pad. success_only also skips the episodes that never set next_success (demonstrations
        that ran to the 500-step limit without solving the task)."""
        if drop_last < 0:
            raise ValueError(f"drop_last must be >= 0, got {drop_last}")
        ep = self.cols["episode_index"]
        g = self._idx
        to = np.array([self.ep_to[int(e)] for e in ep])
        fr = np.array([self.ep_from[int(e)] for e in ep])
        keep = g < (to - drop_last)
        # whole episode present?
        u, c = np.unique(ep, return_counts=True)
        counts = dict(zip(u.tolist(), c.tolist()))
        full = np.array([counts[int(e)] == (t - f) for e, t, f in zip(ep, to, fr)])
        if success_only:
            solved = set(np.unique(ep[self.cols["next_success"]]).tolist())
            keep &= np.array([int(e) in solved for e in ep])
        return np.nonzero(keep & full)[0]


class MT50Dataset(torch.utils.data.Dataset):
    def __init__(self, store: MT50Store, n_obs_steps: int, horizon: int, decode: str = "cpu",
                 image_obs_steps: int | None = None, fovea_obs_steps: int | None = None):
        self.s = store
        self.n_obs = n_obs_steps
        self.horizon = horizon
        self.decode = decode
        # None: an image for every observation step (the original behaviour). k: only the last k steps.
        self.image_obs = image_obs_steps
        # None: a fovea window for every image step (the original behaviour). k: only the last k of them.
        self.fovea_obs = fovea_obs_steps
        self.obs_offsets = np.arange(1 - n_obs_steps, 1)
        self.act_offsets = np.arange(1 - n_obs_steps, 1 - n_obs_steps + horizon)

    def __len__(self):
        return self.s.n

    def _window(self, pos: int, offsets: np.ndarray):
        g = int(self.s.cols["index"][pos])
        ep = int(self.s.cols["episode_index"][pos])
        lo, hi = self.s.ep_from[ep], self.s.ep_to[ep] - 1
        want = g + offsets
        pad = (want < lo) | (want > hi)
        idx = np.clip(want, lo, hi)
        return np.searchsorted(self.s._idx, idx), pad

    def __getitem__(self, pos: int):
        from PIL import Image

        c = self.s.cols
        opos, opad = self._window(pos, self.obs_offsets)
        apos, apad = self._window(pos, self.act_offsets)
        ipos = opos if self.image_obs is None else opos[-self.image_obs:]
        if self.decode == "gpu":
            img = [self.s.jpeg(p) for p in ipos]  # numpy views; packed into ONE tensor per batch by collate
        else:
            img = torch.from_numpy(
                np.stack([np.asarray(Image.open(io.BytesIO(self.s.jpeg(p).tobytes()))) for p in ipos])
            ).permute(0, 3, 1, 2).contiguous()
        item = {
            "observation.image": img,
            "observation.state": torch.from_numpy(c["state"][opos]),
            "observation.state_is_pad": torch.from_numpy(opad),
            "action": torch.from_numpy(c["action"][apos]),
            "action_is_pad": torch.from_numpy(apad),
            "task_index": int(c["task_index"][pos]),
            "timestamp": float(c["timestamp"][pos]),
            "index": int(c["index"][pos]),
        }
        if self.s.fovea is not None:
            fpos = ipos if self.fovea_obs is None else ipos[-self.fovea_obs:]
            if self.decode == "gpu":
                item["observation.fovea"] = [self.s.fovea_jpeg(p) for p in fpos]
            else:
                item["observation.fovea"] = torch.from_numpy(
                    np.stack([np.asarray(Image.open(io.BytesIO(self.s.fovea_jpeg(p).tobytes()))) for p in fpos])
                ).permute(0, 3, 1, 2).contiguous()
            item["state_aux"] = torch.from_numpy(self.s.aux[pos].copy())
            item["state_aux_mask"] = torch.from_numpy(np.repeat(self.s.aux_mask[pos], 3))
        return item


def collate(items: list[dict]) -> dict:
    out = {}
    for k in items[0]:
        v = [it[k] for it in items]
        if k in ("observation.image", "observation.fovea") and isinstance(v[0], list):
            # One flat uint8 tensor + lengths per batch: returning one tensor per JPEG from the
            # workers costs one shared-memory fd each and hit EMFILE (measured 2026-11-03).
            flat = [a for seq in v for a in seq]
            out[k] = torch.from_numpy(np.concatenate(flat))
            out[k + ".lengths"] = torch.tensor([len(a) for a in flat], dtype=torch.int64)
            out[k + ".n_obs"] = torch.tensor(len(v[0]))
        elif isinstance(v[0], torch.Tensor):
            out[k] = torch.stack(v)
        else:
            out[k] = torch.tensor(v)
    return out


def gpu_decode(flat: torch.Tensor, lengths: torch.Tensor, n_obs: int, device) -> torch.Tensor:
    from torchvision.io import decode_jpeg

    parts = list(torch.split(flat, lengths.tolist()))
    dec = decode_jpeg(parts, device=device)
    b = len(parts) // n_obs
    return torch.stack(dec).view(b, n_obs, *dec[0].shape)


class ResumableSampler(torch.utils.data.Sampler):
    """Deterministic shuffled epochs over the valid positions; resumable from (epoch, offset)."""

    def __init__(self, positions: np.ndarray, seed: int, epoch: int = 0, offset: int = 0):
        self.positions = positions
        self.seed = seed
        self.epoch = epoch
        self.offset = offset

    def __iter__(self):
        while True:
            rng = np.random.default_rng([self.seed, self.epoch])
            perm = self.positions[rng.permutation(len(self.positions))]
            for i in range(self.offset, len(perm)):
                self.offset = i + 1
                yield int(perm[i])
            self.epoch += 1
            self.offset = 0

    def __len__(self):
        return 2**62


class TaskBalancedSampler(torch.utils.data.Sampler):
    """Every draw picks a task uniformly, then one of that task's valid positions uniformly, with replacement:
    a position's weight is 1 / (number of tasks x valid positions of its task). Tasks with short episodes are
    then drawn as often as tasks with long ones, which is how the benchmark's per-task average counts them.

    Like ResumableSampler the stream is a pure function of the seed: draw number i comes from block
    i // BLOCK, generated by default_rng([seed, STREAM, block]). So a run resumed with `consumed` draws
    behind it continues with exactly the draws an uninterrupted run would have made."""

    BLOCK = 1 << 16
    STREAM = 0x7A5C  # keeps these generators apart from ResumableSampler's default_rng([seed, epoch])

    def __init__(self, positions: np.ndarray, tasks: np.ndarray, seed: int, consumed: int = 0):
        positions, tasks = np.asarray(positions), np.asarray(tasks)
        if len(positions) == 0 or len(positions) != len(tasks):
            raise ValueError(f"need one task per valid position, got {len(positions)} positions and {len(tasks)} tasks")
        order = np.lexsort((positions, tasks))  # by task, then by position: independent of the caller's order
        self.positions = positions[order]
        self.task_ids, self.starts, self.counts = np.unique(tasks[order], return_index=True, return_counts=True)
        self.seed = seed
        self.consumed = int(consumed)

    def block(self, b: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, self.STREAM, b])
        t = rng.integers(0, len(self.task_ids), size=self.BLOCK)
        return self.positions[self.starts[t] + rng.integers(0, self.counts[t])]

    def __iter__(self):
        while True:
            b, off = divmod(self.consumed, self.BLOCK)
            draws = self.block(b)
            for i in range(off, self.BLOCK):
                self.consumed = b * self.BLOCK + i + 1
                yield int(draws[i])

    def __len__(self):
        return 2**62
