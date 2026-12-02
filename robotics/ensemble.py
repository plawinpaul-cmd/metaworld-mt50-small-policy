"""Seed ensemble: N trained runs of one recipe acting as one policy (eval_run params.members).

At every inference call each member gets the same observation through its OWN pre-processor (its own
normalization stats), acts through its own select_action (its own observation history and action
queue), and its action goes through its OWN post-processor back to the env's action units. The
ensemble's action is the plain mean of those unnormalized actions.

Why per step and not per chunk: with chunk execution (temporal_ensemble_coeff None, n_action_steps k)
every member predicts a chunk on the same call and then pops it one step at a time. All members are
reset together and use the same k, so they refill on the same calls (checked on every call), and the
mean of the members' t-th popped actions is exactly the t-th action of the mean chunk: the mean is
taken element by element either way. Doing it this way reuses each member's own select_action
unchanged (fovea cut, observation queues), so a 1-member ensemble is the member itself.

Why unnormalized: each member keeps its own normalization, and the only space all members share is
the env's action space. For MIN_MAX or MEAN_STD action normalization with equal stats (seed replicates
of one dataset) the unnormalizer is affine, so the mean is the same in either space.

Params of the ensemble = the sum of its members' parameters (nn.ModuleList: parameters() covers all).

What lerobot's eval reads on the policy (scripts/lerobot_eval.py, v0.6.1; checked against the vendored copy):
eval_policy: isinstance(policy, PreTrainedPolicy), policy.config.save_predicted_video (getattr), policy.training,
policy.eval(), policy.train(mode). rollout: isinstance(policy, nn.Module), policy.reset(), policy.select_action(obs)
under torch.inference_mode, hasattr(policy, "use_original_modules"), and with save_predicted_video
policy.last_predicted_latents / decode_predicted_latents. PreTrainedPolicy is an abc.ABC, so the ensemble is
registered as a virtual subclass (bottom of this file) instead of inheriting its abstract training/hub API, which
an ensemble does not have. config = member 0's (check_compatible makes the members agree on what eval reads);
an ensemble refuses save_predicted_video because there is no meaningful mean of predicted latents.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from torch import nn

COMBINE = ("mean of the members' unnormalized actions (each member's own pre/post-processor); with chunk "
           "execution the members refill in lockstep, so this is the mean of their predicted action chunks")
# Config fields every member must share: they decide what an action and an observation mean, and when
# a member replans.
SAME_FIELDS = ("type", "n_obs_steps", "horizon", "n_action_steps", "temporal_ensemble_coeff", "adaptive_horizon",
               "bid_samples", "rtc_weight", "task_to_index", "fovea", "image_obs_steps")


def _copy_obs(obs: dict) -> dict:
    """A private copy per member: a pre-processor may write into its input."""
    out = {}
    for k, v in obs.items():
        if torch.is_tensor(v):
            out[k] = v.clone()
        elif isinstance(v, list):
            out[k] = list(v)
        elif isinstance(v, dict):
            out[k] = _copy_obs(v)
        else:
            out[k] = v
    return out


def _queue_len(m: nn.Module) -> int | None:
    q = getattr(m, "_queues", None)
    if isinstance(q, dict) and "action" in q:
        return len(q["action"])
    return None


def check_compatible(cfgs: Sequence[Any]) -> None:
    """Refuse an ensemble whose members would not act on the same observation the same way."""
    if not cfgs:
        raise ValueError("an ensemble needs at least one member")
    c0 = cfgs[0]
    for i, c in enumerate(cfgs[1:], 1):
        for f in SAME_FIELDS:
            a, b = getattr(c0, f, None), getattr(c, f, None)
            if a != b:
                raise ValueError(f"ensemble member {i} differs from member 0 in {f}: {b!r} != {a!r}")
        for attr in ("input_features", "output_features"):
            fa, fb = getattr(c0, attr, None) or {}, getattr(c, attr, None) or {}
            sa = {k: tuple(getattr(v, "shape", ())) for k, v in fa.items()}
            sb = {k: tuple(getattr(v, "shape", ())) for k, v in fb.items()}
            if sa != sb:
                raise ValueError(f"ensemble member {i} differs from member 0 in {attr}: {sb} != {sa}")


class SeedEnsemble(nn.Module):
    """Drop-in policy for lerobot's rollout: pass `identity` as its pre- and post-processor (each member
    applies its own inside select_action)."""

    def __init__(self, members: Sequence[nn.Module], preprocessors: Sequence[Callable], postprocessors: Sequence[Callable]):
        super().__init__()
        if not (len(members) == len(preprocessors) == len(postprocessors) >= 1):
            raise ValueError("members, preprocessors and postprocessors must be non-empty and the same length")
        self.members = nn.ModuleList(members)
        self._pre = list(preprocessors)
        self._post = list(postprocessors)
        self.config = getattr(members[0], "config", None)
        if any(getattr(getattr(m, "config", None), "save_predicted_video", False) for m in members):
            raise ValueError("a seed ensemble cannot save predicted video: members' predicted latents do not average")

    def reset(self) -> None:
        for m in self.members:
            m.reset()

    @torch.no_grad()
    def member_actions(self, batch: dict, **kwargs) -> list[torch.Tensor]:
        outs = []
        for m, pre, post in zip(self.members, self._pre, self._post):
            outs.append(post(m.select_action(pre(_copy_obs(batch)), **kwargs)))
        lens = [_queue_len(m) for m in self.members]
        if len(set(lens)) > 1:  # a member replanned on a different call: its chunk would mix observations
            raise RuntimeError(f"ensemble members out of lockstep (action queue lengths {lens})")
        return outs

    @torch.no_grad()
    def select_action(self, batch: dict, **kwargs) -> torch.Tensor:
        outs = self.member_actions(batch, **kwargs)
        return torch.stack(outs, dim=0).mean(dim=0)


# lerobot's eval_policy refuses anything that is not isinstance(policy, PreTrainedPolicy) (2026-11-25: queue job
# val30-ens-mt50v6d-l1-s1000-2000 failed 4 times on it). Register, don't inherit: see the module docstring.
PreTrainedPolicy.register(SeedEnsemble)


def identity(x):
    return x
