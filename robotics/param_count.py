"""Exact parameter counts for every train_eval config in the queue (CPU only, no data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def count(spec: dict) -> dict:
    import torch  # noqa: F401
    from lerobot.policies.tinyflow.modeling_tinyflow import TinyflowPolicy

    from robotics.train_loop import build_config

    if spec["dataset"]["type"] == "mt50_144":
        keys, shape, sd, ad, nt = ["observation.image"], (3, 480, 480), 4, 4, 50
    else:  # LIBERO: 2 cameras 256x256, 8-D state, 7-D action, 40 tasks
        keys, shape, sd, ad, nt = ["observation.images.image", "observation.images.image2"], (3, 256, 256), 8, 7, 40
    pol = dict(spec["policy"])
    pol.pop("num_tasks", None)
    pol.pop("distill_teacher_path", None)
    cfg = build_config({**spec, "policy": pol}, keys, shape, sd, ad, nt)
    cfg.device = "cpu"
    p = TinyflowPolicy(cfg)
    total = sum(x.numel() for x in p.parameters())
    return {"total": total, "by_module": {n: sum(x.numel() for x in m.parameters()) for n, m in p.named_children()}}


if __name__ == "__main__":
    q = json.loads(Path(sys.argv[1]).read_text())
    out = {}
    for j in q["jobs"]:
        if j.get("kind") == "train_eval":
            out[j["id"]] = count(j["spec"])
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
