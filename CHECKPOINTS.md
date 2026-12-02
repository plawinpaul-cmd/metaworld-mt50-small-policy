# Checkpoints

Not in this repository (about 37 MB each, 8 policies, about 300 MB in all). Each directory is a LeRobot
`pretrained_model` export: `config.json`, `model.safetensors` (38,260,420 bytes for v8), and the policy
pre/post-processor files with their normalization statistics. Each is a `.tar.gz` asset of release v1.0: https://github.com/plawinpaul-cmd/metaworld-mt50-small-policy/releases/tag/v1.0 (unpack into
`$ROBOTICS_ROOT/runs/<directory>/`).

| directory (relative to the run root) | recipe | training seed | sha256 of model.safetensors |
|---|---|---:|---|
| `runs/mt50v8-l1-seed1000/pretrained_model/` | v8 (dataset only) | 1000 | `d5459d0d0a343d9df8039099b872f49f050ad65cfc80c5fa80e8c14465da21e8` |
| `runs/mt50v8-l1-seed2000/pretrained_model/` | v8 (dataset only) | 2000 | `07d9fdd95cf6b20c5f8a898039bab05d99be5fda870f04d5a7a49be449edae56` |
| `runs/mt50v8-l1-seed3000/pretrained_model/` | v8 (dataset only) | 3000 | `a3328a6f12a937b8160166a6a750294da5608cbaeab4a482fe02ae0a45a0eede` |
| `runs/mt50v8-l1-seed4000/pretrained_model/` | v8 (dataset only) | 4000 | `6387e071b99d6b46894dade013315541693d237228db9c9a596290b2941564f5` |
| `runs/mt50v8-l1-seed5000/pretrained_model/` | v8 (dataset only) | 5000 | `69798946974de9391d701b3e56041fd441fb770683c927dc6f013a1d9f2492cb` |
| `runs/mt50v6-l1-seed1000/pretrained_model/` | v6 + demos (disclosed) | 1000 | `2e0abe2d1339d51fe3ab51f619d1b7150081334baff2c94137664856b70221a4` |
| `runs/mt50v6-l1-seed2000/pretrained_model/` | v6 + demos (disclosed) | 2000 | `c6195f0f00dad405f7a76ca8710b301a037de8e23569ad185e7f75d5dd72fba6` |
| `runs/mt50v6-l1-seed3000/pretrained_model/` | v6 + demos (disclosed) | 3000 | `f90e85f19b1ba388b948635f9fd7f2223b46977ef3549e5aebe27598e1f6d125` |

Evaluate one with an `eval_run` job in `configs/queue.json` once the directory is in place under
`$ROBOTICS_ROOT/runs/`.
