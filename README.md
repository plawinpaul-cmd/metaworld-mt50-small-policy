# A 9.6M-parameter policy for Meta-World MT50 (LeRobot v0.6.1 protocol)

Code, configurations and per-episode-group results for the paper in `paper/report.md`.
Author: Paul Plawin.

A 9,561,765-parameter image and proprioception policy (MINERVA's tinyflow architecture with an L1
action-chunk objective), trained from scratch and evaluated through the unmodified Meta-World
environment of LeRobot v0.6.1. All model and inference choices were made on validation reset seeds
(500000 and up), disjoint from the test seeds (1000 to 1049).

## Results (tier average of easy, medium, hard and very hard success, 50 test episodes per task)

| track | recipe | training seeds | per seed | mean ± std |
|---|---|---:|---|---|
| dataset only (2,500 public demos of lerobot/metaworld_mt50) | v8 | 5, fixed in advance | 92.63, 93.19, 93.29, 93.24, 94.67 | **93.40 ± 0.76** |
| dataset + disclosed scripted-expert demos | v6 + demos | 3 | 96.02, 97.71, 97.50 | **97.07 ± 0.92** |
| reference: Meta-World's scripted expert (privileged state) | none | none | 98.35 | none |

On the dataset-only track the 95% t-interval over seeds is 92.46 to 94.35, and every seed is above
92.3, the highest self-reported MT50 average on the Evo-SOTA leaderboard (a different harness; see
the paper, Section 5.7). The two tracks are reported separately and never mixed. Every number above
is in `results/` (one `eval_info.json` per evaluation, with per-task rates) and `results/results.csv`.
The `*-val30.json` files ran on the validation seeds (500000 and up) although their `role` field
reads "test"; `results.csv` labels each file by the seeds it used.

## Layout

- `robotics/`: training (`train_loop.py`), evaluation (`evaluate.py`, LeRobot's own rollout per task),
  data (`mt50_convert.py` builds the 144 px store from lerobot/metaworld_mt50, `mt50_data.py` reads it,
  `mt50_expert.py` generates scripted-expert and recovery demos for the disclosed track,
  `mt50_fovea_convert.py` and `fovea.py` for v6), the start-layout overlap audit and the
  scripted-expert evaluation (`mt50_audit.py`), and the job runner (`run_job.py`).
- `configs/queue.json`: every job behind the reported numbers (data builds, the 8 training runs, their
  evaluations, the audit and the expert runs), with the exact specs.
- `patches/minerva/`: our two local commits to MINERVA's tinyflow policy (fovea view and an optional
  pretrained backbone; both off by default, and v8 uses neither). `config/tinyflow-mps.patch` is only
  for training on Apple GPUs.
- `results/`, `paper/`, `CHECKPOINTS.md` (hashes; the weights are released separately).

Code comments mention design notes (docs/V6-FOVEA.md, docs/V7-PRETRAINED.md) and unit tests from the
working repository that are not part of this release; the paper covers the same material.

## Reproduce

Environment of every reported run: Python 3.12.3, torch 2.11.0 (CUDA 12.8 build on Linux),
torchvision 0.26.0, LeRobot 0.6.1 from k1000dai/MINERVA at commit 64c3cc8 plus the two patches here,
Meta-World 3.0.0, MuJoCo 3.3.2, gymnasium 1.3.0 (`requirements.txt`).

```
git clone https://github.com/k1000dai/MINERVA && cd MINERVA && git checkout 64c3cc8
git am ../patches/minerva/tinyflow-local-patches.mbox
pip install -e . && pip install -r ../requirements.txt
cd .. && mkdir -p work && cp configs/queue.json work/queue.json
export ROBOTICS_ROOT=$PWD/work
python -m robotics.run_job --job convert-mt50          # 144 px store from lerobot/metaworld_mt50
python -m robotics.run_job --job convert-mt50-fovea    # listed as a need of v8 (only v6 reads it)
python -m robotics.run_job --job mt50v8-l1-seed1000    # train 100,000 steps, then validation + 10-episode test
python -m robotics.run_job --job tight50-mt50v8-l1-seed1000   # the 50-episode test reported above
```

A job exits 0 when done and 75 when stopped; run it again to resume from its last checkpoint. One
100,000-step run takes about 8.6 GPU-hours on a 6 GB laptop GPU; seeds 3000 to 5000 use gradient
accumulation (`"accum": 4`, the same whole-batch loss) to fit beside other GPU work. Seeds 1000 and
2000 were trained on Apple GPUs (`robotics/remote_seed.py`, `config/tinyflow-mps.patch`, JPEG
decode on the CPU), and seeds 3000 and 4000 moved from a Mac to the CUDA host mid-run; the paper's
hardware disclosure gives the steps.

## License

Our code is Apache-2.0 (`LICENSE`). MINERVA and LeRobot are Apache-2.0 (Hugging Face and the MINERVA
authors); the patches in `patches/minerva/` modify MINERVA's files and keep its license. The dataset
lerobot/metaworld_mt50 and Meta-World keep their own licenses.
