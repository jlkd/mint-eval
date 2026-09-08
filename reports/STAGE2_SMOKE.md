# MINT-4B LIBERO 1-state × 40-task smoke evaluation

Date: 2026-07-17

## Protocol

- Released `huangrm/MINT-libero` policy and `huangrm/MINT-tokenizer-libero`
- All 40 tasks in LIBERO Spatial, Object, Goal, and LIBERO-10
- Fixed initialization index 0 for each task
- Seed 42
- Four actions executed from each 16-action prediction chunk
- Official LeRobot observation/environment processors and rollout loop
- Sequential task construction to stay within 16 GB VRAM

## Result

| Suite | Successes | Trials | Rate |
|---|---:|---:|---:|
| LIBERO Spatial | 10 | 10 | 100% |
| LIBERO Object | 10 | 10 | 100% |
| LIBERO Goal | 10 | 10 | 100% |
| LIBERO-10 | 9 | 10 | 90% |
| **Overall** | **39** | **40** | **97.5%** |

The failed rollout was LIBERO-10 task 8, initialization 0: `put both
moka pots on the stove`. This smoke result is a functional gate, not a
paper-grade estimate; one rollout per task has very wide statistical
uncertainty.

The 40 rollouts took 606.56 seconds after policy startup. The same-task EGL
context reuse path was separately checked on Spatial task 0, initialization
states 0 and 1; both succeeded.

## Evidence

- `outputs/eval_stage_1x40_sequential/episodes.jsonl`
- `outputs/eval_stage_1x40_sequential/summary.json`
- `logs/eval_stage_1x40_sequential.log`
- `outputs/eval_stage_1x40_sequential/videos/`
- `outputs/eval_reuse_preflight/episodes.jsonl`
- `logs/eval_reuse_preflight.log`
