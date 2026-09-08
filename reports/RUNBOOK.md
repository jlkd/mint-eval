# MINT-4B LIBERO reproduction runbook

This runbook records the local procedure used to evaluate the released
MINT-4B checkpoint on 50 fixed initialization states for each of 40 LIBERO
tasks.

## Fixed artifacts

- MINT source: `e839375ca39c09ce9d0fdbabe8d5866497ab24b3`
- MINT policy: `huangrm/MINT-libero@9e5c72e4044d94c3f77046427db84b84f3f68fb1`
- Policy weight SHA-256:
  `e0248497a1a9b750249ac65945baa53ab2ad57a8e9941229a7bf3ed0e6d218c9`
- SDAT tokenizer:
  `huangrm/MINT-tokenizer-libero@cf061fe46497f95e768f845f007646a85c883df3`
- Tokenizer weight SHA-256:
  `f0c4bebe96be6d3db9f45321d16623b56dea78c5772b8205ac7b45cb8c123ccc`
- Transformers `fix/lerobot_openpi`:
  `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`
- LeRobot 0.4.3
- Python 3.12.13
- PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128

PyTorch 2.11 CUDA 12.8 is intentional. LeRobot 0.4.3's default PyTorch
constraint selects a CUDA build without RTX 5080 (`sm_120`) kernels.

## Required local configuration

The exact Gemma license must be accepted by the Hugging Face account, followed
by `hf auth login`. The evaluator uses the gated
`google/paligemma-3b-pt-224` tokenizer; it does not use a tokenizer mirror.

LIBERO reads `.libero/config.yaml`, which maps local assets and fixed initial
states from the installed `hf-libero` package and the demonstration datasets
under `/home/jykd/VLA-Mint`.

## Smoke evaluation

```bash
cd /home/jykd/mint-eval
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python scripts/eval_libero_sequential.py \
  --output-dir outputs/eval_stage_1x40_sequential \
  --episodes-per-task 1 \
  --record-first-task-per-suite
```

Result: 39/40 (97.5%). This is only a functional smoke gate.

## Paper-protocol evaluation

```bash
cd /home/jykd/mint-eval
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python scripts/eval_libero_sequential.py \
  --output-dir outputs/eval_paper_50x40 \
  --episodes-per-task 50 \
  --record-first-task-per-suite
```

Protocol details:

- Suites: Spatial, Object, Goal, LIBERO-10, in that order
- Tasks: 0 through 9 per suite
- Fixed initialization states: 0 through 49 per task
- Seeds: 42 through 91, computed as `42 + init_state_index`
- Action chunk: predict 16, execute 4
- Two 256×256 RGB cameras plus robot state and task language
- One policy instance and one task simulator active at a time
- The same task's MuJoCo/EGL context is reused across its 50 states

The final three points avoid the stock CLI's behavior of constructing all 40
EGL contexts before loading the policy, which exceeds 16 GB VRAM. Policy
processors and the control rollout itself remain LeRobot's official
implementations.

The command is resumable. On restart it reads `episodes.jsonl`, skips every
completed `(suite, task_id, init_state_index)` key, and resumes at the first
missing state. Each record is flushed and fsynced before progress advances.

## Monitoring

```bash
tail -f /home/jykd/mint-eval/logs/eval_paper_50x40.log
wc -l /home/jykd/mint-eval/outputs/eval_paper_50x40/episodes.jsonl
cat /home/jykd/mint-eval/outputs/eval_paper_50x40/summary.json
```

## Integrity validation and final report

During a run, an explicitly marked progress report can be generated with:

```bash
.venv/bin/python scripts/report_libero_eval.py \
  --input-dir outputs/eval_paper_50x40 \
  --output reports/EVALUATION_PROGRESS.md \
  --allow-incomplete
```

The final command intentionally has no `--allow-incomplete`:

```bash
.venv/bin/python scripts/report_libero_eval.py \
  --input-dir outputs/eval_paper_50x40 \
  --output reports/FINAL_EVALUATION.md
```

It refuses to write a final report unless all 2,000 expected keys are present,
unique, correctly seeded, in range, and structurally valid. The final report
includes per-suite and per-task results, Wilson 95% confidence intervals,
paper deltas, all failed state indices, runtime, and an SHA-256 digest of the
episode JSONL.
