# MINT-4B reproduction: Stage 1 record

Date: 2026-07-17

## Revisions and artifacts

- MINT source: `e839375ca39c09ce9d0fdbabe8d5866497ab24b3`
- Transformers `fix/lerobot_openpi`: `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`
- LeRobot: `0.4.3`
- Policy revision: `9e5c72e4044d94c3f77046427db84b84f3f68fb1`
- Policy SHA-256: `e0248497a1a9b750249ac65945baa53ab2ad57a8e9941229a7bf3ed0e6d218c9`
- Tokenizer revision: `cf061fe46497f95e768f845f007646a85c883df3`
- Tokenizer SHA-256: `f0c4bebe96be6d3db9f45321d16623b56dea78c5772b8205ac7b45cb8c123ccc`

## Environment

- Python 3.12.13
- NVIDIA GeForce RTX 5080, 16,303 MiB VRAM, compute capability 12.0
- PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128
- MuJoCo 3.8.1 through `hf-libero` 0.1.4
- Headless renderer: EGL

LeRobot 0.4.3 normally pins PyTorch below 2.8. That build does not contain
RTX 5080 (`sm_120`) kernels, so the environment intentionally uses the
known-working PyTorch 2.11 CUDA 12.8 build already validated by the local
Isaac Lab installation.

## Completed checks

1. CUDA BF16 matrix multiplication: passed.
2. LIBERO Spatial task 0 creation and deterministic reset: passed.
3. Both 256x256 RGB observations: passed.
4. EGL render and no-op simulator step: passed.
5. Released SDAT weight load: zero missing and zero unexpected keys.
6. Released MINT-4B policy load: passed.
7. Synthetic-token, two-camera action-chunk inference: passed with finite
   output of shape `[1, 16, 7]` and intent shape `[1, 32]`.
8. Authenticated exact PaliGemma tokenizer load: passed as
   `GemmaTokenizerFast` with vocabulary size 257,153.
9. Real closed-loop rollout on LIBERO Spatial task 0, fixed init state 0:
   passed. MINT succeeded in 78 control steps with reward 1.0.

## Measurements

- Policy parameters: 3,512,186,668
- BF16 parameters: 3,497,036,912
- FP32 parameters: 15,149,756
- Policy load time: 27.38 seconds
- Static CUDA allocation: 7,054,774,784 bytes
- Synthetic action-chunk latency: 0.379 seconds
- Synthetic inference peak CUDA allocation: 7,173,295,104 bytes
- First real rollout wall time, including environment/video overhead: 14.56 seconds

## Upstream compatibility fixes

The published policy `config.json` contains SDAT architecture fields that the
released `MINTConfig` dataclass omitted. LeRobot's strict decoder rejected the
checkpoint. The local source declares those serialized fields and still
refreshes them from the verified tokenizer `config.yaml`.

## Stage 1 outcome

Stage 1 is complete. The Hugging Face account has accepted the Gemma license,
and the exact `google/paligemma-3b-pt-224` tokenizer is used. The stock LeRobot
multi-suite command creates all 40 EGL contexts before loading MINT and runs
out of GPU memory on 16 GB. `scripts/eval_libero_sequential.py` preserves the
same official processors and rollout loop while creating one task and one
fixed initial-state environment at a time. Its JSONL output is durable and
resumable per episode.

## Training feasibility note

The released configuration trains approximately 3.5B parameters end to end.
Even an optimistic lower bound using BF16 parameters, gradients, and both Adam
moments is 26.07 GiB before activations. Consequently, the paper's 8k/10k
MINT-4B learning curve cannot be reproduced with the released trainer on a
single 16 GB GPU. The public checkpoint can be evaluated, but its exact
training iteration cannot be verified from its config or safetensors metadata.
Table VII reports the learning curve through 10k, whereas Appendix B states
that the main LIBERO policies were trained for 30k iterations. An end-to-end
training reproduction requires distributed sharding/offload or substantially
more aggregate GPU memory.

## Evidence files

- `logs/stage1_cuda_libero.log`
- `artifacts/stage1_libero_render.png`
- `logs/stage1_model_load.log`
- `results/stage1_model_load.json`
- `logs/stage1_synthetic_inference.log`
- `results/stage1_synthetic_inference.json`
- `logs/stage1_authenticated_tokenizer.log`
- `logs/eval_preflight_spatial_t0.log`
- `outputs/eval_preflight_spatial_t0/episodes.jsonl`
- `outputs/eval_preflight_spatial_t0/summary.json`
