# MINT-4B training feasibility on the local RTX 5080

Date: 2026-07-17

## Finding

The released end-to-end MINT-4B training recipe cannot fit on this machine's
single RTX 5080 (16,303 MiB). Python 3.12 is not the constraint; CUDA memory is.
Evaluation fits and is running, but an 8k/10k full-model training reproduction
requires distributed sharding/offload or substantially larger aggregate GPU
memory.

## Measured model state

- Total parameters: 3,512,186,668
- Trainable parameters: 3,498,686,704
- Static CUDA allocation for loaded inference policy: 6.57 GiB
- Released config: `train_expert_only=false`, BF16 model, AdamW, gradient
  checkpointing enabled
- Frozen component: the SDAT VQ-VAE; the PaliGemma backbone is trainable

## Conservative lower bound

For 3,498,686,704 trainable parameters:

| State | Assumed storage | Memory |
|---|---:|---:|
| Parameters | BF16, 2 bytes | 6.52 GiB |
| Gradients | BF16, 2 bytes | 6.52 GiB |
| Adam first moment | BF16, 2 bytes | 6.52 GiB |
| Adam second moment | BF16, 2 bytes | 6.52 GiB |
| **Minimum subtotal** |  | **26.07 GiB** |

This deliberately optimistic bound already exceeds 15.92 GiB and excludes
activations, attention intermediates, CUDA workspaces, allocator fragmentation,
the simulator, and any FP32 optimizer/master copies. If both Adam moments are
FP32, parameters + gradients + moments alone are about 39.10 GiB. Gradient
checkpointing reduces activations; it does not remove parameter, gradient, or
optimizer state.

## Interpretation of “8k”

The paper's 8k column is a training iteration checkpoint, not an evaluation
sample count. Table VII reports MINT-4B success rates of 0.96 at 8k and 0.97 at
10k. Separately, Appendix B says the main LIBERO policies were trained for 30k
iterations. Evaluating the public checkpoint can test the artifact's behavior,
but it does not recreate the learning curve. The released safetensors metadata
contains tensor-alias information only and does not identify its training
iteration, so the exact checkpoint step cannot be independently verified.

Training only the small action expert, adding LoRA, or using optimizer/CPU
offload could make a new experiment fit, but each changes the released
end-to-end recipe and cannot honestly be labeled a reproduction of the paper's
MINT-4B 8k/10k learning-curve result or 30k main training run.
