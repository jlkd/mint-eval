# MINT-4B LIBERO evaluation

Status: **INCOMPLETE — PROGRESS ONLY**

Generated: 2026-07-17T15:22:18.160099+00:00

## Protocol integrity

- Durable records: 1800/2,000
- Unique expected protocol keys: 1800/2,000
- Missing protocol keys: 200
- Validation errors: 0
- Episode JSONL SHA-256: `ad68512717badd5530804df5028098f944577eb8e19164a1a31a51cca9a4c377`
- Start seed: 42 (seed = start seed + fixed init-state index)
- Action execution horizon: 4
- Observation size: 256×256
- Python / PyTorch: 3.12.13 / 2.11.0+cu128
- GPU: NVIDIA GeForce RTX 5080
- MINT source revision: `e839375ca39c09ce9d0fdbabe8d5866497ab24b3`
- Policy revision: `9e5c72e4044d94c3f77046427db84b84f3f68fb1`
- Policy SHA-256: `e0248497a1a9b750249ac65945baa53ab2ad57a8e9941229a7bf3ed0e6d218c9`
- Tokenizer revision: `cf061fe46497f95e768f845f007646a85c883df3`
- Tokenizer SHA-256: `f0c4bebe96be6d3db9f45321d16623b56dea78c5772b8205ac7b45cb8c123ccc`

## Success-rate comparison

| Suite | Ours | Trials | Ours rate | 95% Wilson CI | Paper MINT-4B | Difference |
|---|---:|---:|---:|---:|---:|---:|
| LIBERO Spatial | 472 | 500 | 94.4% | [92.0, 96.1]% | 97.4% | -3.0 pp |
| LIBERO Object | 495 | 500 | 99.0% | [97.7, 99.6]% | 99.6% | -0.6 pp |
| LIBERO Goal | 490 | 500 | 98.0% | [96.4, 98.9]% | 98.2% | -0.2 pp |
| LIBERO-10 (Long) | 289 | 300 | 96.3% | [93.6, 97.9]% | 97.8% | -1.5 pp |
| **Overall** | **1746** | **1800** | **97.0%** | **[96.1, 97.7]%** | **98.3%** | **-1.3 pp** |

Paper rates are the MINT-4B LIBERO results reported in the supplied paper. Each paper suite rate represents 500 trials; the overall value is the reported average.

Table VII separately reports a 0.96 average at 8k training iterations and 0.97 at 10k. Appendix B states that the main LIBERO policies were trained for 30k iterations. The public checkpoint metadata does not contain a training-step identifier, so this report evaluates the released artifact without assigning it an unverified iteration.

## Per-task results

| Suite | Task | Successes | Trials | Rate | Mean seconds |
|---|---:|---:|---:|---:|---:|
| LIBERO Spatial | 0 | 50 | 50 | 100.0% | 8.01 |
| LIBERO Spatial | 1 | 50 | 50 | 100.0% | 10.39 |
| LIBERO Spatial | 2 | 50 | 50 | 100.0% | 9.18 |
| LIBERO Spatial | 3 | 49 | 50 | 98.0% | 8.77 |
| LIBERO Spatial | 4 | 46 | 50 | 92.0% | 12.76 |
| LIBERO Spatial | 5 | 30 | 50 | 60.0% | 14.37 |
| LIBERO Spatial | 6 | 49 | 50 | 98.0% | 10.29 |
| LIBERO Spatial | 7 | 50 | 50 | 100.0% | 11.11 |
| LIBERO Spatial | 8 | 50 | 50 | 100.0% | 9.55 |
| LIBERO Spatial | 9 | 48 | 50 | 96.0% | 11.81 |
| LIBERO Object | 0 | 50 | 50 | 100.0% | 12.45 |
| LIBERO Object | 1 | 50 | 50 | 100.0% | 11.30 |
| LIBERO Object | 2 | 49 | 50 | 98.0% | 10.82 |
| LIBERO Object | 3 | 49 | 50 | 98.0% | 11.73 |
| LIBERO Object | 4 | 50 | 50 | 100.0% | 12.42 |
| LIBERO Object | 5 | 50 | 50 | 100.0% | 11.63 |
| LIBERO Object | 6 | 50 | 50 | 100.0% | 12.53 |
| LIBERO Object | 7 | 47 | 50 | 94.0% | 12.05 |
| LIBERO Object | 8 | 50 | 50 | 100.0% | 12.51 |
| LIBERO Object | 9 | 50 | 50 | 100.0% | 10.90 |
| LIBERO Goal | 0 | 49 | 50 | 98.0% | 11.11 |
| LIBERO Goal | 1 | 50 | 50 | 100.0% | 8.20 |
| LIBERO Goal | 2 | 47 | 50 | 94.0% | 9.26 |
| LIBERO Goal | 3 | 49 | 50 | 98.0% | 15.35 |
| LIBERO Goal | 4 | 50 | 50 | 100.0% | 8.20 |
| LIBERO Goal | 5 | 48 | 50 | 96.0% | 12.02 |
| LIBERO Goal | 6 | 50 | 50 | 100.0% | 8.49 |
| LIBERO Goal | 7 | 50 | 50 | 100.0% | 7.36 |
| LIBERO Goal | 8 | 50 | 50 | 100.0% | 7.61 |
| LIBERO Goal | 9 | 47 | 50 | 94.0% | 11.93 |
| LIBERO-10 (Long) | 0 | 45 | 50 | 90.0% | 23.82 |
| LIBERO-10 (Long) | 1 | 49 | 50 | 98.0% | 20.71 |
| LIBERO-10 (Long) | 2 | 49 | 50 | 98.0% | 19.36 |
| LIBERO-10 (Long) | 3 | 49 | 50 | 98.0% | 18.37 |
| LIBERO-10 (Long) | 4 | 47 | 50 | 94.0% | 20.91 |
| LIBERO-10 (Long) | 5 | 50 | 50 | 100.0% | 15.07 |
| LIBERO-10 (Long) | 6 | 0 | 0 | — | — |
| LIBERO-10 (Long) | 7 | 0 | 0 | — | — |
| LIBERO-10 (Long) | 8 | 0 | 0 | — | — |
| LIBERO-10 (Long) | 9 | 0 | 0 | — | — |

## Runtime and failures

- Sum of measured rollout times: 6.14 hours
- Failed rollouts: 54

| Suite | Task | Init state | Seed | Instruction |
|---|---:|---:|---:|---|
| LIBERO Spatial | 3 | 4 | 46 | pick up the black bowl on the cookie box and place it on the plate |
| LIBERO Spatial | 4 | 1 | 43 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| LIBERO Spatial | 4 | 18 | 60 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| LIBERO Spatial | 4 | 20 | 62 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| LIBERO Spatial | 4 | 45 | 87 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| LIBERO Spatial | 5 | 1 | 43 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 3 | 45 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 7 | 49 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 13 | 55 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 22 | 64 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 24 | 66 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 26 | 68 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 27 | 69 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 29 | 71 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 32 | 74 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 33 | 75 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 34 | 76 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 35 | 77 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 36 | 78 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 38 | 80 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 40 | 82 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 42 | 84 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 43 | 85 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 46 | 88 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 5 | 49 | 91 | pick up the black bowl on the ramekin and place it on the plate |
| LIBERO Spatial | 6 | 37 | 79 | pick up the black bowl next to the cookie box and place it on the plate |
| LIBERO Spatial | 9 | 13 | 55 | pick up the black bowl on the wooden cabinet and place it on the plate |
| LIBERO Spatial | 9 | 39 | 81 | pick up the black bowl on the wooden cabinet and place it on the plate |
| LIBERO Object | 2 | 15 | 57 | pick up the salad dressing and place it in the basket |
| LIBERO Object | 3 | 6 | 48 | pick up the bbq sauce and place it in the basket |
| LIBERO Object | 7 | 2 | 44 | pick up the milk and place it in the basket |
| LIBERO Object | 7 | 20 | 62 | pick up the milk and place it in the basket |
| LIBERO Object | 7 | 31 | 73 | pick up the milk and place it in the basket |
| LIBERO Goal | 0 | 32 | 74 | open the middle drawer of the cabinet |
| LIBERO Goal | 2 | 6 | 48 | put the wine bottle on top of the cabinet |
| LIBERO Goal | 2 | 42 | 84 | put the wine bottle on top of the cabinet |
| LIBERO Goal | 2 | 48 | 90 | put the wine bottle on top of the cabinet |
| LIBERO Goal | 3 | 20 | 62 | open the top drawer and put the bowl inside |
| LIBERO Goal | 5 | 1 | 43 | push the plate to the front of the stove |
| LIBERO Goal | 5 | 43 | 85 | push the plate to the front of the stove |
| LIBERO Goal | 9 | 16 | 58 | put the wine bottle on the rack |
| LIBERO Goal | 9 | 20 | 62 | put the wine bottle on the rack |
| LIBERO Goal | 9 | 38 | 80 | put the wine bottle on the rack |
| LIBERO-10 (Long) | 0 | 14 | 56 | put both the alphabet soup and the tomato sauce in the basket |
| LIBERO-10 (Long) | 0 | 38 | 80 | put both the alphabet soup and the tomato sauce in the basket |
| LIBERO-10 (Long) | 0 | 39 | 81 | put both the alphabet soup and the tomato sauce in the basket |
| LIBERO-10 (Long) | 0 | 41 | 83 | put both the alphabet soup and the tomato sauce in the basket |
| LIBERO-10 (Long) | 0 | 42 | 84 | put both the alphabet soup and the tomato sauce in the basket |
| LIBERO-10 (Long) | 1 | 41 | 83 | put both the cream cheese box and the butter in the basket |
| LIBERO-10 (Long) | 2 | 15 | 57 | turn on the stove and put the moka pot on it |
| LIBERO-10 (Long) | 3 | 29 | 71 | put the black bowl in the bottom drawer of the cabinet and close it |
| LIBERO-10 (Long) | 4 | 12 | 54 | put the white mug on the left plate and put the yellow and white mug on the right plate |
| LIBERO-10 (Long) | 4 | 26 | 68 | put the white mug on the left plate and put the yellow and white mug on the right plate |
| LIBERO-10 (Long) | 4 | 47 | 89 | put the white mug on the left plate and put the yellow and white mug on the right plate |

## Completion warning

This file is a progress report. Rates and confidence intervals must not be cited as the final 2,000-rollout result until protocol integrity reports zero missing keys and zero errors.

