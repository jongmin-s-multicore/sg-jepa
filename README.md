# SG-JEPA: Datasets and Training

This branch fixes the four evaluation problems we found while reproducing the paper. The changes are listed under [Evaluation fixes](#evaluation-fixes). Training and data generation are the same as on `main`.

![SG-JEPA training step, drawn unrolled over the 5 rollout steps](assets/sgjepa_pipeline.png)

SG-JEPA training step, drawn unrolled over the 5 rollout steps. The frames are from one generated Arm Catcher Ball training episode (g = 4.37).

SG-JEPA ([paper](https://arxiv.org/abs/2609.10464), [project page](https://sg-jepa.github.io)) is LeWorldModel with the law of motion as an input. Each episode has one signed gravity value g. It is appended to the action at every step, so one predictor learns the dynamics over a range of gravity values. The encoder and the predictor are trained together from scratch with a 5-step autoregressive latent rollout loss and SIGReg. One model is trained per task, for 20 epochs. The two baselines, Original LeWM and DINO-WM, are trained on the same action rows, g included.

```math
\begin{aligned} \mathcal{L} &= \underbrace{\sum_{k=1}^{K} w_k \lVert \hat{z}_{t+k} - z_{t+k} \rVert_2^2}_{\text{rollout}} + \lambda_{\mathrm{sig}} \, \underbrace{\mathrm{SIGReg}(Z)}_{\text{anti-collapse}}, \qquad w_k = \frac{\gamma^{k-1}}{\sum_{j=1}^{K} \gamma^{j-1}} \\ \hat{z}_{t+k} &= p_\theta\left(z^{\mathrm{roll}}_{t+k-H:t+k-1},\, c_{t+k-H:t+k-1}\right), \qquad c_t = q_\psi([u_t;\, g]), \qquad z_t = \mathrm{enc}(o_t) \end{aligned}
```

The predictor starts from H = 20 encoded frames. It feeds each prediction back into the next 20-frame window, so z^roll is the encoded latent up to t and the prediction after t. All SG-JEPA configs use K = 5 and γ = 0.95. The targets come from the same encoder and receive gradients. There is no stop-gradient or EMA.

SIGReg keeps the encoded latents close to N(0, I) along 1024 random directions. Its weight λ\_sig is set per task (Training setup). The Original LeWM baseline is the one-step teacher-forced loss with a Transformer predictor. DINO-WM keeps a frozen DINOv2 encoder and trains only the predictor.

## Dataset requirements

SG-JEPA can be trained on any offline dataset that meets these conditions.

- Each step has one RGB frame (`pixels`) and one action row (`action`) of fixed size. The action at step t drives the transition from frame t to frame t+1.
- The physics parameter g is one coordinate of the action and stays constant within an episode. Planar tasks store (Jx, Jz, g), with the impulse nonzero only at t = 0. Approach Ball stores g alone. The arm tasks store (g, Δx, Δy, Δz) plus two paddle angles where the paddle tilts.
- All action channels, g included, are z-scored with the mean and standard deviation of the training split. The statistics are stored in the checkpoint and in `normalization_stats.json`, and reused for validation, test and evaluation.
- Episodes are 64 frames at 16 Hz. A rollout training window needs H + K = 25 consecutive frames, a one-step window H + 1 = 21.
- No rewards or task labels go into the world model. The gravity value of every episode must be known.
- Out-of-distribution tests need a gravity grid held out from training. Training gravity is drawn from a Gaussian. The test split is a fixed grid that reaches well beyond that range.
- Probes and prediction metrics need the physical state of every frame (`state`). Planar tasks use the 8-D rigid-body state \[x, z, vx, vz, ϑ, ω, x\_anchor, z\_anchor\].
- Diffusion policies are trained only on episodes the scripted expert solved.
- The file is a Lance dataset with one row per frame and JPEG-encoded RGB. The loader is `sg_jepa/data/dataset.py`.

## Training step

Each training sample is a window of 25 consecutive frames and their actions. The first 20 frames are the history. The predictor then rolls forward 5 steps on its own predictions, and each prediction is compared with the encoded frame at that step.

![One rollout training window: 20 history frames and 5 predicted steps](assets/sgjepa_rollout_window.png)

Step k uses a window of the last 20 latents, where the latents after frame 20 are the predictions of the earlier steps. The weights are w\_k = 0.95^(k−1) / Σ\_j 0.95^(j−1).

- Windows start at every frame, so a 64-frame episode gives 40 rollout windows (44 one-step windows).
- The encoder is a ViT-Tiny (12 layers, 3 heads, width 192) with 8×8 patches at 128 px and 16×16 patches at 256 px. Its CLS token goes through a one-hidden-layer projector to z ∈ R^256.
- The action row \[u\_t; g\] goes through the action encoder (a temporal convolution and a SiLU MLP) to c\_t ∈ R^256.
- The GRU predictor has 3 residual layers of width 512, MLP width 2048 and dropout 0.1. The action embedding is concatenated at every layer. The SSM variant replaces each GRU with a Mamba/S6-style block.
- SIGReg is computed on encoded latents only, with 1024 random projections and 17 knots.
- Frames are normalized with ImageNet statistics at their stored size. DINO-WM resizes them to 112×112 for DINOv2 ViT-S/14 and predicts the next 8×8 grid of patch tokens.

## Training setup

All SG-JEPA models share the optimizer, the rollout and the epoch count. The image size, the batch layout and λ\_sig change per task family.

| Item | Value |
| --- | --- |
| Model | ViT-Tiny encoder + projector and a GRU or SSM predictor. 22.25M parameters at 128 px, 22.36M at 256 px (GRU) |
| Optimizer | Muon for every 2-D tensor (lr 1e-4, Nesterov momentum 0.95, 5 Newton–Schulz steps, scale 0.4). AdamW for the rest (lr 5e-5, weight decay 1e-3) |
| LR schedule | Warmup over 1 epoch, then cosine decay from 80% of training to 0.1×, in 3 of 15 configs. Constant in the other 12 |
| Batch, precision | 64 for planar, Paddle and Franka. 32 with 2-step gradient accumulation for Approach and Catcher. bf16, gradient clipping 1.0 |
| Epochs | 20, and the epoch-20 checkpoint is reported |
| Steps per epoch | 4,500 for rollout models, 4,950 for Original LeWM, 9,900 for DINO-WM (7,200 training episodes) |
| λ\_sig | 0.72 planar and Paddle, 0.18 Approach and Catcher, 0.09 Franka and Original LeWM |
| Validation split | 10% of the 8,000 training episodes |
| DINO-WM | Predictor only (20.40M). AdamW lr 5e-4, weight decay 1e-2, batch 32, constant LR |

- LR schedule: only the Square GRU, Franka and Paddle configs set `lr_schedule: warmup_cosine_cooldown` and `num_workers: 8`. These are the three models with released checkpoints. The other 12 configs fall back to the code defaults, a constant learning rate and no DataLoader workers. The paper does not state the schedule.
- DataLoader: with no workers the training process reads, decodes and normalizes each batch while the GPU waits. On a 16-core (32-thread) CPU an Approach batch takes 0.62 s with no workers and 0.37 s with 4. Adding `train.num_workers` to a config changes it, and `--resume` refuses a checkpoint whose config differs.
- Memory: batch 64 at 128 px uses 39.7 GB for the GRU model, so the paper batch does not fit a 24 GB GPU. DINO-WM uses 7.8 GB.
- DINO-WM stability: the Right Triangle DINO-WM diverged at step 179,913 of 198,000 (epoch 19) with the paper settings. The training loss went from 0.047 to above 1. Resuming from epoch 18 with the same or a shuffled batch order diverged again within 40 steps of the same point. A second training from scratch with the same seed (42) also diverged in epoch 19, at step 178,628.

## Datasets

The datasets are not released. They are generated with MuJoCo by `python -m data_generation.generate --recipe data_generation/recipes/main_text.yaml --task <task> --split all --menagerie-root outputs/menagerie_assets --output <dir>`. Every task has 8,000 training episodes of 64 frames at 16 Hz.

| Dataset | Role | RGB | Action | State record | Training gravity | Test split | Size here |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Square | Prediction | 128×128 | (Jx, Jz, g) | Rigid body (8) | max(N(4, 0.5²), 0.1) | 25 values from −2 to 10, 1,600 each. Metrics use a 5,000-episode manifest, 200 per value | 2.5 GB |
| Right Triangle | Prediction | 128×128 | (Jx, Jz, g) | Rigid body (8) | max(N(4, 0.5²), 0.1) | Same as Square | 2.3 GB |
| Approach Ball | Prediction | 256×256 | g | Ball (16) | max(N(9.8, 2²), 0) | 1,600 over 25 values: 0 to 20, plus 0.62, 1.63, 3.72, 8.87 | 14 GB |
| Arm Catcher Ball | Control | 256×256 | (g, Δx, Δy, Δz) | Ball (16), catcher (9), Z1 arm (18) | max(N(4, 0.5²), 0.1) | 1,600 over 23 values from −1 to 10 | 18 GB |
| Arm Paddle Ball | Control | 256×256 | (g, Δx, Δy, Δz, ϕ, θ) | Ball (16), paddle (9), Z1 arm (18) | max(N(9.8, 2²), 0) | 1,600 over the Approach Ball values | 2.4 GB (test only) |
| Franka Paddle-to-Basket | Control | 256×256 | (g, Δx, Δy, Δz, ϕ, θ) | Ball (16), paddle (9), Panda arm (21), basket (6) | max(N(9.8, 2²), 0) | 5,000 over the Approach Ball values, 200 each | 4.2 GB (test only) |

The planar recipe writes 48,000 episodes at paper scale (8,000 training, 40,000 test). Training and the headline metrics need only the training episodes and the 5,000 episodes in `data_generation/manifests/planar_test_gstrat200_seed42.json`. The sizes in the table are for those 13,000. The paper's Pentagon and House datasets have no training config here.

Every generated manifest is marked `qualitative_reproduction`. The released Square checkpoint reproduces Table 8 to three decimals on the regenerated planar test data. The released Franka and Paddle policies land within 0.4 percentage points of the paper on the regenerated test episodes. Approach Ball and Arm Catcher Ball have no released checkpoint to check against.

The generator does not set `DEMO_MUJOCO_ARM_CATCHER_WALL_EMISSION`, so Arm Catcher Ball walls are rendered with the renderer default 0.0. The evaluation environment on `main` renders them at 0.34. At the same simulator state the two frames differ by 17.9 on average (0–255), almost all of it on the walls. On this branch the evaluation uses the same default as the generator, and the difference is 1.8.

## Released checkpoints

The authors release eight inference-only checkpoints in the Hugging Face dataset repo [`sg-jepa/sg-jepa`](https://huggingface.co/datasets/sg-jepa/sg-jepa), pinned to revision `a0345d0101f99251029fdbe7991b73c5ff763328` (about 1.39 GB). Each safetensors file has a JSON sidecar with its architecture and SHA-256. There is no optimizer or RNG state and no trajectory data.

| Directory | Checkpoints | Check on regenerated test data (ours / paper) |
| --- | --- | --- |
| `square/` | SG-JEPA GRU world model (epoch 20), state probe | Table 8 rollout errors equal to three decimals, e.g. h44 position 1.034 / 1.034 m |
| `franka-basket/` | SG-JEPA GRU encoder (epoch 20), SG-JEPA policy (EMA, step 300,000), DINO policy (EMA, step 300,000) | Strict entry 30.26 / 30.36 % (SG-JEPA), 27.58 / 27.60 % (DINO), 5 seeds × 5,000 episodes |
| `arm-paddle/` | SG-JEPA GRU encoder (epoch 20), SG-JEPA policy (EMA, step 300,000), DINO policy (EMA, step 250,000) | Success 23.70 / 23.8 % (SG-JEPA), 17.65 / 17.7 % (DINO), 5 seeds × 1,600 episodes |

The released Paddle policies execute different numbers of actions before they replan. Their sidecars set `execution_horizon` to 4 for SG-JEPA and 8 for DINO, and the evaluation uses these values. The paper states 4 for Arm Paddle Ball. Our DINO success rate was obtained with 8 and matches the paper's.

Not released: the Approach Ball models, the other planar world models, the Square and Right Triangle DINO-WM predictors, and the Arm Catcher Ball SG-JEPA world model (`CHECKPOINTS.md`). Results for those tasks need training from scratch. The ids and revisions are in `sg_jepa/pretrained.json`, and `sg_jepa.hub` loads them (`load_pretrained`, `load_probe`, `load_policy`).

## Evaluation fixes

The released code (commit `1b7794b`), which is also the code on `main`, has four problems that stop or change the evaluation. This branch fixes them.

| File | Problem on `main` | On this branch |
| --- | --- | --- |
| `sg_jepa/evaluation/frozen_catcher.py` | `evaluate_control.py` passes `episode_start` and `paper_cohort` for every task, and `run_frozen_catcher_evaluation` takes neither. Arm Catcher Ball evaluation stops with a TypeError | The function takes both, as the Franka and Paddle evaluations do |
| `sg_jepa/envs/catcher.py` | The evaluation environment drives the arm through joint control targets, unlike the data generator. Replaying the recorded actions of 12 test episodes the expert solved captures none of them | Each step follows the generator loop `simulate_arm_catcher_ball_scene`. The joints are set along a smoothstep path, with the generator's target leash, joint-step and displacement limits, ground bounce, capture window and capture check at every substep. The replay captures 64 of 64 episodes the expert solved, 63 of them at the recorded frame, and 0 of 12 it failed |
| `sg_jepa/envs/catcher.py` | Walls are rendered with emission 0.34, while the generated data use 0.0 (Datasets) | The evaluation reads `DEMO_MUJOCO_ARM_CATCHER_WALL_EMISSION` with the generator's default 0.0. Our policies, trained on generated data, capture 18.06 % (SG-JEPA) and 8.50 % (DINO) with 1 seed. With the variable set to 0.34 they capture 2.88 % and 5.09 % (5 seeds). The paper reports 23.3 % and 9.5 % |
| `sg_jepa/evaluation/state_probe.py` | The planar DINO-WM evaluation prepends the 20 history frames to the output of `rollout_visual_tokens`, which already starts with them. Predicted steps h1–h20 are history frames, and the Square DINO-WM h5 position error reads 3.235 m (paper 0.454) | Only the predicted frames are scored. The h5 position error is 0.408 m |

The replay check needs the generated Arm Catcher Ball data and the Unitree Z1 assets:

```bash
python scripts/check_catcher_replay.py --data <dir> --menagerie-root outputs/menagerie_assets
```

`tests/test_evaluate_control.py` and `tests/test_state_probe.py` cover the first and the last fix. The Approach Ball evaluation (`sg_jepa/evaluation/frozen_approach.py`) uses the rollout output as it is and is not affected. Training-side notes (schedule, DataLoader workers, DINO-WM stability) are under Training setup.

## References

- Paper: [Semigroup-JEPA: Latent Dynamics Consistency for Zero-Shot Physics Generalization, arXiv 2609.10464 v1](https://arxiv.org/abs/2609.10464) (2026-09-09). Section 2, Appendix B (datasets), C (training details), F (3D results).
- Code: [sg-jepa/sg-jepa](https://github.com/sg-jepa/sg-jepa), mirrored at [jongmin-s-multicore/sg-jepa](https://github.com/jongmin-s-multicore/sg-jepa) commit `1b7794b`. `train.py`, `sg_jepa/training.py`, `sg_jepa/baselines/training.py`, `configs/train/`, `data_generation/`. Installation, data, training and evaluation commands are in the upstream README.
- Checkpoints: Hugging Face dataset repo [`sg-jepa/sg-jepa`](https://huggingface.co/datasets/sg-jepa/sg-jepa), revision `a0345d0`.
- Base model: [LeWorldModel, arXiv 2603.19312](https://arxiv.org/abs/2603.19312) and its data and training notes in [jongmin-s-multicore/le-wm](https://github.com/jongmin-s-multicore/le-wm).
- License: MIT for project code. DINO-WM, stable-pretraining, DINOv2 and MuJoCo Menagerie terms are in `THIRD_PARTY_NOTICES.md`.

```bibtex
@software{semigroup_jepa,
  title  = {Semigroup-JEPA: Latent Dynamics Consistency for Zero-Shot Physics Generalization},
  author = {{Semigroup-JEPA Contributors}},
  year   = {2026},
  url    = {https://github.com/sg-jepa/sg-jepa}
}
```
