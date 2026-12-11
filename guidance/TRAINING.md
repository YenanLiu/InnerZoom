# Training

Run the staged pipeline:

```bash
bash scripts/train_zoomin_2phase.sh
```

Each stage loads the last `checkpoint-<step>` from the previous stage. Phase 0 writes a LoRA checkpoint; merge it with `scripts/merge_lora.py` before Phase 1.

Single-stage scripts: `scripts/train_sft_phase0.sh`, `scripts/train_zoomin_phase1.sh`, `scripts/train_zoomin_phase2.sh`, `scripts/train_zoomin_phase3.sh`.

## Stages

| Stage | Default | Trained | Loss |
|---|---|---|---|
| Phase 0, format SFT | skipped (`SKIP_PHASE0=1`) | LoRA on all LLM layers and the MLP. Vision encoder and ZoomOnce adapter are frozen. | Causal LM loss only. |
| Phase 1, gate calibration | runs (`SKIP_PHASE1=0`) | ROI-layer q/k projections only. Adapter scale is held at 0. | ROI coverage loss. Answer and think loss weights are 0. |
| Phase 2, joint training | runs (`SKIP_PHASE2=0`) | Gate, adapter, decoder, and LLM layers from the ROI layer. Vision encoder and MLP stay frozen. | Causal LM loss plus ROI coverage loss. |
| Phase 3, full decoder | skipped (`SKIP_PHASE3=1`) | LoRA on all decoder layers, the MLP, and the adapter. Vision encoder stays frozen. | Causal LM loss plus a lighter ROI coverage loss. |

## Shared defaults

| Parameter | Value |
|---|---|
| Per-device batch size | 1 |
| Gradient accumulation | 2 |
| `min_pixels` / `max_pixels` | 65,536 / 8,847,360 |
| ROI layer | 19 |
| DeepSpeed | ZeRO-2 |
| `loss_scale` | `last_round` |
| Answer / think loss weight | 1.5 / 1.0 (Phase 1 sets both to 0) |
| Eval datasets | `os_g`, `os_g_refine`, `screenspot_pro`, `screenspot_v2`, `ui_vision` |
| Eval every | 100 steps |

## Phase 0

| Parameter | Value |
|---|---|
| Epochs | 0.32 |
| Learning rate / min | 3e-5 / 3e-7 |
| Warmup ratio | 0.05 |
| LoRA r / alpha / dropout | 48 / 96 / 0.10 |
| Inject layers | 20, 21 |
| `hard_top_k` / `hard_pad_ratio` / `hard_q_thr` | 3 / 0.25 / 0.7 |
| ROI coverage weight | 0 |
| `include_thinking_loss` | true |
| Save every / keep | 100 steps / 10 checkpoints |

## Phase 1

| Parameter | Value |
|---|---|
| Epochs | 0.032 |
| Learning rate / min | 5e-6 / 5e-7 |
| Warmup ratio | 0.1 |
| Inject layers | 21, 22, 26 |
| `hard_top_k` / `hard_pad_ratio` / `hard_q_thr` | 5 / 0.5 / 0.7 |
| ROI coverage weight | 2.0 |
| `include_thinking_loss` | false |
| Save | final checkpoint only |

## Phase 2

| Parameter | Value |
|---|---|
| Epochs | 0.16 |
| Learning rate / min | 3e-6 / 3e-7 |
| Warmup ratio | 0.05 |
| Adapter alpha target / warmup steps | 0.1 / 400 |
| `freeze_before_roi` | true |
| LoRA | off |
| Inject layers | 21, 22, 26 |
| `hard_top_k` / `hard_pad_ratio` / `hard_q_thr` | 3 / 0.25 / 0.7 |
| ROI coverage weight | 0.5 |
| `include_thinking_loss` | true |
| Save | final checkpoint only |

## Phase 3

| Parameter | Value |
|---|---|
| Epochs | 0.5 |
| Learning rate / min | 2e-5 / 2e-6 |
| Warmup ratio | 0.05 |
| LoRA r / alpha / dropout | 64 / 128 / 0.05 |
| Adapter alpha target / warmup steps | 1.0 / 0 |
| `freeze_before_roi` | false |
| Inject layers | 21, 22, 26 |
| `hard_top_k` / `hard_pad_ratio` / `hard_q_thr` | 3 / 0.25 / 0.7 |
| ROI coverage weight | 0.2 |
| `include_thinking_loss` | true |
| Save every / keep | 100 steps / 20 checkpoints |

The pipeline sets `ADAPTER_TYPE=pooled`. Override it before launch if you need another adapter.

## RL

GRPO on a ZoomOnce checkpoint. VERL is separate: set `VERL_SRC_PATH` to that checkout.

```bash
ACTOR_MODEL=/path/to/checkpoint \
TRAIN_FILE=/path/to/train.parquet \
TEST_FILE=/path/to/val.parquet \
CHECKPOINT_DIR=/path/to/output \
VERL_SRC_PATH=/path/to/verl \
bash scripts/train_rl.sh
```

| Parameter | Value |
|---|---|
| Estimator | GRPO |
| Epochs | 1 |
| Learning rate | 1e-6 |
| Train batch / mini-batch | 512 / 512 |
| PPO micro-batch per GPU | 8 |
| Rollout samples `n` | 8 |
| Rollout micro-batch | 2 |
| Temperature / top-p / top-k | 1.0 / 1.0 / -1 |
| Max response length | 128 |
| Max prompt length | 10240 |
| Vision tower | frozen |
| KL loss / KL in reward | off / off |
| Rollout | Hugging Face |
| `ADAPTER_USE_HS_ROI` | false |
| Reward | click, strict format |
| Save every | 50 steps |
| Resume | `auto` |
