# Innerzoom (public)

Training and evaluation code for the paper. In one forward pass the model reads text-to-vision attention to take an ROI, injects those visual tokens into selected decoder layers, and trains with a causal language-model loss.

## Training

The staged entry point is `scripts/train_zoomin_2phase.sh` (optional Phase 0 SFT, then Phase 1 gate calibration, Phase 2 joint training). Single-stage scripts:

- `scripts/train_sft_phase0.sh`
- `scripts/train_zoomin_phase1.sh`
- `scripts/train_zoomin_phase2.sh`
- `scripts/train_zoomin_phase3.sh`

Set `INITIAL_MODEL` (or `MODEL_PATH`) and `DATASET_PATH`, then run `bash scripts/train_zoomin_2phase.sh`. Cluster submit: `bash scripts/submit_train.sh`. LoRA merge: `scripts/merge_lora.py`.

RL is GRPO via `bash scripts/train_rl.sh`. Set `ACTOR_MODEL`, `TRAIN_FILE`, `TEST_FILE`, `CHECKPOINT_DIR`, and `VERL_SRC_PATH`.

Stages and default parameters: `guidance/TRAINING.md`.

## Evaluation

```bash
bash scripts/eval_only.sh
```

Paper evaluation scripts:

- `scripts/eval_zoomOnce_2B.sh` (cluster: `scripts/eval_zoomOnce_2B_cluster.sh`)
- `scripts/eval_zoomOnce_4B.sh`
- `scripts/eval_zoomOnce_8B.sh`

Default datasets: UI-Vision, ScreenSpot-Pro, ScreenSpot-v2, OSWorld-G, OSWorld-G-Refine.
