# Innerzoom 

This repository provides the PyTorch implementation for the **EMNLP 2026** paper "One Forward Beats Two: InnerZoom for Accurate and Efficient GUI Grounding". [[Arxiv]]([https://arxiv.org/abs/2503.12840](https://arxiv.org/pdf/2606.30084))

Training and evaluation code for the paper. In one forward pass the model reads text-to-vision attention to take an ROI, injects those visual tokens into selected decoder layers, and trains with a causal language-model loss.

### Approach
![Pipeline](https://github.com/YenanLiu/InnerZoom/blob/main/Snipaste_2026-12-11_11-22-18.png)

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

### Citation

```
@article{liu2026one,
  title={One Forward Beats Two: InnerZoom for Accurate and Efficient GUI Grounding},
  author={Liu, Chen and Chen, Ling and Zhou, Hanzhang and Chen, Liangyu and Cai, Chenglin and Yu, Xin and Hoi, Steven and Wang, Yue},
  journal={arXiv preprint arXiv:2606.30084},
  year={2026}
}
@inproceedings{liu-etal-2026-one,
    title = "One Forward Beats Two: {I}nner{Z}oom for Accurate and Efficient {GUI} Grounding",
    author = "Liu, Chen and  Chen, Ling and Zhou, Hanzhang  and Chen, Liangyu and Cai, Chenglin and Yu, Xin and Hoi, Steven and Wang, Yue",
    editor = "Lee, Hung-Yi and Dev, Sunipa and Li, Junyi Jessy  and Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
}
```
### License
This project is licensed under the MIT License - see the [LICENSE file](https://github.com/YenanLiu/DDESeg_TPAMI/blob/main/LICENSE) for details.
