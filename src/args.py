from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class TrainArgs:
    model_name_or_path: str = ""
    dataset_use: str = ""
    output_dir: str = "output_qwen3vl_finetune"

    mode: str = "zoomin_onepass"

    num_epochs: float = 1.0
    batch_size: int = 1
    lr: float = 3e-6
    min_lr: float = 1e-6
    weight_decay: float = 0.0
    max_length: int = 64
    gradient_accumulation_steps: int = 1

    max_pixels: int = 16_777_216
    min_pixels: int = 65_536

    tune_mm_llm: bool = True
    tune_mm_vision: bool = False
    tune_mm_mlp: bool = False
    tune_zoomin_adapter: bool = True
    tune_zoomin_decoder: bool = True
    gate_only_training: bool = False
    adapter_alpha_target: float = 0.05
    adapter_warmup_steps: int = 500

    roi_layers: List[int] = field(default_factory=lambda: [19])
    inject_layers: List[int] = field(default_factory=lambda: [20, 21, 26])
    vision_extract_layer: int = -1
    gate_mode: str = "hard"
    chunk_k: int = 256
    hard_q_thr: float = 0.90
    hard_top_k: int = 1
    hard_pad_ratio: float = 0.30
    freeze_before_roi: bool = True

    # Adapter type: choose the ROI injection architecture.
    adapter_type: str = "pooled"

    adapter_ffn_mult: int = 4

    crossattn_d_head: int = 512

    adapter_use_hs_roi: bool = True

    save_vis_images: bool = False
    enable_roi_supervision: bool = False
    roi_coverage_weight: float = 0.5
    roi_margin: float = 0.05
    slot_sep_weight: float = 0.0

    torch_dtype: str = "bfloat16"
    warmup_ratio: float = 0.05
    save_steps: int = 1
    save_total_limit: int = 20
    logging_steps: int = 10
    eval_steps: int = 50
    dataloader_num_workers: int = 0
    dataset_num_proc: int = 0
    split_dataset_ratio: float = 0.0
    overwrite_output_dir: bool = False
    save_only_model: bool = False

    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    train_llm_from_roi: bool = False
    train_llm_layers_start: int = -1
    report_to: str = "wandb"
    logging_dir: str = ""

    wandb_api_key: str = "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"
    wandb_project: str = "qwen3vl-zoomonce-debug"
    wandb_run_name: str = "zoomtest"
    wandb_entity: str = ""

    attn_impl: str = "flash_attn"
    use_liger_kernel: bool = False
    deepspeed: str = ""
    gradient_checkpointing: bool = False
    max_grad_norm: float = 1.0
    loss_scale: str = "last_round"
    seed: int = 42

    include_thinking_loss: bool = False
    loss_include_tags: bool = False
    answer_loss_weight: float = 1.0
    think_loss_weight: float = 1.0

    eval_datasets: str = "os_g,os_g_refine,screenspot_pro,screenspot_v2,ui_vision"
    eval_task: str = "all"
    eval_inst_style: str = "instruction"
    eval_language: str = "en"
    eval_gt_type: str = "positive"
    eval_batch_size: int = 100
    eval_use_demo_format: bool = True

    eval_max_new_tokens: int = 128

    resume_from_checkpoint: str = ""
