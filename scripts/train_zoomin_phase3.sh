#!/bin/bash
set -euo pipefail

check_and_install_deepspeed() {
    if python -c "import deepspeed" 2>/dev/null; then
        DS_VERSION=$(python -c "import deepspeed; print(deepspeed.__version__)" 2>/dev/null || echo "unknown")
        echo "✓ DeepSpeed installed (v${DS_VERSION})"
        return 0
    fi
    echo "DeepSpeed not found, continuing without it"
    return 1
}

NNODES=${NNODES:-16}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_TIMEOUT_SEC="${TORCH_NCCL_TIMEOUT_SEC:-7200}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-7200}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-7200}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0,ib0}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-INFO}"
export NCCL_SHARP_DISABLE="${NCCL_SHARP_DISABLE:-1}"

unset NCCL_BLOCKING_WAIT NCCL_ASYNC_ERROR_HANDLING 2>/dev/null || true

SEED="${SEED:-42}"

_DEFAULT_BASE_MODEL="${INITIAL_MODEL:-${MODEL_PATH:-}}"
_LORA_ENABLE_CHECK="${LORA_ENABLE:-true}"
if [ "${_LORA_ENABLE_CHECK}" = "true" ] && [ -n "${RESUME_FROM:-}" ]; then
    if [ ! -f "${RESUME_FROM}/adapter_config.json" ]; then
        echo "ℹ️  [Phase 3] LORA_ENABLE=true + full-weight RESUME_FROM detected."
        echo "   Using RESUME_FROM as BASE_MODEL for LoRA training:"
        echo "   BASE_MODEL = ${RESUME_FROM}"
        BASE_MODEL="${RESUME_FROM}"
        RESUME_FROM=""
    else
        BASE_MODEL="${BASE_MODEL:-${_DEFAULT_BASE_MODEL}}"
    fi
else
    BASE_MODEL="${BASE_MODEL:-${_DEFAULT_BASE_MODEL}}"
fi

DATASET_PATH="${DATASET_PATH:?Set DATASET_PATH}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/phase3}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${OUTPUT_DIR}/tensorboard}"

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs" "${TENSORBOARD_DIR}" 2>/dev/null || true

if [ -d "${OUTPUT_DIR}" ] && [ -w "${OUTPUT_DIR}" ]; then
    export TORCHELASTIC_ERROR_FILE="${OUTPUT_DIR}/torchelastic_error.json"
else
    export TORCHELASTIC_ERROR_FILE="/tmp/torchelastic_error_phase3_rank${NODE_RANK}.json"
    echo "OUTPUT_DIR not writable; writing torchelastic errors to ${TORCHELASTIC_ERROR_FILE}"
fi

BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"

LR="${PHASE3_LR:-2e-5}"
MIN_LR="${PHASE3_MIN_LR:-2e-6}"
WARMUP_RATIO=0.05
NUM_EPOCHS="${PHASE3_EPOCHS:-0.5}"
MAX_LENGTH=32768
WEIGHT_DECAY=0.01

MODE="zoomin_onepass"

TUNE_MM_LLM=true
TUNE_MM_VISION=false
TUNE_MM_MLP=true
TUNE_ZOOMIN_ADAPTER=true
TUNE_ZOOMIN_DECODER=true

FREEZE_BEFORE_ROI=false

ADAPTER_ALPHA_TARGET="${ADAPTER_ALPHA_TARGET:-1.0}"
ADAPTER_WARMUP_STEPS=0

TRAIN_LLM_FROM_ROI=false
TRAIN_LLM_LAYERS_START="${PHASE3_LLM_START:-0}"

ROI_LAYERS="${ROI_LAYERS:-19}"
INJECT_LAYERS="${INJECT_LAYERS:-21 22 26}"
VISION_EXTRACT_LAYER="${VISION_EXTRACT_LAYER:--1}"
GATE_MODE="${GATE_MODE:-hard}"
CHUNK_K="${CHUNK_K:-256}"

HARD_Q_THR="${HARD_Q_THR:-0.7}"
HARD_TOP_K="${HARD_TOP_K:-3}"
HARD_PAD_RATIO="${HARD_PAD_RATIO:-0.25}"

# Adapter type: "pooled" (PreMergeROIAdapter) | "crossattn" (ROITokenCrossAttnAdapter) | "prior_corrected"
ADAPTER_TYPE="${ADAPTER_TYPE:-pooled}"
ADAPTER_FFN_MULT="${ADAPTER_FFN_MULT:-4}"
CROSSATTN_D_HEAD="${CROSSATTN_D_HEAD:-512}"
SAVE_VIS_IMAGES=false

LORA_ENABLE="${LORA_ENABLE:-true}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT=0.05

ENABLE_ROI_SUPERVISION=true
ROI_COVERAGE_WEIGHT="${ROI_COVERAGE_WEIGHT:-0.2}"
ROI_MARGIN=0.0

SLOT_SEP_WEIGHT="${SLOT_SEP_WEIGHT:-0.0}"

GRADIENT_CHECKPOINTING=true
ATTN_IMPL="flash_attn"
TORCH_DTYPE="bfloat16"
USE_LIGER_KERNEL="${USE_LIGER_KERNEL:-false}"

DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-zero2}"
[ -n "${DEEPSPEED_CONFIG}" ] && [ "${DEEPSPEED_CONFIG}" != "none" ] && {
    check_and_install_deepspeed || true
}

WANDB_API_KEY="${WANDB_API_KEY:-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}"
WANDB_PROJECT="${WANDB_PROJECT:-qwen3vl-zoomin-phase3}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-phase3-full-decoder-$(date +%Y%m%d-%H%M)}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-false}"
DATALOADER_NUM_WORKERS=64
DATASET_NUM_PROC=64
SPLIT_DATASET_RATIO=0.0

SAVE_STEPS="${SAVE_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-20}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
EVAL_STEPS="${EVAL_STEPS:-100}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"

MIN_PIXELS=${MIN_PIXELS:-65536}
MAX_PIXELS=${MAX_PIXELS:-8847360}

INCLUDE_THINKING_LOSS="${INCLUDE_THINKING_LOSS:-true}"
LOSS_INCLUDE_TAGS="${LOSS_INCLUDE_TAGS:-false}"
ANSWER_LOSS_WEIGHT="${ANSWER_LOSS_WEIGHT:-1.5}"
THINK_LOSS_WEIGHT="${THINK_LOSS_WEIGHT:-1.0}"
LOSS_SCALE="${LOSS_SCALE:-last_round}"

EVAL_DATASETS="${EVAL_DATASETS:-os_g,os_g_refine,screenspot_pro,screenspot_v2,ui_vision}"
EVAL_TASK="${EVAL_TASK:-all}"
EVAL_INST_STYLE="${EVAL_INST_STYLE:-instruction}"
EVAL_LANGUAGE="${EVAL_LANGUAGE:-en}"
EVAL_GT_TYPE="${EVAL_GT_TYPE:-positive}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-100}"
EVAL_USE_DEMO_FORMAT="${EVAL_USE_DEMO_FORMAT:-true}"

TRAIN_SCRIPT="src/train.py"
TRAIN_ARGS=(
    --model_name_or_path "${BASE_MODEL}"
    --dataset_use "${DATASET_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --mode "${MODE}"
    --num_epochs "${NUM_EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --lr "${LR}"
    --min_lr "${MIN_LR}"
    --warmup_ratio "${WARMUP_RATIO}"
    --max_length "${MAX_LENGTH}"
    --seed "${SEED}"
    --tune_mm_llm "${TUNE_MM_LLM}"
    --tune_mm_vision "${TUNE_MM_VISION}"
    --tune_mm_mlp "${TUNE_MM_MLP}"
    --train_llm_from_roi "${TRAIN_LLM_FROM_ROI}"
    --train_llm_layers_start "${TRAIN_LLM_LAYERS_START}"
    --tune_zoomin_adapter "${TUNE_ZOOMIN_ADAPTER}"
    --tune_zoomin_decoder "${TUNE_ZOOMIN_DECODER}"
    --adapter_alpha_target "${ADAPTER_ALPHA_TARGET}"
    --adapter_warmup_steps "${ADAPTER_WARMUP_STEPS}"
    --roi_layers ${ROI_LAYERS}
    --inject_layers ${INJECT_LAYERS}
    --vision_extract_layer "${VISION_EXTRACT_LAYER}"
    --gate_mode "${GATE_MODE}"
    --chunk_k "${CHUNK_K}"
    --hard_q_thr "${HARD_Q_THR}"
    --hard_top_k "${HARD_TOP_K}"
    --hard_pad_ratio "${HARD_PAD_RATIO}"
    --freeze_before_roi "${FREEZE_BEFORE_ROI}"
    --adapter_type "${ADAPTER_TYPE}"
    --adapter_ffn_mult "${ADAPTER_FFN_MULT}"
    --crossattn_d_head "${CROSSATTN_D_HEAD}"
    --adapter_use_hs_roi "${ADAPTER_USE_HS_ROI:-true}"
    --save_vis_images "${SAVE_VIS_IMAGES}"
    --gradient_checkpointing "${GRADIENT_CHECKPOINTING}"
    --attn_impl "${ATTN_IMPL}"
    --torch_dtype "${TORCH_DTYPE}"
    --use_liger_kernel "${USE_LIGER_KERNEL}"
    --lora_enable "${LORA_ENABLE}"
    --lora_r "${LORA_R}"
    --lora_alpha "${LORA_ALPHA}"
    --lora_dropout "${LORA_DROPOUT}"
    --enable_roi_supervision "${ENABLE_ROI_SUPERVISION}"
    --roi_coverage_weight "${ROI_COVERAGE_WEIGHT}"
    --roi_margin "${ROI_MARGIN}"
    --slot_sep_weight "${SLOT_SEP_WEIGHT}"
    --wandb_api_key "${WANDB_API_KEY}"
    --wandb_project "${WANDB_PROJECT}"
    --wandb_run_name "${WANDB_RUN_NAME}"
    --wandb_entity "${WANDB_ENTITY}"
    --save_only_model "${SAVE_ONLY_MODEL}"
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
    --dataset_num_proc "${DATASET_NUM_PROC}"
    --split_dataset_ratio "${SPLIT_DATASET_RATIO}"
    --min_pixels "${MIN_PIXELS}"
    --max_pixels "${MAX_PIXELS}"
    --save_steps "${SAVE_STEPS}"
    --save_total_limit "${SAVE_TOTAL_LIMIT}"
    --logging_steps "${LOGGING_STEPS}"
    --eval_steps "${EVAL_STEPS}"
    --deepspeed "${DEEPSPEED_CONFIG}"
    --logging_dir "${TENSORBOARD_DIR}"
    --report_to "tensorboard"
    --overwrite_output_dir
    --max_grad_norm 1.0
    --weight_decay "${WEIGHT_DECAY}"
    --include_thinking_loss "${INCLUDE_THINKING_LOSS}"
    --loss_include_tags "${LOSS_INCLUDE_TAGS}"
    --answer_loss_weight "${ANSWER_LOSS_WEIGHT}"
    --think_loss_weight "${THINK_LOSS_WEIGHT}"
    --loss_scale "${LOSS_SCALE}"
    --eval_datasets "${EVAL_DATASETS}"
    --eval_task "${EVAL_TASK}"
    --eval_inst_style "${EVAL_INST_STYLE}"
    --eval_language "${EVAL_LANGUAGE}"
    --eval_gt_type "${EVAL_GT_TYPE}"
    --eval_batch_size "${EVAL_BATCH_SIZE}"
    --eval_use_demo_format "${EVAL_USE_DEMO_FORMAT}"
    --eval_max_new_tokens "${EVAL_MAX_NEW_TOKENS}"
)

if [ -n "${RESUME_FROM}" ]; then
    TRAIN_ARGS+=(--resume_from_checkpoint "${RESUME_FROM}")
fi


echo "=========================================="
echo "Phase 3: Full Decoder Fine-tuning"
echo "=========================================="
echo "Strategy:"
echo "  Train: ALL LLM layers (0–27) [LoRA r=${LORA_R}] + MLP Projector + Adapter"
echo "  Freeze: Vision Encoder only"
echo "  Loss: answer=${ANSWER_LOSS_WEIGHT}, think=${THINK_LOSS_WEIGHT}, heat=${ROI_COVERAGE_WEIGHT} (light supervision)"
echo "  Goal: action_acc +1–3% on top of Phase 2, roi_coverage ≥70%"
echo "  LR=${LR} (LoRA learning rate, about 10x a full finetune)"
echo "=========================================="
echo "Base Model: ${BASE_MODEL}"
echo "Resume From: ${RESUME_FROM:-<Phase 2 checkpoint>}"
echo "Training: ${NUM_EPOCHS} epochs"
echo "=========================================="

if [ "${NNODES}" -gt 1 ] && [ "${NODE_RANK}" -ne 0 ]; then
    MASTER_CONNECT_TIMEOUT="${MASTER_CONNECT_TIMEOUT:-180}"
    echo "🔌 Waiting for master ${MASTER_ADDR}:${MASTER_PORT} (timeout: ${MASTER_CONNECT_TIMEOUT}s)..."
    start_ts=$(date +%s)
    while true; do
        if (echo >/dev/tcp/"${MASTER_ADDR}"/"${MASTER_PORT}") >/dev/null 2>&1; then
            echo "✓ Master port reachable"
            break
        fi
        now_ts=$(date +%s)
        if [ $((now_ts - start_ts)) -ge "${MASTER_CONNECT_TIMEOUT}" ]; then
            echo "Cannot reach master ${MASTER_ADDR}:${MASTER_PORT} within ${MASTER_CONNECT_TIMEOUT}s"
            exit 2
        fi
        sleep 2
    done
fi

torchrun \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv_conf="timeout=7200" \
    --max_restarts=0 \
    "${TRAIN_SCRIPT}" \
    "${TRAIN_ARGS[@]}"

TRAIN_EXIT_CODE=$?

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Phase 3 Completed!"
    echo "=========================================="
    echo "Full decoder fine-tuning done. Check metrics:"
    echo "  grep 'action_acc' ${OUTPUT_DIR}/logs/*.log | tail -20"
    echo "  grep 'roi_coverage_rate' ${OUTPUT_DIR}/logs/*.log | tail -5"
    echo "  compare Phase 2 and Phase 3 action_acc before keeping the Phase 3 checkpoint"
    echo "=========================================="
else
    echo "Phase 3 Failed (exit code: ${TRAIN_EXIT_CODE})"
    exit $TRAIN_EXIT_CODE
fi
