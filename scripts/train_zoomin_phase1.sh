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

BASE_MODEL="${BASE_MODEL:-${INITIAL_MODEL:-}}"
[ -n "${BASE_MODEL}" ] || { echo "Set BASE_MODEL or INITIAL_MODEL" >&2; exit 1; }
RESUME_FROM="${RESUME_FROM:-}"

if [ -n "${MODEL_PATH:-}" ]; then
    echo "MODEL_PATH is deprecated, use RESUME_FROM instead"
    RESUME_FROM="${MODEL_PATH}"
fi

DATASET_PATH="${DATASET_PATH:?Set DATASET_PATH}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/phase1}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${OUTPUT_DIR}/tensorboard}"

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs" "${TENSORBOARD_DIR}" 2>/dev/null || true

if [ -d "${OUTPUT_DIR}" ] && [ -w "${OUTPUT_DIR}" ]; then
    export TORCHELASTIC_ERROR_FILE="${OUTPUT_DIR}/torchelastic_error.json"
else
    export TORCHELASTIC_ERROR_FILE="/tmp/torchelastic_error_phase1_rank${NODE_RANK}.json"
    echo "OUTPUT_DIR not writable; writing torchelastic errors to ${TORCHELASTIC_ERROR_FILE}"
fi

BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
TOTAL_GPUS=$((NNODES * NPROC_PER_NODE))

LR=5e-6
MIN_LR=5e-7
WARMUP_RATIO=0.1
NUM_EPOCHS="${PHASE1_EPOCHS:-0.032}"
MAX_LENGTH=32768
WEIGHT_DECAY=0.0

MODE="zoomin_onepass"

GATE_ONLY_TRAINING=true

TUNE_MM_LLM=true
TUNE_MM_VISION=false
TUNE_MM_MLP=false
TUNE_ZOOMIN_ADAPTER=false
TUNE_ZOOMIN_DECODER=false

TRAIN_LLM_FROM_ROI=true
TRAIN_LLM_LAYERS_START=-1

ADAPTER_ALPHA_TARGET=0.0
ADAPTER_WARMUP_STEPS=0

ROI_LAYERS="${ROI_LAYERS:-19}"
INJECT_LAYERS="${INJECT_LAYERS:-21 22 26}"
VISION_EXTRACT_LAYER="${VISION_EXTRACT_LAYER:--1}"
GATE_MODE="${GATE_MODE:-hard}"
CHUNK_K="${CHUNK_K:-256}"

HARD_Q_THR="${HARD_Q_THR:-0.7}"
HARD_TOP_K="${HARD_TOP_K:-5}"
HARD_PAD_RATIO="${HARD_PAD_RATIO:-0.5}"
FREEZE_BEFORE_ROI="${FREEZE_BEFORE_ROI:-true}"

# Adapter type: "pooled" (PreMergeROIAdapter) | "crossattn" (ROITokenCrossAttnAdapter) | "prior_corrected"
ADAPTER_TYPE="${ADAPTER_TYPE:-prior_corrected}"
SAVE_VIS_IMAGES=false

INCLUDE_THINKING_LOSS=false
LOSS_INCLUDE_TAGS=false
ANSWER_LOSS_WEIGHT=0.0
THINK_LOSS_WEIGHT=0.0
LOSS_SCALE="last_round"

ENABLE_ROI_SUPERVISION=true
ROI_COVERAGE_WEIGHT="${ROI_COVERAGE_WEIGHT:-2.0}"
ROI_MARGIN=0.0

LORA_ENABLE=false
LORA_R=32
LORA_ALPHA=64
LORA_DROPOUT=0.0

GRADIENT_CHECKPOINTING=false
ATTN_IMPL="flash_attn"
TORCH_DTYPE="bfloat16"
USE_LIGER_KERNEL="${USE_LIGER_KERNEL:-false}"

DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-zero2}"
[ -n "${DEEPSPEED_CONFIG}" ] && [ "${DEEPSPEED_CONFIG}" != "none" ] && {
    check_and_install_deepspeed || true
}

WANDB_API_KEY="${WANDB_API_KEY:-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}"
WANDB_PROJECT="${WANDB_PROJECT:-qwen3vl-zoomin-phase1}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-phase1-gate-calib-$(date +%Y%m%d-%H%M)}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-false}"
DATALOADER_NUM_WORKERS=64
DATASET_NUM_PROC=64
SPLIT_DATASET_RATIO=0.0

SAVE_STEPS="${SAVE_STEPS:-999999}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
EVAL_STEPS="${EVAL_STEPS:-100}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"

MIN_PIXELS=${MIN_PIXELS:-65536}
MAX_PIXELS=${MAX_PIXELS:-8847360}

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
    --gate_only_training "${GATE_ONLY_TRAINING}"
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
echo "Phase 1: Gate Calibration (gate only)"
echo "=========================================="
echo "Strategy:"
echo "  Train: ONLY Layer ${ROI_LAYERS} (gate q/k proj) via heat_loss"
echo "  Freeze: Vision, MLP, Layer 0-18, Layer 20+, Adapter (scale=0)"
echo "  Loss: heat_loss only (ANSWER_LOSS_WEIGHT=0, CE=0)"
echo "  ROI Supervision: weight=${ROI_COVERAGE_WEIGHT}, margin=${ROI_MARGIN}"
echo "  Goal: roi_coverage_rate 45% → 60%+ (action_acc should stay flat)"
echo "  ⏱️  Duration: ${NUM_EPOCHS} epoch (~200 steps)"
echo "=========================================="
echo "Base Model: ${BASE_MODEL}"
echo "Resume From: ${RESUME_FROM}"
echo "ROI params: top_k=${HARD_TOP_K}, pad=${HARD_PAD_RATIO}, thr=${HARD_Q_THR} (loose)"
echo "LR: ${LR}"
echo "=========================================="
echo ""
echo "After Phase 1:"
echo "   roi_coverage_rate >= 60% → continue to Phase 2"
echo "   roi_coverage_rate < 50% → train longer (raise NUM_EPOCHS or ROI_COVERAGE_WEIGHT)"
echo "   a flat action_acc means Phase 1 is behaving correctly"
echo "   if heat_loss does not fall, check the grad=ON/OFF log"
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
    echo "Phase 1 Completed!"
    echo "=========================================="
    echo "Gate calibration done. Check roi_coverage_rate:"
    echo "  grep 'roi_coverage_rate\|Hit@1' ${OUTPUT_DIR}/logs/*.log | tail -5"
    echo ""
    echo "Checks:"
    echo "  roi_coverage_rate >= 60% → continue to Phase 2"
    echo "  roi_coverage_rate < 50%  → raise NUM_EPOCHS and rerun Phase 1"
    echo "  action_acc stays flat    → expected (gate calibration does not change the output)"
    echo "  heat_loss keeps falling  → the gate is learning"
    echo "=========================================="
    if [ "${NODE_RANK:-0}" -eq 0 ]; then
        touch "${OUTPUT_DIR}/.save_complete"
        echo "[Rank 0] Checkpoint sentinel written: ${OUTPUT_DIR}/.save_complete"
    fi
else
    echo "Phase 1 Failed (exit code: ${TRAIN_EXIT_CODE})"
    exit $TRAIN_EXIT_CODE
fi
