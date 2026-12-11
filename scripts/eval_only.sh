#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "${SCRIPT_DIR}/.." && pwd)"

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

MODEL_DEVICE_MAP="${MODEL_DEVICE_MAP:-}"
if [ -n "${MODEL_DEVICE_MAP}" ]; then
    NPROC_PER_NODE=${NPROC_PER_NODE:-1}
else
    NPROC_PER_NODE=${NPROC_PER_NODE:-8}
fi

[ -n "${MODEL_PATH:-}" ] || { echo "Set MODEL_PATH" >&2; exit 1; }
OUTPUT_DIR="${OUTPUT_DIR:-./eval_results}"

EVAL_DATASETS="${EVAL_DATASETS:-ui_vision,screenspot_pro,screenspot_v2,os_g_refine,os_g}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-100}"
IS_ZOOMIN="${IS_ZOOMIN:-auto}"

PRINT_SAMPLES="${PRINT_SAMPLES:-10}"
LIANGYU_MODE="${LIANGYU_MODE:-0}"

TWO_STAGE_ZOOM="${TWO_STAGE_ZOOM:-${EVAL_TWO_STAGE_ZOOM:-0}}"

LIANGYU_COMBINE_MODE="${LIANGYU_COMBINE_MODE:-0}"
if [ "${LIANGYU_COMBINE_MODE}" = "1" ]; then
    SYSTEM_PROMPT_STYLE="${SYSTEM_PROMPT_STYLE:-liangyu_combine}"
    TEXT_BEFORE_IMAGE="${TEXT_BEFORE_IMAGE:-true}"
    EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-512}"
    MAGIC_PROMPT="${MAGIC_PROMPT:-false}"
    USE_GUIDE_TEXT="${USE_GUIDE_TEXT:-false}"
fi

SYSTEM_PROMPT_STYLE="${SYSTEM_PROMPT_STYLE:-auto}"
MAGIC_PROMPT="${MAGIC_PROMPT:-true}"
USE_GUIDE_TEXT="${USE_GUIDE_TEXT:-true}"
TEXT_BEFORE_IMAGE="${TEXT_BEFORE_IMAGE:-false}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"
EVAL_TASK="${EVAL_TASK:-all}"
EVAL_INST_STYLE="${EVAL_INST_STYLE:-instruction}"
EVAL_LANGUAGE="${EVAL_LANGUAGE:-en}"
EVAL_GT_TYPE="${EVAL_GT_TYPE:-positive}"

EVAL_MAX_FACTOR="${EVAL_MAX_FACTOR:-12544}"
EVAL_MIN_FACTOR="${EVAL_MIN_FACTOR:-64}"
EVAL_MAX_PIXELS="${MAX_PIXELS:-${EVAL_MAX_PIXELS:-12845056}}"
EVAL_MIN_PIXELS="${MIN_PIXELS:-${EVAL_MIN_PIXELS:-65536}}"

export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions
export TORCH_KERNEL_CACHE_DIR=/tmp/torch_kernels
mkdir -p /tmp/torch_extensions /tmp/torch_kernels

export ZOOMONCE_QUIET="${ZOOMONCE_QUIET:-1}"

export EVAL_DATASET_TIMEOUT="${EVAL_DATASET_TIMEOUT:-3600}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_TIMEOUT_SEC="${TORCH_NCCL_TIMEOUT_SEC:-3600}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-0}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0,ib0}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-3}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-INFO}"
export TORCHELASTIC_ERROR_FILE="${OUTPUT_DIR}/torchelastic_error.json"
export NCCL_SHARP_DISABLE="${NCCL_SHARP_DISABLE:-1}"

unset NCCL_BLOCKING_WAIT NCCL_ASYNC_ERROR_HANDLING 2>/dev/null || true

export NNODES RANK MASTER_ADDR MASTER_PORT NPROC_PER_NODE
export NODE_RANK="${NODE_RANK:-${RANK}}"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && export CUDA_VISIBLE_DEVICES
[ -n "${MEGATRON_LM_PATH:-}" ] && export MEGATRON_LM_PATH
[ -n "${MODELSCOPE_CACHE:-}" ] && export MODELSCOPE_CACHE HF_HOME="${MODELSCOPE_CACHE}" TRANSFORMERS_CACHE="${MODELSCOPE_CACHE}"

mkdir -p "${OUTPUT_DIR}"

echo "========================================"
echo "Multi-GPU evaluation"
echo "========================================"
echo "Nodes: ${NNODES}, Rank: ${NODE_RANK}, Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Ranks per Node: ${NPROC_PER_NODE}"
if [ -n "${MODEL_DEVICE_MAP}" ]; then
    echo "Model placement: device_map='${MODEL_DEVICE_MAP}' (intra-rank TP across all GPUs of each rank)"
else
    echo "Model placement: data-parallel (1 model copy per GPU)"
fi
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Model: ${MODEL_PATH}"
echo "Datasets: ${EVAL_DATASETS}"
echo "Output: ${OUTPUT_DIR}"
echo "Prompt mode: liangyu_mode=${LIANGYU_MODE} liangyu_combine_mode=${LIANGYU_COMBINE_MODE} magic_prompt=${MAGIC_PROMPT} use_guide_text=${USE_GUIDE_TEXT}"
echo "  text_before_image=${TEXT_BEFORE_IMAGE} max_new_tokens=${EVAL_MAX_NEW_TOKENS} system_prompt_style=${SYSTEM_PROMPT_STYLE}"
echo "  two_stage_zoom=${TWO_STAGE_ZOOM}  (inference-time 2nd-pass on centred crop; orthogonal to IS_ZOOMIN)"
echo "  (liangyu_mode=1: qwen2_5vl pipeline, dynamic resolution, /resized_W norm)"
echo "  (liangyu_combine_mode=1: qwen3_combine pipeline, grounding_think prompt, /1000 norm)"
echo "========================================"

EXTRA_PIXEL_ARGS=()
if [ -n "${EVAL_MAX_PIXELS}" ]; then
    EXTRA_PIXEL_ARGS+=( --max_pixels "${EVAL_MAX_PIXELS}" )
fi
if [ -n "${EVAL_MIN_PIXELS}" ]; then
    EXTRA_PIXEL_ARGS+=( --min_pixels "${EVAL_MIN_PIXELS}" )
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
    src/eval_only.py \
    --model_path "${MODEL_PATH}" \
    --datasets ${EVAL_DATASETS//,/ } \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --is_zoomin "${IS_ZOOMIN}" \
    --task "${EVAL_TASK}" \
    --inst_style "${EVAL_INST_STYLE}" \
    --language "${EVAL_LANGUAGE}" \
    --gt_type "${EVAL_GT_TYPE}" \
    --max_factor "${EVAL_MAX_FACTOR}" \
    --min_factor "${EVAL_MIN_FACTOR}" \
    --system_prompt_style "${SYSTEM_PROMPT_STYLE}" \
    --print_samples "${PRINT_SAMPLES}" \
    --model_device_map "${MODEL_DEVICE_MAP}" \
    --liangyu_mode "${LIANGYU_MODE}" \
    --magic_prompt "${MAGIC_PROMPT}" \
    --use_guide_text "${USE_GUIDE_TEXT}" \
    --text_before_image "${TEXT_BEFORE_IMAGE}" \
    --max_new_tokens "${EVAL_MAX_NEW_TOKENS}" \
    --two_stage_zoom "${TWO_STAGE_ZOOM}" \
    "${EXTRA_PIXEL_ARGS[@]}"

EVAL_EXIT_CODE=$?

if [ $EVAL_EXIT_CODE -eq 0 ]; then
    echo "Evaluation finished."
else
    echo "Evaluation failed, exit code: $EVAL_EXIT_CODE"
    exit $EVAL_EXIT_CODE
fi
