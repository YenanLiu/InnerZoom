#!/bin/bash

mkdir -p logs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions
export TORCH_KERNEL_CACHE_DIR=/tmp/torch_kernels
mkdir -p /tmp/torch_extensions /tmp/torch_kernels

if [ -n "${DEEPSPEED_CONFIG:-}" ] && [ "${DEEPSPEED_CONFIG}" != "none" ]; then
    echo "=========================================="
    echo "Checking DeepSpeed (config: ${DEEPSPEED_CONFIG})..."
    if python -c "import deepspeed" 2>/dev/null; then
        DS_VERSION=$(python -c "import deepspeed; print(deepspeed.__version__)" 2>/dev/null || echo "unknown")
        echo "***********************************************"
        echo "*** ✓ DeepSpeed is already installed       ***"
        echo "*** Version: ${DS_VERSION}                         ***"
        echo "***********************************************"
    else
        echo "DeepSpeed not found, installing..."
        [ -f /usr/pip.conf ] && sed -i 's/pypi.ngc.nvidia.com/mirrors.cloud.aliyuncs.com/g; s/mirrors.aliyuncs.com/mirrors.cloud.aliyuncs.com/g; s/mirrors.aliyun.com/mirrors.cloud.aliyuncs.com/g' /usr/pip.conf 2>/dev/null || true
        pip config set global.index-url https://mirrors.cloud.aliyuncs.com/pypi/simple/ 2>/dev/null || true
        if pip install --user deepspeed; then
            DS_VERSION=$(python -c "import deepspeed; print(deepspeed.__version__)" 2>/dev/null || echo "unknown")
            echo "***********************************************"
            echo "*** ✓ DeepSpeed installed successfully!    ***"
            echo "*** Version: ${DS_VERSION}                         ***"
            echo "***********************************************"
        else
            echo "*** WARNING: DeepSpeed installation failed ***"
            echo "*** Training will continue without DeepSpeed ***"
        fi
    fi
    echo "=========================================="
fi

export NNODES RANK MASTER_ADDR MASTER_PORT NPROC_PER_NODE
export NODE_RANK="${NODE_RANK:-${RANK}}"
[ -n "${MEGATRON_LM_PATH:-}" ] && export MEGATRON_LM_PATH
[ -n "${MODELSCOPE_CACHE:-}" ] && export MODELSCOPE_CACHE HF_HOME="${MODELSCOPE_CACHE}" TRANSFORMERS_CACHE="${MODELSCOPE_CACHE}"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && export CUDA_VISIBLE_DEVICES

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export INITIAL_MODEL="${INITIAL_MODEL:-${MODEL_PATH:-}}"
export DATASET_PATH="${DATASET_PATH:-}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

if [ -z "${MODEL_TAG:-}" ]; then
    _tag=$(basename "${INITIAL_MODEL}" | grep -oiE '[0-9]+\.?[0-9]*[bB]' | head -1 | tr '[:upper:]' '[:lower:]')
    export MODEL_TAG="${_tag:-8b}"
else
    export MODEL_TAG="${MODEL_TAG}"
fi

export MAX_LENGTH="${MAX_LENGTH:-16384}"

export ROI_LAYERS="${ROI_LAYERS:-19}"
export INJECT_LAYERS="${INJECT_LAYERS:-20 21 22 26}"
export VISION_EXTRACT_LAYER="${VISION_EXTRACT_LAYER:--1}"
export GATE_MODE="${GATE_MODE:-hard}"
export CHUNK_K="${CHUNK_K:-256}"
export HARD_Q_THR="${HARD_Q_THR:-0.7}"
export HARD_TOP_K="${HARD_TOP_K:-3}"
export HARD_PAD_RATIO="${HARD_PAD_RATIO:-0.25}"
export ADAPTER_TYPE="${ADAPTER_TYPE:-prior_corrected}"
export ADAPTER_USE_HS_ROI="${ADAPTER_USE_HS_ROI:-true}"
if echo "${INITIAL_MODEL}" | grep -iqE '8[bB]'; then
    export CROSSATTN_D_HEAD="${CROSSATTN_D_HEAD:-1024}"
else
    export CROSSATTN_D_HEAD="${CROSSATTN_D_HEAD:-512}"
fi
export ADAPTER_FFN_MULT="${ADAPTER_FFN_MULT:-4}"

export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-zero2}"

export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"
export EVAL_DATASETS="${EVAL_DATASETS:-os_g,os_g_refine,screenspot_pro,screenspot_v2,ui_vision}"
export EVAL_TASK="${EVAL_TASK:-all}"
export EVAL_INST_STYLE="${EVAL_INST_STYLE:-instruction}"
export EVAL_LANGUAGE="${EVAL_LANGUAGE:-en}"
export EVAL_GT_TYPE="${EVAL_GT_TYPE:-positive}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-100}"
export EVAL_USE_DEMO_FORMAT="${EVAL_USE_DEMO_FORMAT:-true}"

export EVAL_PER_DATASET_PIXELS="${EVAL_PER_DATASET_PIXELS:-1}"
export BUDGET_SCREENSPOT_PRO_MIN="${BUDGET_SCREENSPOT_PRO_MIN:-10485760}"
export BUDGET_SCREENSPOT_PRO_MAX="${BUDGET_SCREENSPOT_PRO_MAX:-12845056}"
export BUDGET_SCREENSPOT_V2_MIN="${BUDGET_SCREENSPOT_V2_MIN:-4194304}"
export BUDGET_SCREENSPOT_V2_MAX="${BUDGET_SCREENSPOT_V2_MAX:-12845056}"
export BUDGET_UI_VISION_MIN="${BUDGET_UI_VISION_MIN:-4194304}"
export BUDGET_UI_VISION_MAX="${BUDGET_UI_VISION_MAX:-12845056}"
export BUDGET_OS_G_MIN="${BUDGET_OS_G_MIN:-4194304}"
export BUDGET_OS_G_MAX="${BUDGET_OS_G_MAX:-12845056}"
export BUDGET_OS_G_REFINE_MIN="${BUDGET_OS_G_REFINE_MIN:-6553600}"
export BUDGET_OS_G_REFINE_MAX="${BUDGET_OS_G_REFINE_MAX:-12845056}"

export EVAL_STEPS="${EVAL_STEPS:-100}"
export LOGGING_STEPS="${LOGGING_STEPS:-5}"

export INCLUDE_THINKING_LOSS="${INCLUDE_THINKING_LOSS:-true}"
export LOSS_INCLUDE_TAGS="${LOSS_INCLUDE_TAGS:-false}"
export ANSWER_LOSS_WEIGHT="${ANSWER_LOSS_WEIGHT:-1.5}"
export THINK_LOSS_WEIGHT="${THINK_LOSS_WEIGHT:-1.0}"
export LOSS_SCALE="${LOSS_SCALE:-last_round}"
export SLOT_SEP_WEIGHT="${SLOT_SEP_WEIGHT:-0.0}"

export WANDB_API_KEY="${WANDB_API_KEY:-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}"

export DEBUG_ROI_BBOXES="${DEBUG_ROI_BBOXES:-0}"
export ROI_LOG_GLOBAL_RANK="${ROI_LOG_GLOBAL_RANK:-0}"
export ROI_LOG_EVERY_STEPS="${ROI_LOG_EVERY_STEPS:-20}"
export ROI_LOG_SINGLE_SAMPLE="${ROI_LOG_SINGLE_SAMPLE:-1}"
export ROI_LOG_SAMPLE_IDX="${ROI_LOG_SAMPLE_IDX:-0}"

export SAVE_ROI_VIS="${SAVE_ROI_VIS:-1}"

echo "=========================================="
echo "Starting Training"
echo "Nodes: ${NNODES}, Rank: ${NODE_RANK}, Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "GPUs per Node: ${NPROC_PER_NODE}"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
[ -n "${SLURM_JOB_ID:-}" ] && echo "SLURM Job ID: ${SLURM_JOB_ID}"
echo "Repo root: ${REPO_ROOT}"
echo "--- Global Config ---"
echo "  Model      : ${INITIAL_MODEL}  [MODEL_TAG=${MODEL_TAG}]"
echo "  Dataset    : ${DATASET_PATH}"
echo "  OutputRoot : ${OUTPUT_ROOT}"
echo "  MaxLen     : ${MAX_LENGTH}  MaxPixels: ${MAX_PIXELS} ($(( MAX_PIXELS / 32 / 32 )) tiles, Qwen3-VL 32x32 px/tile)"
echo "  DeepSpeed  : ${DEEPSPEED_CONFIG}  GA: ${GRADIENT_ACCUMULATION_STEPS}"
echo "  EvalTokens : ${EVAL_MAX_NEW_TOKENS}  EvalDatasets: ${EVAL_DATASETS}"
echo "  EvalPixels : per-dataset (EVAL_PER_DATASET_PIXELS=${EVAL_PER_DATASET_PIXELS}, optimal-4B sweep)"
echo "               sp_pro=(${BUDGET_SCREENSPOT_PRO_MIN},${BUDGET_SCREENSPOT_PRO_MAX})"
echo "               sp_v2 =(${BUDGET_SCREENSPOT_V2_MIN},${BUDGET_SCREENSPOT_V2_MAX})"
echo "               ui_v  =(${BUDGET_UI_VISION_MIN},${BUDGET_UI_VISION_MAX})"
echo "               os_g  =(${BUDGET_OS_G_MIN},${BUDGET_OS_G_MAX})"
echo "               os_gR =(${BUDGET_OS_G_REFINE_MIN},${BUDGET_OS_G_REFINE_MAX})"
echo "  Save/Eval/Log steps: ${SAVE_STEPS:-<per-phase>}/${EVAL_STEPS}/${LOGGING_STEPS}"
echo "EVAL_TASK: ${EVAL_TASK:-<unset>}"
echo "Debug Mode: ROI BBox=${DEBUG_ROI_BBOXES:-0}, ROI Supervision=${DEBUG_ROI_SUPERVISION:-0}, Save Vis=${SAVE_ROI_VIS:-0}, ROI_LOG_GLOBAL_RANK=${ROI_LOG_GLOBAL_RANK:-0}, ROI_LOG_EVERY_STEPS=${ROI_LOG_EVERY_STEPS:-20}, ROI_LOG_SINGLE_SAMPLE=${ROI_LOG_SINGLE_SAMPLE:-1}, ROI_LOG_SAMPLE_IDX=${ROI_LOG_SAMPLE_IDX:-0}"
echo "=========================================="

export AUTO_CONFIRM=true

EXP_SCRIPT="${EXP_SCRIPT:-scripts/train_zoomin_2phase.sh}"
echo "EXP_SCRIPT: ${EXP_SCRIPT}"
bash "${EXP_SCRIPT}"
