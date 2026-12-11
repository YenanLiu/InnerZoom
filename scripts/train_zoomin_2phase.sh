#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.." || exit 1

export DEBUG_ROI_BBOXES="${DEBUG_ROI_BBOXES:-1}"
export SAVE_ROI_VIS="${SAVE_ROI_VIS:-1}"

BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-./outputs}"
_mtag="${MODEL_TAG:-8b}"
PHASE0_DIR="${BASE_OUTPUT_DIR}/qwen3vl_${_mtag}_zoomin_phase0_sft"
PHASE0_MERGED_DIR="${PHASE0_DIR}/merged"
PHASE1_DIR="${BASE_OUTPUT_DIR}/qwen3vl_${_mtag}_zoomin_phase1"
PHASE2_DIR="${PHASE2_DIR:-${BASE_OUTPUT_DIR}/qwen3vl_${_mtag}_zoomin_phase2}"
PHASE3_DIR="${BASE_OUTPUT_DIR}/qwen3vl_${_mtag}_zoomin_phase3"

SKIP_PHASE0="${SKIP_PHASE0:-1}"

SKIP_PHASE1="${SKIP_PHASE1:-0}"
PHASE1_MIN_COVERAGE="${PHASE1_MIN_COVERAGE:-60}"

SKIP_PHASE2="${SKIP_PHASE2:-0}"

SKIP_PHASE3="${SKIP_PHASE3:-1}"

# Adapter type: "pooled" (PreMergeROIAdapter) | "crossattn" (ROITokenCrossAttnAdapter)
export ADAPTER_TYPE="${ADAPTER_TYPE:-pooled}"
export CROSSATTN_D_HEAD="${CROSSATTN_D_HEAD:-512}"

export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${BASE_OUTPUT_DIR}/tensorboard}"
export WANDB_PROJECT="${WANDB_PROJECT:-qwen3vl-zoomin-2phase}"
WANDB_RUN_PREFIX="zoomin-2phase"

INITIAL_MODEL="${INITIAL_MODEL:-${MODEL_PATH:-}}"
export INITIAL_MODEL
[ -n "${INITIAL_MODEL}" ] || { echo "Set INITIAL_MODEL or MODEL_PATH" >&2; exit 1; }
[ -n "${DATASET_PATH:-}" ] || { echo "Set DATASET_PATH" >&2; exit 1; }
export DATASET_PATH

wait_for_phase_checkpoints() {
    local output_dir="$1"
    local timeout_s="${2:-300}"
    local interval=5
    local elapsed=0

    echo "⏳ Waiting for checkpoint sentinel in ${output_dir} (timeout: ${timeout_s}s)..."
    while true; do
        local sentinel
        sentinel=$(find "${output_dir}" -maxdepth 2 -name ".save_complete" 2>/dev/null | head -1)
        if [ -n "${sentinel}" ]; then
            echo "Checkpoint sentinel visible: ${sentinel}"
            sleep 2
            return 0
        fi
        if [ "${elapsed}" -ge "${timeout_s}" ]; then
            echo "Timeout (${timeout_s}s): no sentinel found, continuing anyway..."
            return 1
        fi
        sleep "${interval}"
        elapsed=$((elapsed + interval))
        [ $((elapsed % 30)) -eq 0 ] && echo "   Still waiting... (${elapsed}/${timeout_s}s)"
    done
}

find_last_checkpoint() {
    local output_dir="$1"
    local max_step
    max_step=$(find "${output_dir}" -maxdepth 1 -name "checkpoint-*" -type d 2>/dev/null | \
               sed 's/.*checkpoint-//' | grep -E '^[0-9]+$' | sort -n | tail -1)
    [ -n "${max_step}" ] && echo "${output_dir}/checkpoint-${max_step}"
}

wait_for_rank0_ready() {
    local sentinel_file="$1"
    local timeout_s="${2:-600}"
    local interval=5
    local elapsed=0
    echo "⏳ [Rank ${NODE_RANK:-?}] Waiting for rank-0 ready sentinel: ${sentinel_file} (timeout: ${timeout_s}s)..."
    while true; do
        if [ -f "${sentinel_file}" ]; then
            echo "[Rank ${NODE_RANK:-?}] Rank-0 ready sentinel found"
            return 0
        fi
        if [ "${elapsed}" -ge "${timeout_s}" ]; then
            echo "[Rank ${NODE_RANK:-?}] Timeout waiting for rank-0 ready sentinel (${timeout_s}s), proceeding anyway..."
            return 0
        fi
        sleep "${interval}"
        elapsed=$((elapsed + interval))
        [ $((elapsed % 60)) -eq 0 ] && echo "   Still waiting for rank-0... (${elapsed}/${timeout_s}s)"
    done
}

run_phase() {
    local phase_num="$1"
    local script_name="$2"
    local output_dir="$3"
    local resume_from="$4"

    if [ "${phase_num}" -ne 0 ]; then
        [ -z "${resume_from}" ] && echo "FATAL: resume_from is empty for Phase ${phase_num}" && exit 1
        [ ! -d "${resume_from}" ] && echo "FATAL: checkpoint not found: ${resume_from}" && exit 1
    fi
    if [ "${phase_num}" -eq 3 ]; then
        [ -n "${PHASE3_LR:-}"     ] && export PHASE3_LR
        [ -n "${PHASE3_MIN_LR:-}" ] && export PHASE3_MIN_LR
        [ -n "${PHASE3_EPOCHS:-}" ] && export PHASE3_EPOCHS
    fi

    echo ""
    echo "=========================================="
    echo "Starting Phase ${phase_num}"
    echo "=========================================="
    echo "Script: ${script_name}"
    echo "Resume From: ${resume_from:-<base model>}"
    echo "Output: ${output_dir}"
    echo "=========================================="

    export RESUME_FROM="${resume_from}"
    export OUTPUT_DIR="${output_dir}"
    export ROI_VIS_DIR="${output_dir}/roi_debug_vis"

    if [ "${phase_num}" -eq 0 ]; then
        export WANDB_RUN_NAME="${WANDB_RUN_PREFIX}-phase0-sft"
    elif [ "${phase_num}" -eq 1 ]; then
        export WANDB_RUN_NAME="${WANDB_RUN_PREFIX}-phase1-gate-calib"
    elif [ "${phase_num}" -eq 2 ]; then
        export WANDB_RUN_NAME="${WANDB_RUN_PREFIX}-phase2-joint"
    else
        export WANDB_RUN_NAME="${WANDB_RUN_PREFIX}-phase3-full-finetune"
    fi

    mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs" "${TENSORBOARD_DIR}" 2>/dev/null || true

    bash "${SCRIPT_DIR}/${script_name}" || {
        echo "Phase ${phase_num} failed"
        exit 1
    }
    echo "Phase ${phase_num} completed"
}

echo "=========================================="
echo "ZoomOnce Training Pipeline"
echo "=========================================="
echo "Initial Model : ${INITIAL_MODEL}"
echo "Pipeline      : Phase 0 (SFT) → Phase 1 (Gate) → Phase 2 (Joint)"
echo "SKIP_PHASE0   : ${SKIP_PHASE0}  (0=run SFT, 1=skip)"
echo "SKIP_PHASE1   : ${SKIP_PHASE1}  (0=run gate calib, 1=skip)"
echo "SKIP_PHASE2   : ${SKIP_PHASE2}  (0=run joint training, 1=skip — reuse existing ${PHASE2_DIR})"
echo "=========================================="
echo ""

[ "${AUTO_CONFIRM:-false}" != "true" ] && {
    read -p "Continue? (y/n) " -n 1 -r
    echo
    [[ ! $REPLY =~ ^[Yy]$ ]] && echo "Aborted." && exit 0
}

PHASE1_INPUT="${INITIAL_MODEL}"

if [ "${SKIP_PHASE0}" = "0" ] || [ "${SKIP_PHASE0}" = "false" ]; then
    run_phase 0 "train_sft_phase0.sh" "${PHASE0_DIR}" "${INITIAL_MODEL}"

    echo ""
    wait_for_phase_checkpoints "${PHASE0_DIR}" 300

    PHASE0_CHECKPOINT=$(find_last_checkpoint "${PHASE0_DIR}")

    if [ -z "${PHASE0_CHECKPOINT}" ] || [ ! -d "${PHASE0_CHECKPOINT}" ]; then
        echo "FATAL: Phase 0 checkpoint not found"
        exit 1
    fi
    echo "Phase 0 checkpoint: ${PHASE0_CHECKPOINT}"

    echo ""
    echo "=========================================="
    echo "🔗 Merging LoRA weights (Phase 0 → merged)"
    echo "=========================================="
    MERGE_SENTINEL="${PHASE0_MERGED_DIR}/.merge_done"
    _cur_rank="${NODE_RANK:-${RANK:-0}}"
    if [ "${_cur_rank}" = "0" ]; then
        python "${SCRIPT_DIR}/merge_lora.py" \
            --base_model      "${INITIAL_MODEL}" \
            --lora_checkpoint "${PHASE0_CHECKPOINT}" \
            --output_dir      "${PHASE0_MERGED_DIR}" || {
            echo "FATAL: LoRA merge failed"
            exit 1
        }
        touch "${MERGE_SENTINEL}"
        echo "LoRA merged: ${PHASE0_MERGED_DIR}"
    else
        echo "⏳ Node ${_cur_rank}: waiting for rank-0 merge to finish..."
        _wait=0
        while [ ! -f "${MERGE_SENTINEL}" ]; do
            sleep 5
            _wait=$((_wait + 5))
            [ $((_wait % 30)) -eq 0 ] && echo "   still waiting... (${_wait}s)"
            [ "${_wait}" -ge 600 ] && echo "FATAL: merge timeout (600s)" && exit 1
        done
        echo "Node ${_cur_rank}: merge sentinel found, continuing"
    fi

    PHASE1_INPUT="${PHASE0_MERGED_DIR}"
    [ "${SKIP_PHASE1}" = "1" ] && {
        echo ""
        echo "Tip: After Phase 0 SFT, setting SKIP_PHASE1=0 is recommended"
        echo "   to re-calibrate the ROI gate (SFT may shift Layer 19 QK)."
        echo "   Current: SKIP_PHASE1=${SKIP_PHASE1}"
    }
else
    echo "⏭️  Skipping Phase 0 SFT (SKIP_PHASE0=${SKIP_PHASE0})"
    echo "   Phase 1 will start from: ${INITIAL_MODEL}"
fi

PHASE2_INPUT="${PHASE1_INPUT}"

_PHASE2_READY="${PHASE1_DIR}/.phase2_ready"

if [ "${SKIP_PHASE1}" = "1" ] || [ "${SKIP_PHASE1}" = "true" ]; then
    echo "⏭️  Skipping Phase 1 (SKIP_PHASE1=${SKIP_PHASE1})"
    echo "   Phase 2 will start from: ${PHASE1_INPUT}"
    if [ "${NODE_RANK:-${RANK:-0}}" = "0" ] && [ "${NNODES:-1}" -gt 1 ]; then
        mkdir -p "${PHASE1_DIR}" 2>/dev/null || true
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] rank-0 Phase 1 skipped, Phase 2 ready" > "${_PHASE2_READY}"
        echo "⏳ [Rank 0] Waiting 30s for sentinel to propagate across nodes..."
        sleep 30
    fi
else
    _PHASE1_EXIT=0
    ( run_phase 1 "train_zoomin_phase1.sh" "${PHASE1_DIR}" "${PHASE1_INPUT}" ) || _PHASE1_EXIT=$?

    echo ""
    wait_for_phase_checkpoints "${PHASE1_DIR}" 300 || \
        echo "Sentinel wait timed out; checkpoint may still be valid — continuing..."

    if [ "${NODE_RANK:-${RANK:-0}}" = "0" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] rank-0 Phase 1 wrap-up complete (exit=${_PHASE1_EXIT})" > "${_PHASE2_READY}"
        echo "[Rank 0] Phase 2 ready sentinel written: ${_PHASE2_READY}"
        echo "⏳ [Rank 0] Waiting 30s for sentinel to propagate across nodes..."
        sleep 30
    fi

    if [ "${_PHASE1_EXIT}" -ne 0 ]; then
        echo "Phase 1 failed (exit=${_PHASE1_EXIT}), pipeline aborted."
        exit "${_PHASE1_EXIT}"
    fi

    PHASE1_CHECKPOINT=$(find_last_checkpoint "${PHASE1_DIR}")
    if [ -z "${PHASE1_CHECKPOINT}" ] || [ ! -d "${PHASE1_CHECKPOINT}" ]; then
        echo "FATAL: Phase 1 checkpoint not found in ${PHASE1_DIR}"
        exit 1
    fi
    echo "Phase 1 checkpoint: ${PHASE1_CHECKPOINT}"

    PHASE2_INPUT="${PHASE1_CHECKPOINT}"

    if [ "${PHASE1_MIN_COVERAGE}" -gt 0 ] && [ "${NODE_RANK:-${RANK:-0}}" = "0" ]; then
        LATEST_LOG=$(find "${PHASE1_DIR}/logs" -name "*.log" -type f 2>/dev/null | sort | tail -1)
        if [ -n "${LATEST_LOG}" ]; then
            COVERAGE=$(grep -oP 'Hit@1=\K[0-9.]+' "${LATEST_LOG}" 2>/dev/null | tail -1 || echo "0")
            echo "  Phase 1 roi_coverage_rate: ${COVERAGE}% (target: ${PHASE1_MIN_COVERAGE}%)"
            if command -v bc >/dev/null 2>&1 && \
               [ "$(echo "${COVERAGE} < ${PHASE1_MIN_COVERAGE}" | bc -l)" -eq 1 ]; then
                echo "Phase 1 coverage below target (${COVERAGE}% < ${PHASE1_MIN_COVERAGE}%)"
                echo "   Increase NUM_EPOCHS or ROI_COVERAGE_WEIGHT and rerun Phase 1."
                echo "   Continuing into Phase 2."
            else
                echo "Phase 1 coverage OK"
            fi
        fi
    fi
fi

if [ "${NODE_RANK:-${RANK:-0}}" != "0" ] && [ "${NNODES:-1}" -gt 1 ]; then
    wait_for_rank0_ready "${_PHASE2_READY}" 600
fi

if [ "${SKIP_PHASE2}" = "1" ] || [ "${SKIP_PHASE2}" = "true" ]; then
    echo "⏭️  Skipping Phase 2 (SKIP_PHASE2=${SKIP_PHASE2})"
    echo "   Phase 3 will use existing checkpoint from: ${PHASE2_DIR}"
    _p2_existing=$(find "${PHASE2_DIR}" -maxdepth 1 -name "checkpoint-*" -type d 2>/dev/null | \
        sed 's/.*checkpoint-//' | grep -E '^[0-9]+$' | sort -n | tail -1)
    if [ -z "${_p2_existing}" ]; then
        echo "FATAL: SKIP_PHASE2=1 but no checkpoint-* found in ${PHASE2_DIR}"
        echo "   Ensure Phase 2 already ran and saved a checkpoint there."
        exit 1
    fi
    echo "Found existing Phase 2 checkpoint: ${PHASE2_DIR}/checkpoint-${_p2_existing}"
else
    run_phase 2 "train_zoomin_phase2.sh" "${PHASE2_DIR}" "${PHASE2_INPUT}"
fi

FINAL_OUTPUT_DIR="${PHASE2_DIR}"

if [ "${SKIP_PHASE3}" = "0" ] || [ "${SKIP_PHASE3}" = "false" ]; then
    echo ""
    echo "⏳ Preparing Phase 3 input from Phase 2 checkpoint..."

    _PHASE3_READY="${PHASE2_DIR}/.phase3_ready"
    _PHASE2_MERGED_DIR="${PHASE2_DIR}/merged"
    _MERGE_SENTINEL="${_PHASE2_MERGED_DIR}/.merge_done"

    if [ "${NODE_RANK:-${RANK:-0}}" = "0" ]; then
        PHASE2_CHECKPOINT=$(find_last_checkpoint "${PHASE2_DIR}")

        if [ -z "${PHASE2_CHECKPOINT}" ] || [ ! -d "${PHASE2_CHECKPOINT}" ]; then
            echo "FATAL: Phase 2 checkpoint not found in ${PHASE2_DIR}"
            echo "ERROR:checkpoint_not_found:${PHASE2_DIR}" > "${_PHASE3_READY}"
            echo "⏳ [Rank 0] Waiting 30s for error sentinel to propagate..."
            sleep 30
            exit 1
        fi
        echo "Phase 2 checkpoint found: ${PHASE2_CHECKPOINT}"

        _has_lora=false
        [ -f "${PHASE2_CHECKPOINT}/adapter_config.json" ]       && _has_lora=true
        [ -f "${PHASE2_CHECKPOINT}/adapter_model.safetensors" ] && _has_lora=true
        [ -f "${PHASE2_CHECKPOINT}/adapter_model.bin" ]         && _has_lora=true

        PHASE3_INPUT="${PHASE2_CHECKPOINT}"

        if [ "${_has_lora}" = "true" ]; then
            echo "🔗 Phase 2 checkpoint contains LoRA weights, merging before Phase 3..."
            _PHASE2_BASE_MODEL="${INITIAL_MODEL}"
            python "${SCRIPT_DIR}/merge_lora.py" \
                --base_model      "${_PHASE2_BASE_MODEL}" \
                --lora_checkpoint "${PHASE2_CHECKPOINT}" \
                --output_dir      "${_PHASE2_MERGED_DIR}" || {
                echo "FATAL: Phase 2 LoRA merge failed"
                echo "ERROR:lora_merge_failed:${PHASE2_CHECKPOINT}" > "${_PHASE3_READY}"
                echo "⏳ [Rank 0] Waiting 30s for error sentinel to propagate..."
                sleep 30
                exit 1
            }
            touch "${_MERGE_SENTINEL}"
            echo "Phase 2 LoRA merged: ${_PHASE2_MERGED_DIR}"
            PHASE3_INPUT="${_PHASE2_MERGED_DIR}"
        else
            echo "ℹ️  Phase 2 checkpoint is full-weight (no LoRA), using directly for Phase 3"
        fi

        echo "Phase 3 will start from: ${PHASE3_INPUT}"

        echo "${PHASE3_INPUT}" > "${_PHASE3_READY}"
        echo "[Rank 0] Phase 3 ready sentinel written: ${_PHASE3_READY}"
        echo "⏳ [Rank 0] Waiting 30s for sentinel to propagate across nodes..."
        sleep 30
    fi

    if [ "${NODE_RANK:-${RANK:-0}}" != "0" ] && [ "${NNODES:-1}" -gt 1 ]; then
        wait_for_rank0_ready "${_PHASE3_READY}" 600
        PHASE3_INPUT=$(cat "${_PHASE3_READY}")
        echo "[Rank ${NODE_RANK:-?}] PHASE3_INPUT from sentinel: ${PHASE3_INPUT}"
        case "${PHASE3_INPUT}" in
            ERROR:*)
                echo "FATAL: Rank-0 reported Phase 3 prep failure: ${PHASE3_INPUT}"
                exit 1 ;;
        esac
        if [ -z "${PHASE3_INPUT}" ] || [ ! -d "${PHASE3_INPUT}" ]; then
            echo "FATAL: PHASE3_INPUT read from sentinel is invalid: '${PHASE3_INPUT}'"
            exit 1
        fi
    fi

    run_phase 3 "train_zoomin_phase3.sh" "${PHASE3_DIR}" "${PHASE3_INPUT}"
    FINAL_OUTPUT_DIR="${PHASE3_DIR}"
else
    echo "⏭️  Skipping Phase 3 (SKIP_PHASE3=${SKIP_PHASE3})"
    echo "   To enable: set SKIP_PHASE3=0"
fi

echo ""
echo "=========================================="
echo "🎉 Training Completed!"
echo "=========================================="
_FINAL_CKPT=$(find_last_checkpoint "${FINAL_OUTPUT_DIR}")
echo "Checkpoint: ${_FINAL_CKPT:-${FINAL_OUTPUT_DIR}}"
echo ""
echo "Next steps:"
echo "  tensorboard --logdir=${TENSORBOARD_DIR}"
echo "  grep 'action_acc' ${FINAL_OUTPUT_DIR}/logs/*.log | tail -10"
echo "  grep 'roi_coverage_rate' ${FINAL_OUTPUT_DIR}/logs/*.log | tail -5"
if [ "${SKIP_PHASE3}" = "0" ] || [ "${SKIP_PHASE3}" = "false" ]; then
    echo ""
    echo "Compare Phase 2 and Phase 3 action_acc:"
    echo "  grep 'action_acc' ${PHASE2_DIR}/logs/*.log | tail -3"
    echo "  grep 'action_acc' ${PHASE3_DIR}/logs/*.log | tail -3"

    _P3_CKPT=$(find_last_checkpoint "${PHASE3_DIR}")
    if [ -n "${_P3_CKPT}" ] && [ -f "${_P3_CKPT}/adapter_config.json" ]; then
        echo ""
        echo "Phase 3 used LoRA. Merge the weights before deployment:"
        echo "   python scripts/merge_lora.py \\"
        echo "       --base_model  ${PHASE2_CHECKPOINT:-${PHASE2_DIR}} \\"
        echo "       --lora_checkpoint ${_P3_CKPT} \\"
        echo "       --output_dir  ${PHASE3_DIR}/merged"
        echo "   Merged model: ${PHASE3_DIR}/merged"
    fi
fi
echo "=========================================="
