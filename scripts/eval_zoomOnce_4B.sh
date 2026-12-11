#!/bin/bash
set -euo pipefail

ZOOMONCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:?MODEL_PATH required}"
OUTPUT_DIR="${OUTPUT_DIR:-./eval_results/zoomOnce_4B}"
RAW_DIR="${OUTPUT_DIR}/_raw"
SUMMARY_TSV="${OUTPUT_DIR}/summary.tsv"

mkdir -p "${OUTPUT_DIR}" "${RAW_DIR}"
[ ! -f "${SUMMARY_TSV}" ] && \
    printf "timestamp\tdataset\tmin_pixels\tmax_pixels\tbatch_size\taction_acc\toutput_json\n" \
        > "${SUMMARY_TSV}"

if [ -n "${CONDA_ENV_BIN:-}" ]; then
    export PATH="${CONDA_ENV_BIN}:${PATH}"
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export NPROC_PER_NODE="${NPROC_PER_NODE:-$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)}"
fi

unset BENCHMARK_SCREENSPOT_V2_IMGS BENCHMARK_SCREENSPOT_V2_TEST \
    BENCHMARK_SCREENSPOT_PRO_IMGS BENCHMARK_SCREENSPOT_PRO_TEST \
    BENCHMARK_UI_VISION_IMGS BENCHMARK_UI_VISION_TEST \
    BENCHMARK_OS_G_IMGS BENCHMARK_OS_G_TEST \
    BENCHMARK_OS_G_REFINE_IMGS BENCHMARK_OS_G_REFINE_TEST \
    BENCHMARK_MMBENCH_IMGS BENCHMARK_MMBENCH_TEST 2>/dev/null || true

export SYSTEM_PROMPT_STYLE=auto
export IS_ZOOMIN=auto
export MAGIC_PROMPT=true
export USE_GUIDE_TEXT=true
export EVAL_MAX_NEW_TOKENS=128
export PRINT_SAMPLES=0
export ZOOMONCE_QUIET=1
export EVAL_SAMPLE_LIMIT=0
export EVAL_COMPLETENESS_THRESHOLD=0.95
export EVAL_DATASET_TIMEOUT="${EVAL_DATASET_TIMEOUT:-7200}"
export EVAL_GATHER_DETAILS=1
export EVAL_PER_DATASET_PIXELS=1

export BUDGET_SCREENSPOT_V2_MIN=4194304
export BUDGET_SCREENSPOT_V2_MAX=12845056
export BUDGET_OS_G_MIN=4194304
export BUDGET_OS_G_MAX=12845056
export BUDGET_OS_G_REFINE_MIN=6553600
export BUDGET_OS_G_REFINE_MAX=12845056
export BUDGET_UI_VISION_MIN=4194304
export BUDGET_UI_VISION_MAX=12845056
export BUDGET_SCREENSPOT_PRO_MIN=10485760
export BUDGET_SCREENSPOT_PRO_MAX=12845056

MMBENCH_MIN=10485760
MMBENCH_MAX=12845056
export EVAL_MIN_PIXELS="${MMBENCH_MIN}"
export EVAL_MAX_PIXELS="${MMBENCH_MAX}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-12}"

ALL_DATASETS="screenspot_v2,os_g,os_g_refine,ui_vision,screenspot_pro"
[ "${SKIP_MMBENCH:-0}" != "1" ] && ALL_DATASETS="${ALL_DATASETS},MMBench"

_publish() {
    local ds="$1" target_base="$2" mn="$3" mx="$4"
    local src="${RAW_DIR}/eval_ckpt0_${ds}.json"
    local dst="${OUTPUT_DIR}/${target_base}.json"
    if [ ! -f "${src}" ]; then
        echo "[WARN] missing ${src}"
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$(date '+%F %T')" "${ds}" "${mn}" "${mx}" "${EVAL_BATCH_SIZE}" "MISSING" \
            "${target_base}.json" >> "${SUMMARY_TSV}"
        return 1
    fi
    cp -f "${src}" "${dst}"
    acc=$(python3 - "${dst}" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])).get("metrics", {})
src = m.get("overall_global") or m.get("overall") or {}
acc = src.get("action_acc")
if acc is None:
    fg = m.get("fine_grained") or {}
    tot = sum(int(v.get("num_total", 0)) for v in fg.values())
    ok = sum(int(v.get("num_correct_action", 0)) for v in fg.values())
    acc = (ok / tot) if tot else None
print("" if acc is None else f"{acc*100:.4f}")
PY
)
    [ -z "${acc}" ] && acc="UNKNOWN"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$(date '+%F %T')" "${ds}" "${mn}" "${mx}" "${EVAL_BATCH_SIZE}" "${acc}" \
        "${target_base}.json" >> "${SUMMARY_TSV}"
    echo "[publish] ${ds} → ${target_base}.json  (acc=${acc}%)"
    ln -sf "${target_base}.json" "${OUTPUT_DIR}/${ds}.json" 2>/dev/null || \
        cp -f "${dst}" "${OUTPUT_DIR}/${ds}.json"
}

echo "============================================================"
echo "ZoomOnce 4B eval"
echo "  MODEL_PATH = ${MODEL_PATH}"
echo "  OUTPUT_DIR = ${OUTPUT_DIR}"
echo "  DATASETS   = ${ALL_DATASETS}"
echo "  CUDA       = ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "============================================================"

export MODEL_PATH
export EVAL_DATASETS="${ALL_DATASETS}"
export OUTPUT_DIR="${RAW_DIR}"
cd "${ZOOMONCE_ROOT}"
bash scripts/eval_only.sh 2>&1 | tee "${RAW_DIR}/eval.log"

_publish screenspot_v2   screenspot_v2_min4194304_max12845056    4194304  12845056 || true
_publish os_g            os_g_min4194304_max12845056             4194304  12845056 || true
_publish os_g_refine     os_g_refine_min6553600_max12845056      6553600  12845056 || true
_publish ui_vision       ui_vision_min4194304_max12845056        4194304  12845056 || true
_publish screenspot_pro  screenspot_pro_min10485760_max12845056  10485760 12845056 || true
[ "${SKIP_MMBENCH:-0}" != "1" ] && \
    _publish MMBench "MMBench_min${MMBENCH_MIN}_max${MMBENCH_MAX}" "${MMBENCH_MIN}" "${MMBENCH_MAX}" || true

echo
echo "DONE @ $(date '+%F %T')  →  ${OUTPUT_DIR}"
column -t -s $'\t' "${SUMMARY_TSV}" 2>/dev/null || cat "${SUMMARY_TSV}"
