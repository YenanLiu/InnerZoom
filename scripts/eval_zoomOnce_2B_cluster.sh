#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZOOMONCE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/_resolve_eval_datasets.sh"

MODEL_PATH="${MODEL_PATH:?MODEL_PATH required}"
OUTPUT_DIR="${OUTPUT_DIR:-./eval_results/zoomOnce_2B}"
RAW_DIR="${OUTPUT_DIR}/_raw"
SUMMARY_TSV="${OUTPUT_DIR}/summary.tsv"

MIN_PX="${MIN_PX:-14680064}"
MAX_PX="${MAX_PX:-14680064}"

mkdir -p "${OUTPUT_DIR}" "${RAW_DIR}"
[ ! -f "${SUMMARY_TSV}" ] && \
    printf "timestamp\tdataset\tmin_pixels\tmax_pixels\tbatch_size\taction_acc\ttext_acc\ticon_acc\toutput_json\n" \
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
    BENCHMARK_MMBENCH_IMGS BENCHMARK_MMBENCH_TEST \
    ASSETS SSPRO 2>/dev/null || true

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
export EVAL_PER_DATASET_PIXELS=0
export EVAL_MIN_PIXELS="${MIN_PX}"
export EVAL_MAX_PIXELS="${MAX_PX}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"

_GUI_DS="screenspot_v2,os_g,os_g_refine,ui_vision,screenspot_pro"
if [ "${ONLY_MMBENCH:-0}" = "1" ]; then
    ALL_DATASETS="MMBench"
elif [ -n "${RUN_DATASETS:-}" ]; then
    ALL_DATASETS="${RUN_DATASETS}"
elif [ -n "${EVAL_DATASETS:-}" ]; then
    ALL_DATASETS="${EVAL_DATASETS}"
elif [ "${SKIP_MMBENCH:-0}" = "1" ]; then
    ALL_DATASETS="${_GUI_DS}"
else
    ALL_DATASETS="${_GUI_DS},MMBench"
fi
ALL_DATASETS="$(resolve_eval_datasets "${ALL_DATASETS}")"

_publish() {
    local ds="$1"
    local src="${RAW_DIR}/eval_ckpt0_${ds}.json"
    local dst="${OUTPUT_DIR}/${ds}_min${MIN_PX}_max${MAX_PX}.json"
    if [ ! -f "${src}" ]; then
        echo "[WARN] missing ${src}"
        printf "%s\t%s\t%s\t%s\t%s\tMISSING\tMISSING\tMISSING\t%s\n" \
            "$(date '+%F %T')" "${ds}" "${MIN_PX}" "${MAX_PX}" "${EVAL_BATCH_SIZE}" \
            "${ds}_min${MIN_PX}_max${MAX_PX}.json" >> "${SUMMARY_TSV}"
        return 1
    fi
    cp -f "${src}" "${dst}"
    read -r acc text icon <<< "$(python3 - "${dst}" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])).get("metrics", {})
src = m.get("overall_global") or m.get("overall") or {}
def pct(k):
    v = src.get(k)
    return "" if v is None else f"{v*100:.4f}"
print(pct("action_acc"), pct("text_acc"), pct("icon_acc"))
PY
)"
    [ -z "${acc}" ] && acc="UNKNOWN"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$(date '+%F %T')" "${ds}" "${MIN_PX}" "${MAX_PX}" "${EVAL_BATCH_SIZE}" \
        "${acc}" "${text:-}" "${icon:-}" "${ds}_min${MIN_PX}_max${MAX_PX}.json" >> "${SUMMARY_TSV}"
    ln -sf "${ds}_min${MIN_PX}_max${MAX_PX}.json" "${OUTPUT_DIR}/${ds}.json" 2>/dev/null || \
        cp -f "${dst}" "${OUTPUT_DIR}/${ds}.json"
    echo "[publish] ${ds} → ${dst}  action=${acc}% text=${text:-?}% icon=${icon:-?}%"
}

echo "============================================================"
echo "ZoomOnce 2B eval — MIN=MAX=${MIN_PX}"
echo "  MODEL_PATH = ${MODEL_PATH}"
echo "  OUTPUT_DIR = ${OUTPUT_DIR}"
echo "  DATASETS   = ${ALL_DATASETS}"
echo "  CUDA       = ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "============================================================"

export MODEL_PATH
unset EVAL_DATASETS
export EVAL_DATASETS="${ALL_DATASETS}"
export OUTPUT_DIR="${RAW_DIR}"
cd "${ZOOMONCE_ROOT}"
bash scripts/eval_only.sh 2>&1 | tee "${RAW_DIR}/eval.log"

for ds in ${ALL_DATASETS//,/ }; do
    _publish "${ds}" || true
done

python3 - "${OUTPUT_DIR}" "${SUMMARY_TSV}" "${ALL_DATASETS}" <<'PY'
import csv, json, sys
from pathlib import Path

outd, tsv, run_ds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
run_set = set(run_ds)
rows = list(csv.DictReader(tsv.open(), delimiter="\t"))
rows = [r for r in rows if r.get("dataset") in run_set]
print("\n=== Overall summary ===")
print(f"{'dataset':<16} {'action':>8} {'text':>8} {'icon':>8}  json")
for r in rows:
    print(f"{r['dataset']:<16} {r.get('action_acc',''):>8} {r.get('text_acc',''):>8} "
          f"{r.get('icon_acc',''):>8}  {r.get('output_json','')}")

report = outd / "fine_grained_summary.txt"
lines = ["# Fine-grained breakdown per dataset\n"]
for r in rows:
    jp = outd / r["output_json"]
    if not jp.is_file():
        continue
    payload = json.load(jp.open())
    n_details = len(payload.get("details") or [])
    m = payload.get("metrics", {})
    fg = m.get("fine_grained") or {}
    lines.append(f"\n## {r['dataset']} (action={r.get('action_acc')}%, details={n_details})")
    for key, v in sorted(fg.items()):
        acc = v.get("action_acc", 0) * 100
        n = v.get("num_total", 0)
        lines.append(f"  {key}: {acc:.1f}% (n={n})")
report.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nWrote {report}")
PY

echo
echo "DONE @ $(date '+%F %T')  →  ${OUTPUT_DIR}"
column -t -s $'\t' "${SUMMARY_TSV}" 2>/dev/null || cat "${SUMMARY_TSV}"
