#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../rl/env.sh"

: "${ACTOR_MODEL:?Set ACTOR_MODEL}"
: "${TRAIN_FILE:?Set TRAIN_FILE}"
: "${TEST_FILE:?Set TEST_FILE}"
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR}"

ACTOR_MODEL="${ACTOR_MODEL%/}"

export GPUS_PER_NODE="${NPROC_PER_NODE}"
export NODE_RANK="${RANK:-0}"
export RL_USE_EVAL_SYSTEM_PROMPT="${RL_USE_EVAL_SYSTEM_PROMPT:-1}"
export ZOOMIN_ROLLOUT_DIAG="${ZOOMIN_ROLLOUT_DIAG:-1}"
export RL_ROLLOUT_LEGACY="${RL_ROLLOUT_LEGACY:-0}"
export RL_HF_ROLLOUT_DISABLE_GENERATE_AUTOCAST="${RL_HF_ROLLOUT_DISABLE_GENERATE_AUTOCAST:-0}"
export VAL_PRINT_ALL="${VAL_PRINT_ALL:-${RL_PRINT_ALL_ROLLOUTS:-0}}"

case "${TRAINER_RESUME_MODE}" in
    disable|auto|resume_path|from_pretrained) ;;
    *)
        echo "TRAINER_RESUME_MODE must be disable, auto, resume_path, or from_pretrained (got: ${TRAINER_RESUME_MODE})" >&2
        exit 1
        ;;
esac
if [[ "${TRAINER_RESUME_MODE}" == "resume_path" && -z "${TRAINER_RESUME_FROM_PATH}" ]]; then
    echo "Set TRAINER_RESUME_FROM_PATH when TRAINER_RESUME_MODE=resume_path" >&2
    exit 1
fi

if [[ "${TRAINER_RESUME_MODE}" == "resume_path" && -n "${TRAINER_RESUME_FROM_PATH}" ]] && [[ "${RESUME_SKIP_FSDP_SHARD_CHECK:-0}" != "1" ]]; then
    _resume_step="${TRAINER_RESUME_FROM_PATH%/}"
    _actor_dir="${_resume_step}/actor"
    if [[ ! -d "${_actor_dir}" ]]; then
        echo "resume actor dir missing: ${_actor_dir}" >&2
        exit 1
    fi
    export _ZOOMONCE_RESUME_ACTOR="${_actor_dir}"
    if ! python3 <<'PY'
import json, os, re, sys
from pathlib import Path
actor = Path(os.environ["_ZOOMONCE_RESUME_ACTOR"])
if not actor.is_dir():
    print(f"no actor dir: {actor}", file=sys.stderr)
    sys.exit(2)
fsdp = actor / "fsdp_config.json"
exp = None
if fsdp.is_file():
    try:
        exp = int(json.loads(fsdp.read_text())["world_size"])
    except Exception:
        pass
counts = {}
for p in actor.iterdir():
    if not p.is_file():
        continue
    m = re.match(r"^model_world_size_(\d+)_rank_(\d+)\.pt$", p.name)
    if m:
        w = int(m.group(1))
        counts[w] = counts.get(w, 0) + 1
if not counts:
    print("no model_world_size_*_rank_*.pt shards", file=sys.stderr)
    sys.exit(2)
if exp is None:
    if len(counts) != 1:
        print(f"ambiguous shard groups: {counts}", file=sys.stderr)
        sys.exit(2)
    exp = next(iter(counts.keys()))
n = counts.get(exp, 0)
if n != exp:
    print(f"incomplete shards: {n}/{exp} (world_size={exp})", file=sys.stderr)
    sys.exit(2)
for w, c in counts.items():
    if w != exp and c:
        print(f"unexpected world_size {w}: {c} files", file=sys.stderr)
        sys.exit(2)
sys.exit(0)
PY
    then
        echo "FSDP model shards are incomplete under ${_actor_dir}" >&2
        exit 1
    fi
fi

_TRAINER_RESUME_ARGS=( "trainer.resume_mode=${TRAINER_RESUME_MODE}" )
if [[ -n "${TRAINER_RESUME_FROM_PATH}" ]]; then
    _TRAINER_RESUME_ARGS+=( "trainer.resume_from_path=${TRAINER_RESUME_FROM_PATH}" )
else
    _TRAINER_RESUME_ARGS+=( "trainer.resume_from_path=null" )
fi
if [[ "${TRAINER_RESUME_MODE}" == "from_pretrained" ]]; then
    _pretrain="${TRAINER_PRETRAIN_FROM_PATH:-${ACTOR_MODEL}}"
    _TRAINER_RESUME_ARGS+=( "+trainer.pretrain_from_path=${_pretrain}" )
fi

export ACTOR_CKPT_SAVE_HF_MODEL="${ACTOR_CKPT_SAVE_HF_MODEL:-1}"
ACTOR_CKPT_HF_ARGS=()
if [[ "${ACTOR_CKPT_SAVE_HF_MODEL}" == "1" ]]; then
    ACTOR_CKPT_HF_ARGS+=(
        'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]'
        'actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]'
    )
fi

RAY_PORT="${RAY_PORT:-6381}"

if [[ "${NODE_RANK}" == "0" ]]; then
    mkdir -p "${CHECKPOINT_DIR}"
    REWARD_FN_SHARED="${CHECKPOINT_DIR}/reward_click.py"
    cp "${PROJECT_ROOT}/zoomin_rl/reward_click.py" "${REWARD_FN_SHARED}"

    if [[ -z "${RAY_OBJECT_STORE_MB:-}" ]]; then
        _total_ram_mb=$(awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo)
        RAY_OBJECT_STORE_MB=$(( _total_ram_mb * 55 / 100 ))
    fi
    if [[ "${NNODES}" -gt 1 ]]; then
        ray stop --force 2>/dev/null || true
        rm -f /tmp/ray/ray_current_cluster 2>/dev/null || true
        ray start --head --port="${RAY_PORT}" --num-gpus="${GPUS_PER_NODE}" \
            --object-store-memory="$((RAY_OBJECT_STORE_MB * 1024 * 1024))" \
            --disable-usage-stats --block &
        sleep 20
        export RAY_ADDRESS="localhost:${RAY_PORT}"
    fi

    set +e
    python3 -m zoomin_rl.main_ppo_zoomin \
        algorithm.adv_estimator=grpo \
        custom_reward_function.path="${REWARD_FN_SHARED}" \
        custom_reward_function.name=click_reward \
        data.train_files="${TRAIN_FILE}" \
        data.val_files="${TEST_FILE}" \
        data.train_batch_size="${BATCH_SIZE}" \
        data.max_prompt_length=10240 \
        data.max_response_length="${MAX_RESPONSE_LENGTH:-128}" \
        data.filter_overlong_prompts=False \
        data.filter_overlong_prompts_workers=64 \
        data.truncation=right \
        data.image_key=images \
        '+data.apply_chat_template_kwargs={enable_thinking:false}' \
        data.dataloader_num_workers=0 \
        actor_rollout_ref.model.path="${ACTOR_MODEL}" \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.model.use_remove_padding=False \
        "+actor_rollout_ref.model.override_config={attn_implementation:${FSDP_ATTN_IMPL:-flash_attention_2}}" \
        actor_rollout_ref.actor.strategy=fsdp2 \
        actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}" \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BS}" \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_PER_GPU:-10496}" \
        actor_rollout_ref.actor.freeze_vision_tower="${FREEZE_VISION_TOWER:-True}" \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.use_torch_compile=False \
        actor_rollout_ref.actor.optim.lr="${LR}" \
        actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
        actor_rollout_ref.actor.entropy_checkpointing=True \
        "${ACTOR_CKPT_HF_ARGS[@]}" \
        actor_rollout_ref.rollout.name=hf \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.rollout.micro_batch_size="${HF_ROLLOUT_MICRO_BS}" \
        actor_rollout_ref.rollout.n="${ROLLOUT_NUM}" \
        actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" \
        actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
        actor_rollout_ref.rollout.top_k="${ROLLOUT_TOP_K}" \
        actor_rollout_ref.rollout.val_kwargs.do_sample=False \
        actor_rollout_ref.rollout.val_kwargs.temperature=0 \
        actor_rollout_ref.rollout.val_kwargs.n=1 \
        actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
        algorithm.use_kl_in_reward=False \
        trainer.total_epochs="${TOTAL_EPOCHS}" \
        trainer.project_name=zoomin_rl \
        trainer.experiment_name="${EXPERIMENT_NAME}" \
        trainer.logger="['console','tensorboard']" \
        trainer.nnodes="${NNODES}" \
        trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
        trainer.save_freq="${SAVE_FREQ}" \
        trainer.val_before_train=False \
        trainer.test_freq=-1 \
        trainer.log_val_generations=4 \
        +trainer.max_val_batches=8 \
        trainer.critic_warmup=0 \
        "${_TRAINER_RESUME_ARGS[@]}" \
        trainer.default_local_dir="${CHECKPOINT_DIR}" \
        trainer.rollout_data_dir="${CHECKPOINT_DIR}/rollout_dumps" \
        ${EXTRA_MAIN_PPO_ARGS:-}
    TRAIN_EXIT_CODE=$?
    set -e

    if [[ "${TRAIN_EXIT_CODE}" -eq 0 ]]; then
        echo "Training finished (exit 0)."
    else
        echo "Training failed (exit ${TRAIN_EXIT_CODE})."
    fi
    ray stop --force 2>/dev/null || true
    exit 0
else
    : "${MASTER_ADDR:?Set MASTER_ADDR on worker nodes}"
    if [[ -z "${RAY_OBJECT_STORE_MB:-}" ]]; then
        _total_ram_mb=$(awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo)
        RAY_OBJECT_STORE_MB=$(( _total_ram_mb * 55 / 100 ))
    fi
    ray start --address="${MASTER_ADDR}:${RAY_PORT}" --num-gpus="${GPUS_PER_NODE}" \
        --object-store-memory="$((RAY_OBJECT_STORE_MB * 1024 * 1024))" --block || true
fi
