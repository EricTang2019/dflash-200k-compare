#!/bin/bash
# Train CE and previous-start-weighted DFlash arms and run serving acceptance
# evaluation after every epoch. The eval logs:
#   - serving/accepted_len
#   - serving/accept_pos_1, serving/accept_pos_2, ...
#   - serving/completion_tok_s and latency metrics
# to Weights & Biases when WANDB_PROJECT is set.
#
# Edit DATA, HS, OUT_ROOT, account/qos, and VENV for your cluster before use.

#SBATCH --job-name=dflash-200k-epoch-eval
#SBATCH --partition=ghx4
#SBATCH --account=bgsw-dtai-gh
#SBATCH --qos=bgsw-dtai-gh
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j_dflash_200k_epoch_eval.log

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "${SCRIPT_DIR}/../.." && pwd)}
VENV=${VENV:-${HOME}/.venvs/vllm-dflash}
MODEL=${MODEL:-Qwen/Qwen3-8B}
DATA=${DATA:?Set DATA to the prepared 200k DFlash data directory}
HS=${HS:-${REPO}/outputs/hidden_states_qwen3_8b_rollout_ultrachat_200k_3072}
OUT_ROOT=${OUT_ROOT:-${REPO}/outputs/dflash_200k_epoch_eval_${SLURM_JOB_ID}}
LOCAL_TMP=${LOCAL_TMP:-/tmp/${USER}_dflash_200k_epoch_eval_${SLURM_JOB_ID}}
TARGET_LAYER_IDS=${TARGET_LAYER_IDS:-"2 18 33"}
EPOCHS=${EPOCHS:-5}
LR=${LR:-3e-4}
PORT=${PORT:-$((25000 + SLURM_JOB_ID % 20000))}
WANDB_PROJECT=${WANDB_PROJECT:-dflash-200k-compare}
WANDB_GROUP=${WANDB_GROUP:-dflash_200k_epoch_eval_${SLURM_JOB_ID}}
WANDB_MODE_SETTING=${WANDB_MODE_SETTING:-online}
EVAL_NUM_PROMPTS=${EVAL_NUM_PROMPTS:-80}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-8}
EVAL_MAX_TOKENS=${EVAL_MAX_TOKENS:-512}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-0.6}
EVAL_TOP_P=${EVAL_TOP_P:-0.95}
EVAL_PROMPTS_JSONL=${EVAL_PROMPTS_JSONL:-}
SCHEDULER_TOTAL_STEPS=${SCHEDULER_TOTAL_STEPS:-}
WANDB_ENTITY=${WANDB_ENTITY:-}

mkdir -p "$OUT_ROOT" "$LOCAL_TMP"
cd "$REPO"

source "${VENV}/bin/activate"

export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export NCCL_NET=${NCCL_NET:-Socket}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TMPDIR="${LOCAL_TMP}/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_TMP}/torchinductor"
export TRITON_CACHE_DIR="${LOCAL_TMP}/triton"
export PYTHONPYCACHEPREFIX="${LOCAL_TMP}/pycache"
export HF_HOME=${HF_HOME:-${HOME}/.cache/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-${LOCAL_TMP}/xdg-cache}
export DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-${LOCAL_TMP}/deep_gemm_jit_cache}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$PYTHONPYCACHEPREFIX" "$HF_HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" \
  "$DG_JIT_CACHE_DIR" "$HS"

echo "START=$(date -Is) HOST=$(hostname) JOB=${SLURM_JOB_ID} OUT_ROOT=${OUT_ROOT}"
echo "DATA=${DATA}"
echo "HS=${HS}"
echo "WANDB_PROJECT=${WANDB_PROJECT} WANDB_GROUP=${WANDB_GROUP}"
echo "WANDB_MODE=${WANDB_MODE_SETTING}"

scheduler_args=()
if [[ -n "$SCHEDULER_TOTAL_STEPS" ]]; then
    scheduler_args+=(--scheduler-total-steps "$SCHEDULER_TOTAL_STEPS")
fi

wandb_entity_args=()
if [[ -n "$WANDB_ENTITY" ]]; then
    wandb_entity_args+=(--wandb-entity "$WANDB_ENTITY")
fi

SERVER_PID=""

stop_server() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    SERVER_PID=""
    sleep 5
}

cleanup() {
    stop_server
    rm -rf "$LOCAL_TMP"
    echo "END=$(date -Is)"
}
trap cleanup EXIT INT TERM

wait_ready() {
    local log_file=$1
    for _ in $(seq 1 900); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            return 0
        fi
        if [[ -n "${SERVER_PID:-}" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "server died; tail of ${log_file}:"
            tail -n 160 "$log_file" || true
            return 1
        fi
        sleep 2
    done
    echo "timeout waiting for server; tail of ${log_file}:"
    tail -n 160 "$log_file" || true
    return 1
}

start_hidden_state_server() {
    local log_file=$1
    CUDA_VISIBLE_DEVICES=0,1 python -u scripts/launch_vllm.py "$MODEL" \
        --hidden-states-path "$HS" \
        --target-layer-ids $TARGET_LAYER_IDS \
        -- --data-parallel-size 2 \
           --port "$PORT" \
           --gpu-memory-utilization 0.75 \
           --max-model-len 16384 \
        > "$log_file" 2>&1 &
    SERVER_PID=$!
    wait_ready "$log_file"
}

start_serving_server() {
    local checkpoint=$1
    local log_file=$2
    CUDA_VISIBLE_DEVICES=0 vllm serve "$checkpoint" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --gpu-memory-utilization 0.80 \
        --max-model-len 8192 \
        --max-num-seqs 128 \
        --default-chat-template-kwargs '{"enable_thinking": false}' \
        --api-key "" \
        > "$log_file" 2>&1 &
    SERVER_PID=$!
    wait_ready "$log_file"
}

train_one_epoch() {
    local arm=$1
    local start_weight_type=$2
    local epoch=$3
    local arm_dir="${OUT_ROOT}/${arm}"
    local train_log="${arm_dir}/train_epoch_${epoch}.log"
    local hidden_log="${arm_dir}/hidden_vllm_epoch_${epoch}.log"
    local wandb_id="${WANDB_GROUP}_${arm}"

    mkdir -p "$arm_dir"
    echo "TRAIN_START arm=${arm} epoch=${epoch} time=$(date -Is)"
    start_hidden_state_server "$hidden_log"

    set +e
    WANDB_RUN_ID="$wandb_id" WANDB_RESUME=allow WANDB_RUN_GROUP="$WANDB_GROUP" \
    CUDA_VISIBLE_DEVICES=2,3 torchrun \
        --standalone --nproc_per_node 2 \
        scripts/train.py \
        --verifier-name-or-path "$MODEL" \
        --data-path "$DATA" \
        --hidden-states-path "$HS" \
        --vllm-endpoint "http://127.0.0.1:${PORT}/v1" \
        --save-path "${arm_dir}/checkpoints" \
        --draft-vocab-size 8192 \
        --epochs "$epoch" \
        --lr "$LR" \
        --logger wandb \
        --log-dir "${arm_dir}/logs" \
        --run-name "dflash_200k_${arm}" \
        --wandb-project "$WANDB_PROJECT" \
        --wandb-group "$WANDB_GROUP" \
        --wandb-tags qwen3 dflash 200k seq8192 uniform-anchors "$arm" \
        --wandb-mode "$WANDB_MODE_SETTING" \
        --total-seq-len 8192 \
        --speculator-type dflash \
        --block-size 8 \
        --max-anchors 3072 \
        --num-layers 5 \
        --target-layer-ids $TARGET_LAYER_IDS \
        --loss-type ce \
        --position-weight-gamma 4.0 \
        "${scheduler_args[@]}" \
        --start-weight-type "$start_weight_type" \
        --start-weight-alpha 0.25 \
        --start-weight-clip-min 0.5 \
        --start-weight-clip-max 1.5 \
        --on-missing generate \
        --on-generate cache \
        --num-workers 8 \
        --prefetch-factor 2 \
        --checkpoint-freq 1 \
        > "$train_log" 2>&1
    local rc=$?
    set -e
    stop_server
    if [[ "$rc" -ne 0 ]]; then
        echo "TRAIN_FAILED arm=${arm} epoch=${epoch} rc=${rc}; tail follows"
        tail -n 160 "$train_log" || true
        return "$rc"
    fi
    echo "TRAIN_END arm=${arm} epoch=${epoch} time=$(date -Is)"
}

eval_epoch() {
    local arm=$1
    local epoch=$2
    local arm_dir="${OUT_ROOT}/${arm}"
    local checkpoint="${arm_dir}/checkpoints/$((epoch - 1))"
    local eval_dir="${arm_dir}/serving_eval_epoch_${epoch}"
    local serve_log="${eval_dir}/vllm_server.log"
    local wandb_id="${WANDB_GROUP}_${arm}"

    if [[ ! -d "$checkpoint" ]]; then
        echo "Missing checkpoint for arm=${arm} epoch=${epoch}: ${checkpoint}" >&2
        return 1
    fi

    mkdir -p "$eval_dir"
    echo "EVAL_START arm=${arm} epoch=${epoch} checkpoint=${checkpoint} time=$(date -Is)"
    start_serving_server "$checkpoint" "$serve_log"

    prompt_args=()
    if [[ -n "$EVAL_PROMPTS_JSONL" ]]; then
        prompt_args+=(--prompts-jsonl "$EVAL_PROMPTS_JSONL")
    fi

    python scripts/evaluate_serving_acceptance.py \
        --port "$PORT" \
        --out-dir "$eval_dir" \
        --tag "${arm}_epoch_${epoch}" \
        --arm "$arm" \
        --epoch "$epoch" \
        --server-log "$serve_log" \
        --num-prompts "$EVAL_NUM_PROMPTS" \
        --concurrency "$EVAL_CONCURRENCY" \
        --max-tokens "$EVAL_MAX_TOKENS" \
        --temperature "$EVAL_TEMPERATURE" \
        --top-p "$EVAL_TOP_P" \
        --wandb-project "$WANDB_PROJECT" \
        --wandb-group "$WANDB_GROUP" \
        --wandb-run-id "$wandb_id" \
        --wandb-run-name "dflash_200k_${arm}" \
        "${wandb_entity_args[@]}" \
        "${prompt_args[@]}"

    stop_server
    echo "EVAL_END arm=${arm} epoch=${epoch} time=$(date -Is)"
}

run_arm() {
    local arm=$1
    local start_weight_type=$2
    for epoch in $(seq 1 "$EPOCHS"); do
        train_one_epoch "$arm" "$start_weight_type" "$epoch"
        eval_epoch "$arm" "$epoch"
    done
}

run_arm ce none
run_arm prevstart mixed_clipped_prev_token_reject

echo "DONE OUT_ROOT=${OUT_ROOT}"
