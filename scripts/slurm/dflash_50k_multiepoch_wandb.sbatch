#!/bin/bash
#SBATCH --job-name=dflash-50k-3ep
#SBATCH --partition=ghx4
#SBATCH --account=bgsw-dtai-gh
#SBATCH --qos=bgsw-dtai-gh
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=10:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm-%A_%a_dflash_50k_multiepoch_wandb.log

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "${SCRIPT_DIR}/../.." && pwd)}
VENV=${VENV:-${HOME}/.venvs/vllm-dflash}
MODEL=${MODEL:-Qwen/Qwen3-8B}
DATA=${DATA:?Set DATA to the prepared 50k DFlash data directory}
OUT_ROOT=${OUT_ROOT:-${REPO}/outputs}
TARGET_LAYER_IDS=${TARGET_LAYER_IDS:-"2 18 33"}
TASK_ID=${TASK_ID:-${SLURM_ARRAY_TASK_ID:-0}}
WANDB_MODE_SETTING=${WANDB_MODE_SETTING:-online}
WANDB_PROJECT=${WANDB_PROJECT:-dflash-compare}
WANDB_GROUP=${WANDB_GROUP:-qwen3-8b-rollout-50k-3epoch-seq8192}
TOTAL_SEQ_LEN=8192
MAX_ANCHORS=3072
ANNEAL_STEPS=16767

PORT=$((20000 + (SLURM_JOB_ID + TASK_ID) % 20000))

case "$TASK_ID" in
    0)
        ARM=ce
        RUN_NAME="dflash-50k-3ep-seq8192-ce-${SLURM_JOB_ID}"
        LOSS_ARGS=(
            --loss-type ce
        )
        ;;
    1)
        ARM=forward_kl_linear_t1_to_t05_full_vocab
        RUN_NAME="dflash-50k-3ep-seq8192-pure-fkl-anneal-t1-t05-${SLURM_JOB_ID}"
        LOSS_ARGS=(
            --loss-type forward_kl
            --fkl-aux-weight 0.0
            --fkl-aux-top-k 0
            --fkl-aux-top-p 1.0
            --fkl-aux-temperature 1.0
            --fkl-aux-temperature-final 0.5
            --fkl-aux-temperature-schedule linear
            --fkl-aux-temperature-anneal-steps "$ANNEAL_STEPS"
        )
        ;;
    2)
        ARM=ce_processed_forward_kl_w025_linear_t1_to_t05_top20_p095
        RUN_NAME="dflash-50k-3ep-seq8192-ce-processed-fkl-w025-anneal-t1-t05-${SLURM_JOB_ID}"
        LOSS_ARGS=(
            --loss-type ce_processed_forward_kl
            --fkl-aux-weight 0.25
            --fkl-aux-top-k 20
            --fkl-aux-top-p 0.95
            --fkl-aux-temperature 1.0
            --fkl-aux-temperature-final 0.5
            --fkl-aux-temperature-schedule linear
            --fkl-aux-temperature-anneal-steps "$ANNEAL_STEPS"
        )
        ;;
    *)
        echo "Unknown TASK_ID=${TASK_ID}" >&2
        exit 2
        ;;
esac

OUT=${OUT_ROOT}/dflash_50k_3epoch_seq8192_uniform3072_${ARM}_${SLURM_JOB_ID}_${TASK_ID}
LOCAL_TMP=${LOCAL_TMP:-/tmp/${USER}_dflash_50k_3ep_${SLURM_JOB_ID}_${TASK_ID}}
HS=${LOCAL_TMP}/hidden_states
LOCAL_CKPT=${LOCAL_TMP}/checkpoints

mkdir -p "$OUT" "$HS" "$LOCAL_CKPT" "$OUT/wandb"
cd "$REPO"

source "${VENV}/bin/activate"

export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-${LOCAL_TMP}/deep_gemm_jit_cache}
export NCCL_NET=Socket
export NCCL_DEBUG=WARN
export VLLM_DEEP_GEMM_WARMUP=skip
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=${HF_HOME:-${HOME}/.cache/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-${LOCAL_TMP}/xdg-cache}
export WANDB_DIR="$OUT/wandb"
export WANDB_MODE="$WANDB_MODE_SETTING"
DFLASH_CXX=${DFLASH_CXX:-$(command -v g++ || command -v c++ || true)}
if [[ -z "${DFLASH_CXX}" ]]; then
    echo "No C++ compiler found for Torch Inductor" >&2
    exit 3
fi
export CXX="${DFLASH_CXX}"
export TMPDIR=${LOCAL_TMP}/tmp
export TORCHINDUCTOR_CACHE_DIR=${LOCAL_TMP}/torchinductor
export TRITON_CACHE_DIR=${LOCAL_TMP}/triton
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$HF_HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" "$DG_JIT_CACHE_DIR"

VLLM_PID=""

stop_vllm() {
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        kill -TERM -- "-${VLLM_PID}" 2>/dev/null || kill -TERM "${VLLM_PID}" 2>/dev/null || true
        sleep 10
        if kill -0 "${VLLM_PID}" 2>/dev/null; then
            kill -KILL -- "-${VLLM_PID}" 2>/dev/null || kill -KILL "${VLLM_PID}" 2>/dev/null || true
        fi
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
}

cleanup() {
    rc=$?
    stop_vllm
    rm -rf "$LOCAL_TMP"
    echo "END=$(date -Is) RC=${rc}"
}
trap cleanup EXIT

echo "START=$(date -Is)"
echo "HOST=$(hostname)"
echo "COMMIT=$(git rev-parse --short HEAD)"
echo "DIRTY_COUNT=$(git status --short | wc -l)"
echo "TASK_ID=${TASK_ID}"
echo "ARM=${ARM}"
echo "OUT=${OUT}"
echo "LOCAL_CKPT=${LOCAL_CKPT}"
echo "CXX=${CXX}"
echo "WANDB_MODE=${WANDB_MODE_SETTING}"
echo "WANDB_PROJECT=${WANDB_PROJECT}"
echo "WANDB_GROUP=${WANDB_GROUP}"
echo "RUN_NAME=${RUN_NAME}"
echo "TOTAL_SEQ_LEN=${TOTAL_SEQ_LEN}"
echo "MAX_ANCHORS=${MAX_ANCHORS}"
echo "ANNEAL_STEPS=${ANNEAL_STEPS}"
printf "LOSS_ARGS=%q " "${LOSS_ARGS[@]}"
echo
echo "START_WEIGHT_TYPE=none"
echo "ANCHOR_SELECTION=uniform_random_sampled"

CUDA_VISIBLE_DEVICES=0,1 setsid python -u scripts/launch_vllm.py "$MODEL" \
    --hidden-states-path "$HS" \
    --target-layer-ids $TARGET_LAYER_IDS \
    -- --data-parallel-size 2 --port "$PORT" \
       --gpu-memory-utilization 0.75 --max-model-len 16384 \
    > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!

for _ in $(seq 1 600); do
    if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
        echo "VLLM_READY=$(date -Is)"
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "VLLM_DIED=$(date -Is)" >&2
        exit 98
    fi
    sleep 2
done

if ! curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "VLLM_HEALTH_TIMEOUT=$(date -Is)" >&2
    exit 99
fi

CUDA_VISIBLE_DEVICES=2,3 torchrun \
    --standalone --nproc_per_node 2 \
    scripts/train.py \
    --verifier-name-or-path "$MODEL" \
    --data-path "$DATA" \
    --hidden-states-path "$HS" \
    --vllm-endpoint "http://localhost:${PORT}/v1" \
    --save-path "$LOCAL_CKPT" \
    --draft-vocab-size 8192 \
    --epochs 3 \
    --lr 3e-4 \
    --logger wandb \
    --log-dir "$OUT/wandb" \
    --run-name "$RUN_NAME" \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-group "$WANDB_GROUP" \
    --wandb-tags qwen3 dflash 50k multiepoch seq8192 uniform-anchors "$ARM" \
    --wandb-mode "$WANDB_MODE_SETTING" \
    --log-freq 100 \
    --total-seq-len "$TOTAL_SEQ_LEN" \
    --speculator-type dflash \
    --block-size 8 \
    --max-anchors "$MAX_ANCHORS" \
    --num-layers 5 \
    --target-layer-ids $TARGET_LAYER_IDS \
    --position-weight-gamma 4 \
    --start-weight-type none \
    --start-weight-alpha 0.0 \
    --on-missing generate \
    --on-generate cache \
    --request-timeout 240 \
    --max-retries 0 \
    --num-workers 8 \
    --prefetch-factor 2 \
    --checkpoint-freq 1 \
    --save-best \
    --seed 42 \
    "${LOSS_ARGS[@]}" \
    > "$OUT/train.log" 2>&1

mkdir -p "$OUT/checkpoints"
cp -a "$LOCAL_CKPT"/. "$OUT/checkpoints"/

VAL_PREFIXES=$(grep -o "val/offline_prefix_accept_len_epoch=[0-9.]*" "$OUT/train.log" | cut -d= -f2 | paste -sd, - || true)
VAL_FULL_ACCS=$(grep -o "val/full_acc_epoch=[0-9.]*" "$OUT/train.log" | cut -d= -f2 | paste -sd, - || true)
VAL_LOSSES=$(grep -o "val/loss_epoch=[0-9.]*" "$OUT/train.log" | cut -d= -f2 | paste -sd, - || true)
if [[ "${WANDB_MODE_SETTING}" == "offline" ]]; then
    find "$OUT/wandb" -maxdepth 2 -type d -name 'offline-run-*' -print | sed 's/^/WANDB_OFFLINE_DIR=/'
fi
echo "RESULT arm=${ARM} val_losses=${VAL_LOSSES:-NA} val_full_accs=${VAL_FULL_ACCS:-NA} val_offline_prefix_accept_lens=${VAL_PREFIXES:-NA}"
