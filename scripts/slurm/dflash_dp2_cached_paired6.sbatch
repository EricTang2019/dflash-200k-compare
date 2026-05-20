#!/bin/bash
#SBATCH --job-name=dflash-dp2-cache-chunk4
#SBATCH --partition=ghx4-interactive
#SBATCH --account=bgsw-dtai-gh
#SBATCH --qos=bgsw-dtai-gh
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:45:00
#SBATCH --output=/projects/bgqt/jtang11/outputs/auto_research_logs/%j_dp2_cached_chunk4_submit.log

set -euo pipefail

REPO=/projects/bgqt/jtang11/speculators-v0.5.0
VENV=/u/jtang11/.venvs/vllm-dflash
MODEL=Qwen/Qwen3-8B
SOURCE_DATA=/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192
INIT=/projects/bgqt/jtang11/outputs/dflash_50k_prevstart_ce1_2300041/checkpoints/checkpoint_best
OUT_ROOT=/projects/bgqt/jtang11/outputs/dflash_50k_prevstart_dp2_cached_mid24_chunk4_paired3_${SLURM_JOB_ID}
DATA_SUBSET=${OUT_ROOT}/data_subset_mid24
HIDDEN_STATES=${OUT_ROOT}/shared_hidden_states
LOCAL_TMP=/tmp/jtang11_dflash_50k_dp2_cached_chunk4_${SLURM_JOB_ID}
PORT=$((25000 + SLURM_JOB_ID % 20000))
SUMMARY=${OUT_ROOT}/summary.tsv
SUBSET_SAMPLES=24
ARM_TIMEOUT=900

mkdir -p "$OUT_ROOT" "$LOCAL_TMP"
cd "$REPO"

source "${VENV}/bin/activate"

export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"
export CPATH="/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPATH:-}"
export C_INCLUDE_PATH="/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${C_INCLUDE_PATH:-}"
export CPLUS_INCLUDE_PATH="/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPLUS_INCLUDE_PATH:-}"
export LD_LIBRARY_PATH="${VENV}/lib64/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export DG_JIT_CACHE_DIR=/projects/bgqt/jtang11/tmp/deep_gemm_jit_cache
export NCCL_NET=Socket
export NCCL_DEBUG=WARN
export TMPDIR="${LOCAL_TMP}/tmp"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_TMP}/torchinductor"
export TRITON_CACHE_DIR="${LOCAL_TMP}/triton"
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$HIDDEN_STATES"

echo "START=$(date -Is) HOST=$(hostname) JOB=${SLURM_JOB_ID} PORT=${PORT} OUT_ROOT=${OUT_ROOT} LOCAL_TMP=${LOCAL_TMP}"
printf "arm\trc\tseconds\toffline_prefix_accept_len\tlast_step\n" > "$SUMMARY"

VLLM_PID=""

stop_vllm() {
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "VLLM_STOP pid=${VLLM_PID} time=$(date -Is)"
        kill -TERM -- "-${VLLM_PID}" 2>/dev/null || kill -TERM "${VLLM_PID}" 2>/dev/null || true
        sleep 10
        if kill -0 "${VLLM_PID}" 2>/dev/null; then
            kill -KILL -- "-${VLLM_PID}" 2>/dev/null || kill -KILL "${VLLM_PID}" 2>/dev/null || true
        fi
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
    VLLM_PID=""
}

cleanup() {
    stop_vllm
    rm -rf "$LOCAL_TMP"
    echo "END=$(date -Is)"
}
trap cleanup EXIT

extract_metric() {
    local log=$1
    local metric
    metric=$(grep -o "val/offline_prefix_accept_len=[0-9.]*" "$log" | tail -n 1 | cut -d= -f2 || true)
    if [[ -z "$metric" ]]; then
        metric=$(grep -o "train/offline_prefix_accept_len=[0-9.]*" "$log" | tail -n 1 | cut -d= -f2 || true)
    fi
    if [[ -z "$metric" ]]; then
        metric=0.000000
    fi
    printf "%s" "$metric"
}

extract_step() {
    local log=$1
    local step
    step=$(grep -o "global_step=[0-9]*" "$log" | tail -n 1 | cut -d= -f2 || true)
    if [[ -z "$step" ]]; then
        step=-1
    fi
    printf "%s" "$step"
}

echo "CREATE_SUBSET time=$(date -Is) samples=${SUBSET_SAMPLES} selection=nearest_seq_len_1536"
export SOURCE_DATA DATA_SUBSET SUBSET_SAMPLES
python - <<'PY'
import os
from datasets import load_from_disk

source = os.environ["SOURCE_DATA"]
target = os.environ["DATA_SUBSET"]
count = int(os.environ["SUBSET_SAMPLES"])

dataset = load_from_disk(source)
seq_lens = list(dataset["seq_len"])
target_len = 1536
indices = sorted(
    range(len(seq_lens)),
    key=lambda idx: (abs(seq_lens[idx] - target_len), seq_lens[idx], idx),
)[: min(count, len(dataset))]
subset = dataset.select(indices)
print(
    "subset_seq_len_min={} max={} mean={:.1f}".format(
        min(subset["seq_len"]),
        max(subset["seq_len"]),
        sum(subset["seq_len"]) / len(subset),
    ),
    flush=True,
)
subset.save_to_disk(target)
PY
for mapping_file in d2t.npy t2d.npy token_freq.pt; do
    if [[ -f "${SOURCE_DATA}/${mapping_file}" ]]; then
        cp "${SOURCE_DATA}/${mapping_file}" "${DATA_SUBSET}/${mapping_file}"
    fi
done

SPEC_CFG='{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[2,18,33,36]}}}'
KV_CFG="{\"kv_connector\":\"ExampleHiddenStatesConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"shared_storage_path\":\"${HIDDEN_STATES}\"}}"

start_vllm() {
    local chunk=$1
    local log="${OUT_ROOT}/vllm_pregen_chunk${chunk}.log"

    echo "VLLM_START chunk=${chunk} time=$(date -Is) shared=${HIDDEN_STATES}"
    CUDA_VISIBLE_DEVICES=0,1 setsid python -u -m vllm.entrypoints.cli.main serve "$MODEL" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --speculative_config "$SPEC_CFG" \
        --kv_transfer_config "$KV_CFG" \
        --data-parallel-size 2 \
        --gpu-memory-utilization 0.75 \
        --max-model-len 16384 \
        --max-num-seqs 16 \
        > "$log" 2>&1 &
    VLLM_PID=$!

    for _ in $(seq 1 360); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "VLLM_HEALTHY chunk=${chunk} time=$(date -Is) pid=${VLLM_PID}"
            return 0
        fi
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            echo "VLLM_DIED chunk=${chunk} time=$(date -Is)"
            return 1
        fi
        sleep 2
    done

    echo "VLLM_HEALTH_TIMEOUT chunk=${chunk} time=$(date -Is)"
    return 1
}

for target_count in 4 8 12 16 20 24; do
    chunk_log="${OUT_ROOT}/pregenerate_to_${target_count}.log"
    start_vllm "$target_count"
    echo "PREGENERATE_START target=${target_count} time=$(date -Is)"
    CUDA_VISIBLE_DEVICES=0,1 python scripts/data_generation_offline.py \
        --model "$MODEL" \
        --endpoint "http://127.0.0.1:${PORT}/v1" \
        --preprocessed-data "$DATA_SUBSET" \
        --output "$HIDDEN_STATES" \
        --max-samples "$target_count" \
        --concurrency 1 \
        --request-timeout 180 \
        --max-retries 0 \
        --fail-on-error \
        --validate-outputs \
        > "$chunk_log" 2>&1
    current_count=$(find "$HIDDEN_STATES" -maxdepth 1 -name 'hs_*.safetensors' | wc -l)
    echo "PREGENERATE_END target=${target_count} time=$(date -Is) files=${current_count}"
    stop_vllm
    if [[ "$current_count" -lt "$target_count" ]]; then
        echo "PREGENERATE_INCOMPLETE target=${target_count} files=${current_count}" >&2
        exit 1
    fi
done

run_arm() {
    local arm=$1
    local start_weight=$2
    local arm_dir="${OUT_ROOT}/${arm}"
    local train_log="${arm_dir}/train.log"
    local start_time
    local rc
    local seconds
    local metric
    local step

    mkdir -p "$arm_dir"
    echo "ARM_START name=${arm} time=$(date -Is)"
    start_time=$(date +%s)
    set +e
    CUDA_VISIBLE_DEVICES=0,1 timeout -k 60s "${ARM_TIMEOUT}s" torchrun \
        --standalone --nproc_per_node 2 \
        scripts/train.py \
        --verifier-name-or-path "$MODEL" \
        --data-path "$DATA_SUBSET" \
        --hidden-states-path "$HIDDEN_STATES" \
        --save-path "${LOCAL_TMP}/checkpoints/${arm}" \
        --init-from-checkpoint "$INIT" \
        --draft-vocab-size 8192 \
        --epochs 1 \
        --max-train-steps 3 \
        --max-val-batches 1 \
        --lr 3e-4 \
        --no-resume-from-checkpoint \
        --logger "" \
        --total-seq-len 8192 \
        --log-freq 3 \
        --log-dir "${arm_dir}/logs" \
        --run-name "dflash_50k_cached_${arm}_${SLURM_JOB_ID}" \
        --num-layers 5 \
        --target-layer-ids 2 18 33 \
        --speculator-type dflash \
        --block-size 8 \
        --max-anchors 3072 \
        --loss-type ce \
        --position-weight-gamma 4 \
        --start-weight-type "$start_weight" \
        --start-weight-alpha 0.25 \
        --start-weight-clip-min 0.5 \
        --start-weight-clip-max 1.5 \
        --on-missing raise \
        --num-workers 1 \
        --prefetch-factor 1 \
        --save-best \
        > "$train_log" 2>&1
    rc=$?
    set -e
    seconds=$(( $(date +%s) - start_time ))
    metric=$(extract_metric "$train_log")
    step=$(extract_step "$train_log")
    printf "%s\t%d\t%d\t%s\t%s\n" "$arm" "$rc" "$seconds" "$metric" "$step" >> "$SUMMARY"
    echo "ARM_END name=${arm} rc=${rc} seconds=${seconds} metric=${metric} step=${step} time=$(date -Is)"
}

run_arm ceinit_baseline none
run_arm dynamic_prev_token mixed_clipped_prev_token_reject
run_arm reuse_prev_token mixed_clipped_prev_token_reject_reuse

echo "SUMMARY"
cat "$SUMMARY"
