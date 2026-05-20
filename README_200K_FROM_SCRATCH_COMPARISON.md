# 200k / 5-Epoch From-Scratch Comparison

This codebase contains both methods. The experiment is:

```text
pure CE from scratch
vs
previous-token start-weighted CE from scratch
```

Use the same data, model, Slurm resources, vLLM settings, random seed if
available, and eval settings for both arms.

## Data

Use 200k Qwen3-8B UltraChat rollout rows generated with:

```text
target model: Qwen/Qwen3-8B
max output tokens: 3072
sampling: temperature=0.6, top_p=0.95, top_k=20
thinking: disabled / non-thinking
```

Prepare:

```bash
python scripts/prepare_data.py \
  --model Qwen/Qwen3-8B \
  --data /path/to/qwen3_8b_rollout_ultrachat_0_200k_3072.jsonl \
  --output /path/to/dflash_data_qwen3_8b_rollout_ultrachat_200k_3072_len8192 \
  --seq-length 8192 \
  --max-samples 200000 \
  --num-preprocessing-workers 16
```

Set:

```bash
MODEL=Qwen/Qwen3-8B
DATA=/path/to/dflash_data_qwen3_8b_rollout_ultrachat_200k_3072_len8192
HS=/path/to/hidden_states_qwen3_8b_200k
TARGET_LAYER_IDS="2 18 33"
```

## Shared vLLM Hidden-State Server

Example:

```bash
PORT=$((20000 + SLURM_JOB_ID % 20000))

CUDA_VISIBLE_DEVICES=0,1 python scripts/launch_vllm.py "$MODEL" \
  --hidden-states-path "$HS" \
  --target-layer-ids $TARGET_LAYER_IDS \
  -- --data-parallel-size 2 \
     --port "$PORT" \
     --gpu-memory-utilization 0.75 \
     --max-model-len 16384 &
VLLM_PID=$!

trap "kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true" EXIT

until curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; do
  sleep 2
done
```

## Arm A: Pure CE From Scratch

```bash
OUT=/path/to/dflash_qwen3_8b_200k_ce_5epoch

CUDA_VISIBLE_DEVICES=2,3 torchrun \
  --standalone --nproc_per_node 2 \
  scripts/train.py \
  --verifier-name-or-path "$MODEL" \
  --data-path "$DATA" \
  --hidden-states-path "$HS" \
  --vllm-endpoint "http://localhost:${PORT}/v1" \
  --save-path "$OUT/checkpoints" \
  --draft-vocab-size 8192 \
  --epochs 5 \
  --lr 3e-4 \
  --total-seq-len 8192 \
  --speculator-type dflash \
  --block-size 8 \
  --max-anchors 3072 \
  --num-layers 5 \
  --target-layer-ids $TARGET_LAYER_IDS \
  --loss-type ce \
  --position-weight-gamma 4.0 \
  --start-weight-type none \
  --on-missing generate \
  --on-generate delete \
  --num-workers 8 \
  --prefetch-factor 2 \
  --checkpoint-freq 1 \
  --save-best
```

## Arm B: Weighted From Scratch

```bash
OUT=/path/to/dflash_qwen3_8b_200k_prevstart_a025_clip0515_5epoch

CUDA_VISIBLE_DEVICES=2,3 torchrun \
  --standalone --nproc_per_node 2 \
  scripts/train.py \
  --verifier-name-or-path "$MODEL" \
  --data-path "$DATA" \
  --hidden-states-path "$HS" \
  --vllm-endpoint "http://localhost:${PORT}/v1" \
  --save-path "$OUT/checkpoints" \
  --draft-vocab-size 8192 \
  --epochs 5 \
  --lr 3e-4 \
  --total-seq-len 8192 \
  --speculator-type dflash \
  --block-size 8 \
  --max-anchors 3072 \
  --num-layers 5 \
  --target-layer-ids $TARGET_LAYER_IDS \
  --loss-type ce \
  --position-weight-gamma 4.0 \
  --start-weight-type mixed_clipped_prev_token_reject \
  --start-weight-alpha 0.25 \
  --start-weight-clip-min 0.5 \
  --start-weight-clip-max 1.5 \
  --on-missing generate \
  --on-generate delete \
  --num-workers 8 \
  --prefetch-factor 2 \
  --checkpoint-freq 1 \
  --save-best
```

## What to Compare

For each arm, report:

```text
best checkpoint path
val/offline_prefix_accept_len_epoch
val/offline_prefix_pos*_epoch
val/loss_epoch
serving accepted_len
serving per-position acceptance
serving output tok/s or completion tok/s
exact eval command and sampling settings
```

Serving eval must use the same prompt set and sampling settings for both arms.
Do not compare thinking-enabled output to non-thinking output.

