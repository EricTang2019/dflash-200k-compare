# 200k / 5-Epoch From-Scratch Comparison

This codebase contains both the 200k CE-vs-prevstart comparison and the 50k
multi-epoch FKL scale-up scripts. Edit cluster paths/account settings at the top
of the Slurm scripts before running.

The 200k experiment is:

```text
pure CE from scratch
vs
previous-token start-weighted CE from scratch
```

Use the same data, model, Slurm resources, vLLM settings, random seed if
available, and eval settings for both arms.

## 50k Multi-Epoch FKL Scale-Up

To reproduce the current 50k scale-up comparison, use:

```bash
DATA=/path/to/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192 \
OUT_ROOT=/path/to/output_dir \
VENV=/path/to/vllm-dflash-venv \
sbatch scripts/slurm/dflash_50k_multiepoch_wandb.sbatch
```

This runs a three-arm Slurm array:

```text
0. CE baseline
1. pure full-vocabulary forward KL, teacher temperature 1.0 -> 0.5
2. CE + processed forward KL, aux_weight=0.25, top_k=20, top_p=0.95,
   teacher temperature 1.0 -> 0.5
```

The important baseline-compatible settings are:

```text
total_seq_len = 8192
max_anchors = 3072
anchor selection = uniform random sampled assistant/generated-token anchors
start_weight_type = none
no all-anchor DP selection
no DP start weighting
```

Do not change this scale-up back to the older `total_seq_len=3072` short-screen
setup. The data path name may contain `3072` because rollout generation used
`max_tokens=3072`; training should still pack into 8192-token sequences.

Before running, edit or override the Slurm account/partition/QOS at the top of
`scripts/slurm/dflash_50k_multiepoch_wandb.sbatch` for your cluster.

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

## WandB + Per-Epoch Serving Eval

For a one-command run that logs serving metrics after every epoch, use:

```bash
DATA=/path/to/dflash_data_qwen3_8b_rollout_ultrachat_200k_3072_len8192 \
OUT_ROOT=/path/to/output_dir \
VENV=/path/to/vllm-dflash-venv \
sbatch scripts/slurm/dflash_200k_epoch_wandb_eval.sbatch
```

Edit the top of the script first:

```bash
VENV=/path/to/vllm-dflash-venv
DATA=/path/to/dflash_data_qwen3_8b_rollout_ultrachat_200k_3072_len8192
HS=/path/to/hidden_states_qwen3_8b_rollout_ultrachat_200k_3072
OUT_ROOT=/path/to/output_dir
WANDB_PROJECT=dflash-200k-compare
```

The runner trains each arm epoch-by-epoch. After each epoch, it serves the saved
checkpoint and runs `scripts/evaluate_serving_acceptance.py`. The evaluator logs
these metrics to WandB:

```text
serving/accepted_len
serving/accept_pos_1
serving/accept_pos_2
...
serving/conditional_accept_pos_1
serving/completion_tok_s
serving/latency_mean_s
```

By default the script compares:

```text
ce:
  --start-weight-type none

prevstart:
  --start-weight-type mixed_clipped_prev_token_reject
  --start-weight-alpha 0.25
  --start-weight-clip-min 0.5
  --start-weight-clip-max 1.5
```

The serving eval uses non-thinking Qwen3 chat templating:

```text
temperature=0.6
top_p=0.95
max_tokens=512
num_prompts=80
```

To use your own fixed prompt file, set:

```bash
EVAL_PROMPTS_JSONL=/path/to/prompts.jsonl
```

Because the runner restarts `scripts/train.py` once per epoch, both arms are
still compared fairly, but the LR scheduler is re-created on each invocation. If
you know the exact total optimizer-step budget for the full 5-epoch run, set it
explicitly so every epoch chunk uses the same total schedule:

```bash
SCHEDULER_TOTAL_STEPS=<steps_per_epoch_times_5>
```
