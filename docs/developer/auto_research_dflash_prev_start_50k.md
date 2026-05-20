# Validate Block-Start Rejection Weighting on 50k Qwen3 Rollout Data

This is an autonomous research task to retest the previous-token start-weighting
idea on a larger Qwen3-8B UltraChat rollout dataset.

The core question is:

```text
Did the earlier positive start-weighting signal survive when data increased
from 5k rollout samples to 50k rollout samples?
```

The answer must not rely only on validation loss. Use offline fixed-rollout
prefix acceptance for fast iteration, but every promising candidate must be
served and tested with the same DFlash serving benchmark.

The main research direction is not token-specific position hacking. It is:

```text
weight the whole DFlash block by an estimate of how likely this prefix is to be
a real block start, using start/rejection probability signals.
```

Try controlled variants of this idea until it either shows stable serving
improvement or clearly fails.

## Core Hypothesis

DFlash trains on blocks that begin at anchor positions. For an anchor at prefix
position `t`, a principled proxy for how often decoding reaches that start is
the previous token's exact-match miss probability on the fixed rollout path:

```text
start_weight(t) ~= P(previous token is rejected)
                ~= 1 - q_draft_from_prefix_(t-1)(y_t)
```

Here `y_t` is the fixed target-generated rollout token at position `t`.

This is different from the older current-block `draft_reject` proxy:

```text
old proxy:
  1 - p_target(argmax draft at the current block's first speculative token)

target proxy in this task:
  1 - q_draft_from_prefix_(t-1)(fixed rollout token y_t)
```

The old proxy asks whether the current block's first speculative token would be
rejected. The new proxy asks how likely the previous token was missed, which is
closer to the probability that the current prefix becomes a new block start.

## Setup

1. **Worktree and branch**
   - Work in `/projects/bgqt/jtang11/speculators-v0.5.0`.
   - Create or use a dedicated branch named `auto-dflash-prev-start-50k`.
   - Do not overwrite unrelated user changes.
   - Do not modify files outside this repository except:
     - outputs under `/projects/bgqt/jtang11/outputs`
     - temporary files under `/projects/bgqt/jtang11/tmp`
     - Slurm/log artifacts needed for this experiment
   - Treat rollout JSONL files, prepared datasets, baseline checkpoints, and
     model weights as read-only unless this document explicitly says otherwise.
   - Do not commit `results.tsv` or logs.

2. **Environment**
   - Activate `/u/jtang11/.venvs/vllm-dflash`.
   - Do not install new packages or dependencies.
   - Do not disable DeepGEMM and do not use eager fallback.
   - Set `NCCL_NET=Socket` for torchrun jobs to avoid the system OFI NCCL plugin
     issue observed on DeltaAI.
   - Use the known-good runtime library/JIT environment:

```bash
source /u/jtang11/.venvs/vllm-dflash/bin/activate
cd /projects/bgqt/jtang11/speculators-v0.5.0

export PYTHONPATH=/projects/bgqt/jtang11/speculators-v0.5.0/src:${PYTHONPATH:-}
export CPATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPATH:-}
export C_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${C_INCLUDE_PATH:-}
export CPLUS_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPLUS_INCLUDE_PATH:-}
export LD_LIBRARY_PATH=/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export DG_JIT_CACHE_DIR=/projects/bgqt/jtang11/tmp/deep_gemm_jit_cache
export NCCL_NET=Socket
```

3. **Slurm**
   - Use GPUs only through Slurm.
   - Preferred account for this round: `bgsw-dtai-gh`.
   - Use `ghx4-interactive` for short training/eval. It is limited to about
     2 hours and may run only a few 4-GPU jobs at a time due billing-minute
     caps.
   - Use `bgqt-dtai-gh` only if the preferred account is unavailable.
   - Redirect output to log files. Do not flood the terminal.
   - Monitor logs. Cancel quickly if vLLM startup, hidden-state generation, or
     train/eval stalls.

4. **Read before editing**
   - `scripts/train.py`
   - `scripts/launch_vllm.py`
   - `scripts/prepare_data.py`
   - `src/speculators/train/trainer.py`
   - `src/speculators/models/dflash/core.py`
   - `src/speculators/models/dflash/config.py`
   - `src/speculators/models/dflash/metrics.py`
   - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py`
   - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/v1/spec_decode/dflash.py`

Kick off experimentation after setup. Do not ask the human whether to continue.

## Fixed 50k Data

Raw rollout source JSONL:

```text
/projects/bgqt/jtang11/outputs/qwen3_8b_rollout_ultrachat_0_100k_3072/qwen3_8b_rollout_ultrachat_0_100k_3072.jsonl
```

Dataset facts:

```text
source rows = 100000
phase-1 rows = first 50000 via --max-samples 50000
source idx coverage = 0..99999
errors = 0
target model = Qwen/Qwen3-8B
rollout max_tokens = 3072
rollout sampling = temperature 0.6, top_p 0.95, top_k 20
```

Prepared dataset path to create/reuse:

```text
/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192
```

Prepare the 50k dataset first:

```bash
python scripts/prepare_data.py \
  --model Qwen/Qwen3-8B \
  --data /projects/bgqt/jtang11/outputs/qwen3_8b_rollout_ultrachat_0_100k_3072/qwen3_8b_rollout_ultrachat_0_100k_3072.jsonl \
  --output /projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192 \
  --seq-length 8192 \
  --max-samples 50000 \
  --num-preprocessing-workers 16
```

Do not use the old 5k prepared dataset for this task.

## Comparison Rule

The old 5k CE checkpoint is not a fair control for this larger-data experiment.
It is historical context only.

For each training budget, compare:

```text
50k CE control with the same steps/epochs/seed/settings
vs
50k previous-token start-weight candidate
```

The candidate is interesting only if it beats the paired larger-data CE control
on:

```text
1. offline fixed-rollout prefix acceptance
2. serving accepted length
```

If a candidate improves validation but loses serving acceptance, treat it as not
proven.

Use 50k examples for this task. This is 10x larger than the old 5k setup but
much less likely to exceed the 2-hour interactive wall-time.

The most promising prior result was:

```text
CE-init + dynamic helper-anchor + clipped previous-token reject + alpha=0.25
```

Use this as the starting point, not a broad sweep. `CE-init` means:

```text
1. train or reuse a paired CE control on the same 50k data budget
2. initialize the start-weight candidate from that CE control's model weights
3. reset optimizer/scheduler for the candidate unless explicitly testing resume
4. change only the start-weight objective
```

If the training code lacks model-weight-only initialization from another
checkpoint, add a small `--init-from-checkpoint` style option. It should load
model weights only and should not resume optimizer state, scheduler state, epoch
number, or best-val bookkeeping.

## Required Small Engineering First

Because the 50k dataset is 10x larger than the old 5k setup, do not run 5
epochs. Use the 2-hour interactive partition and keep every training job safely
under the wall-time. Prefer 1 epoch as the meaningful budget. Add minimal
training-loop controls if they are missing:

```text
--max-train-steps N
```

Semantics:

```text
Stop training after N optimizer steps total.
Run validation after stopping.
Save a checkpoint.
Work with distributed training.
Default None preserves existing behavior.
```

Optional but useful for smoke/debug only:

```text
--max-val-batches N
```

Semantics:

```text
Limit validation to N batches for early signal.
Default None validates the full validation split.
Use only for fast screening; full validation is needed for a keep candidate.
```

Keep these controls simple. Do not restructure the trainer.

For candidate decisions, prefer:

```text
--epochs 1
```

Use `--max-train-steps` only for smoke tests, runtime calibration, or if a 50k
epoch is observed to exceed the 2-hour interactive limit.

## Metrics

Primary fast metric:

```text
val/offline_prefix_accept_len
val/offline_prefix_pos1..pos7
```

Primary final metric:

```text
serving accepted length from DFlash vLLM benchmark
```

Also track:

```text
val/loss_epoch
val/full_acc_epoch
train/loss
start_weight_mean/min/max
prev_reject_q_mean if available
completion tok/s
```

Validation prefix acceptance is useful for selecting candidates. Serving
accepted length decides whether the result is real.

## Research Direction

Focus on the previous-token fixed-rollout miss probability:

```text
w_raw(t) = 1 - q_draft_from_prefix_(t-1)(y_t)
```

The weight for anchor `t` must come from predicting token `y_t` using prefix
`t-1`. If the implementation cannot prove that, it is not testing this idea.

Conservative form:

```text
norm_w = w_raw / mean_valid(w_raw)
w = (1 - alpha) + alpha * norm_w
```

Primary candidate:

```text
CE-init
dynamic helper-anchor previous-token reject
clipped normalized weights
alpha = 0.25
```

CLI flags:

```text
--start-weight-type mixed_clipped_prev_token_reject
--start-weight-alpha 0.25
--start-weight-clip-min 0.5
--start-weight-clip-max 1.5
```

The unclipped form is a diagnostic, not the main starting point:

```text
--start-weight-type mixed_prev_token_reject
--start-weight-alpha 0.25
```

Try only one axis per experiment:

```text
alpha 0.25 vs 0.5
clipped vs unclipped
dynamic helper-anchor vs static CE-sidecar only if needed
warmup then start weighting only if the direct version is close
```

Do not revisit position-1/2-only weighting. The intended idea is block-level
start weighting, applied to the whole block.

Do not add latent codebook changes in this task.

Do not add top-1 margin losses. The sampled rollout token is not uniquely
correct under the sampling target distribution, so margin loss is not a proper
objective here.

## Suggested Experiment Ladder

Use the shortest run that can answer the next question.

1. **Prepare data**
   - Create/reuse the 50k prepared dataset.
   - Confirm sample count and train/val split.

2. **50k CE one-epoch control**
   - Plain CE.
   - Original exponential position decay unless explicitly testing no-decay.
   - Train 1 epoch if it fits in 2 hours.
   - If runtime calibration shows 1 epoch will exceed 2 hours, use the largest
     safe `--max-train-steps` budget and record the exact step count.
   - Save checkpoint and validation metrics.

3. **CE-init clipped previous-token start-weight candidate**
   - Initialize from the paired 50k CE control checkpoint.
   - Same exact epoch/step budget as the CE control.
   - Only change start weighting:
     `mixed_clipped_prev_token_reject`, `alpha=0.25`, clamp `0.5..1.5`.
   - Compare offline prefix acceptance.

4. **Serving eval**
   - Serve CE control and candidate under the same benchmark settings.
   - Do this even if the offline signal is only close, because final judgment is
     serving accepted length.
   - Use enough requests to reduce noise. Small smoke eval is allowed first,
     but a keep/discard decision needs a larger eval.

5. **Only then try variants**
   - unclipped alpha 0.25 as a diagnostic
   - alpha 0.5
   - clamp range `0.75..1.25`
   - delayed start weighting after CE warmup

6. **If start weighting is stably positive, try decay improvements**
   - Keep start weighting fixed at the best stable variant.
   - Then test whether the in-block exponential decay can be improved from the
     same theory.
   - Practical options: flatter survival-style decay, learned/static
     prefix-survival weights, or a clipped/floored decay that does not overkill
     later positions.
   - Change only the decay schedule per experiment.

7. **Performance with efficiency awareness**
   - The dynamic helper-anchor implementation is allowed for proving the idea,
     but training efficiency is part of the research objective.
   - Continue trying to improve serving accepted length and throughput.
   - At the same time, avoid changes that make training much slower than the
     paired CE baseline unless the serving gain is clearly large and replicated.
   - Every candidate must report:

```text
train wall-clock time
steps/sec
relative speed vs paired CE
offline_prefix_accept_len
serving accepted_len if validation is close or better
```

   - Do not keep a method that gives a tiny serving gain but is much slower than
     CE unless the gain is large and replicated.

Do not spend a full 5 epochs. This task is about whether the 50k one-epoch
signal and serving eval support the start-weight idea.

## Continued Research Focus

The current strongest dynamic helper-anchor result is:

```text
CE-init + mixed_clipped_prev_token_reject
alpha = 0.25
clamp = 0.5..1.5
```

It improves serving accepted length and replicated against the paired CE
baseline. Continue research from this result.

The next goal is broader than only reducing training time:

```text
keep improving serving performance, while treating training efficiency as a
first-class constraint.
```

Do not follow a prescribed route. Reason from the current implementation,
training logs, validation metrics, and serving results. Choose simple controlled
experiments that are likely to improve accepted length, throughput, or the
performance/efficiency tradeoff. A good next experiment should change one clear
thing, explain why that thing follows from the start/rejection weighting theory,
and report both quality and training-speed effects.

If a method improves serving accepted length but is much slower to train, it
should either have a large replicated gain or motivate a follow-up efficiency
improvement. If a method is faster but loses serving accepted length, it is not
a keep unless it is an important diagnostic.

Once the start/rejection weighting direction has a stable efficient variant, it
is reasonable to revisit the original exponential in-block decay and ask whether
a theory-driven decay schedule improves the same serving metric.

## Training Template

Use this as the base template. Replace `EXPERIMENTAL_FLAGS_HERE`.

```bash
srun --account=bgsw-dtai-gh \
  --partition=ghx4-interactive \
  --job-name=dflash-50k-prevstart \
  --nodes=1 \
  --ntasks=1 \
  --gpus-per-node=4 \
  --cpus-per-task=32 \
  --mem=256G \
  --time=02:00:00 \
  bash -lc '
set -euo pipefail

source /u/jtang11/.venvs/vllm-dflash/bin/activate
cd /projects/bgqt/jtang11/speculators-v0.5.0

export PYTHONPATH=/projects/bgqt/jtang11/speculators-v0.5.0/src:${PYTHONPATH:-}
export LD_LIBRARY_PATH=/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export CPATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPATH:-}
export C_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${C_INCLUDE_PATH:-}
export CPLUS_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPLUS_INCLUDE_PATH:-}
export NCCL_NET=Socket

export TMPDIR=/projects/bgqt/jtang11/tmp/dflash_50k_prevstart_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
export HF_HOME=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash
export HF_HUB_CACHE=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash/hub
export XDG_CACHE_HOME=/projects/bgqt/jtang11/tmp/xdg-cache-vllm-dflash-50k-${SLURM_JOB_ID}
export PYTHONPYCACHEPREFIX=/projects/bgqt/jtang11/tmp/pycache-vllm-dflash
export DG_JIT_CACHE_DIR=/projects/bgqt/jtang11/tmp/deep_gemm_jit_cache
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$DG_JIT_CACHE_DIR"

MODEL=Qwen/Qwen3-8B
DATA=/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192
OUT=/projects/bgqt/jtang11/outputs/dflash_50k_prevstart_${SLURM_JOB_ID}
PORT=$((20000 + SLURM_JOB_ID % 20000))
TARGET_LAYER_IDS="2 18 33"
mkdir -p "$OUT" "$OUT/hidden_states"

CUDA_VISIBLE_DEVICES=0,1 python scripts/launch_vllm.py "$MODEL" \
  --hidden-states-path "$OUT/hidden_states" \
  --target-layer-ids $TARGET_LAYER_IDS \
  -- --data-parallel-size 2 --port "$PORT" --gpu-memory-utilization 0.75 --max-model-len 16384 \
  > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!

trap "kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true" EXIT

until curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; do
  sleep 2
done

CUDA_VISIBLE_DEVICES=2,3 torchrun \
  --standalone --nproc_per_node 2 \
  scripts/train.py \
  --verifier-name-or-path "$MODEL" \
  --data-path "$DATA" \
  --hidden-states-path "$OUT/hidden_states" \
  --vllm-endpoint "http://localhost:${PORT}/v1" \
  --save-path "$OUT/checkpoints" \
  --draft-vocab-size 8192 \
  --epochs 1 \
  --lr 3e-4 \
  --total-seq-len 8192 \
  --log-freq 20 \
  --speculator-type dflash \
  --block-size 8 \
  --max-anchors 3072 \
  --num-layers 5 \
  --target-layer-ids $TARGET_LAYER_IDS \
  --on-missing generate \
  --on-generate delete \
  --num-workers 8 \
  --prefetch-factor 2 \
  --checkpoint-freq 1 \
  --save-best \
  EXPERIMENTAL_FLAGS_HERE \
  > "$OUT/train.log" 2>&1

echo "OUT=$OUT"
echo "BEST=$OUT/checkpoints/checkpoint_best"
'
```

For the 50k CE one-epoch control, use:

```text
--loss-type ce
--position-weight-gamma 4
--start-weight-type none
```

For the primary CE-init start-weight candidate, initialize from the paired CE
checkpoint and use:

```text
--loss-type ce
--position-weight-gamma 4
--start-weight-type mixed_clipped_prev_token_reject
--start-weight-alpha 0.25
--start-weight-clip-min 0.5
--start-weight-clip-max 1.5
```

Use the same epoch/step budget for the paired CE control and candidate. If a
step cap is needed to stay under 2 hours, use the same `N`.

## Serving Eval

Use the existing fixed DFlash serving benchmark script if available. The eval
must compare CE control and candidate with:

```text
same prompts
same sampling: temperature 0.6, top_p 0.95, top_k 20
same max_tokens
same concurrency/rate
same vLLM/speculator config
```

Start with a smoke eval if needed, then run a larger eval before keeping a
candidate. Do not declare victory from a tiny eval.

Record:

```text
accepted_len_est
accept_rate
per-position acceptance
completion tok/s
latency median
```

## Disk Hygiene

The 50k runs can create large hidden-state caches and checkpoints. Do not
keep large artifacts for discarded runs.

Before each experiment:

```bash
df -h /projects/bgqt/jtang11
du -sh /projects/bgqt/jtang11/outputs
```

Always preserve lightweight evidence under:

```text
/projects/bgqt/jtang11/outputs/auto_research_logs
```

For every discarded/crashed run:

1. copy `train.log`, `vllm.log`, eval summaries, and small JSON/TXT files to
   `outputs/auto_research_logs`
2. append result to the TSV
3. delete the large output directory

Never delete:

```text
/projects/bgqt/jtang11/outputs/qwen3_8b_rollout_ultrachat_0_100k_3072
/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192
/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
```

## Results Logging

Use a separate TSV so this does not mix with old 5k experiments:

```text
results_50k_prevstart.tsv
```

Header:

```text
commit	accepted_len	offline_prefix_accept_len	status	description
```

Use tab-separated fields.

Status:

```text
keep
discard
crash
diagnostic
```

For crashes or stopped runs, use `0.000000` for unavailable metrics.

## Keep / Discard Criteria

Keep only if the candidate beats its paired 50k CE control under the same
training budget.

Primary:

```text
serving accepted length improves
```

Secondary:

```text
offline_prefix_accept_len improves
throughput does not materially regress
implementation stays simple
```

If offline improves but serving loses, mark as `discard` or `diagnostic`, not
`keep`.

If serving improves but offline does not, replicate once before keeping.

## Experiment Loop

Loop autonomously until interrupted:

1. Check branch, commit, and worktree state.
2. Prepare/reuse the 50k dataset.
3. If missing, implement simple `--max-train-steps` support.
4. Train a paired CE one-epoch control, or the largest safe step-capped control
   if one epoch would exceed 2 hours.
5. Train the CE-init clipped previous-token candidate with the same budget.
6. Compare validation/offline prefix acceptance.
7. Serve-evaluate the paired CE control and candidate.
8. Log results to `results_50k_prevstart.tsv`.
9. Archive lightweight logs.
10. Delete large discard/crash outputs.
11. Keep code only if it improves serving accepted length over the paired CE
    control or is a clearly useful diagnostic.
12. Continue with one controlled variant at a time.

Do not ask whether to continue.

## First Runs

Use a short smoke only to verify runtime and correctness. Pick `N` after
checking observed speed. Reasonable smoke values:

```text
N = 500 for smoke
N = 1000 if 500 steps is too noisy
```

Run in this order:

1. Prepare/reuse the 50k dataset.
2. Runtime smoke if needed: CE `N=500`, then CE-init clipped prev-token `N=500`.
3. Real first test: CE 1 epoch on 50k.
4. Real first candidate: initialize from that CE checkpoint and run 1 epoch with
   clipped previous-token reject alpha 0.25.
5. Serve-evaluate both real first-test checkpoints.
6. Only then try alpha/clipping/warmup variants.
7. If start weighting is stably better, try theory-driven alternatives to the
   original exponential in-block decay while keeping the best start weighting
   fixed.

The goal is not to finish five epochs. The goal is to decide whether the
previous-token start-weighting signal remains positive when the data is much
larger, while staying within 2-hour interactive jobs.
