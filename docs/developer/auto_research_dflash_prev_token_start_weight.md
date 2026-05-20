# Improve DFlash Start Weighting from Previous-Token Exact-Match Rejection

This is an autonomous research task to improve DFlash speculative decoding for
Qwen3-8B on model-generated rollout data. The specific direction is:

```text
Use the previous token's fixed-rollout exact-match rejection probability
as a principled estimate of whether the current prefix becomes a new block start.
```

This is intentionally narrower than the older broad loss-search prompt. Keep the
same model, data, training shape, and eval harness unless an experiment explicitly
tests a data hypothesis. The goal is to improve serving accepted length over the
fixed CE baseline while keeping the implementation simple and fast.

## Core Theory

DFlash serves blocks from prefixes. If the current prefix is:

```text
x_1, ..., x_t
```

then a block starting at `t` is visited when decoding has just corrected/accepted
the sequence up to token `x_t`. In an exact-match verifier, a new block start at
this prefix is driven by rejection events immediately before this prefix.

For fixed-rollout training data, the target token at position `t` is fixed:

```text
y_t
```

From the fixed-target-token perspective, the draft miss probability is:

```text
r_t = P(draft does not produce y_t)
    ~= 1 - q_draft_t(y_t)
```

This is the quantity to explore as a start-visitation proxy:

```text
weight(anchor at t) ~= previous-token reject probability
                    ~= 1 - q_draft_t(y_t)
```

This is different from the earlier `draft_reject` idea:

```text
old current-block proxy:
  w_t = 1 - p_target(argmax q_draft at t+1)

new previous-token proxy:
  w_t = 1 - q_draft_t(y_t)
```

The old proxy asks: "if this block starts, is its first draft token rejected by
the target?" It does not estimate how likely the block is to start.

The new proxy asks: "how likely was the previous token to be missed by the draft
on the fixed rollout path?" This is closer to the probability that the next
prefix becomes a new start after correction.

Do not confuse this with block-local first-failure hazard:

```text
hazard_i = survival_{i-1} * reject_i
```

That is useful for analyzing where the next start lands within a single verified
block, but this prompt focuses first on the global per-prefix proxy:

```text
start_prob(t) ~= reject_prob(t-1)
```

## What Has Already Been Tried

The older start-weighting direction tried many variants of:

```text
1 - p_target(argmax draft at current block's first speculative token)
```

Results were mostly worse than the CE baseline. The only keep was small and not
stable:

```text
CE baseline accepted length ~= 1.724
mixed normalized draft_reject alpha=0.5 accepted length = 1.740
replicate of alpha=0.5 accepted length = 1.648
```

Therefore, do not continue sweeping old current-block `draft_reject` variants
unless explicitly using them as a negative control. This task is about the
previous-token fixed-rollout miss probability.

## Setup

1. **Worktree and branch**
   - Work in `/projects/bgqt/jtang11/speculators-v0.5.0`.
   - Start from the current code state.
   - Create or use a dedicated branch named `auto-dflash-prev-start`.
   - Do not overwrite unrelated user changes.
   - Do not modify files outside this repository except for explicitly allowed
     experiment outputs under `/projects/bgqt/jtang11/outputs`, temporary files
     under `/projects/bgqt/jtang11/tmp`, and Slurm/log artifacts required by
     this experiment.
   - Within this repository, only edit files directly needed for this
     previous-token start-weighting experiment. Do not touch unrelated projects,
     unrelated docs, old experiment code, or user work in progress.
   - Treat model directories, baseline checkpoints, prepared datasets, and
     rollout JSONL files as read-only unless this document explicitly says
     otherwise.
   - Before each experiment, record the starting git commit. If the experiment
     is worse, reset back to that commit.

2. **Environment**
   - Activate `/u/jtang11/.venvs/vllm-dflash`.
   - Do not install new packages or dependencies.
   - Do not use fallback paths such as eager mode or disabling DeepGEMM.
   - Always include local source, Python headers, cu13 library path, and
     DeepGEMM JIT cache:

```bash
source /u/jtang11/.venvs/vllm-dflash/bin/activate
cd /projects/bgqt/jtang11/speculators-v0.5.0

export PYTHONPATH=/projects/bgqt/jtang11/speculators-v0.5.0/src:${PYTHONPATH:-}
export CPATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPATH:-}
export C_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${C_INCLUDE_PATH:-}
export CPLUS_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPLUS_INCLUDE_PATH:-}
export LD_LIBRARY_PATH=/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export DG_JIT_CACHE_DIR=/projects/bgqt/jtang11/tmp/deep_gemm_jit_cache
```

3. **Slurm**
   - Training uses 4 GPUs.
   - Serving/eval can use 1 GPU unless the experiment needs more.
   - Always launch GPU work through `srun`.
   - Use `ghx4-interactive` for smoke tests, normal 5-epoch candidate training,
     and serving eval. It has a practical wall-time limit of about 2 hours.
   - Normal candidate training is expected to take about 30 minutes.
   - For jobs requiring more than 2 hours, use the non-interactive GPU partition.
     Queue wait may be long; waiting for allocation is not a failure.
   - Redirect output to log files. Do not flood the terminal.
   - Monitor logs and cancel quickly if a run is obviously broken.

4. **Read these files before editing**
   - `scripts/train.py`
   - `scripts/launch_vllm.py`
   - `scripts/prepare_data.py`
   - `src/speculators/models/dflash/core.py`
   - `src/speculators/models/dflash/config.py`
   - `src/speculators/models/dflash/metrics.py`
   - `src/speculators/models/dflash/utils.py`
   - `src/speculators/models/dflash/attention.py`
   - `examples/evaluate/eval-guidellm/scripts/run_guidellm.sh`
   - `examples/evaluate/eval-guidellm/scripts/parse_logs.py`
   - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py`
   - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/v1/spec_decode/dflash.py`
   - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/transformers_utils/configs/speculators/algos.py`

5. **Read baseline artifacts**
   - CE validation:
     `/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0/checkpoints/3/val_metrics.json`
   - CE serving:
     `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772/acceptance_analysis.txt`
     `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772/guidellm_results.json`
     `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772/vllm_server.log`
   - Previous start-weight results:
     `results.tsv`

Kick off experimentation after setup. Do not ask the human whether to continue.

## Fixed Data and Baseline

Use this rollout dataset unless an experiment is explicitly about data:

```text
/projects/bgqt/jtang11/outputs/qwen3_8b_rollout_ultrachat_5k_2215875.jsonl
```

Prepared dataset:

```text
/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
```

Dataset facts:

```text
samples = 5000
seq_length = 8192
trainable tokens ~= 7.5M
```

CE baseline checkpoint:

```text
/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0/checkpoints/3
```

CE validation:

```text
loss_epoch=3.017857
full_acc_epoch=0.242253
position 1 acc_epoch=0.552784
position 2 acc_epoch=0.363607
position 3 acc_epoch=0.248635
position 4 acc_epoch=0.179772
position 5 acc_epoch=0.138658
position 6 acc_epoch=0.113855
position 7 acc_epoch=0.097071
```

CE serving accepted length:

```text
accepted_len ~= 1.724
per-position acceptance ~= [0.481, 0.174, 0.058, 0.010, 0.001, 0.000, 0.000]
```

Do not retrain or reevaluate the CE baseline unless you change the eval harness,
runtime settings, or serving path in a way that invalidates comparability.

## Research Direction

The main idea is to use fixed-rollout previous-token miss probability as a start
weight. The model should reason from this principle and try simple controlled
variants.

### Required Diagnostic First

Before expensive training variants, add or create a cheap validation diagnostic
if it does not already exist:

```text
val/offline_prefix_accept_len
val/offline_prefix_pos1..pos7
```

This should compute exact-match prefix acceptance on the fixed validation
rollout:

```text
draft_i = argmax logits_i
correct_i = [draft_i == target_i]
prefix_i = correct_1 & ... & correct_i
offline_accept_len = 1 + sum_i mean(prefix_i)
```

This metric is lower-noise than serving eval and more aligned with exact-match
speculation than token-level `full_acc`.

Also log any new start-weight statistics:

```text
prev_reject_weight_mean
prev_reject_weight_min
prev_reject_weight_max
prev_reject_q_mean
```

### Implementation Options

The key engineering issue: for an anchor at position `t`, DFlash predicts
tokens `t+1, ..., t+block_size-1`. The previous-token miss signal for the anchor
at `t` needs the draft probability of target token `y_t`, which is predicted
from prefix `t-1`, not from the current anchor.

Do not fake this by reusing the current block first-token `p_target(argmax)`.
That is the old direction.

Reason through one of these implementation paths:

1. **Neighbor-anchor dynamic signal**
   - For each selected main anchor `t`, also run a helper anchor `t-1`.
   - Use the helper anchor's offset-1 logits to compute:

```text
q_prev = q_draft_from_anchor_(t-1)(y_t)
w_t_raw = 1 - q_prev
```

   - Detach `w_t_raw` and use it only as a loss weight for the main anchor `t`.
   - Helper anchors must not add training loss unless they are also selected as
     main anchors.
   - This may increase compute. If memory/time grows, reduce the number of main
     anchors so total helper+main anchors stays comparable.

2. **Static CE-checkpoint sidecar**
   - Use the fixed CE checkpoint to estimate `1 - q_draft(y_t)` for validation
     and training positions.
   - Save a sidecar of start weights or compute them in a preprocessing pass.
   - Train with these detached static weights.
   - This is less dynamic but cleaner for testing whether the principle has any
     signal.

3. **Adjacent-anchor reuse diagnostic**
   - If both `t-1` and `t` happen to be selected in the same forward pass, reuse
     the `t-1` logits to weight `t`.
   - Do not make this the final method unless coverage is high and measured.
   - Log coverage. If coverage is low, move to helper anchors or sidecar.

Prefer the simplest correct implementation. If a method cannot prove that the
weight for anchor `t` came from token `t` predicted by prefix `t-1`, treat it as
invalid.

### Weight Forms To Try

Start with a conservative mixed weight:

```text
raw_w_t = 1 - q_draft_prev(y_t)
norm_w_t = raw_w_t / mean_valid(raw_w)
w_t = (1 - alpha) + alpha * norm_w_t
```

Initial alpha:

```text
alpha = 0.25 or 0.5
```

Try one axis at a time:

```text
plain normalized previous-token reject, alpha=0.25
plain normalized previous-token reject, alpha=0.5
clipped normalized weights, e.g. clamp 0.5..1.5
delayed start weighting after 1 CE warmup epoch
static CE sidecar weights vs dynamic current-model weights
```

Avoid broad alpha sweeps until one implementation shows a validation/offline
prefix signal.

### What Not To Do

- Do not continue old current-block `draft_reject` variants as the main line.
- Do not use position-1/2-only weighting unless a diagnostic specifically
  motivates it.
- Do not add latent codebook changes in this prompt.
- Do not change model, rollout data, benchmark prompts, or eval parser.
- Do not disable DeepGEMM or fall back to eager.
- Do not keep a change because loss looks nicer if accepted length and prefix
  acceptance do not improve.

## Training Template

Use this template for normal candidate training. The placeholder
`EXPERIMENTAL_FLAGS_HERE` should contain only the flags needed for the current
experiment.

```bash
srun --account=bgqt-dtai-gh \
  --partition=ghx4-interactive \
  --job-name=dflash-prevstart-exp \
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
export CPATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPATH:-}
export C_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${C_INCLUDE_PATH:-}
export CPLUS_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPLUS_INCLUDE_PATH:-}
export LD_LIBRARY_PATH=/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}

export TMPDIR=/projects/bgqt/jtang11/tmp/dflash_prevstart_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
export HF_HOME=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash
export HF_HUB_CACHE=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash/hub
export XDG_CACHE_HOME=/projects/bgqt/jtang11/tmp/xdg-cache-vllm-dflash-prevstart-${SLURM_JOB_ID}
export PYTHONPYCACHEPREFIX=/projects/bgqt/jtang11/tmp/pycache-vllm-dflash
export DG_JIT_CACHE_DIR=/projects/bgqt/jtang11/tmp/deep_gemm_jit_cache
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$DG_JIT_CACHE_DIR"

MODEL=Qwen/Qwen3-8B
DATA=/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
OUT=/projects/bgqt/jtang11/outputs/dflash_prevstart_${SLURM_JOB_ID}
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
  --epochs 5 \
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

If helper anchors double compute, either reduce `--max-anchors` for the first
smoke test or explicitly log the compute increase. Do not compare a fast
half-sized run directly to the fixed baseline; use it only for debugging.

## Serving Eval Template

Use the same benchmark and sampling settings as the fixed baseline.

```bash
srun --account=bgqt-dtai-gh \
  --partition=ghx4-interactive \
  --job-name=eval-prevstart \
  --nodes=1 \
  --ntasks=1 \
  --gpus-per-node=1 \
  --cpus-per-task=16 \
  --mem=128G \
  --time=01:30:00 \
  bash -lc '
set -euo pipefail
export XDG_CACHE_HOME=/projects/bgqt/jtang11/tmp/xdg-cache-vllm-dflash-eval-${SLURM_JOB_ID}
CHECKPOINT=CHECKPOINT_PATH_HERE \
DATASET=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash/hub/datasets--RedHatAI--speculator_benchmarks/snapshots/2ae86affa2cb97a972b7fc681dd51c04fbff083e/math_reasoning.jsonl \
OUT=/projects/bgqt/jtang11/outputs/eval_dflash_prevstart_${SLURM_JOB_ID} \
GUIDELLM_RATE=64 \
MAX_MODEL_LEN=8192 \
GPU_MEMORY_UTILIZATION=0.80 \
TEMPERATURE=0.6 \
TOP_P=0.95 \
TOP_K=20 \
bash /projects/bgqt/jtang11/tmp/eval_guidellm_dflash_one.sh --worker \
  > /projects/bgqt/jtang11/outputs/eval_dflash_prevstart_${SLURM_JOB_ID}.log 2>&1
'
```

Run `TEMPERATURE=1.0` only for a promising candidate. `TEMPERATURE=0` is a
diagnostic, not the main metric.

## Monitoring and Early Kill Rules

Cancel quickly if any of these happen:

- `DeepGEMM backend is not available`: fix library path; do not disable DeepGEMM.
- `too many values to unpack`: stale compile cache; use fresh `XDG_CACHE_HOME`.
- `fully_shard doesn't support scalar parameters`: scalar parameter bug; use
  shape `[1]`.
- vLLM server dies before health is ready.
- Repeated request timeouts during hidden-state generation.
- Training finishes with no checkpoint or no `checkpoint_best`.
- Eval finishes with no `SpecDecoding metrics` line.
- No log progress for more than 30 minutes after allocation.

If queued, wait for allocation. Queue time is not a failure.

## Logging Results

Append to `results.tsv` at the repo root. Do not commit this file.

Use tab-separated columns:

```text
commit	accepted_len	status	description
```

Fields:

1. `commit`: short 7-character git commit hash.
2. `accepted_len`: serving accepted length. Use `0.000000` for crashes.
3. `status`: `keep`, `discard`, or `crash`.
4. `description`: short text without tabs.

Descriptions should make clear this is previous-token fixed-rollout reject
weighting, not old current-block `draft_reject`.

Examples:

```text
abc1234	1.760000	keep	prev-token q(y) reject weights alpha 0.25 helper anchors
def5678	1.690000	discard	prev-token static CE-sidecar weights alpha 0.5
bad9999	0.000000	crash	helper-anchor mapping shape mismatch before first batch
```

## Disk Hygiene

The `/projects` filesystem is quota constrained. Do not leave full checkpoints
for discarded experiments. Preserve lightweight evidence first, then delete the
large training output directory for any `discard` or `crash` run.

Before each experiment, check disk space:

```bash
df -h /projects/bgqt/jtang11
lfs quota -h -u jtang11 /projects
```

If available space is below about `80G`, clean old discarded outputs before
launching a new training job. Do not start a run that is likely to fail because
checkpoints cannot be written.

Always keep these artifacts:

```text
/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
/projects/bgqt/jtang11/outputs/qwen3_8b_rollout_ultrachat_5k_2215875.jsonl
```

For every run, copy lightweight evidence into:

```text
/projects/bgqt/jtang11/outputs/auto_research_logs
```

Use a unique prefix containing the experiment name and Slurm job id where
possible. Preserve at least:

```text
train.log
vllm.log
eval log
acceptance_analysis.txt
guidellm_results.json
small config/args/json summaries if present
```

Example preservation snippet:

```bash
LOG_ARCHIVE=/projects/bgqt/jtang11/outputs/auto_research_logs
mkdir -p "$LOG_ARCHIVE"
RUN_NAME="$(basename "$OUT")"

cp "$OUT/train.log" "$LOG_ARCHIVE/${RUN_NAME}.train.log" 2>/dev/null || true
cp "$OUT/vllm.log" "$LOG_ARCHIVE/${RUN_NAME}.vllm.log" 2>/dev/null || true
find "$OUT" -maxdepth 2 -type f \
  \( -name "*.json" -o -name "*.txt" -o -name "*.log" \) \
  -size -20M \
  -exec cp -n {} "$LOG_ARCHIVE/" \; 2>/dev/null || true

if [ -n "${EVAL_OUT:-}" ] && [ -d "$EVAL_OUT" ]; then
  EVAL_NAME="$(basename "$EVAL_OUT")"
  find "$EVAL_OUT" -maxdepth 2 -type f \
    \( -name "*.json" -o -name "*.txt" -o -name "*.log" \) \
    -size -20M \
    -exec cp -n {} "$LOG_ARCHIVE/" \; 2>/dev/null || true
  cp "/projects/bgqt/jtang11/outputs/${EVAL_NAME}.log" \
    "$LOG_ARCHIVE/${EVAL_NAME}.wrapper.log" 2>/dev/null || true
fi
```

After `results.tsv` has been updated and lightweight logs are archived:

- If the run is `discard` or `crash`, delete the large training output directory:

```bash
rm -rf "$OUT"
```

- If the run is `keep`, preserve the checkpoint needed for serving, but remove
  optimizer states and non-best checkpoints when safe. Never delete the only
  serving checkpoint for a kept run.

Do not commit `results.tsv` or archived logs unless explicitly requested.

## Keep / Discard Criteria

Primary metric:

```text
serving accepted length > 1.724
```

Secondary metrics:

```text
val/offline_prefix_accept_len
position 1 and 2 accuracy
throughput
implementation complexity
```

Suggested decisions:

- `>= 1.75`: keep if code is simple and throughput is not worse.
- `1.724 to 1.75`: keep only if offline prefix acceptance also improves or the
  result replicates.
- `< 1.724`: discard unless the run is a diagnostic that unlocks a clear next
  experiment.
- Crash: log as `crash`, fix trivial bugs, otherwise reset and move on.

Do not keep a result that only improves a noisy serving eval while validation
prefix acceptance and throughput clearly degrade, unless a replicate confirms
the gain.

## Experiment Loop

Loop autonomously until interrupted:

1. Check current branch, commit, and working tree.
2. Record the starting commit.
3. Pick one simple previous-token start-weight idea.
4. Edit code directly.
5. Run syntax/import checks.
6. Commit the change.
7. Launch training through Slurm.
8. Monitor logs.
9. Evaluate the best checkpoint through the serving eval template.
10. Record the result in `results.tsv`.
11. Copy lightweight logs and summaries to `outputs/auto_research_logs`.
12. If accepted length improves and complexity is acceptable, keep the commit
    and preserve only serving-needed checkpoint artifacts.
13. If equal/worse, delete the large training output directory and reset to the
    starting commit.
14. Continue.

Never ask the human whether to continue. If stuck, reread this theory section
and simplify the implementation.

## First Suggested Experiments

Run these in order unless the logs reveal a better reasoned path:

1. **Metric-only diagnostic**
   - Add `offline_prefix_accept_len` validation metric.
   - No training objective change.
   - Confirm CE baseline metric can be read and compared.

2. **Static CE-sidecar previous-token weights**
   - Use CE checkpoint estimates of `1 - q_draft(y_t)`.
   - Mean-normalize and mix with unit weights.
   - Start with `alpha=0.25`.

3. **Dynamic helper-anchor previous-token weights**
   - Compute `1 - q_draft_from_anchor_(t-1)(y_t)` in the same training forward.
   - Use detached weights for main anchor `t`.
   - Start with `alpha=0.25`.
   - If memory increases too much, reduce main anchors only for smoke, then
     restore comparable compute for the real run.

4. **Alpha/clip variants only if one of the above is close**
   - `alpha=0.5`
   - clamp normalized weights to `0.5..1.5`
   - delayed start weighting after one CE-like epoch

Stop this branch if previous-token weighting fails both offline prefix
acceptance and serving accepted length across the minimal variants.

## Final Principle

The success criterion is exact-match prefix acceptance, not making a weight
schedule active. A good implementation should be able to answer:

```text
For anchor t, did this weight really come from the draft probability of y_t
under prefix t-1?
```

If the answer is no, it is not testing this idea.
