# Improve DFlash Loss and Training for Qwen3-8B Rollout Data

This is an autonomous research task to improve DFlash speculative decoding for
Qwen3-8B on model-generated rollout data. The current CE DFlash baseline is
stronger than the first codebook-latent DFlash attempt and several early loss
variants. Your job is to search over loss functions, weighting schemes, latent
block-mode ideas, and simple combinations of these ideas to improve exact-match
speculative decoding acceptance without relying on fallback modes.

The immediate problem to solve is that the current latent model is wired into
training and vLLM serving, but it hurts early draft-token exact match and reduces
serving throughput. There is also an earlier start-weighted gradient idea that
did not clearly improve performance in its first form. The research goal is to
improve the best observed accepted length / acceptance rate while keeping the
implementation simple.

Treat this as a broad DFlash training-objective search, not as a latent-only
project. The main search axes are:

```text
1. loss variants and soft/hard teacher objectives
2. start-weighted gradients based on first-token reject probability
3. theory-driven position decay based on prefix survival / accepted length
4. codebook latent block-mode conditioning
```

The first axis is the general loss family; the other three are concrete ideas
that can be tested alone or combined with a loss variant.

## Setup

1. **Start from the current code state**
   - Work in `/projects/bgqt/jtang11/speculators-v0.5.0`.
   - Create or use a dedicated branch named `auto-dflash-loss`.
   - Do not overwrite unrelated user changes.
   - Before each experiment, record the current git commit. If the experiment
     is worse, reset back to that commit.

2. **Use the existing environment**
   - Activate `/u/jtang11/.venvs/vllm-dflash`.
   - Do not install new packages or dependencies.
   - Do not use fallback paths such as eager mode or disabling DeepGEMM.
   - Always include the Python headers and cu13 library path:

```bash
source /u/jtang11/.venvs/vllm-dflash/bin/activate
cd /projects/bgqt/jtang11/speculators-v0.5.0

export PYTHONPATH=/projects/bgqt/jtang11/speculators-v0.5.0/src:${PYTHONPATH:-}
export CPATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPATH:-}
export C_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${C_INCLUDE_PATH:-}
export CPLUS_INCLUDE_PATH=/u/jtang11/conda-envs/distillsd-deltaai/include/python3.12:${CPLUS_INCLUDE_PATH:-}
export LD_LIBRARY_PATH=/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
```

3. **Use Slurm for GPU work**
   - Training uses 4 GPUs.
   - Serving/eval can use 1 GPU unless the experiment needs more.
   - Always launch GPU experiments through `srun`.
   - Use `ghx4-interactive` for smoke tests, short training runs, and serving
     evals. This partition is convenient but has a hard practical limit of about
     2 hours per interactive allocation.
   - A normal 5-epoch candidate training run for this setup is expected to take
     roughly 30 minutes, so `ghx4-interactive` is the default for most
     experiments.
   - For long training runs that need more than 2 hours, use the non-interactive
     GPU partition instead of `ghx4-interactive`. These jobs may wait a long
     time in the queue, but the long wait is expected and is not a failure.
   - Redirect output to files. Do not flood the terminal.
   - Actively monitor logs. If a run is clearly broken, cancel it quickly.

4. **Read the in-scope files**
   - Training entry points:
     - `scripts/train.py`
     - `scripts/launch_vllm.py`
     - `scripts/prepare_data.py`
   - DFlash model and loss code:
     - `src/speculators/models/dflash/core.py`
     - `src/speculators/models/dflash/config.py`
     - `src/speculators/models/dflash/metrics.py`
     - `src/speculators/models/dflash/utils.py`
     - `src/speculators/models/dflash/attention.py`
   - Evaluation scripts:
     - `examples/evaluate/eval-guidellm/scripts/run_guidellm.sh`
     - `examples/evaluate/eval-guidellm/scripts/parse_logs.py`
   - Docs:
     - `docs/cli/train.md`
     - `docs/cli/launch_vllm.md`
     - `docs/cli/response_regeneration.md`
     - DFlash user/developer docs in `docs/`
   - Patched vLLM serving code, if serving-path changes are needed:
     - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/model_executor/models/qwen3_dflash.py`
     - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/v1/spec_decode/dflash.py`
     - `/u/jtang11/.venvs/vllm-dflash/lib64/python3.12/site-packages/vllm/transformers_utils/configs/speculators/algos.py`

5. **Read the baseline logs before experimenting**
   - CE baseline validation:
     - `/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0/checkpoints/3/val_metrics.json`
   - CE baseline serving:
     - `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772/acceptance_analysis.txt`
     - `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772/guidellm_results.json`
     - `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772/vllm_server.log`
   - Failed latent validation:
     - `/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_latent_k8_gate001_2227619/checkpoints/3/val_metrics.json`
   - Failed latent serving:
     - `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_latent_2227619_2227758/acceptance_analysis.txt`
     - `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_latent_2227619_2227758/guidellm_results.json`
     - `/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_latent_2227619_2227758/vllm_server.log`

Kick off experimentation after setup. Do not ask the human whether to continue.

## Baselines and Artifacts

Use the same rollout data and checkpoint family unless an experiment explicitly
tests a data-related hypothesis. Do not change the rollout task itself.

### Data

Model-generated rollout JSONL:

```text
/projects/bgqt/jtang11/outputs/qwen3_8b_rollout_ultrachat_5k_2215875.jsonl
```

Prepared dataset:

```text
/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
```

The dataset has 5000 samples and was prepared with sequence length 8192.

### CE Baseline

Do not retrain this baseline for every experiment. Use this checkpoint and the
metrics below as the fixed control. Rerun the baseline only if you change the
evaluation harness, parser, vLLM serving path, or runtime settings in a way that
could invalidate comparability.

Checkpoint:

```text
/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0/checkpoints/3
```

Validation metrics:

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

Serving eval output:

```text
/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_ce_2216667_2227772
```

Serving acceptance at `temperature=0.6, top_p=0.95, top_k=20`:

```text
Per-position acceptance: [0.481, 0.174, 0.058, 0.010, 0.001, 0.000, 0.000]
Mean acceptance length: about 1.724 including the target bonus token
Output throughput: 1758.5 output tok/s
Median latency: 16.3s
```

### Failed Latent Baseline

This is a negative control, not the baseline to beat.

Checkpoint:

```text
/projects/bgqt/jtang11/outputs/dflash_train_qwen3_8b_rollout_ultrachat_5k_latent_k8_gate001_2227619/checkpoints/3
```

Validation metrics:

```text
loss_epoch=3.080357
full_acc_epoch=0.238182
position 1 acc_epoch=0.543006
position 2 acc_epoch=0.356471
position 3 acc_epoch=0.243670
position 4 acc_epoch=0.175627
position 5 acc_epoch=0.136658
position 6 acc_epoch=0.112471
position 7 acc_epoch=0.098015
latent_prior_loss_epoch=0.150419
latent_balance_loss_epoch=0.292940
latent_batch_entropy_epoch=1.785076
latent_sample_entropy_epoch=0.033604
latent_prior_posterior_agree_epoch=0.942732
latent_active_codes_epoch=6.0
latent_scale_epoch=0.075684
```

Serving eval output:

```text
/projects/bgqt/jtang11/outputs/eval_guidellm_rollout_latent_2227619_2227758
```

Serving acceptance at `temperature=0.6, top_p=0.95, top_k=20`:

```text
Per-position acceptance: [0.424, 0.141, 0.044, 0.008, 0.001, 0.000, 0.000]
Mean acceptance length: about 1.618 including the target bonus token
Output throughput: 1372.1 output tok/s
Median latency: 17.2s
```

Interpretation: the latent path is active, but it hurts early draft-token exact
match. It is not enough to show that active codes or high prior/posterior
agreement exist. The latent code must improve prefix acceptance.

## What You Can Change

- Training code used by `scripts/train.py`.
- DFlash model/loss code under `src/speculators/models/dflash/`.
- Hyperparameters: learning rate, batch/sequence settings, epochs, loss weights,
  latent schedule, optimizer settings.
- Serving code only if it is necessary to evaluate a trained model correctly.
- Evaluation wrappers, as long as the metric and prompts/data are unchanged.

## What You Cannot Change

- Do not change the target model: use `Qwen/Qwen3-8B`.
- Do not change the rollout data or regenerate a different task unless the
  experiment is explicitly about data preparation and is logged separately.
- Do not modify the benchmark prompts or acceptance metric.
- Do not install packages.
- Do not disable compile, DeepGEMM, or use eager fallback as a way to pass.
- Do not report an old ShareGPT checkpoint result as the rollout CE baseline.
- Do not retrain the CE baseline unless comparability was invalidated by a
  serving or evaluation change.
- Do not change the benchmark dataset or prompts.
- Do not change the target model or use a different checkpoint family.

## Fixed Entrypoints

Use the templates in this document as the entrypoints for experiments. Do not
invent a new ad hoc launch path unless the template itself is broken.

- Training entrypoint: the **Training Template** below.
- Serving eval entrypoint: the **Serving Eval Template** below.

You may modify experimental flags, output paths, and small hyperparameters, but
keep the environment setup, Slurm allocation shape, target model, dataset,
target layer IDs, and evaluation settings fixed for comparable runs.

If you create helper shell scripts for convenience, they must be thin wrappers
around these templates and must preserve the same environment variables.

## Primary Metric

Maximize speculative decoding accepted length on the same benchmark.

Use vLLM's per-position acceptance line:

```text
Mean accepted length estimate = 1 + sum(per-position acceptance rates)
```

The leading `1` is the target bonus token. Higher is better.

Primary comparison:

```text
temperature=0.6, top_p=0.95, top_k=20
dataset=math_reasoning.jsonl
baseline accepted length ~= 1.724
```

Also run `temperature=1.0` when evaluating sampling behavior. `temperature=0`
is only a diagnostic for greedy target paths; exact-match verification also
applies at `temperature>0`.

Secondary metrics:

- Output tokens per second.
- Median request latency.
- Validation full accuracy.
- Validation position 1 and position 2 accuracy.
- Validation loss.

Do not keep a change that improves only late positions while hurting position 1
or 2 unless serving acceptance improves.

## Simplicity Criterion

All else equal, simpler is better.

- A tiny accepted-length gain with large, fragile complexity is not worth
  keeping.
- Equal performance with simpler code is a keep.
- A small improvement from deleting code or simplifying the objective is a good
  result.
- Do not keep machinery that only improves internal diagnostics while serving
  accepted length is flat or worse.
- Complexity is justified only by a clear serving acceptance gain or by a
  diagnostic that decisively narrows the search.

Use this as a rough guide:

```text
>= 0.03 accepted_len gain: worth considering if stable
0.005-0.03 gain: keep only if simple and early-position metrics are healthy
< 0.005 gain: usually discard unless the code is simpler
```

## High-Priority Research Hypotheses

### 1. Loss variants and objective search

The baseline uses weighted hard-label CE. Several alternatives are plausible,
but a loss is only useful if it improves exact-match acceptance, especially
position 1 and 2.

Candidate losses:

```text
hard CE
forward KL / teacher soft CE
TVD to teacher distribution
CE + small forward KL
CE + small TVD
CE + top-1 margin
CE + confidence calibration penalty
position-1/2 focused CE
accepted-length surrogate loss
```

Important caveat: dense soft losses over the full vocab are expensive. If a soft
loss is much slower and does not clearly improve acceptance, discard it. Prefer
simple, cheap variants first.

Useful combinations:

```text
loss variant + prefix-survival position weights
loss variant + clamped start weights
loss variant + CE warm-start
loss variant + latent only after it beats CE by itself
```

Suggested first loss experiments:

```text
CE baseline with modified position weights
CE + small top-1 margin for positions 1 and 2
CE + small FKL only at position 1 and 2
TVD or FKL only if cost is acceptable
```

Do not keep a loss solely because validation loss improves. Keep it only if
serving accepted length improves or it unlocks a strong diagnostic.

### 2. CE warm start with near-zero latent gate

The failed latent model was trained from scratch with hard ST enabled. This
confounds latent benefit with a different optimization trajectory.

Test:

```text
load CE DFlash checkpoint
add latent modules
initialize latent_gate = 0 or 0.001
verify gate=0 evaluation matches CE baseline
then train latent gently
```

If `gate=0` does not reproduce CE behavior, fix loading/eval before continuing.

### 3. Soft posterior warmup before ST

The failed latent run used `latent_st=true` and reached posterior entropy
`0.033`, which is almost hard assignment. Try soft code injection first:

```text
latent_st=false
latent_temperature=1.0 or 2.0
latent_gate init=0 or 0.001
latent_prior_weight small or warmed up
latent_balance_weight around 1e-3
```

Only enable ST hardening after soft training shows a token-prediction or
posterior-oracle acceptance gain.

### 4. Posterior-oracle diagnostic

Add an eval-only path that uses:

```text
k = argmax posterior(k | context, anchor, future block)
```

Then compute token accuracy and accepted prefix length offline. This does not
need to be a real serving path because posterior sees the future.

Interpretation:

```text
posterior-oracle <= CE baseline:
  latent structure or injection is not useful; do not move to top-M/DDTree.

posterior-oracle > CE but prior top-1 <= CE:
  latent has expression power; solve prior-posterior gap.

posterior-oracle > CE and prior top-1 > CE:
  keep and evaluate serving.
```

### 5. Prior top-1 validation metric

Current validation metrics mostly reflect the training/posterior path. Add a
validation diagnostic for prior top-1 code without changing official serving.
This isolates whether serving fails because the prior chooses bad codes.

### 6. Early-position weighted objectives

Exact-match acceptance is prefix-sensitive. Position 1 and 2 matter much more
than late positions. Try simple loss weighting changes that protect early
positions, but keep complexity low.

Examples:

```text
increase position 1 and 2 CE weight
add small margin/top-1 loss only for position 1 and 2
reduce any objective that improves late positions while hurting early positions
```

This can be combined with any loss family:

```text
CE + early-position boost
FKL at early positions only
margin at early positions only
start weighting clipped to early positions
survival weighting with an early-position floor
```

### 7. Gate and overhead ablations

Measure whether slowdown comes from acceptance loss or extra latent compute:

```text
CE checkpoint
latent checkpoint with normal gate
latent checkpoint with gate forced to 0
latent checkpoint with prior computed but z forced to 0
```

If `gate=0` is still much slower, optimize serving path before training more
latent variants. If `gate=0` is close to CE, the main problem is latent signal.

### 8. Start-weighted gradients

A previous idea was to upweight anchor starts whose first draft token is unlikely
under the teacher:

```text
w_start(s) = 1 - p_target(argmax draft_first_token at s + 1)
```

This is implemented as:

```bash
--start-weight-type draft_reject
```

The first version did not clearly improve performance, so do not blindly repeat
it as-is. The failure mode is plausible: it may over-focus training on hard or
ambiguous starts that are not actually recoverable, hurting easy starts that
drive most prefix acceptance.

More promising variants:

```text
clamp the start weight to a narrow range
mix weighted CE with ordinary CE instead of replacing all weights
apply start weighting only to position 1 and 2
use a warmup before enabling start weighting
combine start weighting with CE warm-start rather than training from scratch
```

Keep only if serving accepted length improves. Do not keep a version that merely
improves high-weight training loss while hurting position 1 or 2 accuracy.

### 9. Theory-driven position decay / prefix-survival weighting

The default DFlash loss uses a hand-written exponential decay over in-block
positions:

```text
w_i = exp(-(i - 1) / gamma), i = 1..7
```

This is only a heuristic. For exact-match speculative decoding, the value of
position `i` is proportional to the probability that all previous draft tokens
in the block are accepted. A more theory-aligned weight is:

```text
survival_0 = 1
survival_i = product_{j=1..i} conditional_acceptance_j
w_i = survival_{i-1}
```

This directly targets expected accepted length:

```text
E[accepted draft tokens] = sum_i P(prefix through i is accepted)
```

Start simple. Good first experiments:

```text
static weights estimated from CE baseline acceptance
EMA weights updated from validation per-position accuracy
EMA weights updated from training per-position accuracy
hybrid weights: exponential decay mixed with survival weights
floor/ceiling to avoid starving late positions completely
```

Example static baseline-derived weights using CE serving acceptance:

```text
conditional ~= [0.481, 0.362, 0.333, 0.172, 0.100, 0.000, nan]
survival weights for positions 1..7 ~= [1.000, 0.481, 0.174, 0.058, 0.010, 0.001, 0.000]
```

The raw survival weights are very sharp. Try smoothing:

```text
w_i = alpha * exp_decay_i + (1 - alpha) * survival_i
w_i = max(survival_i, floor)
w_i = survival_i ** beta, with beta in [0.25, 0.75]
normalize weights to preserve average loss scale
```

The key principle: position weights should reflect prefix usefulness, not just
token index. This direction is independent of latent codebook changes and may
be tested on plain CE first.

### 10. Later combinations

Do not start with combinations. First let each of the three core ideas develop
on its own. Consider a combination only after the logs suggest two ideas are
complementary, for example one improves early-position accuracy while another
improves later-position survival without hurting the early positions.

Avoid broad grid search. Do not cross every loss with every weighting and latent
setting. If a combination is tried, keep it minimal and ablate one component at
a time before keeping it.

Bad combinations to avoid:

```text
hard ST latent from step 0 + high prior weight + high balance weight
unclipped start weights + sharp survival weights
dense full-vocab soft loss + large max_anchors if it makes training too slow
changes that improve late-token accuracy while hurting first-token accuracy
```

For each combination, write down which component is supposed to help:

```text
loss: improves token distribution or top-1 margin
start weighting: focuses on bad anchor starts
position decay: aligns loss with accepted-length utility
latent: models shared block-level mode
```

Loss variants are a later secondary knob. First establish whether the three
core ideas help under CE.

## Experiment Commands

Always redirect logs. Do not use `tee`.
Do not let output flood the terminal or context. Store logs in the experiment
output directory and inspect them with `tail`, `grep`, or targeted parsers.
Use `--log-freq 20` for normal experiments so logs stay readable. Only reduce
to `--log-freq 1` for short debugging runs where per-step metrics are needed.

### Training Template

Use this as a template. Modify only the experimental flags and output path.
Use the same training budget for candidate comparisons. Short 1-epoch smoke
runs are allowed only for crash testing and should not be compared against the
baseline metric.

The template below uses `ghx4-interactive`, so keep `--time=02:00:00` or less.
Most normal candidate runs should finish in about 30 minutes under this
template.
If an experiment requires longer training, switch to the non-interactive GPU
partition and request the longer wall time there. Non-interactive jobs can sit
pending for a long time; wait for allocation rather than treating queue time as
an experiment failure.

```bash
srun --account=bgqt-dtai-gh \
  --partition=ghx4-interactive \
  --job-name=dflash-qwen3-exp \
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

export TMPDIR=/projects/bgqt/jtang11/tmp/dflash_exp_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
export HF_HOME=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash
export HF_HUB_CACHE=/projects/bgqt/jtang11/tmp/hf-home-vllm-dflash/hub
export XDG_CACHE_HOME=/projects/bgqt/jtang11/tmp/xdg-cache-vllm-dflash-train-${SLURM_JOB_ID}
export PYTHONPYCACHEPREFIX=/projects/bgqt/jtang11/tmp/pycache-vllm-dflash
export DG_JIT_CACHE_DIR=/projects/bgqt/jtang11/tmp/deep_gemm_jit_cache
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$DG_JIT_CACHE_DIR"

MODEL=Qwen/Qwen3-8B
DATA=/projects/bgqt/jtang11/outputs/dflash_data_qwen3_8b_rollout_ultrachat_5k_ce_len8192_2216667_node0
OUT=/projects/bgqt/jtang11/outputs/dflash_exp_${SLURM_JOB_ID}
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

### Serving Eval Template

Use a unique cache directory after any forward-signature or vLLM model change.

```bash
srun --account=bgqt-dtai-gh \
  --partition=ghx4-interactive \
  --job-name=eval-dflash-exp \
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
OUT=/projects/bgqt/jtang11/outputs/eval_dflash_exp_${SLURM_JOB_ID} \
GUIDELLM_RATE=64 \
MAX_MODEL_LEN=8192 \
GPU_MEMORY_UTILIZATION=0.80 \
TEMPERATURE=0.6 \
TOP_P=0.95 \
TOP_K=20 \
bash /projects/bgqt/jtang11/tmp/eval_guidellm_dflash_one.sh --worker \
  > /projects/bgqt/jtang11/outputs/eval_dflash_exp_${SLURM_JOB_ID}.log 2>&1
'
```

Also run a `TEMPERATURE=1.0` evaluation for promising candidates. Run
`TEMPERATURE=0` only as a diagnostic, not as the main metric.

## Monitoring and Early Kill Rules

Watch the output log while jobs run. Cancel quickly if any of these occur:

- `DeepGEMM backend is not available`: fix `LD_LIBRARY_PATH`; do not disable DeepGEMM.
- `too many values to unpack (expected 9)`: stale torch compile cache; use a fresh `XDG_CACHE_HOME`.
- `fully_shard doesn't support scalar parameters`: scalar parameter bug; use shape `[1]`.
- vLLM health never becomes ready and the server process died.
- Repeated data starvation or hidden-state generation failures.
- Training finishes but no checkpoint or `checkpoint_best` exists.
- Eval finishes but no `SpecDecoding metrics` line appears in `vllm_server.log`.
- `guidellm_results.json` is empty or malformed.
- No log progress for more than 30 minutes. This is an idle-progress timeout,
  not the expected total runtime; normal candidate training is also around 30
  minutes but should keep producing log updates.

If the job is queued, wait for allocation. Do not cancel only because it is
pending. This is especially important for non-interactive GPU jobs, where the
queue wait can be much longer than `ghx4-interactive`.

If a run crashes:

```text
easy typo/import/shape bug: fix and rerun the same idea
fundamentally broken idea: log crash, reset, move on
repeated crash after a few fixes: give up on that branch
```

If eval output is empty, inspect both `vllm_server.log` and `guidellm_output.log`
before deciding whether it is a crash or a parser issue.

## Logging Results

Create or append to `results.tsv` at the repo root. Do not commit this file.

Use tab-separated columns:

```text
commit	accepted_len	status	description
```

Fields:

1. `commit`: short 7-character git commit hash.
2. `accepted_len`: best accepted length estimate. Use `0.000000` for crashes.
3. `status`: `keep`, `discard`, or `crash`.
4. `description`: short text without tabs.

Example:

```text
abc1234	1.742000	keep	CE warm start soft latent K8 gate zero prior warmup
def5678	1.610000	discard	from scratch hard ST K8 hurts early acceptance
bad9999	0.000000	crash	posterior oracle eval shape mismatch
```

## Keep / Discard Criteria

Keep a change if it improves the primary metric over CE baseline and does not
add disproportionate complexity.

Baseline accepted length:

```text
1.724
```

This is from the existing CE rollout baseline eval. Do not spend GPU time
retraining or reevaluating the baseline in normal experiments.

Suggested thresholds:

- `>= 1.75`: meaningful keep if code is simple and stable.
- `1.724 to 1.75`: keep only if validation and throughput are not worse, or if
  the change simplifies code.
- `< 1.724`: discard unless it is a diagnostic-only commit that unlocks a clear
  next experiment.
- Crash: log as `crash`, fix if trivial, otherwise revert.

Do not keep changes that only improve position 6 or 7 while hurting positions 1
or 2 unless serving accepted length improves.

## Experiment Loop

Loop autonomously until interrupted:

1. Check current branch, commit, and working tree.
2. Record the starting commit.
3. Pick one simple experimental idea.
4. Edit code directly.
5. Run local syntax checks.
6. Commit the change.
7. Launch training through Slurm.
8. Monitor logs; kill quickly on known failure signatures.
9. Evaluate the resulting checkpoint with the serving eval template.
10. Record result in `results.tsv`.
11. If the metric improves and complexity is acceptable, keep the commit and
    advance the branch.
12. If equal/worse, reset back to the starting commit.
13. Continue with the next idea.

Never ask the human whether to continue. If stuck, reread the in-scope files and
try a simpler diagnostic.

Never commit `results.tsv`; leave it untracked.

## Starting Experiment Queue

Do not shotgun a long list of ideas. Run controlled experiments around three
key ideas, changing one axis at a time while keeping data, model, epochs,
max anchors, block size, target layers, and evaluation fixed.

The research space is intentionally constrained to these three ideas and their
small variants:

```text
position idea: in-block loss decay / prefix survival
start idea: anchor/start weighting
correlation idea: codebook latent block mode
```

Do not invent unrelated architecture changes unless all three directions fail
and the logs clearly motivate a new direction.

### Phase 1: Single-axis tests

Deep-dive each idea by itself before moving on. For each idea, run one minimal
version and then one or two small variants if the minimal version is close,
interesting, or diagnostically useful. Keep every other axis fixed.

1. **Theory-driven position decay**
   - Base: plain CE.
   - Change only the in-block position weights.
   - No latent.
   - No start weighting.
   - Goal: test whether prefix-survival weighting beats exponential decay.
   - Minimal version: static smoothed survival weights from CE baseline.
   - Variants: different smoothing floor, power `beta`, or exponential/survival mix.

2. **Start-weighted gradients**
   - Base: plain CE with the original exponential decay.
   - Change only start weighting.
   - No latent.
   - Goal: test whether a softened/clipped `draft_reject` weighting helps.
   - Minimal version: clipped `draft_reject` weight mixed with ordinary CE.
   - Variants: apply only to positions 1/2, narrower clamp, or delayed warmup.

3. **Codebook latent**
   - Base: CE checkpoint warm-start when possible.
   - Keep original CE loss and original exponential decay.
   - No start weighting.
   - Required sanity: `latent_gate=0` should match CE behavior before training.
   - Goal: test whether soft latent block-mode conditioning helps by itself.
   - Minimal version: CE warm-start, near-zero gate, soft posterior, no ST.
   - Variants: gate scale, posterior temperature, prior/balance warmup.

Do not proceed to Phase 2 combinations until the single-axis results are logged
and the best variant within each idea is clear enough to justify combining.

### Phase 2: Continue from the best single-axis evidence

After Phase 1, continue from whichever of the three ideas has the best signal.
Do not automatically run all pairwise combinations. Choose the next experiment
from the logs:

```text
if position decay helps, deepen position decay variants
if start weighting helps, deepen start weighting variants
if latent posterior-oracle helps, deepen latent/prior variants
if no idea helps, simplify or stop that branch
```

Try a combination only if there is a concrete reason from the metrics, not just
because two knobs exist.

### Phase 3: Loss variants

Try alternative losses only after one of the three key ideas has clean
single-axis evidence or after all three fail under CE. When trying a loss
variant, change only the loss and keep the best known setting fixed.

Priority:

```text
CE + small early-position margin
CE + small early-position FKL
TVD only if the cost is acceptable
```

Stop any branch that hurts position 1 or 2 and does not improve serving
accepted length.

## Final Research Principle

The objective is not to make any particular mechanism active. It is to improve
exact-match prefix acceptance. Lower training loss, active latent codes, high
prior/posterior agreement, or prettier weight schedules are diagnostics, not
success metrics.

Prefer a small, robust improvement over a complex mechanism. If deleting a
complicated latent component restores CE performance, that is also useful
research progress.
