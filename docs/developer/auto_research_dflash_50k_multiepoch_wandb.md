# Auto Research Pivot: 50k Multi-Epoch DFlash Loss Comparison with W&B

This is a pivot from short 5000-step screening to fairer multi-epoch training.
Use this after the currently running short-screen experiment finishes.

## Motivation

The 5000-step screens used a `total_seq_len=3072` diagnostic setup and cover
about 28% of one such 50k training epoch:

```text
50k full train epoch: 17,643 optimizer steps
5000-step screen: 28% epoch
5000-step CE train time: about 36.5 min
full epoch train estimate: about 128 min
validation estimate: about 4-5 min per epoch
```

For the multi-epoch scale-up, use the historical packed CE baseline protocol
instead of the 3072-token short-screen protocol:

```text
total_seq_len = 8192
uniform random sampled DFlash anchors from assistant/generated-token positions
max_anchors = 3072
no all-anchor DP selection
no DP start weighting
no seq_len=3072 padding setup
```

Under `total_seq_len=8192`, the 45k training split packs into 5,589 optimizer
steps per epoch per rank with DP=2. A three-epoch linear temperature anneal
therefore spans 16,767 optimizer steps.

Temperature annealing may be unreliable in such a short run. The next question
is whether the best small-run signals survive when the model sees the full 50k
dataset for multiple epochs.

## Required Arms

Run these three arms from scratch, with matched settings:

```text
A. CE baseline
   loss_type = ce

B. Pure full-vocabulary FKL anneal
   loss_type = forward_kl
   teacher temperature linear 1.0 -> 0.5

C. CE + processed FKL anneal
   loss_type = ce_processed_forward_kl
   aux_weight = 0.25
   teacher temperature linear 1.0 -> 0.5
   top_k = 20
   top_p = 0.95
```

All arms must start from the same base initialization. Do not warm-start from
the CE checkpoint or from any previous candidate checkpoint.

## Fixed Training Settings

```text
Data:
  Set DATA to the prepared 50k DFlash data directory, e.g.
  /path/to/dflash_data_qwen3_8b_rollout_ultrachat_50k_3072_len8192

Model:
  Qwen/Qwen3-8B

Training:
  total_seq_len = 8192
  max_anchors = 3072
  anchor selection = historical uniform random sampled anchors from
                     assistant/generated-token positions
  epochs = 3
  no max_train_steps
  lr = 3e-4
  position_weight_gamma = 4
  start_weight_type = none
  do not use total_seq_len=3072 padding
  no all-anchor DP selection
  no DP start weighting
  no latent
  no margin loss
  checkpoint_freq = 1
  save_best = true

Serving eval:
  Run the fixed repeat512 serving benchmark after each epoch checkpoint if
  practical. At minimum, run serving eval for checkpoint_best and the final
  epoch checkpoint for all three arms.
```

## Slurm Rules

Do not use `ghx4-interactive` for these multi-epoch jobs. It is limited to 2
hours and can terminate a full epoch.

Use:

```text
account = bgsw-dtai-gh
partition = ghx4
qos = bgsw-dtai-gh
1 node, 4 GPUs, 32 CPUs, 256G
```

Time estimate:

```text
8192 packed epoch: 5,589 optimizer steps per epoch per rank with DP=2
3 epochs: 16,767 optimizer steps
training estimate: substantially shorter than the 3072 short-screen estimate
serving eval per run: budget 0.5-1.0 hour total if evaluating several checkpoints
recommended walltime: 10:00:00
```

Do not request an unnecessarily long walltime. Use about 10 hours as a safe
first run because each arm includes online hidden-state generation, validation,
checkpointing, W&B logging, and serving eval. If a dry run or the first arm
shows the 8192 setup is much faster, future follow-up jobs may request less
time. Do not request multi-day jobs for this 50k test.

You may submit the three arms in parallel if the queue/account allows it. If
QOS billing limits keep them pending, let Slurm schedule them naturally instead
of cancelling.

## W&B Logging

Use W&B for all three arms.

The training code supports:

```text
--logger wandb
--wandb-project
--wandb-group
--wandb-tags
--wandb-mode
```

The local venv has `wandb` installed. `WANDB_API_KEY` may not be present in the
environment, but `~/.netrc` contains a wandb entry. Use W&B online mode unless a
smoke test fails; if online mode fails due auth/network, switch to offline mode
and record the sync directory.

Recommended W&B settings:

```text
--logger wandb
--log-dir "$OUT/wandb"
--wandb-project dflash-compare
--wandb-group qwen3-8b-rollout-50k-3epoch
--wandb-tags qwen3 dflash 50k multiepoch
--wandb-mode online
```

Use clear run names:

```text
dflash-50k-3ep-ce-${SLURM_JOB_ID}
dflash-50k-3ep-pure-fkl-anneal-t1-t05-${SLURM_JOB_ID}
dflash-50k-3ep-ce-processed-fkl-w025-anneal-t1-t05-${SLURM_JOB_ID}
```

If serving eval metrics are not directly logged to W&B yet, record them in the
TSV and compact logs as before. Prefer adding a small W&B logging helper for
serving metrics if it is simple and low risk.

## Logging Results

Use an untracked TSV:

```text
results_50k_multiepoch_wandb.tsv
```

Header:

```text
commit	arm	epoch	checkpoint	offline_prefix_accept_len	serving_accept_len	output_tok_s	status	description
```

Decision rule:

```text
Primary metric: serving accepted length.
Secondary metrics: per-position serving acceptance, output tok/s, validation
offline_prefix_accept_len, and training stability.
```

Keep all three arms until the comparison is complete. Do not discard one arm
mid-run just because early offline metrics look worse.

## Experiment Loop

1. Wait for the currently running short-screen job to finish and log it.
2. Prepare a clean Slurm script or array for the three required arms.
3. Before submission, verify the Slurm script contains `--total-seq-len 8192`,
   `--max-anchors 3072`, `--start-weight-type none`, and no DP/all-anchor
   selection flags.
4. Verify the output directory names and W&B tags make clear this is the 8192
   packed baseline-compatible scale-up, not the older `seq3072` screen.
5. Run static checks before submission.
6. Submit on `ghx4`, not `ghx4-interactive`.
7. Monitor W&B startup and first training metrics.
8. Let all three arms complete 3 epochs unless there is a real crash.
9. Run serving eval for comparable checkpoints.
10. Log TSV results and compact evidence.
11. Summarize whether the small-run signal survives multi-epoch training.
