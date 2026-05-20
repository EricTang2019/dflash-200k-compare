# Export: current modified DFlash research code

This directory is a source-only export of the current working tree from:

- Source repo: `/projects/bgqt/jtang11/speculators-v0.5.0`
- Branch: `auto-dflash-prev-start-50k`
- Base committed HEAD: `b310e2d Add DFlash position weight gamma`
- Includes uncommitted working-tree code changes and auto-research docs/scripts present at export time.
- Excludes `.git`, Python caches, and local `results*.tsv` files.

Use this version if you want to run the current experimental code for:

- DFlash CE/FKL/TVD training variants
- offline prefix acceptance metrics
- previous-token start weighting
- mixed/clipped start weighting
- max train step controls and related research Slurm helpers

The main experiment direction in this tree is block-level start weighting:

```text
start_weight(t) ~= 1 - q_draft_from_prefix(t-1)(y_t)
```

where `y_t` is the fixed target-generated rollout token.

