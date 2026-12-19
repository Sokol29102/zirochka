# Experiments

Each script runs a paired comparison over three shuffled grouped-CV partitions
and prints the per-partition difference against a named baseline, because the
spread between folds is about +-1.2 points: a single-partition difference under
roughly one point says nothing. Pass the training TSV as the first argument.

    python experiments/sweep_targets.py  Data/WinOmicsHack_YP_IRES_train.tsv
    python experiments/sweep_capacity.py Data/WinOmicsHack_YP_IRES_train.tsv

- `sweep_targets.py` -- rank-Gaussian targets, huber on the delta heads, and the
  lambda grid under both the local and the official R_hi convention.
- `sweep_capacity.py` -- min_child_samples at fixed num_leaves=255, plus an
  ablation that drops the two hairpin proxy features.
- `s3_calibration.py` -- every calibration knob that leaves S4 bit-identical:
  the shared lambda on a fine grid, the split of that lambda into a coefficient
  on the cell-invariant level and one on the cell-varying remainder, per-cell
  level coefficients, and `kappa_c` against the fold's own actives mean. Also
  prints S3 as a function of the correlation among actives, which is what
  actually bounds the block. Results in `notes/s3-calibration.md`. The full run
  refits the blend fifteen times and takes tens of minutes; `--partitions 1
  --splits 3` is a few minutes and reproduces every conclusion qualitatively,
  but a single partition's differences are inside the fold spread and mean
  nothing on their own.
