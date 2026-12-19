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
