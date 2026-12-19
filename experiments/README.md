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
- `structure_features.py` -- real RNA secondary structure from ViennaRNA, added
  to the feature frame in four sizes. Measured and rejected; see
  `STRUCTURE.md` for the numbers and the mechanism.
- `structure_fold.py` -- folds a training TSV on every core and writes the
  cache that the three scripts above read. 1686 sequences took 594 s on 14
  cores. Needs `pip install ViennaRNA==2.7.2`; nothing else here does.
- `structure_diagnostic.py` -- how much of each structure feature is GC and
  length, and whether `hairpin_max` was ever structural.
- `structure_why_zero.py` -- out-of-fold reconstruction of each structure
  feature from the existing 107, which is why the block is worth nothing.
