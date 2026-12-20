"""Paired comparison of two models: is the difference real, or fold luck?

    python scripts/paired.py <train.tsv> --a gbm --b shared
    python scripts/paired.py <train.tsv> --a gbm --b shared --seeds 5

Why this is not `evaluate.py` run twice.

`cv_report` prints a fold-to-fold standard deviation -- 0.71 for `gbm` -- and
the repository has been reading it as the threshold a change must clear. For a
*paired* comparison that is the wrong yardstick, and far too strict.

That 0.71 measures how much the score moves between folds, which happens
because the folds hold different rows: some are simply harder. When two models
are scored on the *same* folds, that difficulty is common to both and cancels
in the difference. The quantity to test is the spread of the per-fold
*differences*, which is usually several times smaller.

So: both models are fitted on identical splits, scored fold by fold on exactly
the same held-out rows, and what is reported is the mean difference, the
standard error of that mean, and how many of the individual comparisons came
out positive. With `--seeds > 1` the whole thing repeats under different
LightGBM seeds -- `GroupKFold` itself is deterministic and has no seed, so the
folds are shared across seeds and only the model's own randomness varies.

Calibration is applied to each model separately before scoring, because that is
what `predict.py` does and an uncalibrated comparison compares the wrong pair
of numbers.

Read the output as: a mean difference more than about two standard errors from
zero, with a consistent sign across folds, is a real difference. A mean of
+0.30 with a standard error of +/-0.40 is not, however many folds agree.

First use, `shared` against `gbm`, 5 folds x 3 seeds:

    mean difference  +0.222 +/- 0.168, positive in 8 of 15, verdict zero
    spread of the differences  sd 0.649

Two things that the pooled numbers alone would have hidden.

Pairing barely helped: 0.649 against the 0.71 unpaired figure. The folds are
not the shared difficulty here -- the two models genuinely behave differently
on different folds, which is a noisy difference and not a small steady gain.
Fold 2 in particular goes +1.09, +1.58, +1.25 across the three seeds while the
others mostly go negative, so that is a property of those rows, not of the
model.

And the baseline itself moves: `gbm` scores 36.02, 36.29, 35.90 on the three
seeds. Anything under about half a point has to be measured over several seeds
or it is measuring the seed.
"""
from __future__ import annotations

import argparse
import statistics

import numpy as np

from ires.calibrate import apply_calibration, fit_calibration
from ires.cv import oof_predictions
from ires.data import CELLS, load_train
from ires.features import frame_for_model
from ires.models import GBM_ACTIVES_WEIGHT, GBM_DELTA_WEIGHT
from ires.scoring import score
from ires.seed import SEED, set_global_seed


def make(name: str, seed: int, **kwargs):
    """A factory for `name` with LightGBM's seed overridden.

    Only the tree models are supported: a paired seed sweep over a model that
    takes minutes per fit is a different kind of job.
    """
    params = {"random_state": seed}
    if name == "gbm":
        from ires.models.gbm import IresModel
        return lambda: IresModel(delta_weight=GBM_DELTA_WEIGHT,
                                 actives_weight=GBM_ACTIVES_WEIGHT,
                                 params=params, **kwargs)
    if name == "pooled":
        from ires.models.pooled import PooledActivesModel
        return lambda: PooledActivesModel(params=params, **kwargs)
    if name == "shared":
        from ires.models.shared import SharedActivesModel
        return lambda: SharedActivesModel(params=params, **kwargs)
    if name == "struct":
        from ires.models.struct import StructModel
        return lambda: StructModel(params=params, **kwargs)
    # Anything else discovered by filename, as long as it takes `params`. The
    # `bag*` models read `params["random_state"]` as the *base* of their seed
    # block rather than as one seed, so consecutive bases give disjoint blocks
    # and a multi-seed run here really does compare independent ensembles.
    from ires.models import MODELS, build
    if name in MODELS:
        try:
            return build(name, params=params, **kwargs)
        except TypeError as exc:
            raise ValueError(
                f"{name!r} does not take a `params` dict, so its LightGBM seed "
                "cannot be overridden; a paired seed sweep needs that"
            ) from exc
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def fold_scores(X, y, groups, factory, n_splits: int):
    """Calibrated score of every fold, plus the pooled one."""
    oof, fold_id = oof_predictions(X, y, groups, factory, n_splits, with_folds=True)
    centers, lam = fit_calibration(oof, y)
    cal = apply_calibration(oof, centers, lam)
    per_fold = []
    for k in range(n_splits):
        m = fold_id == k
        per_fold.append(score({c: np.asarray(y[c], float)[m] for c in CELLS},
                              {c: cal[c][m] for c in CELLS}, r_hi="fold").total)
    return per_fold, score(y, cal, r_hi="fold")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--a", default="gbm", help="baseline")
    ap.add_argument("--b", required=True, help="challenger")
    ap.add_argument("--b-actives-weight", type=float, default=None,
                    help="override the challenger's actives_weight. Stating it on "
                         "the command line keeps it visible that the value was "
                         "chosen on this same CV, and the result is optimistic by "
                         "however much that choice was worth.")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    groups = df["cluster"].to_numpy()
    # Each side is handed the frame its own model declares. `struct` wants the
    # ViennaRNA columns, and giving it gbm's frame would silently compare the
    # two models on identical input, which is the one thing this run is for.
    frames = {name: frame_for_model(df, name) for name in {args.a, args.b}}

    diffs: list[float] = []
    print(f"paired: {args.b} minus {args.a}, {args.splits} folds x {args.seeds} seed(s)\n")
    for i in range(args.seeds):
        seed = SEED + i
        fa, pa = fold_scores(frames[args.a], y, groups, make(args.a, seed), args.splits)
        bkw = ({} if args.b_actives_weight is None
               else {"actives_weight": args.b_actives_weight})
        fb, pb = fold_scores(frames[args.b], y, groups,
                             make(args.b, seed, **bkw), args.splits)
        d = [b - a for a, b in zip(fa, fb)]
        diffs.extend(d)
        print(f"seed {seed}   pooled {args.a} {pa.total:.2f} -> {args.b} {pb.total:.2f}"
              f"  ({pb.total - pa.total:+.2f})")
        print("   per fold " + "  ".join(f"{v:+.2f}" for v in d))

    n = len(diffs)
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else float("nan")
    se = sd / (n ** 0.5) if n > 1 else float("nan")
    wins = sum(v > 0 for v in diffs)
    print(f"\nmean difference  {mean:+.3f}  +/- {se:.3f} (standard error, n={n})")
    print(f"spread of differences  sd {sd:.3f}   "
          f"(the unpaired fold-to-fold sd is about 0.71 -- not the right yardstick here)")
    print(f"positive in {wins}/{n} comparisons")
    verdict = ("real" if abs(mean) > 2 * se else "not distinguishable from zero")
    print(f"verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
