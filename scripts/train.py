"""Fit the final model on all training data and save it with its calibration.
    python scripts/train.py <train.tsv> --out models/final.pkl
"""
from __future__ import annotations

import argparse, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from ires.calibrate import fit_calibration
from ires.cv import oof_predictions, per_fold_scores
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.scoring import score
from ires.seed import SEED, set_global_seed

# Fitted, not hand-picked: see notes/blend-weights.md. The blend is linear in
# the three head families, so component-level OOF predictions let the weights be
# chosen against the real scorer. Nested inside every fold -- the training rows'
# components are themselves out of fold, and weights, lambda and centers are
# chosen on those alone -- the fitted weights beat the previous 0.6/0.4 by +0.20
# over three shuffled partitions, positive on all three, against an oracle
# ceiling of +0.30. That is inside the +-1.2 between-fold spread, so it is not a
# point to claim; what is solid is the direction. All fifteen folds wanted w_d
# in 0.3-0.4 and w_a in 0.1-0.3, i.e. both old constants were too high, and the
# modal pair scores +0.34 on the pooled OOF of all three partitions.
DELTA_WEIGHT = 0.35
ACTIVES_WEIGHT = 0.2
# Chosen, not fitted. `fit_calibration` searches lambda on the whole OOF with
# the labels in hand; choosing it inside the fold instead costs 0.17, because
# the grid moves it to 0.3 on about half the folds and 0.3 is slightly wrong.
# A constant is both honest and better, so the grid result is printed for
# comparison and then ignored.
LAMBDA = 0.25
# Both measured as paired per-partition gains over three shuffled grouped-CV
# partitions: rank targets +0.21, rank + huber deltas +0.28, positive on every
# partition.  Huber on its own is +0.01, i.e. nothing; it only helps on top of
# the rank transform.
RANK_TARGETS = True
DELTA_OBJECTIVE = "huber"
# Hepatocytes are a different estimation problem -- prevalence 0.560 against
# 0.123 / 0.178, target sd 1.10 against 2.71 / 2.81, no feature reaching
# |rho| 0.2, and a NEGATIVE correlation with the other two cell types. The
# organizers allow a different model per cell type, and two knobs were built for
# one; only the classifier survived. See experiments/sweep_hepa_blend.py.
#
# `hepa_delta_weight` gave hepa its own, lower reconciliation share. At the old
# hand weights it was worth +0.15. It is set to None -- off -- because
# DELTA_WEIGHT moving 0.6 -> 0.35 does the same thing for every cell type: both
# pull hepa's number away from a level averaged with the two cell types it
# correlates negatively with. On top of 0.35/0.2 the knob is worth -0.02 against
# the classifier alone, so it is a parameter for nothing. The two are
# substitutes and their gains were never additive.
HEPA_DELTA_WEIGHT = None
# The classifier is the part that survives the correction, because it works
# through a different channel: it is fitted on the SIGN of hepa's label, not on
# a blend weight. On top of 0.35/0.2 it is worth +0.07, positive on all three
# partitions ([0.08 0.07 0.07]) -- a consistent sign on a small number, which is
# why it stays, and a twentieth of the between-fold spread, which is why it is
# not a point to claim.
HEPA_CLASSIFIER_WEIGHT = 0.30


def build_model() -> IresModel:
    """The LightGBM-only arm. Unchanged, and reachable with --estimator lgbm.

    Kept bit-identical on purpose: this project's measurement protocol compares
    paired arms, and an "unchanged" arm that silently stopped being bit-identical
    would make every past number non-comparable.
    """
    return IresModel(DELTA_WEIGHT, ACTIVES_WEIGHT,
                     rank_targets=RANK_TARGETS, delta_objective=DELTA_OBJECTIVE,
                     hepa_delta_weight=HEPA_DELTA_WEIGHT,
                     hepa_classifier_weight=HEPA_CLASSIFIER_WEIGHT)


def build_hybrid():
    """The default arm: TabPFN's full architecture on mtubes and tcell,
    LightGBM on hepa. 39.923/75 against this baseline's 37.770 in grouped CV,
    +2.152, positive on every partition -- see notes/tabpfn.md and the audit in
    experiments/tabpfn/verify.py.

    Built with PriorLabs-TabPFN (Prior Labs License 1.1; see
    LICENSE-PriorLabs-TabPFN.txt).
    """
    from ires.tabpfn_model import HybridModel
    return HybridModel()


#: --estimator picks the arm. `lgbm` is the fallback and needs none of torch,
#: TabPFN or the checkpoint cache, so the LightGBM submission stays buildable on
#: a machine that has only requirements.txt installed.
ESTIMATORS = {"tabpfn-hybrid": build_hybrid, "tabpfn": None, "lgbm": build_model}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--out", default="models/final.pkl")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--estimator", choices=sorted(ESTIMATORS), default="tabpfn-hybrid",
                    help="tabpfn-hybrid (default, best measured): TabPFN on "
                         "mtubes+tcell and LightGBM on hepa. tabpfn: TabPFN on "
                         "all three. lgbm: the LightGBM-only fallback, which "
                         "needs no torch and no checkpoint.")
    args = ap.parse_args()
    if args.estimator == "tabpfn":
        from ires.tabpfn_model import TabPFNIresModel
        build = TabPFNIresModel
    else:
        build = ESTIMATORS[args.estimator]
    print(f"estimator: {args.estimator}")

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = featurize(df["sequence"])

    t0 = time.time()
    oof = oof_predictions(X, y, df["cluster"].to_numpy(),
                          build, args.splits)
    centers, grid_lam = fit_calibration(oof, y)
    lam = LAMBDA
    print(f"calibration: lambda={lam} (grid on the pooled OOF would take "
          f"{grid_lam}), centers=" +
          ", ".join(f"{c}={centers[c]:.3f}" for c in CELLS))
    from ires.calibrate import apply_calibration
    print("grouped CV, raw        ", score(y, oof))
    cal = apply_calibration(oof, centers, lam)
    print("grouped CV, calibrated ", score(y, cal))
    folds = per_fold_scores(y, df["cluster"].to_numpy(), cal, n_splits=args.splits)
    print(f"per-fold total          {folds.mean():.2f} +- {folds.std(ddof=1):.2f}  "
          f"{np.array2string(folds, precision=2)}")
    print("   a difference under about 1 point is inside this spread")

    model = build().fit(X, y, groups=df["cluster"].to_numpy())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump({"model": model, "centers": centers, "lambda": lam,
                     "seed": SEED, "feature_names": list(X.columns),
                     "estimator": args.estimator}, fh)
    print(f"wrote {out} ({time.time()-t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
