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

DELTA_WEIGHT = 0.6
ACTIVES_WEIGHT = 0.4
# Both measured as paired per-partition gains over three shuffled grouped-CV
# partitions: rank targets +0.21, rank + huber deltas +0.28, positive on every
# partition.  Huber on its own is +0.01, i.e. nothing; it only helps on top of
# the rank transform.
RANK_TARGETS = True
DELTA_OBJECTIVE = "huber"
# Hepatocytes get their own two knobs; see experiments/sweep_hepa.py for why
# hepa is a different estimation problem and what else was tried and rejected.
# Paired over the same three partitions: +0.30, positive on all three, with S4
# giving back 0.02 of it.
HEPA_DELTA_WEIGHT = 0.30
HEPA_CLASSIFIER_WEIGHT = 0.30


def build_model() -> IresModel:
    return IresModel(DELTA_WEIGHT, ACTIVES_WEIGHT,
                     rank_targets=RANK_TARGETS, delta_objective=DELTA_OBJECTIVE,
                     hepa_delta_weight=HEPA_DELTA_WEIGHT,
                     hepa_classifier_weight=HEPA_CLASSIFIER_WEIGHT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--out", default="models/final.pkl")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = featurize(df["sequence"])

    t0 = time.time()
    oof = oof_predictions(X, y, df["cluster"].to_numpy(),
                          build_model, args.splits)
    centers, lam = fit_calibration(oof, y)
    print(f"calibration: lambda={lam}, centers=" +
          ", ".join(f"{c}={centers[c]:.3f}" for c in CELLS))
    from ires.calibrate import apply_calibration
    print("grouped CV, raw        ", score(y, oof))
    cal = apply_calibration(oof, centers, lam)
    print("grouped CV, calibrated ", score(y, cal))
    folds = per_fold_scores(y, df["cluster"].to_numpy(), cal, n_splits=args.splits)
    print(f"per-fold total          {folds.mean():.2f} +- {folds.std(ddof=1):.2f}  "
          f"{np.array2string(folds, precision=2)}")
    print("   a difference under about 1 point is inside this spread")

    model = build_model().fit(X, y, groups=df["cluster"].to_numpy())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump({"model": model, "centers": centers, "lambda": lam,
                     "seed": SEED, "feature_names": list(X.columns)}, fh)
    print(f"wrote {out} ({time.time()-t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
