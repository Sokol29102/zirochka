"""Honest grouped-CV score of a configuration, with the raw metrics behind it.

    python scripts/evaluate.py <train.tsv>                      # gbm
    python scripts/evaluate.py <train.tsv> --model cnn
    python scripts/evaluate.py <train.tsv> --delta-weight 0.5   # gbm only

This is the loop to work in: it measures and writes nothing. `scripts/train.py`
runs the same cross-validation but prints only the points, and exists to freeze
a model for submission day.

Points are clipped into [0, 1] per block before scaling, so they go flat exactly
where the work is: S3 reads 0.00 whether the RMSE is 2.07 or 0.70. The per-cell
detail lines below the score are what shows movement while a block is still shut.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ires.calibrate import (apply_calibration, fit_calibration,
                            fit_single_cell_calibration)
from ires.cv import cv_report
from ires.data import CELLS, load_train
from ires.features import frame_for_model
from ires.models import MODELS, build
from ires.scoring import BONUS_POINTS, LEAFLET_KAPPA, score
from ires.seed import set_global_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--model", default="gbm", choices=MODELS)
    ap.add_argument("--delta-weight", type=float, default=None,
                    help="gbm only; default is the configured 0.6")
    ap.add_argument("--actives-weight", type=float, default=None,
                    help="gbm only; default is the configured 0.4")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--only-cell", choices=CELLS, default=None,
                    help="bonus task: fit and score one cell type only (9 points, "
                         "no S4). The other cell types' labels never reach the model.")
    ap.add_argument("--out", default=None, help="write the OOF predictions here (.npz)")
    args = ap.parse_args()

    if args.model != "gbm" and (args.delta_weight is not None
                                or args.actives_weight is not None):
        ap.error("--delta-weight and --actives-weight apply to --model gbm only")
    if args.only_cell and args.model != "gbm":
        # Only `gbm` takes `cells`. Any other model is handed a y dict with one
        # key and raises KeyError deep inside its fit -- a bad error to read at
        # 11:00 on submission day.
        ap.error(f"--only-cell needs a model that can be restricted to one cell "
                 f"type; {args.model!r} cannot. Use --model gbm.")

    seed = set_global_seed()
    cells = (args.only_cell,) if args.only_cell else CELLS
    # The bonus pays 3/3/3 for one cell type, not the main task's 7/6/5.
    points = BONUS_POINTS if args.only_cell else None
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in cells}

    t0 = time.time()
    X = frame_for_model(df, args.model)
    kind = "sequences" if list(X.columns) == ["sequence"] else f"{X.shape[1]} feature columns"
    print(f"model={args.model}  seed={seed}  folds={args.splits}  "
          f"input: {kind} for {len(X)} rows ({time.time() - t0:.1f}s)", flush=True)

    overrides = {k: v for k, v in (("delta_weight", args.delta_weight),
                                   ("actives_weight", args.actives_weight))
                 if v is not None}
    if args.only_cell and args.model == "gbm":
        overrides["cells"] = cells
    factory = build(args.model, **overrides)
    if overrides:
        print("overrides: " + ", ".join(f"{k}={v}" for k, v in overrides.items()))
    if args.only_cell:
        print(f"BONUS MODE: {args.only_cell} only, 9 points on offer "
              f"(3 per block), S4 not scored")

    n = len(df)
    const = {c: np.full(n, LEAFLET_KAPPA[c]) for c in cells}
    print(f"constant kappa floor   {score(y, const, r_hi='fold', cells=cells, points=points)}")

    t0 = time.time()
    rep, oof, _ = cv_report(X, y, df["cluster"].to_numpy(), factory,
                            n_splits=args.splits, cells=cells, points=points)
    print(f"grouped CV   [{time.time() - t0:.0f}s]")
    print(rep)

    # `predict.py` always calibrates, so the raw number above is not the one the
    # submission is scored on. Reporting only the raw score understates S3 by
    # 1.19 points and makes every later comparison a comparison of the wrong
    # thing. Lambda is fitted on this same OOF, so this is mildly optimistic --
    # it is a one-parameter fit over 11 grid points, and the per-cell variant
    # buys +0.00, so there is little left here to overfit with.
    if args.only_cell:
        centers, lam = fit_single_cell_calibration(oof, y, args.only_cell)
    else:
        centers, lam = fit_calibration(oof, y)
    cal = score(y, apply_calibration(oof, centers, lam, cells), r_hi="fold",
                cells=cells, points=points)
    print(f"calibrated (as submitted)  {cal}   lambda={lam}")

    for k, v in rep.pooled.detail.items():
        print("   ", k, json.dumps({kk: round(vv, 4) for kk, vv in v.items()}))

    if args.out:
        np.savez(args.out, seed=seed, **{f"oof_{c}": oof[c] for c in cells})
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
