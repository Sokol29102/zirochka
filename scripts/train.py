"""Train one model, score it with grouped CV, and optionally freeze it.

    python scripts/train.py <train.tsv>                       # gbm, the submission model
    python scripts/train.py <train.tsv> --model cnn           # CNN baseline
    python scripts/train.py <train.tsv> --model ridge         # NT embeddings + ridge
    python scripts/train.py <train.tsv> --out models/final.pkl

Scoring always uses fold-recomputed `R_hi`. The leaflet's `R_hi` cannot be
reproduced from the training split (see README), so scoring a local fold with
the leaflet constants reports a flat 0 on S3 and measures nothing.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path



from ires.calibrate import (apply_calibration, fit_calibration,
                            fit_single_cell_calibration)
from ires.cv import oof_predictions
from ires.data import CELLS, load_train
from ires.features import frame_for_model
from ires.models import MODELS, build
from ires.scoring import BONUS_POINTS, score
from ires.seed import SEED, set_global_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train", help="path to WinOmicsHack_YP_IRES_train.tsv")
    ap.add_argument("--model", default="gbm", choices=MODELS)
    ap.add_argument("--out", default=None,
                    help="write a frozen model here (default: score only)")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--only-cell", choices=CELLS, default=None,
                    help="bonus task: freeze a specialist for one cell type. Only "
                         "that cell type's labels are used for training.")
    args = ap.parse_args()

    if args.only_cell and args.model != "gbm":
        # Only `gbm` takes `cells`. Any other model is handed a y dict with one
        # key and raises KeyError deep inside its fit -- a bad error to read at
        # 11:00 on submission day.
        ap.error(f"--only-cell needs a model that can be restricted to one cell "
                 f"type; {args.model!r} cannot. Use --model gbm.")

    set_global_seed()
    cells = (args.only_cell,) if args.only_cell else CELLS
    # The bonus pays 3/3/3 for one cell type, not the main task's 7/6/5.
    points = BONUS_POINTS if args.only_cell else None
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in cells}
    X = frame_for_model(df, args.model)
    factory = build(args.model, cells=cells) if args.only_cell and args.model == "gbm" \
        else build(args.model)

    t0 = time.time()
    oof = oof_predictions(X, y, df["cluster"].to_numpy(), factory, args.splits, cells=cells)
    if args.only_cell:
        centers, lam = fit_single_cell_calibration(oof, y, args.only_cell)
    else:
        centers, lam = fit_calibration(oof, y)
    print(f"model={args.model}  seed={SEED}  folds={args.splits}"
          + (f"  BONUS: {args.only_cell} only" if args.only_cell else ""))
    print(f"calibration: lambda={lam}, centers=" +
          ", ".join(f"{c}={centers[c]:.3f}" for c in cells))
    print("grouped CV, raw        ", score(y, oof, cells=cells, points=points))
    print("grouped CV, calibrated ",
          score(y, apply_calibration(oof, centers, lam, cells),
                cells=cells, points=points))
    print(f"[{time.time() - t0:.0f}s]")

    if args.out:
        model = factory().fit(X, y)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump({"model": model, "centers": centers, "lambda": lam,
                         "seed": SEED, "model_name": args.model,
                         "cells": list(cells), "only_cell": args.only_cell,
                         "feature_names": list(X.columns)}, fh)
        print(f"wrote {out} ({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
