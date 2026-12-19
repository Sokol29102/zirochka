"""Train one model, score it with grouped CV, and optionally freeze it.

    python train.py <train.tsv>                       # gbm, the submission model
    python train.py <train.tsv> --model cnn           # CNN baseline
    python train.py <train.tsv> --model ridge         # NT embeddings + ridge
    python train.py <train.tsv> --out models/final.pkl

Scoring always uses fold-recomputed `R_hi`. The leaflet's `R_hi` cannot be
reproduced from the training split (see README), so scoring a local fold with
the leaflet constants reports a flat 0 on S3 and measures nothing.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from src.calibrate import apply_calibration, fit_calibration
from src.cv import oof_predictions
from src.data import CELLS, load_train
from src.features import featurize
from src.models import build, needs_sequences, MODELS
from src.scoring import score
from src.seed import SEED, set_global_seed


def build_frame(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """Tabular features for `gbm`; the raw sequences for the sequence models."""
    if needs_sequences(model):
        return df[["sequence"]].reset_index(drop=True)
    return featurize(df["sequence"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train", help="path to WinOmicsHack_YP_IRES_train.tsv")
    ap.add_argument("--model", default="gbm", choices=MODELS)
    ap.add_argument("--out", default=None,
                    help="write a frozen model here (default: score only)")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = build_frame(df, args.model)
    factory = build(args.model)

    t0 = time.time()
    oof = oof_predictions(X, y, df["cluster"].to_numpy(), factory, args.splits)
    centers, lam = fit_calibration(oof, y)
    print(f"model={args.model}  seed={SEED}  folds={args.splits}")
    print(f"calibration: lambda={lam}, centers=" +
          ", ".join(f"{c}={centers[c]:.3f}" for c in CELLS))
    print("grouped CV, raw        ", score(y, oof))
    print("grouped CV, calibrated ", score(y, apply_calibration(oof, centers, lam)))
    print(f"[{time.time() - t0:.0f}s]")

    if args.out:
        model = factory().fit(X, y)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump({"model": model, "centers": centers, "lambda": lam,
                         "seed": SEED, "model_name": args.model,
                         "feature_names": list(X.columns)}, fh)
        print(f"wrote {out} ({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
