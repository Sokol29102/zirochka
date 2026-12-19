"""Honest grouped-CV score of a configuration. Run:
    python scripts/evaluate.py <train.tsv> [--delta-weight 0.5]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.models.gbm import IresModel
from ires.cv import cv_report
from ires.scoring import LEAFLET_KAPPA, score
from ires.seed import set_global_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--delta-weight", type=float, default=0.6)
    ap.add_argument("--actives-weight", type=float, default=0.4)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seed = set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}

    t0 = time.time()
    X = featurize(df["sequence"])
    print(f"features: {X.shape[1]} columns for {len(X)} sequences "
          f"({time.time()-t0:.1f}s)", flush=True)

    n = len(df)
    const = {c: np.full(n, LEAFLET_KAPPA[c]) for c in CELLS}
    print(f"constant kappa floor   {score(y, const, r_hi='fold')}")

    t0 = time.time()
    rep, oof, _ = cv_report(X, y, df["cluster"].to_numpy(),
                            lambda: IresModel(args.delta_weight, args.actives_weight),
                            n_splits=args.splits)
    s = rep.pooled
    print(f"grouped CV (dw={args.delta_weight}, aw={args.actives_weight})   [{time.time()-t0:.0f}s]")
    print(rep)
    for k, v in s.detail.items():
        print("   ", k, json.dumps({kk: round(vv, 4) for kk, vv in v.items()}))

    if args.out:
        np.savez(args.out, seed=seed, **{f"oof_{c}": oof[c] for c in CELLS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
