"""Frozen inference. Takes a submission-formatted CSV without predictions and
writes the complete submission. Works on any number of rows: the local template
has 270, the scoring leaflet states the benchmark is 430.

    python scripts/predict.py --model models/final.pkl \
        --template Submission/submission_template.csv --out submission_Team.csv

A model frozen with `train.py --only-cell hepa` is a bonus specialist: it can
only fill its own column. The submission format has three, and the validator
rejects a missing one, so the other two are written as the constant kappa_c --
the leaflet's own floor, which scores exactly zero on every block. A column of
identical numbers is also unmistakable at a glance, so this file can never be
mistaken for the main submission.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path


import pandas as pd
from ires.calibrate import apply_calibration, to_ratio
from ires.data import CELLS, SUBMISSION_COLS
from ires.scoring import LEAFLET_KAPPA
from ires.features import featurize
from ires.seed import set_global_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    set_global_seed()
    t0 = time.time()
    with open(args.model, "rb") as fh:
        art = pickle.load(fh)

    cells = tuple(art.get("cells") or CELLS)
    only = art.get("only_cell")

    df = pd.read_csv(args.template, dtype=str).fillna("")
    if list(df.columns) != list(SUBMISSION_COLS):
        raise SystemExit(f"template columns are {list(df.columns)}, "
                         f"expected {list(SUBMISSION_COLS)}")
    df = df[df["sequence"].str.strip() != ""]
    if df.empty:
        raise SystemExit("template has no sequences to predict on")

    X = featurize(df["sequence"])
    X = X[art["feature_names"]]
    log2 = art["model"].predict(X)
    log2 = apply_calibration(log2, art["centers"], art["lambda"], cells)
    ratios = to_ratio(log2)

    out = df[["guid", "sequence"]].copy()
    for c in CELLS:
        out[f"rel_{c}"] = ratios[c] if c in ratios else 2.0 ** LEAFLET_KAPPA[c]
    if only:
        filler = [c for c in CELLS if c != only]
        print(f"BONUS submission: {only} predicted; "
              f"{', '.join(filler)} written as the constant kappa (scores zero)")
    out = out[list(SUBMISSION_COLS)]
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} rows in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
