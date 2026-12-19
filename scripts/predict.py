"""Frozen inference. Takes a submission-formatted CSV without predictions and
writes the complete submission. Works on any number of rows: the local template
has 270, the scoring leaflet states the benchmark is 430.

    python scripts/predict.py --model models/final.pkl \
        --template Submission/submission_template.csv --out submission_Team.csv
"""
from __future__ import annotations

import argparse, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from ires.calibrate import apply_calibration, to_ratio
from ires.data import CELLS, SUBMISSION_COLS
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

    df = pd.read_csv(args.template, dtype=str).fillna("")
    if list(df.columns) != list(SUBMISSION_COLS):
        raise SystemExit(f"template columns are {list(df.columns)}, "
                         f"expected {list(SUBMISSION_COLS)}")
    df = df[df["sequence"].str.strip() != ""].reset_index(drop=True)
    if df.empty:
        raise SystemExit("template has no sequences to predict on")
    if df["guid"].duplicated().any():
        raise SystemExit("template has duplicate guids; a join by guid would be ambiguous")

    X = featurize(df["sequence"])
    X = X[art["feature_names"]]
    log2 = art["model"].predict(X)
    log2 = apply_calibration(log2, art["centers"], art["lambda"])
    ratios = to_ratio(log2)

    # Built row-by-row from the template frame itself, so guid, sequence and
    # prediction can never drift apart. Nothing in this pipeline joins two
    # frames by position: a differently sorted file would keep the right shape
    # and the right columns and score near zero, with no error anywhere.
    out = df[["guid", "sequence"]].copy()
    for c in CELLS:
        values = np.asarray(ratios[c], float)
        if len(values) != len(out):
            raise SystemExit(f"internal error: {len(values)} predictions for {len(out)} rows")
        out[f"rel_{c}"] = values
    out = out[list(SUBMISSION_COLS)]
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} rows in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
