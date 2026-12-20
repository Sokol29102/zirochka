"""Bonus task: frozen inference for the single-cell-type specialist.

    python scripts/predict_bonus.py --model models/bonus_hepa.pkl \
        --template Submission/submission_template.csv --out submission_bonus_hepa.csv

A COLUMN SHAPE WE COULD NOT DETERMINE
-------------------------------------
The scoring leaflet specifies one submission format: one CSV row per benchmark
sequence with `guid`, `sequence`, `rel_mtubes`, `rel_tcell`, `rel_hepa`, as
ratios rather than logarithms, every value finite and strictly positive. The
bonus says to submit "the same deliverables", and neither document says what a
single-cell-type entry does with the two columns it was not trained for.

The row shape is therefore not in doubt and is produced exactly as specified.
For the two unscored columns we had to choose, and we chose the one option that
cannot be mistaken for a prediction while still satisfying the leaflet's own
"finite and strictly positive" requirement: kappa_c, the constant predictor the
leaflet defines as the floor a submission must beat to score anything on block
3. Blank cells would have been the honest alternative and are available with
`--fill blank`, but they risk failing a parser that reads every column.

Whichever is used, the specialist's number appears in its own column only, and
no value in the other two columns is a prediction of this model.
"""
from __future__ import annotations

import argparse, pickle, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from ires.calibrate import apply_calibration, to_ratio
from ires.data import CELLS, SUBMISSION_COLS
from ires.features import featurize
from ires.scoring import LEAFLET_KAPPA
from ires.seed import set_global_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fill", choices=["kappa", "blank"], default="kappa",
                    help="what goes in the two columns this model was not "
                         "trained for; see the module docstring")
    args = ap.parse_args()

    set_global_seed()
    t0 = time.time()
    with open(args.model, "rb") as fh:
        art = pickle.load(fh)
    cell = art.get("cell")
    if cell not in CELLS:
        raise SystemExit(f"{args.model} is not a single-cell-type specialist "
                         f"(cell={cell!r}); use scripts/predict.py for the main model")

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

    # Same rule as scripts/predict.py: built from the template frame itself, so
    # guid, sequence and prediction cannot drift apart.
    out = df[["guid", "sequence"]].copy()
    for c in CELLS:
        if c == cell:
            values = np.asarray(ratios[c], float)
            if len(values) != len(out):
                raise SystemExit(f"internal error: {len(values)} predictions "
                                 f"for {len(out)} rows")
            if not np.all(np.isfinite(values)) or not np.all(values > 0):
                raise SystemExit("predictions must be finite and strictly positive")
            out[f"rel_{c}"] = values
        elif args.fill == "kappa":
            out[f"rel_{c}"] = float(2.0 ** LEAFLET_KAPPA[c])
        else:
            out[f"rel_{c}"] = ""
    out = out[list(SUBMISSION_COLS)]
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} rows in {time.time()-t0:.1f}s")
    print(f"  rel_{cell} is the specialist's prediction; the other two columns "
          f"are {'kappa_c, the leaflet constant' if args.fill == 'kappa' else 'blank'}, "
          f"not predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
