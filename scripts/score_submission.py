"""Score a finished submission file against a truth file, joining on `guid`.

Exists so the join is written down once, correctly. Matching two differently
sorted frames by position keeps the right shape and the right columns and
scores near zero, and nothing raises -- so every join here is by guid, and a
guid present on one side only is an error rather than a silently dropped row.

    python scripts/score_submission.py submission_Team.csv truth.csv
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from ires.data import CELLS
from ires.scoring import score


def _log2_by_guid(df: pd.DataFrame, label: str) -> dict[str, pd.Series]:
    if "guid" not in df.columns:
        raise SystemExit(f"{label}: no guid column")
    if df["guid"].duplicated().any():
        raise SystemExit(f"{label}: duplicate guids, the join would be ambiguous")
    out = {}
    for c in CELLS:
        col = f"log2_{c}" if f"log2_{c}" in df.columns else f"rel_{c}"
        if col not in df.columns:
            raise SystemExit(f"{label}: neither log2_{c} nor rel_{c} is present")
        v = pd.to_numeric(df[col], errors="coerce").astype(float)
        if col.startswith("rel_"):
            # A non-positive or non-finite ratio has no log2. It becomes NaN and
            # is dropped from that cell type's metrics -- never -inf, which would
            # poison every mean it enters.
            v = v.where(np.isfinite(v) & (v > 0))
            v = np.log2(v)
        out[c] = pd.Series(np.asarray(v, float), index=df["guid"].to_numpy())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("truth")
    ap.add_argument("--sep-truth", default=None, help="defaults to tab for .tsv")
    args = ap.parse_args()

    sub = pd.read_csv(args.submission, dtype={"guid": str})
    sep = args.sep_truth or ("\t" if args.truth.endswith((".tsv", ".tab")) else ",")
    truth = pd.read_csv(args.truth, sep=sep, dtype={"guid": str})

    p, t = _log2_by_guid(sub, "submission"), _log2_by_guid(truth, "truth")
    guids = t[CELLS[0]].index
    missing = set(guids) - set(p[CELLS[0]].index)
    extra = set(p[CELLS[0]].index) - set(guids)
    if missing:
        raise SystemExit(f"submission is missing {len(missing)} guids, "
                         f"e.g. {sorted(missing)[:3]}")
    if extra:
        raise SystemExit(f"submission has {len(extra)} guids that are not in the "
                         f"truth file, e.g. {sorted(extra)[:3]}")

    y_true = {c: t[c].loc[guids].to_numpy() for c in CELLS}
    y_pred = {c: p[c].reindex(guids).to_numpy() for c in CELLS}

    # score() masks a row where either side is NaN, which is right for a missing
    # *measurement* (88 training rows have no hepa) and wrong for a missing
    # *prediction*: that would quietly shrink the denominator and hide the bug.
    # Ground truth may be incomplete here; our predictions may not.
    for c in CELLS:
        bad = int((~np.isfinite(y_pred[c])).sum())
        if bad:
            raise SystemExit(f"{bad} of {len(guids)} predictions for {c} are "
                             f"missing or non-positive; every benchmark row "
                             f"must carry a usable prediction")
    s = score(y_true, y_pred, r_hi="leaflet")
    print(f"joined {len(guids)} rows on guid")
    print(f"official constants: {s}")
    print(f"fold-recomputed R_hi: {score(y_true, y_pred, r_hi='fold')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
