"""Reject anything the scorer would reject, before we submit it."""
from __future__ import annotations

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from ires.data import REL_COLS, SUBMISSION_COLS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--template", default=None,
                    help="check guids and sequences are carried over unchanged")
    args = ap.parse_args()

    errors: list[str] = []
    df = pd.read_csv(args.submission, dtype={"guid": str, "sequence": str})
    if list(df.columns) != list(SUBMISSION_COLS):
        errors.append(f"columns are {list(df.columns)}, expected {list(SUBMISSION_COLS)}")
        print("\n".join(f"ERROR {e}" for e in errors), file=sys.stderr)
        return 1

    if df["guid"].isna().any() or (df["guid"].str.strip() == "").any():
        errors.append("empty guid")
    if df["guid"].duplicated().any():
        dups = df.loc[df["guid"].duplicated(), "guid"].tolist()[:5]
        errors.append(f"duplicate guids, e.g. {dups}")
    bad_seq = df["sequence"].fillna("").str.upper().str.strip("ACGTUN") != ""
    if bad_seq.any():
        errors.append(f"{int(bad_seq.sum())} sequences contain characters outside ACGTUN")

    for col in REL_COLS:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        if np.isnan(v).any():
            errors.append(f"{col}: {int(np.isnan(v).sum())} non-numeric or empty values")
        finite = v[np.isfinite(v)]
        if finite.size and (finite <= 0).any():
            errors.append(f"{col}: {int((finite <= 0).sum())} values are not strictly positive")
        if np.isinf(v).any():
            errors.append(f"{col}: {int(np.isinf(v).sum())} infinite values")

    if args.template:
        t = pd.read_csv(args.template, dtype=str).fillna("")
        t = t[t["sequence"].str.strip() != ""]
        if len(t) != len(df):
            errors.append(f"row count {len(df)} does not match template's {len(t)}")
        missing = set(t["guid"]) - set(df["guid"])
        extra = set(df["guid"]) - set(t["guid"])
        if missing:
            errors.append(f"{len(missing)} template guids are absent, e.g. {sorted(missing)[:3]}")
        if extra:
            errors.append(f"{len(extra)} guids are not in the template, e.g. {sorted(extra)[:3]}")
        if not missing and not extra:
            # Same set of guids. Order is a separate question: a scorer that
            # joins by guid does not care, but one that matches by position
            # would score a reordered file near zero without raising anything,
            # so we refuse to ship a file whose order differs from the template.
            if not (t["guid"].to_numpy() == df["guid"].to_numpy()).all():
                errors.append("guids are in a different order from the template")
            else:
                seq_t = t.set_index("guid")["sequence"].str.upper()
                seq_d = df.set_index("guid")["sequence"].fillna("").str.upper()
                changed = (seq_t != seq_d.reindex(seq_t.index)).sum()
                if changed:
                    errors.append(f"{int(changed)} sequences were altered relative to the template")

    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    if errors:
        print(f"\nFAILED: {len(errors)} error(s)", file=sys.stderr)
        return 1
    print(f"OK: {args.submission}, {len(df)} rows, all predictions finite and positive")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
