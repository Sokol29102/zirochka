"""Score a submission CSV against a labelled file. Model-agnostic: it reads two
files and knows nothing about how either was produced.

    python scripts/score.py submission_zirochka.csv --truth data/train.tsv
    python scripts/score.py sub.csv --truth truth.csv --cells hepa     # bonus model
    python scripts/score.py sub.csv --truth truth.csv --r-hi leaflet --json out.json

Rows are joined on `guid`, never on row order. `--r-hi fold` (the default)
recomputes R_hi on the scored actives; `--r-hi leaflet` uses the official
constants, which on any local split reports a flat 0 on S3 -- see README.
"""
from __future__ import annotations

import argparse
import json
import sys

from ires.data import CELLS
from ires.scoring import score_submission


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", help="submission CSV: guid,sequence,rel_*")
    ap.add_argument("--truth", required=True,
                    help="labelled CSV or the training TSV")
    ap.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS),
                    help="cell types to score (default: all three)")
    ap.add_argument("--r-hi", default="fold", choices=["fold", "leaflet"])
    ap.add_argument("--log2", action="store_true",
                    help="truth holds log2_* rather than rel_* columns")
    ap.add_argument("--json", default=None, help="also write the full breakdown here")
    args = ap.parse_args()

    result = score_submission(args.submission, args.truth, cells=tuple(args.cells),
                              r_hi=args.r_hi, ratios=not args.log2)

    join = result.detail.get("join", {})
    print(f"scored {join.get('matched', 0)} rows on guid "
          f"({join.get('truth_only', 0)} truth-only, {join.get('pred_only', 0)} pred-only)")
    print(f"cells: {', '.join(result.cells)}   R_hi: {args.r_hi}")
    print(result)
    for cell in result.cells:
        d = result.detail.get(cell)
        if d:
            print(f"  {cell:7s} n={d['n']:4d} pi={d['pi']:.3f} auprc={d['auprc']:.3f} "
                  f"rho={d['rho_active']:.3f} rmse={d['rmse']:.3f} R_hi={d['r_hi']:.3f}")

    if join.get("pred_only"):
        print(f"\nWARNING: {join['pred_only']} predicted rows had no truth row and were "
              f"not scored", file=sys.stderr)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result.as_dict(), fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
