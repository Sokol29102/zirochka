"""Full metrics for every saved OOF file, side by side.

    PYTHONPATH=. python scripts/report.py <train.tsv>
    PYTHONPATH=. python scripts/report.py <train.tsv> --models gbm pooled

Reads `oof/*.npz` and writes nothing. No model is fitted, so the whole report
costs seconds: everything below is derived from predictions already on disk.

Why this exists. A run that prints one number hides the three things that
decide what to do next:

  * which block the number came from. S1/S2/S4 are rank blocks and S3 is an
    absolute one; a change can lift the total while making the absolute scale
    worse, and only the per-cell lines show it.
  * both `r_hi` conventions. `fold` recomputes the S3 threshold on the data
    being scored and is the only mode where S3 moves at all locally; `leaflet`
    uses the organizers' fixed constants and is what the submission is graded
    with. The gap is about one point, all of it in S3.
  * the fold-to-fold spread. A fold is ~337 rows against the benchmark's 430,
    so the spread here is the honest error bar on any single number. A model
    that gains 0.3 on the mean and 0.5 on the spread is a worse bet, and the
    per-fold table is where that shows up.

The last two sections are diagnostics rather than score:

  * rank inside the actives against `length` alone, per cell type. S2 and S3
    are computed on true actives only, so this is the comparison that says
    whether the feature matrix earns its place there.
  * error correlation between models, on actives. Two models with correlated
    errors cannot help each other in a blend however far apart their totals are.
"""
from __future__ import annotations

import argparse
import glob
import os
import warnings

import numpy as np
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.model_selection import GroupKFold

from ires.calibrate import apply_calibration, fit_calibration
from ires.data import CELLS, load_train
from ires.scoring import LEAFLET_KAPPA, score


def load_oof(paths: list[str]) -> dict[str, tuple[dict[str, np.ndarray], int | None]]:
    out = {}
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path)
        missing = [c for c in CELLS if f"oof_{c}" not in z]
        if missing:
            print(f"skipping {path}: no columns for {missing}")
            continue
        seed = int(z["seed"]) if "seed" in z else None
        out[name] = ({c: z[f"oof_{c}"] for c in CELLS}, seed)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--oof-dir", default="oof")
    ap.add_argument("--models", nargs="*", default=None,
                    help="OOF names to report; default is every file in --oof-dir")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    df = load_train(args.train)
    n = len(df)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    groups = df["cluster"].to_numpy()

    # GroupKFold has no random state, so this reproduces the same folds every
    # model's OOF was written under -- that is what makes the files comparable.
    fold_id = np.zeros(n, int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=args.splits).split(df, groups=groups)):
        fold_id[te] = k

    if args.models:
        paths = [os.path.join(args.oof_dir, f"{m}.npz") for m in args.models]
        absent = [p for p in paths if not os.path.exists(p)]
        if absent:
            ap.error(f"no such OOF file(s): {absent}")
    else:
        paths = sorted(glob.glob(os.path.join(args.oof_dir, "*.npz")))
    loaded = load_oof(paths)
    if not loaded:
        ap.error(f"no usable OOF files in {args.oof_dir}")

    print(f"rows {n}   fold sizes {[int((fold_id == k).sum()) for k in range(args.splits)]}")
    print("actives per cell: " + "  ".join(
        f"{c}={int(np.nansum(y[c] > 0))}" for c in CELLS))
    print()

    # Every Spearman against a constant predictor is undefined, which is the
    # point of the baseline rather than a problem with it: scipy's warning here
    # would be eight lines of noise above the first real number.
    const = {c: np.full(n, LEAFLET_KAPPA[c]) for c in CELLS}
    print("=== BASELINE: constant kappa ===")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        print(f"  r_hi=fold     {score(y, const, r_hi='fold')}")
        print(f"  r_hi=leaflet  {score(y, const, r_hi='leaflet')}")
    print()

    # Calibrate once per model and reuse: `predict.py` always calibrates, so the
    # calibrated numbers are the ones the submission is scored on.
    rows = []
    for name, (oof, seed) in loaded.items():
        centers, lam = fit_calibration(oof, y)
        cal = apply_calibration(oof, centers, lam)
        rows.append((name, seed, lam, cal,
                     score(y, oof, r_hi="fold"),
                     score(y, cal, r_hi="fold"),
                     score(y, cal, r_hi="leaflet")))

    print("=== HEADLINE ===")
    print(f"{'model':9} {'seed':>9} {'lambda':>7} {'raw/fold':>9} "
          f"{'cal/fold':>9} {'cal/leaflet':>12}")
    for name, seed, lam, _, raw_f, cal_f, cal_l in rows:
        print(f"{name:9} {str(seed):>9} {lam:7.2f} {raw_f.total:9.2f} "
              f"{cal_f.total:9.2f} {cal_l.total:12.2f}")
    print()

    print("=== BLOCKS (calibrated, r_hi=fold) ===")
    print(f"{'model':9} {'S1/21':>7} {'S2/18':>7} {'S3/15':>7} {'S4/21':>7} "
          f"{'total':>7} {'S3 leaflet':>12}")
    for name, _, _, _, _, cal_f, cal_l in rows:
        print(f"{name:9} {cal_f.s1:7.2f} {cal_f.s2:7.2f} {cal_f.s3:7.2f} "
              f"{cal_f.s4:7.2f} {cal_f.total:7.2f} {cal_l.s3:12.2f}")
    print()

    print("=== PER CELL (calibrated) ===")
    for name, _, _, _, _, cal_f, cal_l in rows:
        print(f"-- {name}")
        for c in CELLS:
            d, dl = cal_f.detail[c], cal_l.detail[c]
            print(f"   {c:7} n={d['n']:5d} pi={d['pi']:.3f}  auprc={d['auprc']:.3f}  "
                  f"rho_act={d['rho_active']:+.3f}  rmse={d['rmse']:.3f}  "
                  f"r_hi fold={d['r_hi']:.3f} leaflet={dl['r_hi']:.3f}  "
                  f"S1={d['s1']:.2f} S2={d['s2']:.2f} S3={d['s3']:.2f}/{dl['s3']:.2f}")
        for key, v in cal_f.detail.items():
            if key.startswith("delta_"):
                print(f"   {key:22} rho={v['rho']:+.3f}  n={v['n']}")
    print()

    print("=== PER FOLD (calibrated total, r_hi=fold) ===")
    print(f"{'model':9} " + "".join(f"{'f' + str(k):>8}" for k in range(args.splits))
          + f"{'mean':>8}{'sd':>7}")
    for name, _, _, cal, _, _, _ in rows:
        totals = []
        for k in range(args.splits):
            m = fold_id == k
            totals.append(score({c: y[c][m] for c in CELLS},
                                {c: cal[c][m] for c in CELLS}, r_hi="fold").total)
        print(f"{name:9} " + "".join(f"{t:8.2f}" for t in totals)
              + f"{np.mean(totals):8.2f}{np.std(totals):7.2f}")
    print()

    # S2 and S3 live on the true actives, and there the feature matrix has to
    # beat one column. Where it does not, the 107 features are carrying nothing.
    print("=== RANK INSIDE ACTIVES (Spearman on true actives, vs length alone) ===")
    length = df["sequence"].str.len().to_numpy(float)
    names = list(loaded)
    print(f"{'cell':9}{'n_act':>7}{'length':>9} " + "".join(f"{x:>9}" for x in names))
    for c in CELLS:
        a = np.isfinite(y[c]) & (y[c] > 0)
        base = spearmanr(y[c][a], length[a]).statistic
        cols = "".join(
            f"{spearmanr(y[c][a], loaded[x][0][c][a]).statistic:+9.3f}" for x in names)
        print(f"{c:9}{int(a.sum()):7d}{base:+9.3f} " + cols)
    print()

    print("=== ERROR CORRELATION on actives (1.00 = no blend can help) ===")
    for c in CELLS:
        a = np.isfinite(y[c]) & (y[c] > 0)
        err = {x: loaded[x][0][c][a] - y[c][a] for x in names}
        print(f"-- {c}")
        print(f"   {'':9}" + "".join(f"{x:>8}" for x in names))
        for x in names:
            print(f"   {x:9}" + "".join(
                f"{np.corrcoef(err[x], err[z])[0, 1]:+8.2f}" for z in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
