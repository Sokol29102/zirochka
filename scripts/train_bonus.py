"""Bonus task: fit the single-cell-type specialist and save it with its calibration.

    python scripts/train_bonus.py <train.tsv> --cell hepa --out models/bonus_hepa.pkl

The organizers nominate the cell type, and they had not nominated one when this
was written, so `--cell all` builds all three. Nothing here touches the main
submission path: see bonus/single_cell.py for why the shipped model is not
already compliant and what this one removes.
"""
from __future__ import annotations

import argparse, pickle, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
from bonus.single_cell import SingleCellModel, bonus_points, mask_to_cell
from ires.calibrate import apply_calibration, fit_calibration
from ires.cv import oof_predictions
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.scoring import score
from ires.seed import SEED, set_global_seed


#: The three grouped-CV partitions the rest of the project reports over. The
#: unseeded one is kept for continuity and is the one that does not reproduce
#: across machines (README, "Reproducibility"), which is exactly why a headline
#: here is the mean of three and never partition None alone.
PARTITIONS = (None, 101, 202)


def run_one(cell: str, X, y, clusters, splits: int, out_dir: Path) -> dict:
    print(f"\n=== {cell} ===")
    t0 = time.time()
    build = lambda: SingleCellModel(cell)  # noqa: E731

    # The other two cell types are masked to NaN from here on, so every number
    # below -- the OOF predictions, the calibration centre, the shrinkage and
    # the score -- is a function of this cell type's labels alone.
    y1 = mask_to_cell(y, cell)
    per_part = []
    for seed in PARTITIONS:
        oof = oof_predictions(X, y1, clusters, build, splits, seed=seed)
        with warnings.catch_warnings():
            # The masked cell types have no active rows; their centre is NaN
            # and is never used, because `score` skips a cell type with no
            # finite rows.
            warnings.simplefilter("ignore", RuntimeWarning)
            centers, lam = fit_calibration(oof, y1)
            cal = apply_calibration(oof, centers, lam)
            cal_s = score(y1, cal)
        b = bonus_points(cal_s.detail, cell)
        per_part.append((seed, centers, lam, cal_s, b))
        print(f"  partition {str(seed):>4s}: lambda={lam:<5} centre={centers[cell]:+.3f}  "
              f"S1 {b['s1']:.2f} S2 {b['s2']:.2f} S3 {b['s3']:.2f} = {b['total']:.2f}/9")

    b = {k: float(np.mean([p[4][k] for p in per_part]))
         for k in ("s1", "s2", "s3", "total")}
    b["sd"] = float(np.std([p[4]["total"] for p in per_part], ddof=1))
    print(f"  mean of three: S1 {b['s1']:.2f}/3  S2 {b['s2']:.2f}/3  "
          f"S3 {b['s3']:.2f}/3  = {b['total']:.2f}/9  (sd {b['sd']:.2f})")

    # The shipped artefact carries the seeded partition's calibration, not the
    # unseeded one's: partition 101 reproduces across machines and None does not.
    _, centers, lam, _, _ = per_part[1]
    print(f"  shipping calibration from partition 101: lambda={lam}, "
          f"centre={centers[cell]:.3f} (fitted on {cell}'s S3 alone)")
    model = SingleCellModel(cell).fit(X, y1, groups=clusters)
    print(f"  fitted on {model.n_train_} rows with a measured {cell} value, "
          f"{model.n_actives_} of them active")
    out = out_dir / f"bonus_{cell}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump({"model": model, "centers": centers, "lambda": lam,
                     "seed": SEED, "feature_names": list(X.columns),
                     "estimator": "lgbm-single-cell", "cell": cell}, fh)
    print(f"  wrote {out} ({time.time()-t0:.0f}s)")
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--cell", default="all", choices=["all", *CELLS],
                    help="the cell type the organizers nominate; 'all' builds three")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = featurize(df["sequence"])
    clusters = df["cluster"].to_numpy()

    cells = list(CELLS) if args.cell == "all" else [args.cell]
    print(f"single-cell-type specialists: {', '.join(cells)}  "
          f"(LightGBM, no delta heads, no shared calibration)")
    res = {c: run_one(c, X, y, clusters, args.splits, Path(args.out_dir)) for c in cells}

    print("\n=== bonus score per cell type, grouped CV, r_hi=fold ===")
    print(f"  {'cell':8s} {'S1/3':>6s} {'S2/3':>6s} {'S3/3':>6s} {'total/9':>8s}")
    for c, b in res.items():
        print(f"  {c:8s} {b['s1']:6.2f} {b['s2']:6.2f} {b['s3']:6.2f} {b['total']:8.2f}"
              f"   +- {b['sd']:.2f} over three partitions")
    print("\n  Only the cell type the organizers nominate is submitted; the other")
    print("  two are built because the nomination was unknown at training time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
