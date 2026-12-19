"""A separate model for hepatocytes, which the organizers allow explicitly.

Hepatocytes are a different estimation problem from the other two cell types:

    prevalence 0.560 against 0.123 / 0.178   -- balanced, not rare-event
    target sd  1.10  against 2.71  / 2.81    -- a much tighter target
    no feature reaches |rho| 0.2             -- almost no univariate signal
    correlation with the other two is NEGATIVE (-0.357 / -0.378)
    no length threshold, and the Yn-Xm-AUG motif does not apply

Three things were tried, in this order, each as a paired comparison over the
same three shuffled partitions.

1. Less capacity for hepa's head. The reasoning was that with that little
   signal, capacity has little real structure to find and fits noise instead.
   It is wrong, and not marginally: num_leaves 15, num_leaves 7, and
   num_leaves 31 with reg_lambda 20 lose 0.27, 0.35 and 0.15 points of total,
   monotone in the amount of regularisation and negative on every partition.
   Hepa's signal is in interactions, not in main effects. Not re-run here; see
   the README.

2. `hepa_delta_weight` -- hepa's own reconciliation share. The reconciliation
   keeps (1 - delta_weight) of a cell type's own head and folds the rest into a
   level shared with the other two. At the shared 0.6, a hepa-specific head is
   diluted twice before it reaches the submission, and the cell type it is
   being averaged with is the one it correlates NEGATIVELY with. Two of the
   three delta pairs contain hepa, so lowering it can cost S4: that is the
   number to watch.

3. `hepa_classifier_weight` -- a classifier for "active in hepa", fitted on the
   sign, its standardised logit added to hepa's prediction. At prevalence 0.560
   the detection block is a balanced classification problem, and a regressor
   minimising squared error on a target of sd 1.10 is simply the wrong
   estimator for it. Every block reads the same one number, so this cannot buy
   S1 without moving S2 and S3 too; the breakdown is printed.

Usage: python experiments/sweep_hepa.py <train.tsv>
"""
from __future__ import annotations

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from ires.calibrate import apply_calibration, fit_calibration
from ires.cv import oof_predictions
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.scoring import score
from ires.seed import SEED, set_global_seed

# Three *shuffled* grouped-CV partitions (`group_folds(..., seed=...)`), averaged.
# This is not the same number as the unshuffled `GroupKFold` partition the README
# quotes for the headline score: on an identical configuration the shuffled mean
# runs about half a point above it, because GroupKFold's fixed partition happens
# to be a slightly unlucky one. Paired differences are what this script reports,
# and those are taken within a partition, so the offset cancels.
PARTITIONS = (SEED, SEED + 1, SEED + 2)

BASE = dict(rank_targets=True, delta_objective="huber")

VARIANTS = {
    "baseline (shared heads)": {},
    "clf 0.30": {"hepa_classifier_weight": 0.30},
    "dw 0.30": {"hepa_delta_weight": 0.30},
    "dw 0.30 + clf 0.30": {"hepa_delta_weight": 0.30, "hepa_classifier_weight": 0.30},
    "dw 0.00 + clf 0.30": {"hepa_delta_weight": 0.00, "hepa_classifier_weight": 0.30},
    "dw 0.30 + clf 0.45": {"hepa_delta_weight": 0.30, "hepa_classifier_weight": 0.45},
}


def hepa_blocks(s) -> float:
    d = s.detail["hepa"]
    return d["s1"] + d["s2"] + d["s3"]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__.strip().splitlines()[-1])
        return 2
    set_global_seed()
    df = load_train(sys.argv[1])
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = featurize(df["sequence"])
    groups = df["cluster"].to_numpy()

    out: dict[str, list] = {}
    for name, kw in VARIANTS.items():
        per = []
        for seed in PARTITIONS:
            t0 = time.time()
            oof = oof_predictions(X, y, groups,
                                  lambda kw=kw: IresModel(0.6, 0.4, **BASE, **kw),
                                  5, seed=seed)
            centers, lam = fit_calibration(oof, y)
            s = score(y, apply_calibration(oof, centers, lam))
            per.append(s)
            print(f"  {name:24s} seed={seed} {s}  hepa {hepa_blocks(s):5.2f}/18"
                  f"  [{time.time()-t0:.0f}s]", flush=True)
        out[name] = per
        t = np.array([p.total for p in per])
        print(f"  -> {name}: {t.mean():.2f} +- {t.std(ddof=1):.2f}"
              f"   (hepa blocks {np.mean([hepa_blocks(p) for p in per]):.2f}/18)\n",
              flush=True)

    base = out["baseline (shared heads)"]
    b = np.array([p.total for p in base])
    print("=== paired per-partition differences against the shared heads ===")
    # Broken down per block, not just per cell type. S3 is an RMSE on actives in
    # log2 units, which a classifier on the sign cannot contribute to, so a gain
    # that is entirely S1 is real but narrower than a total suggests. Only hepa's
    # number moves in any of these variants, so the overall S2 and S3 differences
    # are hepa's own.
    print(f"  {'variant':24s} {'per partition':20s} {'total':>7s}"
          f" {'hS1':>6s} {'hS2':>6s} {'hS3':>6s} {'S4':>6s}")
    for name in VARIANTS:
        if name == "baseline (shared heads)":
            continue
        a = np.array([p.total for p in out[name]])
        d = {k: np.mean([p.detail["hepa"][k] for p in out[name]])
                - np.mean([p.detail["hepa"][k] for p in base])
             for k in ("s1", "s2", "s3")}
        d4 = np.mean([p.s4 for p in out[name]]) - np.mean([p.s4 for p in base])
        print(f"  {name:24s} {np.array2string(a - b, precision=2):20s} "
              f"{(a - b).mean():+7.2f} {d['s1']:+6.2f} {d['s2']:+6.2f}"
              f" {d['s3']:+6.2f} {d4:+6.2f}")
    print("\n  A difference under about one point is inside the between-fold spread.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
