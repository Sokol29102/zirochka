"""Diagnostics that decide *which* experiment is worth running next.

    python scripts/diagnose.py <train.tsv>              # all three
    python scripts/diagnose.py <train.tsv> --only oracle

Measures nothing about a model's score; measures what the data permits. Each
block answers one question that, answered wrongly, costs a night of work.

Run order matters only in that `oracle` and `calibration` are seconds while
`volume` refits the model five times per trial.

Results as of 2026-12-19, seed 20261220, grouped 5-fold by `cluster`:

* **oracle** -- `mtubes` and `tcell` share a strong latent factor (0.454 and
  0.611 against each other's true values among actives) that we capture at
  `length` level (0.160, 0.349). `hepa` shares nothing with either (-0.019,
  -0.143) and `length` says nothing about it (-0.042), yet we reach 0.526.
  Conclusion: the information exists; our features do not extract it.
* **volume** -- `hepa` masked to 207 supervised actives still reaches
  0.37/0.43/0.43 against 0.526 on all 895. About 0.12 of rank is volume. With
  the same 207, `mtubes` gets 0.160. Conclusion: scarcity is not the binding
  constraint, so more rows -- pooling, external data -- is the wrong lever.
* **calibration** -- shift onto kappa_c plus one shared lambda is worth +1.19
  (all of it S3). Per-cell lambda, chosen on the true total over an 11^3 grid,
  adds +0.00. Conclusion: closed.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
from scipy.stats import spearmanr

from ires.calibrate import LAMBDA_GRID, apply_calibration
from ires.cv import oof_predictions
from ires.data import CELLS, load_train
from ires.features import frame_for_model
from ires.models import build
from ires.scoring import LEAFLET_KAPPA, score
from ires.seed import set_global_seed

BLOCKS = ("oracle", "volume", "calibration")


def _actives(y_cell: np.ndarray) -> np.ndarray:
    return np.isfinite(y_cell) & (y_cell > 0)


def oracle(df, y, oof) -> None:
    """Rank each cell's true actives by another cell's *true* log2.

    An oracle: at submission time we never know another cell type's measured
    value. It is an upper bound on what a perfect model of the shared factor
    could reach, which is the only way to tell "our features are weak" from
    "the target is noise".
    """
    print("=== oracle: ranking each cell's TRUE actives ===")
    length = df["sequence"].str.len().to_numpy()
    head = f"{'target':8s} {'n':>5s} {'model':>8s} {'length':>8s}"
    print(head + "".join(f"{'true ' + c:>13s}" for c in CELLS))
    for c in CELLS:
        a = _actives(y[c])
        cells = []
        for other in CELLS:
            if other == c:
                cells.append(f"{'-':>13s}")
                continue
            m = a & np.isfinite(y[other])
            cells.append(f"{spearmanr(y[c][m], y[other][m]).statistic:+13.3f}")
        print(f"{c:8s} {a.sum():5d} "
              f"{spearmanr(y[c][a], oof[c][a]).statistic:+8.3f} "
              f"{spearmanr(y[c][a], length[a]).statistic:+8.3f}" + "".join(cells))
    print("  read: a cross term far above length*length means a shared factor\n"
          "  that is not length in disguise.\n")


def volume(df, y, model: str, trials: int, n_keep: int) -> None:
    """Refit with `hepa` masked down to `n_keep` supervised actives.

    Masked, not dropped: the rows stay in the frame and keep their other two
    cell types, so this isolates the number of *supervised actives* from every
    other difference between the cell types. Rank is then read on the actives
    that were never fitted on.
    """
    print(f"=== volume: hepa with only {n_keep} supervised actives ===")
    X = frame_for_model(df, model)
    groups = df["cluster"].to_numpy()
    hepa = y["hepa"]
    act = np.where(_actives(hepa))[0]
    if len(act) <= n_keep:
        print(f"  hepa has {len(act)} actives, nothing to mask"); return
    rng = np.random.default_rng(0)
    for trial in range(trials):
        keep = rng.choice(act, n_keep, replace=False)
        hidden = np.setdiff1d(act, keep)
        masked = hepa.copy()
        masked[hidden] = np.nan
        o = oof_predictions(X, {**y, "hepa": masked}, groups, build(model), n_splits=5)
        r = spearmanr(hepa[hidden], o["hepa"][hidden]).statistic
        print(f"  trial {trial}: rho on {len(hidden)} never-fitted actives {r:+.3f}")
    full = spearmanr(hepa[act], np.load("oof/gbm.npz")["oof_hepa"][act]).statistic \
        if _has_oof() else float("nan")
    print(f"  all {len(act)} actives, for reference: {full:+.3f}\n")


def _has_oof() -> bool:
    from pathlib import Path
    return Path("oof/gbm.npz").exists()


def calibration(y, oof) -> None:
    """Shared vs per-cell lambda, both chosen on the real total."""
    print("=== calibration: how much is left in post-hoc rescaling ===")
    centers = {}
    for c in CELLS:
        a = _actives(y[c]) & np.isfinite(oof[c])
        centers[c] = float(oof[c][a].mean())
        print(f"  {c:7s} OOF mean on actives {centers[c]:+7.3f} vs kappa "
              f"{LEAFLET_KAPPA[c]:+.3f} | OOF sd {oof[c][a].std():.3f} "
              f"vs true sd {y[c][a].std():.3f}")

    def total(p) -> float:
        return score(y, p, r_hi="fold").total

    raw = total(oof)
    shared_lam = max(LAMBDA_GRID, key=lambda l: total(apply_calibration(oof, centers, l)))
    shared = total(apply_calibration(oof, centers, shared_lam))

    def per_cell(lams):
        return {c: LEAFLET_KAPPA[c] + lams[c] * (oof[c] - centers[c]) for c in CELLS}

    best, best_l = -np.inf, None
    for combo in itertools.product(LAMBDA_GRID, repeat=len(CELLS)):
        lams = dict(zip(CELLS, combo))
        t = total(per_cell(lams))
        if t > best:
            best, best_l = t, lams
    print(f"  raw {raw:.2f}  ->  shared lambda={shared_lam} {shared:.2f} "
          f"({shared - raw:+.2f})  ->  per-cell {best_l} {best:.2f} "
          f"({best - shared:+.2f})")
    print("  lambda is fitted on the OOF it is scored on, so both are "
          "optimistic by the same amount.\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--oof", default="oof/gbm.npz",
                    help="OOF predictions to diagnose; run evaluate.py --out first")
    ap.add_argument("--model", default="gbm", help="model to refit for --only volume")
    ap.add_argument("--only", choices=BLOCKS, action="append",
                    help="run one block; repeatable. Default: all")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--keep", type=int, default=207,
                    help="supervised hepa actives to keep; 207 matches mtubes")
    args = ap.parse_args()

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    z = np.load(args.oof)
    oof = {c: z[f"oof_{c}"] for c in CELLS}

    for block in (args.only or BLOCKS):
        if block == "oracle":
            oracle(df, y, oof)
        elif block == "volume":
            volume(df, y, args.model, args.trials, args.keep)
        else:
            calibration(y, oof)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
