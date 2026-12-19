"""Every S4-preserving calibration knob for block S3, measured.

    python experiments/s3_calibration.py <train.tsv>

Writing the blend's prediction as a cell-invariant level plus a cell-varying
part, pred_ic = b_c + alpha * A_i + beta * B_ic, the pairwise deltas S4 scores
are (b_c - b_c') + beta * (B_ic - B_ic'): S4 is invariant in alpha and in any
positive beta. The current calibration is this family at alpha = beta = LAMBDA
and b_c anchored on kappa_c. This enumerates the rest of it.

Every number is paired over the same three shuffled grouped-CV partitions, and
every calibration constant is fitted on a fold's four companions and applied to
the held-out fold. See notes/s3-calibration.md for the results and the reading.
"""
from __future__ import annotations

import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np

from ires.cv import group_folds
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.scoring import LEAFLET_KAPPA, LEAFLET_R_HI, R_LO, score
from ires.seed import set_global_seed

PARTITIONS = (0, 1, 2)
ALPHAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
BETAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


def split_level(pred: dict[str, np.ndarray]):
    """A_i, the level shared by the three cell types, and B_ic, the rest."""
    a = np.mean([pred[c] for c in CELLS], axis=0)
    return a, {c: pred[c] - a for c in CELLS}


def calibrate(pred, y, alpha, beta, fit_mask, b_mode="kappa"):
    """`alpha` may be a float or a dict per cell type. `b_mode` picks the anchor:
    "kappa" is the leaflet constant, "mean" the fitting rows' own actives mean."""
    lvl, rest = split_level(pred)
    out = {}
    for c in CELLS:
        al = alpha[c] if isinstance(alpha, dict) else alpha
        a = fit_mask & np.isfinite(y[c]) & (y[c] > 0) & np.isfinite(pred[c])
        target = LEAFLET_KAPPA[c] if b_mode == "kappa" else float(y[c][a].mean())
        b = target - (al * lvl[a] + beta * rest[c][a]).mean()
        out[c] = b + al * lvl + beta * rest[c]
    return out


def _sub(d, m):
    return {c: np.asarray(v, float)[m] for c, v in d.items()}


def best_alpha_beta(pred, y, mask, r_hi):
    best = (-np.inf, None, None)
    for al in ALPHAS:
        for be in BETAS:
            s = score(_sub(y, mask), _sub(calibrate(pred, y, al, be, mask), mask),
                      r_hi=r_hi).total
            if s > best[0]:
                best = (s, al, be)
    return best[1], best[2]


def honest(pred, y, fold_of, alpha=None, beta=None, r_hi="fold", b_mode="kappa"):
    """Fit on a fold's four companions, apply to the fold. `alpha=None` fits it."""
    out = {c: np.full(len(fold_of), np.nan) for c in CELLS}
    picks = []
    for f in np.unique(fold_of):
        tr, te = fold_of != f, fold_of == f
        al, be = (alpha, beta) if alpha is not None else best_alpha_beta(pred, y, tr, r_hi)
        picks.append((al, be))
        cal = calibrate(pred, y, al, be, tr, b_mode)
        for c in CELLS:
            out[c][te] = cal[c][te]
    return out, picks


def percell_alpha(pred, y, beta=0.25):
    """Least-squares level coefficient per cell type, on that cell's actives."""
    lvl, rest = split_level(pred)
    coefs = {}
    for c in CELLS:
        a = np.isfinite(y[c]) & (y[c] > 0)
        m = np.c_[np.ones(int(a.sum())), lvl[a], rest[c][a]]
        coefs[c] = float(np.linalg.lstsq(m, y[c][a], rcond=None)[0][1])
    return coefs


def correlation_ceiling(pred, y):
    """S3_c as a function of the correlation among actives, at the best lambda.

    Takes the leaflet's own premise that the benchmark actives have spread R_hi
    about kappa_c; the training actives are wider (0.66/0.77/0.43), which is why
    scoring a local fold with the leaflet constants understates S3.
    """
    rows = {}
    for c in CELLS:
        a = np.isfinite(y[c]) & (y[c] > 0)
        r = float(np.corrcoef(y[c][a], pred[c][a])[0, 1])
        hi = LEAFLET_R_HI[c]
        s3 = lambda rr: 5 * min(max(hi * (1 - np.sqrt(max(1 - rr * rr, 0))) / (hi - R_LO), 0), 1)
        rows[c] = (r, s3(r), s3(r + 0.1), float(np.sqrt(1 - (R_LO / hi) ** 2)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--partitions", type=int, default=len(PARTITIONS),
                    help="how many of the three shuffled partitions to use. 1 is a "
                         "smoke test and its single-partition differences mean nothing")
    args = ap.parse_args()
    partitions = PARTITIONS[:max(1, args.partitions)]

    import train as trainmod  # scripts/train.py, for the shipped blend

    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = featurize(df["sequence"])
    groups = df["cluster"].to_numpy()
    n = len(X)

    parts = {}
    for seed in partitions:
        t0 = time.time()
        oof = {c: np.full(n, np.nan) for c in CELLS}
        fold_of = np.full(n, -1)
        for f, (tr, te) in enumerate(group_folds(groups, args.splits, seed=seed)):
            m = trainmod.build_model().fit(
                X.iloc[tr], {c: y[c][tr] for c in CELLS}, groups=groups[tr])
            p = m.predict(X.iloc[te])
            for c in CELLS:
                oof[c][te] = p[c]
            fold_of[te] = f
        parts[seed] = (oof, fold_of)
        print(f"partition {seed}: OOF in {time.time()-t0:.0f}s", flush=True)

    all_rows = np.ones(n, bool)

    print("\n=== S4 is invariant in alpha and in positive beta ===")
    oof, _ = parts[partitions[0]]
    ref = score(y, calibrate(oof, y, 0.25, 0.25, all_rows)).s4
    for al in (0.1, 0.25, 0.3, 0.6, 1.0):
        s = score(y, calibrate(oof, y, al, 0.25, all_rows)).s4
        print(f"  alpha={al:4.2f} beta=0.25  S4={s:.12f}  diff={s-ref:+.2e}")
    for be in (0.1, 0.5, 1.0):
        s = score(y, calibrate(oof, y, 0.25, be, all_rows)).s4
        print(f"  alpha=0.25 beta={be:4.2f}  S4={s:.12f}  diff={s-ref:+.2e}")

    for r_hi in ("fold", "leaflet"):
        print(f"\n################ r_hi={r_hi} ################")
        for seed in partitions:
            oof, fold_of = parts[seed]
            base, _ = honest(oof, y, fold_of, trainmod.LAMBDA, trainmod.LAMBDA, r_hi)
            s_base = score(y, base, r_hi=r_hi)
            print(f"\n  partition {seed}")
            print(f"    shipped lambda={trainmod.LAMBDA}      {s_base}")

            fit, picks = honest(oof, y, fold_of, None, None, r_hi)
            s_fit = score(y, fit, r_hi=r_hi)
            print(f"    (alpha,beta) per fold       {s_fit}  d={s_fit.total-s_base.total:+.2f}")
            print(f"      picks {picks}")
            oa, ob = best_alpha_beta(oof, y, all_rows, r_hi)
            s_orc = score(y, calibrate(oof, y, oa, ob, all_rows), r_hi=r_hi)
            print(f"    oracle (alpha,beta)={oa},{ob}   {s_orc}  d={s_orc.total-s_base.total:+.2f}")

            pc = percell_alpha(oof, y)
            s_pc = score(y, calibrate(oof, y, pc, 0.25, all_rows), r_hi=r_hi)
            print(f"    per-cell alpha {({k: round(v,3) for k,v in pc.items()})}")
            print(f"                                {s_pc}  d={s_pc.total-s_base.total:+.2f}")

            mean_b, _ = honest(oof, y, fold_of, trainmod.LAMBDA, trainmod.LAMBDA,
                               r_hi, b_mode="mean")
            s_mb = score(y, mean_b, r_hi=r_hi)
            print(f"    b_c = fold actives mean     {s_mb}  d={s_mb.total-s_base.total:+.2f}")

        print("\n  fine shared-lambda grid, honest per fold")
        grid = np.round(np.arange(0.15, 0.41, 0.01), 2)
        curves = []
        for seed in partitions:
            oof, fold_of = parts[seed]
            row = [score(y, honest(oof, y, fold_of, l, l, r_hi)[0], r_hi=r_hi).total
                   for l in grid]
            curves.append(row)
            print(f"    partition {seed}: best lambda={grid[int(np.argmax(row))]:.2f} "
                  f"({max(row):.2f}), shipped {trainmod.LAMBDA} -> "
                  f"{row[list(grid).index(trainmod.LAMBDA)]:.2f}")
        m = np.mean(curves, axis=0)
        print(f"    mean over partitions: best lambda={grid[int(np.argmax(m))]:.2f} "
              f"({m.max():.3f}) vs shipped ({m[list(grid).index(trainmod.LAMBDA)]:.3f})")

    print("\n=== S3 against the correlation among actives (leaflet premise) ===")
    print("    S3_c = 5 * R_hi * (1 - sqrt(1 - r^2)) / (R_hi - R_lo)")
    tot = np.zeros(2)
    for c in CELLS:
        rs = [correlation_ceiling(parts[s][0], y)[c] for s in partitions]
        r, s3, s3p, need = (float(np.mean([x[i] for x in rs])) for i in range(4))
        tot += (s3, s3p)
        print(f"  {c:7s} r={r:.3f}  S3={s3:.2f}/5  S2={6*r:.2f}/6  "
              f"at r+0.1: S3={s3p:.2f} (+{s3p-s3:.2f}), S2 +0.60  "
              f"| r for 5/5: {need:.3f}")
    print(f"  total          S3={tot[0]:.2f}/15 -> {tot[1]:.2f}/15 at r+0.1 "
          f"(+{tot[1]-tot[0]:.2f}), with S2 +1.80 that is +{tot[1]-tot[0]+1.8:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
