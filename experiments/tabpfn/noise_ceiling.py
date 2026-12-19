"""What score could a PERFECT predictor of true activity reach against these labels?

This is an estimate under an assumption, not a measurement. The organizers state
15 % RSD over n = 3 replicates; no replicate-level values are published, so the
assumption cannot be tested from the training table. Everything below is
conditional on it, and is run over a ladder of noise levels precisely because
the single assumed value is not established.

Method: the measured log2 y is treated as t + e, t the true activity and
e ~ N(0, sigma^2). Var(t) is Var(y) - sigma^2, so t is y shrunk toward its mean
by k = sqrt(1 - sigma^2 / Var(y)). A fresh draw y' = t + e is then the label a
benchmark would carry, and `score(y_true=y', y_pred=t)` is our own scorer asked
what a perfect model scores. Active rows are selected on y' -- on the noisy
value, exactly as the scoring does -- so the selection effect is included.
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np
from scipy.stats import spearmanr
from ires.data import CELLS, load_train
from ires.scoring import score, R_LO

LOG2E = 1.0 / np.log(2.0)
B = 400

# sigma on the log2 scale, as a function of what the 15 % RSD is taken to mean.
def sigma_ladder(rsd=0.15):
    s1 = LOG2E * rsd                      # one replicate, reference exact
    return {
        'mean of 3, reference exact':   s1 / np.sqrt(3),
        'mean of 3, reference as noisy': s1 / np.sqrt(3) * np.sqrt(2),
        'single replicate, ref exact':  s1,
        'single replicate, ref noisy':  s1 * np.sqrt(2),
    }


def ceiling(y, sigma, rng, r_hi='fold', B=B):
    """Mean score of a perfect predictor over B redrawn label sets."""
    t, mask = {}, {}
    for c in CELLS:
        v = np.asarray(y[c], float)
        m = np.isfinite(v)
        mask[c] = m
        var = float(np.var(v[m]))
        k = np.sqrt(max(0.0, 1.0 - sigma ** 2 / var))
        tc = np.full(len(v), np.nan)
        tc[m] = v[m].mean() + k * (v[m] - v[m].mean())
        t[c] = tc
    totals, rhos = [], {c: [] for c in CELLS}
    for _ in range(B):
        yp = {}
        for c in CELLS:
            e = rng.normal(0.0, sigma, size=len(t[c]))
            v = t[c] + e
            v[~mask[c]] = np.nan
            yp[c] = v
        s = score(yp, t, r_hi=r_hi)
        totals.append(s.total)
        for c in CELLS:
            rhos[c].append(s.detail[c]['rho_active'])
    return np.array(totals), {c: np.array(v) for c, v in rhos.items()}


def within_cluster_sigma(df):
    """An estimate that does NOT use the organizers' assumption.

    For two rows in one homology cluster, Var(y_i - y_j) = Var(t_i - t_j)
    + 2 sigma^2. The first term is >= 0, so sqrt(Var(within)/2) is an UPPER
    bound on sigma, not a lower one: a cluster holds similar sequences, not
    identical ones, and whatever activity difference is real inflates it. There
    are no exact duplicate sequences in the table, so the bound cannot be made
    tight directly; instead it is reported against sequence identity, and what
    matters is where it is heading as identity approaches 1.
    """
    from difflib import SequenceMatcher
    seq = df['sequence'].to_numpy()
    cl = df['cluster'].to_numpy()
    out = []
    for c in np.unique(cl):
        idx = np.flatnonzero(cl == c)
        if len(idx) < 2:
            continue
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                ident = SequenceMatcher(None, seq[i], seq[j], autojunk=False).ratio()
                row = {'ident': ident}
                for cell in CELLS:
                    vi = df['log2_' + cell].iloc[i]
                    vj = df['log2_' + cell].iloc[j]
                    row[cell] = float(vi - vj) if np.isfinite(vi) and np.isfinite(vj) else np.nan
                out.append(row)
    return out


def main():
    df = load_train(sys.argv[1])
    y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
    rng = np.random.default_rng(20261220)

    print("Spread of the measured labels, all rows and true actives only")
    for c in CELLS:
        v = y[c][np.isfinite(y[c])]
        a = v[v > 0]
        print(f"  {c:7s} n {v.size:5d}  sd {v.std():5.3f} | actives n {a.size:4d} "
              f"sd {a.std():5.3f} mean {a.mean():+5.3f}")

    print(f"\nR_LO in the repo is {R_LO}; log2(e)*0.15/sqrt(3) = "
          f"{LOG2E*0.15/np.sqrt(3):.4f} -- the same number, so the repo's noise "
          f"floor already encodes the mean-of-three reading.")

    for mode in ('fold', 'leaflet'):
        print(f"\n=== Ceiling of a perfect predictor, r_hi={mode} ===")
        print(f"{'sigma assumption':32s} {'sigma':>6s}  {'total/75':>14s}   "
              f"{'rho_active mtubes/tcell/hepa':>34s}")
        for name, s in sigma_ladder().items():
            tot, rh = ceiling(y, s, np.random.default_rng(20261220), r_hi=mode)
            rr = "  ".join(f"{np.nanmean(rh[c]):.3f}" for c in CELLS)
            print(f"{name:32s} {s:6.4f}  {tot.mean():6.2f} +- {tot.std():4.2f}   "
                  f"{rr:>34s}")

    print("\n=== Within-cluster spread, no assumption used ===")
    rows = within_cluster_sigma(df)
    ident = np.array([r['ident'] for r in rows])
    print(f"pairs {len(rows)}; identity min {ident.min():.3f} "
          f"median {np.median(ident):.3f} max {ident.max():.3f}")
    print(f"{'identity band':>16s} {'pairs':>6s}   " +
          "  ".join(f"{c:>12s}" for c in CELLS))
    bands = [(0.0, 1.01), (0.90, 1.01), (0.95, 1.01), (0.98, 1.01), (0.99, 1.01)]
    for lo, hi in bands:
        sel = (ident >= lo) & (ident < hi)
        cells = []
        for c in CELLS:
            d = np.array([r[c] for r in rows])[sel]
            d = d[np.isfinite(d)]
            cells.append(f"{np.sqrt(np.var(d)/2):.3f} (n{d.size})" if d.size >= 5
                         else f"-- (n{d.size})")
        print(f"{'>= '+format(lo,'.2f'):>16s} {int(sel.sum()):6d}   " +
              "  ".join(f"{s:>12s}" for s in cells))
    print("\nRead these as upper bounds on sigma: real activity differences "
          "inside a cluster inflate every one of them.")


if __name__ == '__main__':
    main()
