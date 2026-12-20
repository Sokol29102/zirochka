"""Does the +2.15 sit in the same length bands the model already reads?

The known biggest artefact on this project is that the model partly reads
sequence length. If the TabPFN gain lives in the same length bands, it is
plausibly the same artefact amplified and may not transfer to the benchmark; if
it is spread across bands, that worry is answered.

Two cuts, both from the cached out-of-fold predictions, so neither costs a refit:

  1. by sequence-length quartile -- the score restricted to the rows in each band
  2. by held-out fold -- 15 of them across the three partitions, which says how
     often the gain appears at all rather than how big its average is

Scoring a subset uses the same scorer with `r_hi='fold'`, so each band's
reference is that band's own constant-kappa predictor. Bands are not
independent samples and their totals do not add up to the whole, so read the
*sign and spread across bands*, not the individual numbers.
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.cv import group_folds
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration

PARTS = ['None', '101', '202']
SEEDS = [None, 101, 202]
RES = pathlib.Path(sys.argv[1])
TRAIN = sys.argv[2]


def load(arm, part):
    d = np.load(RES / f"{arm}__part{part}.npz")
    return {c: d[c] for c in CELLS}


def calibrated(oof, y):
    ce, lam = fit_calibration(oof, y)
    return apply_calibration(oof, ce, lam)


def subset(d, idx):
    return {c: np.asarray(d[c], float)[idx] for c in CELLS}


def best_arm(part):
    """TabPFN full architecture on mtubes+tcell, LightGBM on hepa."""
    L, T = load('lgbm_full', part), load('tabpfn_full', part)
    return {'mtubes': T['mtubes'], 'tcell': T['tcell'], 'hepa': L['hepa']}


def main():
    df = load_train(TRAIN)
    y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
    g = df['cluster'].to_numpy()
    length = df['length'].astype(float).to_numpy()

    edges = np.quantile(length, [0.0, 0.25, 0.5, 0.75, 1.0])
    bands = []
    for i in range(4):
        lo, hi = edges[i], edges[i + 1]
        sel = (length >= lo) & (length <= hi) if i == 3 else (length >= lo) & (length < hi)
        bands.append((f"{int(lo)}-{int(hi)} nt", sel))

    print("=== 1. By sequence-length quartile ===")
    print(f"{'band':>14s} {'rows':>5s}  " +
          "  ".join(f"{p:>8s}" for p in PARTS) + f"  {'mean d':>8s}")
    rows = []
    for name, sel in bands:
        idx = np.flatnonzero(sel)
        ds = []
        for part in PARTS:
            b = calibrated(load('lgbm_full', part), y)
            t = calibrated(best_arm(part), y)
            sb = score(subset(y, idx), subset(b, idx)).total
            st = score(subset(y, idx), subset(t, idx)).total
            ds.append(st - sb)
        rows.append(ds)
        print(f"{name:>14s} {idx.size:5d}  " +
              "  ".join(f"{v:+8.3f}" for v in ds) + f"  {np.mean(ds):+8.3f}")
    a = np.array(rows)
    print(f"\n  positive in {int((a > 0).sum())}/{a.size} band-partition cells; "
          f"band means {np.array2string(a.mean(1), precision=2)}")
    print(f"  spread of the band means: {a.mean(1).std(ddof=1):.3f} "
          f"around {a.mean():.3f}")

    print("\n=== 2. By held-out fold, all three partitions ===")
    deltas = []
    for sd, part in zip(SEEDS, PARTS):
        b = calibrated(load('lgbm_full', part), y)
        t = calibrated(best_arm(part), y)
        for k, (_, te) in enumerate(group_folds(g, 5, sd)):
            d = score(subset(y, te), subset(t, te)).total - \
                score(subset(y, te), subset(b, te)).total
            deltas.append(d)
            print(f"  part {part:>5s} fold {k}: {d:+7.3f}")
    d = np.array(deltas)
    print(f"\n  improved in {int((d > 0).sum())}/{d.size} held-out folds; "
          f"mean {d.mean():+.3f}, sd {d.std(ddof=1):.3f}, "
          f"worst {d.min():+.3f}, best {d.max():+.3f}")

    print("\n=== 3. Is the gain correlated with length at all? ===")
    from scipy.stats import spearmanr
    per_row = []
    for part in PARTS:
        b = calibrated(load('lgbm_full', part), y)
        t = calibrated(best_arm(part), y)
        # Per-row absolute-error improvement, averaged over the cell types that
        # row has a measurement for. A crude per-row read, but it is the only
        # way to ask the length question without binning.
        imp = np.zeros(len(length)); n = np.zeros(len(length))
        for c in CELLS:
            yt = np.asarray(y[c], float)
            m = np.isfinite(yt)
            e_b = np.abs(np.asarray(b[c], float) - yt)
            e_t = np.abs(np.asarray(t[c], float) - yt)
            imp[m] += (e_b - e_t)[m]; n[m] += 1
        per_row.append(np.where(n > 0, imp / np.maximum(n, 1), np.nan))
    pr = np.nanmean(np.vstack(per_row), axis=0)
    ok = np.isfinite(pr)
    rho = spearmanr(length[ok], pr[ok]).statistic
    print(f"  Spearman(length, per-row error improvement) = {rho:+.3f} "
          f"over {int(ok.sum())} rows")
    print("  Near zero means the gain is not a length effect wearing a new hat.")

    band_actives_control(df, y, length, edges)


def band_actives_control(df, y, length, edges):
    """Why the length-band cut above cannot be read naively.

    Block S2 is scored on true actives only, and the active rows are not spread
    evenly across length: in the shortest quartile mtubes and tcell have ZERO
    actives, and in the second they have 11 and 18. A band with no actives has
    no S2 to win or lose, so "the gain is concentrated in the long bands" is in
    large part a statement about where the actives are, not about where the
    model improves. Hepatocytes, which have actives in every band, are the
    control: they are the only cell type whose per-band numbers mean anything.
    """
    print("\n=== 4. Actives per length band (why band 1-2 cannot be read) ===")
    print(f"{'band':>14s} {'rows':>5s}  " + "  ".join(f"{c:>18s}" for c in CELLS))
    for i in range(4):
        lo, hi = edges[i], edges[i + 1]
        sel = (length >= lo) & (length <= hi) if i == 3 else (length >= lo) & (length < hi)
        cells = []
        for c in CELLS:
            v = np.asarray(y[c], float)[sel]
            v = v[np.isfinite(v)]
            a = int((v > 0).sum())
            cells.append(f"{a:4d}/{v.size:4d} ({a/max(v.size,1):3.0%})")
        print(f"{str(int(lo))+'-'+str(int(hi))+' nt':>14s} {int(sel.sum()):5d}  " +
              "  ".join(f"{x:>18s}" for x in cells))
    print("  Length separates active from inactive almost perfectly for mtubes "
          "and tcell.\n  That is the known artefact, and it is also why their "
          "lower bands carry no signal\n  either way: there is nothing to gain "
          "where there is nothing to rank.")


if __name__ == '__main__':
    main()
