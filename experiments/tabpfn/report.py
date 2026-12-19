"""Score the cached OOF arms, paired per partition, and sweep the LightGBM/TabPFN blend.

Reads only the npz files `run_oof.py` wrote, so it is free to re-run. Every arm
saw the same three partitions (None, 101, 202) and the same targets, which is
what makes a paired difference meaningful; the pooled total is one number with
no error bar and is not quoted on its own.
"""
import sys, pathlib, itertools
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np
from ires.data import CELLS
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration

PARTS = ['None', '101', '202']
RES = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.')


def load(arm, part):
    p = RES / f"{arm}__part{part}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {c: d[c] for c in CELLS}


def scored(oof, y, calibrate=True):
    if calibrate:
        ce, lam = fit_calibration(oof, y)
        oof = apply_calibration(oof, ce, lam)
    return score(y, oof)


def main():
    t = np.load(RES / 'targets.npz')
    y = {c: t[c] for c in CELLS}
    arms = sorted({p.name.split('__')[0] for p in RES.glob('*__part*.npz')})
    print(f"arms found: {arms}\n")

    table = {}
    print(f"{'arm':22s} {'part':>5s}  {'total':>6s}  "
          f"{'S1':>5s} {'S2':>5s} {'S3':>5s} {'S4':>5s}   "
          f"{'rho_active  mtubes  tcell   hepa':>34s}")
    for arm in arms:
        rows = []
        for part in PARTS:
            o = load(arm, part)
            if o is None:
                continue
            s = scored(o, y)
            rows.append((part, s))
            rr = "  ".join(f"{s.detail[c]['rho_active']:6.3f}" for c in CELLS)
            print(f"{arm:22s} {part:>5s}  {s.total:6.3f}  "
                  f"{s.s1:5.2f} {s.s2:5.2f} {s.s3:5.2f} {s.s4:5.2f}   {rr}")
        if rows:
            table[arm] = rows
            tot = np.array([s.total for _, s in rows])
            print(f"{'= mean':22s} {'':>5s}  {tot.mean():6.3f} +- "
                  f"{tot.std(ddof=1) if len(tot) > 1 else 0:5.3f}\n")

    # Paired differences, the only form a result is allowed to be claimed in.
    pairs = [('lgbm_direct_nw', 'tabpfn_direct_nw')]
    for base, other in pairs:
        if base in table and other in table:
            parts = [p for p, _ in table[base]]
            d = np.array([next(s.total for pp, s in table[other] if pp == p)
                          - next(s.total for pp, s in table[base] if pp == p)
                          for p in parts])
            print(f"paired {other} - {base}: {np.array2string(d, precision=3)}  "
                  f"mean {d.mean():+.3f}")
            for c in CELLS:
                dr = np.array([next(s.detail[c]['rho_active'] for pp, s in table[other] if pp == p)
                               - next(s.detail[c]['rho_active'] for pp, s in table[base] if pp == p)
                               for p in parts])
                print(f"    rho_active {c:7s} {np.array2string(dr, precision=3)}  "
                      f"mean {dr.mean():+.3f}")
            print()

    # Blend: TabPFN as a component beside LightGBM, not only as a replacement.
    for base in ('lgbm_full', 'lgbm_direct_nw'):
        if base not in table or 'tabpfn_direct_nw' not in table:
            continue
        print(f"blend w*tabpfn_direct_nw + (1-w)*{base}, per partition totals")
        print(f"{'w':>5s}  " + "  ".join(f"{p:>7s}" for p in PARTS) +
              f"  {'mean':>7s}  {'vs w=0':>7s}")
        ref = None
        for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
            tots = []
            for part in PARTS:
                a, b = load(base, part), load('tabpfn_direct_nw', part)
                if a is None or b is None:
                    continue
                # Blend the z-scores, not the raw scales: the two estimators do
                # not share a location or a spread, and a raw average would just
                # be the wider one. Calibration after the blend, as in production.
                mix = {}
                for c in CELLS:
                    za = (a[c] - np.nanmean(a[c])) / (np.nanstd(a[c]) or 1)
                    zb = (b[c] - np.nanmean(b[c])) / (np.nanstd(b[c]) or 1)
                    mix[c] = (1 - w) * za + w * zb
                tots.append(scored(mix, y).total)
            if not tots:
                continue
            m = float(np.mean(tots))
            if w == 0.0:
                ref = m
            print(f"{w:5.2f}  " + "  ".join(f"{v:7.3f}" for v in tots) +
                  f"  {m:7.3f}  {m-ref:+7.3f}")
        print()


if __name__ == '__main__':
    main()
