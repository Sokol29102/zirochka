"""Take TabPFN only where it actually won: per-cell-type source assignment.

The whole S2 gain sat in tcell, and the model already allows a different head
per cell type, so each of the eight assignments of {LightGBM, TabPFN} to the
three cell types is worth scoring. All from the cached OOF, so this is free.

Two readings, because mixing sources across cell types is not scale-free.
Block S4 scores the predicted differences BETWEEN cell types, so taking mtubes
from one estimator and tcell from another compares two numbers that never
shared a scale. `raw` is the naive swap; `z` standardises each cell type's
column within its own arm first, which costs the production arm a little (its
own calibration is tuned on the raw scale) but makes the two sources
commensurable. Both are reported rather than whichever looks better.
"""
import sys, pathlib, itertools
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np
from ires.data import CELLS
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration

PARTS = ['None', '101', '202']
RES = pathlib.Path(sys.argv[1])
A, B = 'lgbm_full', 'tabpfn_direct_nw'


def load(arm, part):
    d = np.load(RES / f"{arm}__part{part}.npz")
    return {c: d[c] for c in CELLS}


def scored(oof, y):
    ce, lam = fit_calibration(oof, y)
    return score(y, apply_calibration(oof, ce, lam))


def z(v):
    return (v - np.nanmean(v)) / (np.nanstd(v) or 1)


def main():
    t = np.load(RES / 'targets.npz')
    y = {c: t[c] for c in CELLS}
    for mode in ('raw', 'z'):
        print(f"\n=== source per cell type, {mode} ===")
        print(f"{'mtubes':>8s} {'tcell':>8s} {'hepa':>8s}  " +
              "  ".join(f"{p:>7s}" for p in PARTS) + f"  {'mean':>7s} {'vs all-L':>8s}")
        ref = None
        for combo in itertools.product((A, B), repeat=3):
            tots = []
            for part in PARTS:
                src = {A: load(A, part), B: load(B, part)}
                mix = {}
                for c, arm in zip(CELLS, combo):
                    v = np.asarray(src[arm][c], float)
                    mix[c] = z(v) if mode == 'z' else v
                tots.append(scored(mix, y).total)
            m = float(np.mean(tots))
            if combo == (A, A, A):
                ref = m
            tag = ["L" if a == A else "T" for a in combo]
            print(f"{tag[0]:>8s} {tag[1]:>8s} {tag[2]:>8s}  " +
                  "  ".join(f"{v:7.3f}" for v in tots) +
                  f"  {m:7.3f} {m-ref:+8.3f}")
        print("  L = lgbm_full, T = tabpfn_direct_nw")


if __name__ == '__main__':
    main()
