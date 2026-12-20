"""What do we score in the mode we are allowed to quote outside the repo?

`src/ires/scoring.py` has two readings of R_hi. `fold` recomputes it on the fold
being scored and is what everything in this directory tunes on; `leaflet` uses
the organizers' published constants and is the only reading that may be quoted
outside. They differ in S3 alone -- S1, S2 and S4 come out bit-identical -- but
S3 is where the pretrained arms change the most, so the two modes had to be
measured rather than bridged by the old ~1.2-point gap. That gap was measured on
a different model state and does not carry: it is 1.165 for the frozen LightGBM
production, 1.380 for TabPFN and 1.337 for the three-way arm, so subtracting 1.2
would have overstated TabPFN by about 0.18.

Calibration is fitted exactly as the production pipeline fits it, on `fold`.
That is deliberate and follows the in-repo guidance: `fold` for tuning,
`leaflet` for reporting. The mode changes the scorer, not the model.

What this is NOT: an official score. It is the organizers' *constants* on our
own grouped cross-validation over the training split. They score on their own
held-out benchmark. This is the most honest number we can produce ourselves, not
a standing in their table.

    python official_mode.py <results-dir>
"""
import sys, pathlib, itertools
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np

from ires.data import CELLS
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration

PARTS = ['None', '101', '202']
#: Which cached arm supplies each per-cell source letter.
SRC = {'L': 'lgbm_full', 'P': 'tabpfn_full', 'I': 'tabicl_direct_nw'}
#: The arms worth quoting, as per-cell assignments over (mtubes, tcell, hepa).
QUOTED = [('LightGBM production', 'LLL'),
          ('TabPFN (all cells)', 'PPP'),
          ('TabPFN + TabICL hepa', 'PPI')]


def main():
    res = pathlib.Path(sys.argv[1])
    y = {c: np.load(res / 'targets.npz')[c] for c in CELLS}
    cache = {(k, p): {c: np.asarray(np.load(res / f'{v}__part{p}.npz')[c], float)
                      for c in CELLS}
             for k, v in SRC.items() for p in PARTS}

    def totals(combo):
        f, l = [], []
        for p in PARTS:
            o = {c: cache[(a, p)][c] for c, a in zip(CELLS, combo)}
            ce, lam = fit_calibration(o, y)
            cal = apply_calibration(o, ce, lam)
            f.append(score(y, cal, r_hi='fold').total)
            l.append(score(y, cal, r_hi='leaflet').total)
        return np.array(f), np.array(l)

    print(f"{'arm':24s} {'mode':10s} " + '  '.join(f'{p:>7s}' for p in PARTS) +
          f"  {'mean':>7s}")
    quoted = {}
    for name, combo in QUOTED:
        f, l = totals(combo)
        quoted[name] = (f, l)
        print(f'{name:24s} {"internal":10s} ' +
              '  '.join(f'{v:7.3f}' for v in f) + f'  {f.mean():7.3f}')
        print(f'{name:24s} {"OFFICIAL":10s} ' +
              '  '.join(f'{v:7.3f}' for v in l) + f'  {l.mean():7.3f}')
        print(f'{"":24s} {"gap":10s} {f.mean() - l.mean():+7.3f}\n')

    bf, bl = quoted['LightGBM production']
    print('official-mode gain over the frozen LightGBM production:')
    for name in ('TabPFN (all cells)', 'TabPFN + TabICL hepa'):
        d = quoted[name][1] - bl
        print(f'  {name:24s} ' + '  '.join(f'{v:+.3f}' for v in d) +
              f'   mean {d.mean():+.3f}')

    print('\ndoes the official ranking differ from the internal one?')
    rows = []
    for combo in itertools.product('LPI', repeat=3):
        f, l = totals(combo)
        rows.append((''.join(combo), f.mean(), l.mean()))
    bi = [r[0] for r in sorted(rows, key=lambda r: -r[1])][:6]
    bo = [r[0] for r in sorted(rows, key=lambda r: -r[2])][:6]
    print('  internal order:', ' '.join(bi))
    print('  official order:', ' '.join(bo))
    print('  same order:', bi == bo, '  same winner:', bi[0] == bo[0])


if __name__ == '__main__':
    main()
