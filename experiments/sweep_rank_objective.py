"""Paired comparison of pairwise-ranking heads against the squared-error heads.

Same protocol as `sweep_targets.py`: three shuffled grouped-CV partitions, the
same calibration fitted on each, paired per-partition differences. A total
difference under about 1 point is inside the fold spread.

    python experiments/sweep_rank_objective.py <train.tsv> [variant ...]
"""
import sys, os, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.cv import oof_predictions
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration
from ires.rank_heads import RankIresModel
from ires.seed import set_global_seed
import ires.model as _m

set_global_seed()
# LightGBM's thread count is pure wall clock here, not a modelling choice, but
# the repo default of 4 is the worst one on this machine: 152 s against 17 s at
# 1 and 6 s at 8 for one cell head, with n_jobs=1 bit-identical to n_jobs=4 and
# n_jobs=8 differing by 8e-3 (summation order). Exploration runs at 8, the
# headline number at 1.
NJOBS = int(os.environ.get('NJOBS', '1'))
_m.HEPA_CLF_PARAMS['n_jobs'] = NJOBS
TRAIN = sys.argv[1]
WANT = sys.argv[2:]
PARTS = [None, 101, 202]
BASE = dict(rank_targets=True, delta_objective='huber',
            hepa_delta_weight=0.30, hepa_classifier_weight=0.30,
            params={'n_jobs': NJOBS}, actives_params={'n_jobs': NJOBS})

df = load_train(TRAIN)
y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
X = featurize(df['sequence'])
g = df['cluster'].to_numpy()

VARIANTS = {
    'baseline':        {},
    'actives flat':    dict(rank_actives='flat'),
    'actives gap':     dict(rank_actives='gap'),
    'actives lambda':  dict(rank_actives='lambda'),
    'deltas flat':     dict(rank_deltas='flat'),
    'deltas gap':      dict(rank_deltas='gap'),
    'cells cross':     dict(rank_cells='cross'),
    'cells composite': dict(rank_cells='composite'),
    'composite lvl3':  dict(rank_cells='composite', composite_level=3.0),
    'composite raw':   dict(rank_cells='composite', rank_cells_raw=True),
    'composite raw3':  dict(rank_cells='composite', rank_cells_raw=True,
                            composite_level=3.0),
    'cells lambda':    dict(rank_cells='lambda'),
    'cells flat':      dict(rank_cells='flat'),
    'act+delta flat':  dict(rank_actives='flat', rank_deltas='flat'),
}
res = {}


def run(name, **kw):
    tot, blocks = [], []
    for sd in PARTS:
        t0 = time.time()
        o = oof_predictions(X, y, g,
                            lambda kw=kw: RankIresModel(0.6, 0.4, **BASE, **kw),
                            seed=sd)
        ce, lam = fit_calibration(o, y)
        cal = apply_calibration(o, ce, lam)
        s = score(y, cal)
        sl = score(y, cal, r_hi='leaflet')
        tot.append(s.total)
        blocks.append([s.s1, s.s2, s.s3, s.s4, sl.total])
        print(f"  {name:16s} part={str(sd):4s} {s} | leaflet {sl.total:5.2f}"
              f" (lam {lam}) [{time.time()-t0:.0f}s]", flush=True)
    res[name] = (np.array(tot), np.array(blocks))
    b = np.array(blocks).mean(axis=0)
    print(f"= {name:16s} total {np.mean(tot):6.3f} +- {np.std(tot, ddof=1):5.3f}"
          f"  S1 {b[0]:5.2f} S2 {b[1]:5.2f} S3 {b[2]:5.2f} S4 {b[3]:5.2f}"
          f"  leaflet {b[4]:6.3f}\n", flush=True)


names = WANT or list(VARIANTS)
for n in names:
    run(n, **VARIANTS[n])

if 'baseline' in res and len(res) > 1:
    base, bb = res['baseline']
    print('paired differences against baseline, per partition:')
    for k, (v, b) in res.items():
        if k == 'baseline':
            continue
        d = v - base
        db = (b - bb).mean(axis=0)
        print(f"  {k:16s} {np.array2string(d, precision=3):26s} mean {d.mean():+.3f}"
              f"   dS1 {db[0]:+.2f} dS2 {db[1]:+.2f} dS3 {db[2]:+.2f} dS4 {db[3]:+.2f}"
              f"   dleaflet {db[4]:+.3f}")
