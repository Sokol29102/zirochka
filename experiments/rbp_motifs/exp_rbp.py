"""RBP motif features, paired over three shuffled partitions, production config.

Lanes, all on top of the 107 baseline features:
  base      107 features, nothing added
  win200    12 expression-weighted aggregates/contrasts, last 200 nt only
  mot200    31 per-ITAF motif densities, last 200 nt only
  full      everything (86 columns)
"""
import sys, pathlib
_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / 'src'))
sys.path.insert(0, str(_HERE))
import time
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.cv import oof_predictions
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration
from ires.seed import set_global_seed, SEED
from features_rbp import rbp_features
set_global_seed()
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'

W = str(_HERE / 'data')
df = load_train(TRAIN)
y = {c: df['log2_'+c].astype(float).to_numpy() for c in CELLS}
g = df['cluster'].to_numpy()
X = featurize(df['sequence'])
R = rbp_features(df['sequence'].tolist(), W, mode='both')

w200 = [c for c in R.columns if c.startswith(('load200', 'lean200'))]
m200 = [c for c in R.columns if c.startswith('mot200_')]
LANES = {'base': [], 'win200': w200, 'mot200': m200, 'full': list(R.columns)}
print({k: len(v) for k, v in LANES.items()}, flush=True)

PARTS = [None, 101, 202]
KW = dict(rank_targets=True, delta_objective='huber',
          hepa_delta_weight=None, hepa_classifier_weight=0.30)
res = {}
for name, cols in LANES.items():
    Xa = X if not cols else X.join(R[cols])
    tot = []
    for sd in PARTS:
        t0 = time.time()
        o = oof_predictions(Xa, y, g, lambda: IresModel(0.35, 0.2, **KW), seed=sd)
        ce, lam = fit_calibration(o, y)
        s = score(y, apply_calibration(o, ce, lam))
        tot.append(s.total)
        print(f"  {name:8s} part={str(sd):4s} {s.total:6.3f} [{time.time()-t0:.0f}s]", flush=True)
    res[name] = np.array(tot)
    print(f"= {name:8s} {np.mean(tot):6.3f} +- {np.std(tot, ddof=1):5.3f}\n", flush=True)

print('paired differences against base, per partition:')
for k, v in res.items():
    if k == 'base':
        continue
    d = v - res['base']
    print(f"  {k:8s} {np.array2string(d, precision=3)}  mean {d.mean():+.3f}")
