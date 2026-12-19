"""Positional k-mer and composition blocks, paired over three shuffled
grouped-CV partitions against the production baseline.

Read the per-cell `rho_active` columns first, not the total: the total is
dominated by length and by S1/S4, and the block this is aimed at (S2, and
through it S3) is Spearman among that cell type's true actives alone.
"""
import sys, time, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.poskmer import candidate_blocks
from ires.model import IresModel
from ires.cv import oof_predictions
from ires.scoring import score
from ires.calibrate import apply_calibration, fit_calibration
from ires.seed import set_global_seed
set_global_seed()

TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
df = load_train(TRAIN)
y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
g = df['cluster'].to_numpy()
X = featurize(df['sequence'])
B = candidate_blocks(df['sequence'])

# The 15 columns that cleared both screens: |rho| among actives >= 0.23 and
# out-of-fold R^2 from the existing 107 below 0.4 (results/screen_redundancy.csv).
TOP = [c for c in pd.read_csv('results/screen_redundancy.csv')
       .query('r2 < 0.4')['feat'].tolist() if c in B['p4w'].columns]

LANES = {
    'base': X,
    '+comp': pd.concat([X, B['comp']], axis=1),
    '+p3': pd.concat([X, B['p3']], axis=1),
    '+p4w': pd.concat([X, B['p4w']], axis=1),
    '+p4w_top': pd.concat([X, B['p4w'][TOP]], axis=1),
}
PARTS = [None, 101, 202]
KW = dict(rank_targets=True, delta_objective='huber',
          hepa_delta_weight=None, hepa_classifier_weight=0.30)
LAM = 0.25
res, rho = {}, {}
print(f"{len(df)} rows; lanes: " +
      ", ".join(f"{k}={v.shape[1]}" for k, v in LANES.items()) +
      f"; p4w_top={len(TOP)}\n", flush=True)

for name, Xl in LANES.items():
    tot, rr = [], []
    for sd in PARTS:
        t0 = time.time()
        o = oof_predictions(Xl, y, g, lambda: IresModel(0.35, 0.2, **KW), seed=sd)
        centers, _ = fit_calibration(o, y)
        s = score(y, apply_calibration(o, centers, LAM))
        tot.append(s.total)
        rr.append([s.detail[c]['rho_active'] for c in CELLS])
        print(f"  {name:10s} part={str(sd):4s} total {s.total:6.3f}  "
              f"S2 {s.s2:5.2f} S3 {s.s3:5.2f}  rho_active " +
              " ".join(f"{c}={s.detail[c]['rho_active']:+.3f}" for c in CELLS) +
              f"  [{time.time()-t0:.0f}s]", flush=True)
    res[name] = np.array(tot)
    rho[name] = np.array(rr)
    print(f"= {name:10s} total {np.mean(tot):6.3f} +- {np.std(tot, ddof=1):5.3f}  "
          f"rho_active mean " +
          " ".join(f"{c}={v:+.3f}" for c, v in zip(CELLS, np.mean(rr, axis=0))) + "\n",
          flush=True)

print("paired differences against base, per partition:")
for k in LANES:
    if k == 'base':
        continue
    d = res[k] - res['base']
    dr = rho[k] - rho['base']
    print(f"  {k:10s} total {np.array2string(d, precision=3)} mean {d.mean():+.3f}   "
          f"d_rho_active " +
          " ".join(f"{c}={v:+.3f}" for c, v in zip(CELLS, dr.mean(axis=0))))
json.dump({k: {'total': res[k].tolist(), 'rho_active': rho[k].tolist()} for k in LANES},
          open('results/sweep_poskmer.json', 'w'), indent=1)
