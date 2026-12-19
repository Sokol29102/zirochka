"""Hepatocytes: where the missing capacity actually is.

Measured earlier: lowering hepa's capacity loses monotonically, so its signal
sits in interactions rather than main effects. That ladder was never run
upward, and one head is an obvious suspect. ACTIVES_PARAMS (num_leaves=15,
min_child_samples=20, n_estimators=300) was sized deliberately small for the
mtubes actives head and its 207 rows. Hepa has 895 active rows -- four times as
many -- and shares the same small head, which on a tree model is exactly how an
interaction-carried signal gets lost.

Lane 1 raises the hepa actives head alone. Lane 2 raises the shared trunk.
Everything is paired over the same three shuffled partitions.
"""
import sys, time, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.cv import oof_predictions
from ires.scoring import score
from ires.calibrate import apply_calibration, fit_calibration
from ires.seed import set_global_seed
set_global_seed()

TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
ONLY = sys.argv[2] if len(sys.argv) > 2 else None
df = load_train(TRAIN)
y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
g = df['cluster'].to_numpy()
X = featurize(df['sequence'])
PARTS = [None, 101, 202]
KW = dict(rank_targets=True, delta_objective='huber', hepa_classifier_weight=0.30)
LAM = 0.25

LANES = {
    'base': {},
    'hepa_act_63': {'actives_params_cell': {'hepa': {'num_leaves': 63, 'min_child_samples': 10}}},
    'hepa_act_255': {'actives_params_cell': {'hepa': {'num_leaves': 255, 'min_child_samples': 2}}},
    'hepa_act_63_600': {'actives_params_cell': {'hepa': {'num_leaves': 63, 'min_child_samples': 10,
                                                         'n_estimators': 600}}},
    'trunk_511': {'params': {'num_leaves': 511}},
}
if ONLY:
    keep = set(ONLY.split(',')) | {'base'}
    LANES = {k: v for k, v in LANES.items() if k in keep}

res, rho = {}, {}
for name, kw in LANES.items():
    tot, rr = [], []
    for sd in PARTS:
        t0 = time.time()
        o = oof_predictions(X, y, g, lambda: IresModel(0.35, 0.2, **KW, **kw), seed=sd)
        centers, _ = fit_calibration(o, y)
        s = score(y, apply_calibration(o, centers, LAM))
        tot.append(s.total); rr.append([s.detail[c]['rho_active'] for c in CELLS])
        print(f"  {name:18s} part={str(sd):4s} total {s.total:6.3f} S2 {s.s2:5.2f} S3 {s.s3:5.2f}  "
              + " ".join(f"{c}={s.detail[c]['rho_active']:+.3f}" for c in CELLS)
              + f"  [{time.time()-t0:.0f}s]", flush=True)
    res[name] = np.array(tot); rho[name] = np.array(rr)
    print(f"= {name:18s} total {np.mean(tot):6.3f}  rho_active mean "
          + " ".join(f"{c}={v:+.3f}" for c, v in zip(CELLS, np.mean(rr, axis=0))) + "\n", flush=True)

print("paired differences against base, per partition:")
for k in LANES:
    if k == 'base':
        continue
    d = res[k] - res['base']; dr = rho[k] - rho['base']
    print(f"  {k:18s} total {np.array2string(d, precision=3)} mean {d.mean():+.3f}   d_rho "
          + " ".join(f"{c}={v:+.3f}" for c, v in zip(CELLS, dr.mean(axis=0))))
tag = (ONLY or 'all').replace(',', '_')
json.dump({k: {'total': res[k].tolist(), 'rho_active': rho[k].tolist()} for k in LANES},
          open(f'results/sweep_hepa_capacity_{tag}.json', 'w'), indent=1)
