"""Stage 2: narrow the window and the RBP set. Paired against the SAME base run
as stage 1 (deterministic, same config and same three partitions)."""
import sys, pathlib
_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / 'src'))
sys.path.insert(0, str(_HERE))
import time
import numpy as np, pandas as pd
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.cv import oof_predictions
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration
from ires.seed import set_global_seed
import features_rbp2 as F
set_global_seed()
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'

W = str(_HERE / 'data')
df = load_train(TRAIN)
seq = df['sequence'].tolist()
y = {c: df['log2_'+c].astype(float).to_numpy() for c in CELLS}
g = df['cluster'].to_numpy()
X = featurize(seq)
_, itaf, _ = F.load_tables(W)

LANES = {
    # pure cell-type contrast, nothing else: 3 columns
    'lean200':  F.block(seq, W, (200, 0), '200')[[f'lean200_{c}' for c in CELLS]],
    # aggregates on the -50 island Gritsenko reports
    'win100':   F.block(seq, W, (100, 0), '100'),
    # two disjoint islands, -200..-100 and -100..0
    'win2x':    pd.concat([F.block(seq, W, (200, 100), 'A'),
                           F.block(seq, W, (100, 0), 'B')], axis=1),
    # the ten best-evidenced ITAFs only, counts + aggregates, last 200 nt
    'itaf10':   F.block(seq, W, (200, 0), 'T', genes=F.ITAF10, per_rbp=True),
    # negative control: whole sequence, which the redundancy probe says is already known
    'global':   F.block(seq, W, None, 'G', per_rbp=True),
}
print({k: v.shape[1] for k, v in LANES.items()}, flush=True)

PARTS = [None, 101, 202]
KW = dict(rank_targets=True, delta_objective='huber',
          hepa_delta_weight=None, hepa_classifier_weight=0.30)
for name, blk in LANES.items():
    Xa = X.join(blk)
    tot = []
    for sd in PARTS:
        t0 = time.time()
        o = oof_predictions(Xa, y, g, lambda: IresModel(0.35, 0.2, **KW), seed=sd)
        ce, lam = fit_calibration(o, y)
        s = score(y, apply_calibration(o, ce, lam))
        tot.append(s.total)
        print(f"  {name:8s} part={str(sd):4s} {s.total:6.3f} [{time.time()-t0:.0f}s]", flush=True)
    print(f"= {name:8s} {np.mean(tot):6.3f} +- {np.std(tot, ddof=1):5.3f}\n", flush=True)
