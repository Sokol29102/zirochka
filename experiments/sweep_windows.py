"""Control windows for the positional-kmer claim.

If the -200..-50 tetramers help because of WHERE they are, then the same
k-mer alphabet counted in a window further upstream must help less. Without
that control a gain is just "more k-mer columns", which the global-hexamer
direction already showed is worth nothing.
"""
import sys, time, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from itertools import product
import numpy as np
import pandas as pd
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.poskmer import _freqs, _names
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
seqs = [s.upper().replace('U', 'T') for s in df['sequence']]

def block(a, b, k=4):
    """k-mer frequencies in seq[a:b], a and b negative offsets from the 3' end."""
    rows = []
    for s in seqs:
        w = s[a:b] if b is not None else s[a:]
        rows.append(dict(zip(_names(k), _freqs(w, k))))
    return pd.DataFrame(rows).add_prefix(f"q{k}_{a}_{b}_")

WIN = {
    'w200_50': (-200, -50),      # the candidate
    'w400_200': (-400, -200),    # control: same alphabet, further upstream
    'w50': (-50, None),          # control: the proximal island alone
    'wall': (None, None),        # control: global, already known to be worth nothing
}
LANES = {'base': X}
for name, (a, b) in WIN.items():
    Bk = block(a, b) if a is not None else pd.DataFrame(
        [dict(zip(_names(4), _freqs(s, 4))) for s in seqs]).add_prefix('q4_all_')
    LANES['+' + name] = pd.concat([X, Bk], axis=1)

PARTS = [None, 101, 202]
KW = dict(rank_targets=True, delta_objective='huber', hepa_classifier_weight=0.30)
LAM = 0.25
res, rho = {}, {}
print("lanes: " + ", ".join(f"{k}={v.shape[1]}" for k, v in LANES.items()) + "\n", flush=True)
for name, Xl in LANES.items():
    tot, rr = [], []
    for sd in PARTS:
        t0 = time.time()
        o = oof_predictions(Xl, y, g, lambda: IresModel(0.35, 0.2, **KW), seed=sd)
        centers, _ = fit_calibration(o, y)
        s = score(y, apply_calibration(o, centers, LAM))
        tot.append(s.total); rr.append([s.detail[c]['rho_active'] for c in CELLS])
        print(f"  {name:12s} part={str(sd):4s} total {s.total:6.3f}  rho_active " +
              " ".join(f"{c}={s.detail[c]['rho_active']:+.3f}" for c in CELLS) +
              f"  [{time.time()-t0:.0f}s]", flush=True)
    res[name] = np.array(tot); rho[name] = np.array(rr)
    print(f"= {name:12s} total {np.mean(tot):6.3f}  rho_active mean " +
          " ".join(f"{c}={v:+.3f}" for c, v in zip(CELLS, np.mean(rr, axis=0))) + "\n", flush=True)
print("paired differences against base, per partition:")
for k in LANES:
    if k == 'base':
        continue
    d = res[k] - res['base']; dr = rho[k] - rho['base']
    print(f"  {k:12s} total {np.array2string(d, precision=3)} mean {d.mean():+.3f}   d_rho " +
          " ".join(f"{c}={v:+.3f}" for c, v in zip(CELLS, dr.mean(axis=0))))
json.dump({k: {'total': res[k].tolist(), 'rho_active': rho[k].tolist()} for k in LANES},
          open('results/sweep_windows.json', 'w'), indent=1)
