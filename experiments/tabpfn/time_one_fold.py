"""Is TabPFN usable on this laptop at all? One fold, timed, nothing else."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.cv import group_folds

TRAIN = sys.argv[1]
df = load_train(TRAIN)
X = featurize(df['sequence']); g = df['cluster'].to_numpy()
y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
print(f"X {X.shape}  groups {len(np.unique(g))}", flush=True)

tr, te = group_folds(g, 5, None)[0]
print(f"fold 0: train {len(tr)} test {len(te)}", flush=True)

from tabpfn import TabPFNRegressor
t = np.asarray(y['mtubes'], float)
m = np.isfinite(t)
tri = tr[m[tr]]
for ne in (1, 4):
    t0 = time.time()
    r = TabPFNRegressor(n_estimators=ne, device='cpu', random_state=20261220,
                        ignore_pretraining_limits=True)
    r.fit(X.iloc[tri], t[tri])
    tf = time.time() - t0
    t0 = time.time()
    p = r.predict(X.iloc[te])
    tp = time.time() - t0
    from scipy.stats import spearmanr
    mm = np.isfinite(t[te])
    print(f"n_estimators={ne}: fit {tf:.1f}s predict {tp:.1f}s  "
          f"rho_all {spearmanr(t[te][mm], p[mm]).statistic:+.3f}", flush=True)
