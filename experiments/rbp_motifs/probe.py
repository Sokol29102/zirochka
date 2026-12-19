import sys, pathlib
_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / 'src'))
sys.path.insert(0, str(_HERE))
import time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
from ires.data import CELLS, load_train
from ires.features import featurize
from features_rbp import rbp_features

W = str(_HERE / 'data')
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
df = load_train(TRAIN)
seq = df['sequence'].tolist(); g = df['cluster'].to_numpy()
t0 = time.time(); R = rbp_features(seq, W, mode='both'); print(f"built {R.shape} in {time.time()-t0:.0f}s")
X = featurize(seq)
y = {c: df['log2_'+c].astype(float).to_numpy() for c in CELLS}

print("\n-- univariate Spearman vs log2 activity (|rho| >= 0.08 only) --")
rows=[]
for col in R.columns:
    v = R[col].to_numpy()
    if np.std(v) == 0: continue
    r = {}
    for c in CELLS:
        m = np.isfinite(y[c])
        r[c] = spearmanr(v[m], y[c][m]).statistic
    if max(abs(x) for x in r.values()) >= 0.08:
        rows.append((col, r['mtubes'], r['tcell'], r['hepa']))
rows.sort(key=lambda t: -max(abs(t[1]),abs(t[2]),abs(t[3])))
for col,a,b,c in rows[:25]: print(f"  {col:28s} mtubes {a:+.3f}  tcell {b:+.3f}  hepa {c:+.3f}")
print(f"  ({len(rows)} of {R.shape[1]} columns reach |rho| 0.08)")

print("\n-- redundancy: predict each new feature out-of-fold from the 107 --")
folds = list(GroupKFold(n_splits=5).split(np.arange(len(df)).reshape(-1,1), groups=g))
pick = [c for c in R.columns if c.startswith(('load','lean'))] + \
       [f'mot_{k}' for k in ('PTBP1','HNRNPA1','PCBP2','SSB','TIA1')] + \
       [f'mot200_{k}' for k in ('PTBP1','HNRNPA1','PCBP2','SSB','TIA1')]
out=[]
for col in pick:
    t = R[col].to_numpy()
    if np.std(t)==0: continue
    p = np.empty(len(t))
    for tr,te in folds:
        m = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31,
                          random_state=0, n_jobs=4, verbose=-1).fit(X.iloc[tr], t[tr])
        p[te] = m.predict(X.iloc[te])
    out.append((col, spearmanr(p,t).statistic, 1-np.var(t-p)/np.var(t)))
out.sort(key=lambda r: r[1])
for col,rho,r2 in out: print(f"  {col:28s} oof rho vs 107 feats {rho:+.3f}   R2 {r2:+.3f}")
