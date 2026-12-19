"""Cheap screen before any paired CV run.

Two gates, in this order:
  1. Univariate Spearman against log2 among that cell type's ACTIVE rows --
     the block the whole effort is aimed at. The overall score is ~80 % length,
     so a candidate that only moves the total is not evidence.
  2. Out-of-fold R^2 predicting the candidate from the existing 107 features,
     grouped by homology cluster. Above ~0.4 the candidate is already in the
     frame under another name and cannot add anything; two earlier directions
     (real ViennaRNA folding, global hexamers) died exactly here.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.poskmer import candidate_blocks
from ires.seed import set_global_seed, SEED

set_global_seed()
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
df = load_train(TRAIN)
y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
g = df['cluster'].to_numpy()
X = featurize(df['sequence'])
blocks = candidate_blocks(df['sequence'])
print(f"{len(df)} rows, {X.shape[1]} existing features, "
      f"candidates: " + ", ".join(f"{k}={v.shape[1]}" for k, v in blocks.items()), flush=True)

act = {c: np.isfinite(y[c]) & (y[c] > 0) for c in CELLS}
print("actives per cell: " + ", ".join(f"{c}={act[c].sum()}" for c in CELLS), flush=True)

rows = []
for bname, B in blocks.items():
    for col in B.columns:
        v = B[col].to_numpy(float)
        if np.nanstd(v) == 0:
            continue
        r = {}
        for c in CELLS:
            m = act[c]
            r[c] = spearmanr(v[m], y[c][m]).statistic
        rows.append({"block": bname, "feat": col,
                     **{f"rho_{c}": r[c] for c in CELLS},
                     "rho_absmax": max(abs(np.nan_to_num(r[c])) for c in CELLS)})
S = pd.DataFrame(rows).sort_values("rho_absmax", ascending=False)
S.to_csv('results/screen_univariate.csv', index=False)
print("\nTop 25 by |rho| among actives:")
print(S.head(25).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

# Gate 2 on the top candidates only: one grouped-CV regression each.
TOPN = 20
folds = list(GroupKFold(n_splits=5).split(np.arange(len(X)).reshape(-1, 1), groups=g))
P = dict(n_estimators=250, learning_rate=0.05, num_leaves=63, min_child_samples=10,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
         random_state=SEED, n_jobs=8, verbose=-1)
print(f"\nRedundancy: OOF R^2 of each top-{TOPN} candidate from the existing 107\n")
red = []
for _, row in S.head(TOPN).iterrows():
    col = row['feat']
    v = blocks[row['block']][col].to_numpy(float)
    oof = np.empty(len(v))
    t0 = time.time()
    for tr, te in folds:
        oof[te] = LGBMRegressor(**P).fit(X.iloc[tr], v[tr]).predict(X.iloc[te])
    ss = ((v - v.mean()) ** 2).sum()
    r2 = 1 - ((v - oof) ** 2).sum() / ss if ss else 1.0
    red.append({"feat": col, "block": row['block'], "r2": r2,
                "rho_absmax": row['rho_absmax'],
                **{f"rho_{c}": row[f"rho_{c}"] for c in CELLS}})
    print(f"  {col:28s} R2={r2:+.3f}  |rho|max={row['rho_absmax']:.3f}  [{time.time()-t0:.0f}s]",
          flush=True)
R = pd.DataFrame(red).sort_values("r2")
R.to_csv('results/screen_redundancy.csv', index=False)
print("\nSurvivors (R2 < 0.4):")
print(R[R.r2 < 0.4].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
