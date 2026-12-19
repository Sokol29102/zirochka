"""Why the fold adds nothing: how much of each structure feature the existing
107 features already reconstruct, measured out of fold so it is not a fit."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "src"))
from ires.data import CELLS, load_train
from ires.features import featurize

TSV = sys.argv[1]

df = load_train(TSV)
Xb = featurize(df["sequence"])
st = pd.read_csv(os.path.join(HERE, "data", "struct_feats.csv")).drop(columns=["guid"])
groups = df["cluster"].to_numpy()
A = Xb.to_numpy(float)
A = (A - A.mean(0)) / (A.std(0) + 1e-12)

print("out-of-fold R^2 of the existing 107 features predicting each")
print("structure feature, and what signal is left in the residual\n")
print(f"{'feature':24s} {'R2_oof':>7s} {'res_mt':>7s} {'res_tc':>7s} {'res_hp':>7s}")
rows = []
for col in ["open_cost_60", "open_cost_30", "helix_mean", "helix_max",
            "g_unpaired_min", "bpp_long_frac", "t_frac_internal",
            "t_mfe_share", "mfe", "mfe_per_nt", "ens_diversity",
            "g_paired_frac", "t_frac_hairpin", "g_frac_bulge"]:
    v = st[col].to_numpy(float)
    pred = np.zeros_like(v)
    for tr, te in GroupKFold(n_splits=5).split(A, groups=groups):
        m = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(A[tr], v[tr])
        pred[te] = m.predict(A[te])
    r2 = 1 - np.var(v - pred) / np.var(v)
    res = v - pred
    out = [col, r2]
    for c in CELLS:
        yt = df[f"log2_{c}"].to_numpy(float)
        msk = np.isfinite(yt)
        out.append(spearmanr(res[msk], yt[msk])[0])
    rows.append(out)
    print(f"{col:24s} {r2:7.3f} {out[2]:+7.3f} {out[3]:+7.3f} {out[4]:+7.3f}")
