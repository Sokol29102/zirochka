"""Is the fold anything more than a GC proxy, and was hairpin_max ever real?"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "src"))
from ires.data import CELLS, load_train
from ires.features import featurize

TSV = sys.argv[1]

df = load_train(TSV)
Xb = featurize(df["sequence"])
st = pd.read_csv(os.path.join(HERE, "data", "struct_feats.csv"))
assert list(st["guid"]) == list(df["guid"])
st = st.drop(columns=["guid"])

gc = Xb["gc"].to_numpy()
ln = Xb["length"].to_numpy()

print("=== 1. was hairpin_max ever a structural feature? ===")
for name in ("hairpin_max", "hairpin_mean"):
    v = Xb[name].to_numpy()
    print(f"  {name:14s} vs mfe        rho {spearmanr(v, st['mfe'])[0]:+.3f}")
    print(f"  {name:14s} vs mfe_per_nt rho {spearmanr(v, st['mfe_per_nt'])[0]:+.3f}")
    print(f"  {name:14s} vs paired_frac rho {spearmanr(v, st['g_paired_frac'])[0]:+.3f}")
print(f"  gc             vs mfe        rho {spearmanr(gc, st['mfe'])[0]:+.3f}")
print(f"  gc             vs mfe_per_nt rho {spearmanr(gc, st['mfe_per_nt'])[0]:+.3f}")

print("\n=== 2. how much of each structure feature is GC + length? ===")
print("  residual rho = Spearman with target after regressing out GC and length")
A = np.column_stack([np.ones_like(gc), gc, ln, gc * gc, gc * ln])


def resid(v):
    v = np.asarray(v, float)
    beta, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ beta


rows = []
for col in st.columns:
    v = st[col].to_numpy()
    if not np.isfinite(v).all() or np.std(v) == 0:
        continue
    rv = resid(v)
    r2_gc = 1 - np.var(rv) / np.var(v)
    row = {"feature": col, "r2_on_gc_len": r2_gc}
    for c in CELLS:
        yt = df[f"log2_{c}"].to_numpy(float)
        m = np.isfinite(yt)
        row[f"rho_{c}"] = spearmanr(v[m], yt[m])[0]
        row[f"res_{c}"] = spearmanr(rv[m], yt[m])[0]
        # among actives only, which is what S2/S3 are scored on
        a = m & (yt > 0)
        row[f"act_{c}"] = spearmanr(rv[a], yt[a])[0]
    rows.append(row)

r = pd.DataFrame(rows).set_index("feature")
pd.set_option("display.width", 200, "display.max_rows", 100)
print(r.round(3).to_string())

print("\n=== 3. strongest residual signal (GC/length removed) ===")
r["best_res"] = r[[f"res_{c}" for c in CELLS]].abs().max(axis=1)
print(r.sort_values("best_res", ascending=False)
       .head(12)[["r2_on_gc_len"] + [f"res_{c}" for c in CELLS]].round(3).to_string())

print("\n=== 4. same, among true actives only (what S2/S3 score) ===")
r["best_act"] = r[[f"act_{c}" for c in CELLS]].abs().max(axis=1)
print(r.sort_values("best_act", ascending=False)
       .head(12)[["r2_on_gc_len"] + [f"act_{c}" for c in CELLS]].round(3).to_string())
