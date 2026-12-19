"""How much of the 75 points is reachable at all, given how noisy the assay is.

The training file carries no replicate columns, no standard errors and no
confidence intervals (19 columns, checked), so the measurement error is not
given directly. Two independent routes:

  Route A -- the organizers' own number. R_lo = 0.1247 log2 units is the band
  inside which they call a change insignificant, i.e. their estimate of the
  assay's own spread. Attenuation then caps any predictor's correlation
  against the OBSERVED label at sqrt(reliability).

  Route B -- the data's own number. Homology clusters hold near-identical
  sequences; the spread of their measurements bounds the noise from above,
  because it also contains whatever real difference the sequences have. It is
  therefore a pessimistic ceiling, and the two routes bracket the answer.
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
from ires.data import CELLS, load_train
from ires.scoring import R_LO, LEAFLET_R_HI, LEAFLET_KAPPA

TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
df = load_train(TRAIN)
y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}

print("columns:", list(df.columns))
print("no replicate / SE / CI column is present\n")

out = {}
print("Route A -- attenuation from the organizers' own noise band R_lo = %.4f" % R_LO)
print(f"{'cell':8s} {'n_act':>6s} {'sd_obs':>7s} {'reliab':>7s} {'r_max':>7s} "
      f"{'S2_cap':>7s} {'S2_now':>7s}")
NOW = {"mtubes": 0.209, "tcell": 0.392, "hepa": 0.545}   # this thread's base OOF
for c in CELLS:
    t = y[c]
    a = np.isfinite(t) & (t > 0)
    sd = float(t[a].std(ddof=1))
    rel = max(0.0, 1 - (R_LO ** 2) / sd ** 2)
    rmax = float(np.sqrt(rel))
    out[c] = {"n_active": int(a.sum()), "sd_active": sd, "reliability": rel,
              "r_max": rmax, "s2_cap": 6 * rmax, "s2_now": 6 * NOW[c]}
    print(f"{c:8s} {a.sum():6d} {sd:7.3f} {rel:7.3f} {rmax:7.3f} "
          f"{6*rmax:7.2f} {6*NOW[c]:7.2f}")
print(f"\nS2 ceiling {sum(v['s2_cap'] for v in out.values()):5.2f}/18, "
      f"now {sum(v['s2_now'] for v in out.values()):5.2f}/18")

# S3: the scorer's own cap is the noise floor. A predictor that is right up to
# the measurement error has RMSE = R_lo exactly, which is where the formula
# awards full marks -- so S3 is not noise-limited in principle, only in practice.
print("\nS3 under the leaflet's R_hi, if RMSE reached the noise floor R_lo:")
for c in CELLS:
    hi = LEAFLET_R_HI[c]
    print(f"  {c:8s} R_hi {hi:.4f} -> S3 = 5 * ({hi:.4f}-{R_LO:.4f})/({hi:.4f}-{R_LO:.4f}) = 5.00")

print("\nRoute B -- spread inside homology clusters")
sizes = df.cluster.value_counts()
multi = sizes[sizes > 1].index
sub = df[df.cluster.isin(multi)]
print(f"{len(multi)} clusters with more than one member, {len(sub)} rows")
print(f"exact duplicate sequences: {int(df.sequence.duplicated().sum())}")

def identity(a: str, b: str) -> float:
    """Ungapped identity of the two sequences over their shared 3' end -- the
    windows the construct actually shares. Cheap and conservative."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    x, z = a[-n:], b[-n:]
    return sum(1 for p, q in zip(x, z) if p == q) / n

rows = []
for cl in multi:
    idx = df.index[df.cluster == cl].tolist()
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            a, b = df.at[idx[i], 'sequence'].upper(), df.at[idx[j], 'sequence'].upper()
            iden = identity(a, b)
            rec = {"cluster": cl, "identity": iden,
                   "dlen": abs(len(a) - len(b))}
            for c in CELLS:
                va, vb = y[c][idx[i]], y[c][idx[j]]
                rec["d_" + c] = abs(va - vb) if np.isfinite(va) and np.isfinite(vb) else np.nan
            rows.append(rec)
P = pd.DataFrame(rows)
P.to_csv('results/cluster_pairs.csv', index=False)
print(f"{len(P)} within-cluster pairs; identity quartiles "
      f"{np.round(np.nanpercentile(P.identity, [25,50,75,90]), 3).tolist()}")
for thr in (0.90, 0.95, 0.98):
    q = P[P.identity >= thr]
    if len(q) < 5:
        print(f"  identity >= {thr}: only {len(q)} pairs, skipped")
        continue
    line = [f"  identity >= {thr}: {len(q):4d} pairs"]
    for c in CELLS:
        d = q["d_" + c].dropna().to_numpy()
        if len(d) < 5:
            line.append(f"{c}: n<5")
            continue
        # |difference of two measurements| -> sd of one, assuming equal noise.
        sd_pair = float(np.sqrt(np.mean(d ** 2) / 2))
        line.append(f"{c}: sd~{sd_pair:.3f} (n={len(d)})")
    print("  ".join(line))
json.dump(out, open('results/reliability_ceiling.json', 'w'), indent=1)
