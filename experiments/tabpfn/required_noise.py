"""Inverse question: how noisy would the assay have to be for label noise ALONE
to explain the Spearman we actually get among true actives?

Same generative model as `noise_ceiling.py`. For each cell type, sigma is
searched so that a PERFECT predictor of true activity would score exactly the
rho we observe. The resulting sigma is then translated back into the RSD it
implies under the organizers' own reading (mean of three replicates, reference
measured without error), so the answer is in the units of their assumption.
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np
from scipy.stats import spearmanr
from ires.data import CELLS, load_train

LOG2E = 1.0 / np.log(2.0)
# What the production model actually reaches on true actives, per cell type.
OBSERVED = {'mtubes': 0.198, 'tcell': 0.404, 'hepa': 0.522}
B = 300


def rho_ceiling(v, sigma, seed, B=B):
    """Mean Spearman(perfect prediction, redrawn labels) over that cell type's
    true actives, actives selected on the redrawn (noisy) value as scoring does."""
    rng = np.random.default_rng(seed)
    var = float(np.var(v))
    k = np.sqrt(max(0.0, 1.0 - sigma ** 2 / var))
    t = v.mean() + k * (v - v.mean())
    out = []
    for _ in range(B):
        yp = t + rng.normal(0.0, sigma, size=len(t))
        a = yp > 0
        if a.sum() < 3:
            continue
        r = spearmanr(yp[a], t[a]).statistic
        if np.isfinite(r):
            out.append(r)
    return float(np.mean(out)) if out else np.nan


def solve(v, target, seed, lo=0.02, hi=2.0, iters=28):
    """rho_ceiling falls monotonically in sigma, so a bisection is enough."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rho_ceiling(v, mid, seed) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    df = load_train(sys.argv[1])
    print("To explain our observed rho by label noise alone, the assay would need:")
    print(f"{'cell':8s} {'observed rho':>12s} {'sigma_log2':>11s} {'implied RSD':>12s} "
          f"{'vs assumed 15%':>15s}")
    for c in CELLS:
        v = df['log2_' + c].astype(float).to_numpy()
        v = v[np.isfinite(v)]
        s = solve(v, OBSERVED[c], seed=20261220 + hash(c) % 1000)
        # invert sigma = log2(e) * rsd / sqrt(3)
        rsd = s * np.log(2.0) * np.sqrt(3.0)
        print(f"{c:8s} {OBSERVED[c]:12.3f} {s:11.3f} {rsd*100:11.0f}% "
              f"{rsd/0.15:14.0f}x")
    print("\nSame model, same selection-on-noise effect as the ceiling run. "
          "A number far above 15% means measurement reliability is not what is "
          "holding this block down.")


if __name__ == '__main__':
    main()
