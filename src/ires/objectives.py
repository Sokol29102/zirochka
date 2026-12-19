"""Custom LightGBM objectives aimed at what the scoring leaflet actually reads.

60 of the 75 points are rank-only (S1 adjusted AUPRC 21, S2 Spearman among
actives 18, S4 Spearman of delta-log2 21); only S3 (15) reads the value itself.
Every head in `model.py` nevertheless minimises squared error on a target whose
lower tail reaches -8.5, so most of the gradient is spent separating rows that
no block distinguishes. The rank-gaussian transform already moved part of the
way; these objectives go the rest of it and optimise order directly.

All of them are pairwise, RankNet-style: for every ordered pair (i, j) with
y_i > y_j the loss is log(1 + exp(-sigma * (s_i - s_j))). Summed over pairs,
that is a smooth upper bound on the number of discordant pairs, i.e. on
Kendall's tau, which is monotone in the Spearman the scorer computes.

Pair weighting is where the three blocks differ:

* ``"flat"``    -- every pair equally. Spearman counts every pair equally, so
                   this is the honest surrogate for S2 and S4.
* ``"gap"``     -- weight |y_i - y_j|. Pairs the assay can actually resolve
                   dominate; near-ties stop driving the fit.
* ``"lambda"``  -- LambdaRank's |dNDCG| with gain 2^rel - 1. Concentrates on the
                   top of the list, which is what AUPRC (S1) rewards.

The newton step LightGBM takes in a leaf is -sum(grad)/sum(hess), so a common
factor on both cancels; grad and hess are still divided by the row count to
keep `min_sum_hessian_in_leaf` on the same scale it has for the L2 heads.

A ranking objective fixes no location and no scale -- its output is an
arbitrary monotone score. Anything downstream that reads values rather than
order (block S3, the delta reconciliation, the calibration step) therefore has
to put the head back into log2 units; see `rank_heads.affine_to`.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

WEIGHTINGS = ("flat", "gap", "lambda")


def _pair_weights(y: np.ndarray, weighting: str,
                  sample_weight: np.ndarray | None) -> np.ndarray:
    """Weight for every ordered pair, as a full n x n matrix (zero off-pairs).

    Row i, column j holds the weight of the pair "i should rank above j"; the
    caller masks it to the pairs where that is actually true.
    """
    n = len(y)
    if weighting == "flat":
        w = np.ones((n, n))
    elif weighting == "gap":
        w = np.abs(y[:, None] - y[None, :])
        mean = w.mean()
        if mean > 0:
            w = w / mean
    elif weighting == "lambda":
        # Relevance from the target's own rank, mapped to [0, 4] so that
        # 2^rel - 1 spans a factor of 15 between the worst and the best row.
        rel = 4.0 * (rankdata(y) - 1) / max(n - 1, 1)
        gain = np.exp2(rel) - 1.0
        pos = rankdata(-y)              # 1 = highest target
        disc = 1.0 / np.log2(pos + 1.0)
        w = np.abs((gain[:, None] - gain[None, :])
                   * (disc[:, None] - disc[None, :]))
        mean = w.mean()
        if mean > 0:
            w = w / mean
    else:
        raise ValueError(f"unknown pair weighting {weighting!r}")
    if sample_weight is not None:
        sw = np.asarray(sample_weight, float)
        w = w * sw[:, None] * sw[None, :]
    return w


def pairwise_rank_objective(y: np.ndarray, weighting: str = "flat",
                            sigma: float = 1.0,
                            sample_weight: np.ndarray | None = None):
    """Return a LightGBM objective callable for a fixed training target.

    The pair structure depends only on the target, so it is built once here
    instead of per boosting iteration. `y` must be the training target in the
    same row order the estimator is fitted on.
    """
    y = np.asarray(y, float)
    n = len(y)
    better = (y[:, None] - y[None, :]) > 0          # i strictly above j
    # float32 and row chunks: the pair matrix is rebuilt every boosting
    # iteration, and at n = 1348 the float64 version costs 100 ms of the ~170 ms
    # an iteration takes. Chunked float32 is the same arithmetic at a third of
    # the time and a tenth of the peak memory.
    w = (_pair_weights(y, weighting, sample_weight) * better).astype(np.float32)
    scale = np.float32(max(n, 1))
    sig = np.float32(sigma)
    rows = max(1, min(n, int(2e6 // max(n, 1))))

    def objective(y_true: np.ndarray, y_pred: np.ndarray):
        s = np.asarray(y_pred, np.float32).ravel()
        if len(s) != n:                             # refit on a different split
            raise ValueError(f"objective built for n={n}, got {len(s)}")
        grad = np.zeros(n, np.float32)
        hess = np.zeros(n, np.float32)
        for lo in range(0, n, rows):
            hi = min(lo + rows, n)
            # p[i, j] = P(score says j above i) for the pairs where y_i > y_j,
            # i.e. the probability the pair is currently discordant.
            p = s[None, :] - s[lo:hi, None]
            p *= sig
            expit(p, out=p)
            a = w[lo:hi] * p
            grad[lo:hi] -= a.sum(axis=1)
            grad += a.sum(axis=0)
            p *= (1.0 - p)
            p *= w[lo:hi]
            hess[lo:hi] += p.sum(axis=1)
            hess += p.sum(axis=0)
        grad *= sig / scale
        hess *= sig * sig / scale
        return grad.astype(np.float64), np.maximum(hess.astype(np.float64), 1e-6)

    return objective
