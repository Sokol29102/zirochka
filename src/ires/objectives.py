"""Custom LightGBM objectives aimed at what the scoring leaflet actually reads.

MEASURED AND REJECTED. Eight variants over three shuffled grouped-CV
partitions, every one at or below the baseline, from -0.09 for the mildest to
-0.81 for the one that replaces both the loss and the target scale. The
rank-gaussian transform in `model.rank_gauss` had already collected this gain;
an explicit pairwise loss is a second parameterisation of the same thing. Kept
in the tree because the negative result is worth more than the file costs --
see experiments/rank_objective_results.md before trying it again.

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
* ``"cross"``   -- only pairs that straddle the activity threshold count at full
                   weight (`labels` says which rows are active). That is the
                   ordering S1 is scored on and nothing else: within-active and
                   within-inactive order is left to the other blocks' heads.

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

WEIGHTINGS = ("flat", "gap", "lambda", "cross")

#: Weight of a pair that does not straddle the activity threshold, under "cross".
CROSS_OTHER = 0.2


def _pair_weights(y: np.ndarray, weighting: str,
                  sample_weight: np.ndarray | None,
                  labels: np.ndarray | None = None) -> np.ndarray:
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
    elif weighting == "cross":
        if labels is None:
            raise ValueError('weighting "cross" needs `labels`')
        lab = np.asarray(labels, bool)
        w = np.where(lab[:, None] != lab[None, :], 1.0, CROSS_OTHER)
    else:
        raise ValueError(f"unknown pair weighting {weighting!r}")
    if sample_weight is not None:
        sw = np.asarray(sample_weight, float)
        w = w * sw[:, None] * sw[None, :]
    return w


def pairwise_rank_objective(y: np.ndarray, weighting: str = "flat",
                            sigma: float = 1.0,
                            sample_weight: np.ndarray | None = None,
                            labels: np.ndarray | None = None):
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
    w = (_pair_weights(y, weighting, sample_weight, labels) * better).astype(np.float32)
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


def composite_objective(y: np.ndarray, labels: np.ndarray,
                        w_cross: float = 1.0, w_within: float = 1.0,
                        w_inactive: float = 0.2, w_level: float = 1.0,
                        sigma: float = 1.0,
                        sample_weight: np.ndarray | None = None):
    """One objective shaped like the four blocks a cell head's number feeds.

    Each cell type is predicted by one number and that one number is read by
    three blocks at once, so the objective that matches the scorer is a sum, not
    a choice:

    * pairs straddling the activity threshold  -> S1, adjusted AUPRC (21 pts)
    * pairs inside the actives                 -> S2, Spearman on actives (18)
    * squared error on the actives alone       -> S3, RMSE against kappa (15)

    The ranking terms fix no scale; the squared-error term is restricted to the
    actives, which both anchors the scale where S3 measures it and keeps the
    lower tail (down to -8.5, where no block awards anything) out of the
    gradient. `w_inactive` keeps a little pressure on order inside the
    inactives, which S1 still sees through its ranking of the negatives.
    """
    y = np.asarray(y, float)
    lab = np.asarray(labels, bool)
    n = len(y)
    better = (y[:, None] - y[None, :]) > 0
    pw = np.where(lab[:, None] != lab[None, :], w_cross,
                  np.where(lab[:, None] & lab[None, :], w_within, w_inactive))
    if sample_weight is not None:
        sw = np.asarray(sample_weight, float)
        pw = pw * sw[:, None] * sw[None, :]
    w = (pw * better).astype(np.float32)
    scale = np.float32(max(n, 1))
    sig = np.float32(sigma)
    # The level term carries one residual per active row against the pairwise
    # term's ~n per row, so it is divided by the same row count the pairwise
    # term is and multiplied up by `w_level` only.
    lev = np.zeros(n, np.float32)
    lev[lab] = np.float32(w_level)
    if sample_weight is not None:
        # The noise-band rows are down-weighted in the level term too: a row
        # whose measured log2 is inside the assay floor is an active only by
        # the sign of noise, and its value is the last thing S3 should chase.
        lev *= np.asarray(sample_weight, np.float32)
    yf = y.astype(np.float32)
    rows = max(1, min(n, int(2e6 // max(n, 1))))

    def objective(y_true: np.ndarray, y_pred: np.ndarray):
        s = np.asarray(y_pred, np.float32).ravel()
        if len(s) != n:
            raise ValueError(f"objective built for n={n}, got {len(s)}")
        grad = np.zeros(n, np.float32)
        hess = np.zeros(n, np.float32)
        for lo in range(0, n, rows):
            hi = min(lo + rows, n)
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
        grad += lev * (s - yf)
        hess += lev
        return grad.astype(np.float64), np.maximum(hess.astype(np.float64), 1e-6)

    return objective
