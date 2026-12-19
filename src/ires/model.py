"""Model: one LightGBM regressor per cell type on log2 activity, plus explicit
delta heads for the three cell-type pairs (block S4 is worth 21 points and
three independent regressions model it only by accident), plus an actives-only
head per cell type (block S2 is scored on true actives alone, and a regressor
fitted on a 12%-active population barely ranks inside that minority).

Rows with an unmeasured cell type are dropped for that cell type's model only --
never dropped from the frame, because the 88 rows missing hepa are not missing
at random: 59% of them are active in both other cell types versus 8% of
complete rows, so dropping them would remove a quarter of the mtubes and tcell
positives.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from scipy.stats import norm, rankdata
from sklearn.model_selection import GroupKFold, KFold

from .data import CELLS
from .scoring import R_LO
from .seed import SEED

PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))

PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    # Capacity was the single biggest lever left, but the knob is
    # min_child_samples, not num_leaves. An earlier ladder moved the two
    # together (31/25, 63/15, 127/10, 255/5 -> 36.03, 36.70, 37.13, 37.38) and
    # credited num_leaves; on 1348 training rows the trees actually reached
    # 31/58/84/162 leaves, i.e. num_leaves was not binding above 63 and
    # min_child_samples was doing the work. Swept on its own at num_leaves=255,
    # paired over three shuffled partitions, difference against mcs=5:
    #   1 +0.09   2 +0.20   3 +0.14   8 +0.04   12 -0.05   20 -0.43
    # A shallow plateau at 2-3, positive on all three partitions, and below 2
    # it stops paying. Worth +0.2, so the lever is now exhausted.
    num_leaves=255,
    min_child_samples=2,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=4,
    verbose=-1,
)


# Deliberately NOT derived from PARAMS. The mtubes actives head is fitted on
# 207 rows; inheriting a large num_leaves lets it memorise instead of rank, in
# the one head whose entire job is block S2. These are its own numbers and a
# sweep over PARAMS must not reach them -- see `actives_params` below.
ACTIVES_PARAMS = {
    **{k: v for k, v in PARAMS.items()
       if k not in ("num_leaves", "min_child_samples", "n_estimators")},
    "n_estimators": 300,
    "num_leaves": 15,
    "min_child_samples": 20,
}

# Rows whose measured log2 sits inside +/- R_LO are inside the assay's own noise
# floor (15 % RSD over n=3 replicates). Scoring still labels them active or not
# by the sign alone, so for 40 mtubes, 32 tcell and 167 hepa rows the label is
# close to a coin flip. Fitting them at full weight teaches the model that noise.
# Down-weighting is worth +0.47; the plateau is flat from 0.1 to 0.2, and
# dropping them outright is slightly worse (+0.22) than keeping them cheaply.
NOISE_BAND_WEIGHT = 0.2


# Hepatocytes are a different estimation problem from the other two cell types,
# and the organizers allow a different model per cell type. Prevalence there is
# 0.560 against 0.123 and 0.178 -- a balanced problem, not a rare-event one --
# the target sd is 1.10 against 2.71 and 2.81, no feature reaches |rho| 0.2, the
# correlation with the other two cell types is negative, and neither the length
# threshold nor the Yn-Xm-AUG motif applies. A regressor minimising squared
# error on a tight target is the wrong estimator for its detection block, so
# hepa gets a classifier of its own, fitted on the sign of its label, and its
# standardised logit is added to hepa's prediction alone.
#
# The obvious first guess -- that so little univariate signal means hepa wants
# LESS capacity -- was measured and is wrong: num_leaves 15 / 7 / 31-with-
# reg_lambda-20 all lose (-0.27 / -0.35 / -0.15 total), monotonically and on
# every paired partition. Its signal is in interactions, not in main effects.
HEPA_CLF_PARAMS = {
    **{k: v for k, v in PARAMS.items() if k not in ("num_leaves", "n_estimators")},
    "n_estimators": 400,
    "num_leaves": 31,
}


def _sample_weights(target: np.ndarray) -> np.ndarray:
    w = np.ones(len(target))
    w[np.isfinite(target) & (np.abs(target) <= R_LO)] = NOISE_BAND_WEIGHT
    return w


# A difference of two independent measurements carries sqrt(2) times the noise
# of one, so deltas below this are not distinguishable from zero. It matters
# most for the mtubes-tcell pair, the weakest of the three in block S4: 133 of
# its 1686 deltas sit inside the floor, against 35 and 33 for the other pairs.
DELTA_FLOOR = R_LO * float(np.sqrt(2))


def rank_gauss(v: np.ndarray) -> np.ndarray:
    """Rank-gaussianise, then put back the original mean and sd.

    Three of the four scoring blocks read only ranks, but every head minimises
    squared error on raw log2, whose lower tail reaches -8.5. Those rows
    dominate the gradient and buy nothing on any ranking block. Rescaling to
    the original location and spread keeps delta reconciliation and the
    calibration step in the same units they expect.
    """
    r = rankdata(v) / (len(v) + 1.0)
    z = norm.ppf(r)
    return float(v.mean()) + float(v.std() or 1.0) * (z - z.mean()) / (z.std() or 1.0)


def _delta_weights(delta: np.ndarray) -> np.ndarray:
    w = np.ones(len(delta))
    w[np.isfinite(delta) & (np.abs(delta) <= DELTA_FLOOR)] = NOISE_BAND_WEIGHT
    return w


@dataclass
class IresModel:
    """`delta_weight` blends the direct per-cell predictions with what the
    pairwise delta heads imply. `actives_weight` adds the standardised
    actives-only head on top. 0 disables either."""
    delta_weight: float = 0.0
    actives_weight: float = 0.0
    params: dict | None = None
    actives_params: dict | None = None
    #: Overrides for one cell type's actives head, on top of `actives_params`.
    #: ACTIVES_PARAMS was sized for the mtubes head's 207 active rows; hepa has
    #: 895, so the same small head may simply be underfitted there. Default
    #: None keeps every cell type on the shared parameters.
    actives_params_cell: dict | None = None
    actives_stat_splits: int = 3
    rank_targets: bool = False
    delta_objective: str | None = None
    #: Reconciliation share for hepa alone. None follows `delta_weight`; 0
    #: leaves hepa's number to its own head entirely.
    hepa_delta_weight: float | None = None
    #: Weight of the hepa detection classifier's standardised logit. 0 disables it.
    hepa_classifier_weight: float = 0.0

    def __post_init__(self) -> None:
        self.params_ = {**PARAMS, **(self.params or {})}
        self.actives_params_ = {**ACTIVES_PARAMS, **(self.actives_params or {})}
        self.actives_params_cell_ = {
            c: {**self.actives_params_, **((self.actives_params_cell or {}).get(c) or {})}
            for c in CELLS}
        self.cell_models_: dict[str, LGBMRegressor] = {}
        self.delta_models_: dict[tuple[str, str], LGBMRegressor] = {}
        self.actives_models_: dict[str, LGBMRegressor] = {}
        # Standardisation fitted at training time, so a prediction never depends
        # on which other rows happen to be in the same benchmark file.
        self.actives_stats_: dict[str, tuple[float, float]] = {}
        self.hepa_clf_: LGBMClassifier | None = None
        self.hepa_clf_stats_: tuple[float, float] = (0.0, 1.0)

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray],
            groups: np.ndarray | None = None) -> "IresModel":
        """`groups` is the homology cluster per row. The actives-head
        standardisation splits on it; without it that split falls back to
        plain KFold, which leaks motifs between homologous sequences and
        widens the sd it measures."""
        for cell in CELLS:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t)
            # Masks and weights always come from the raw target: the noise band
            # is defined on the measured log2 scale and the active set by its
            # sign, and neither survives a rank transform.
            target = rank_gauss(t[m]) if self.rank_targets else t[m]
            self.cell_models_[cell] = LGBMRegressor(**self.params_).fit(
                X[m], target, sample_weight=_sample_weights(t[m]))
        if self.delta_weight > 0:
            for a, b in PAIRS:
                ta, tb = np.asarray(y[a], float), np.asarray(y[b], float)
                m = np.isfinite(ta) & np.isfinite(tb)
                d = (ta - tb)[m]
                dp = dict(self.params_)
                if self.delta_objective:
                    dp["objective"] = self.delta_objective
                self.delta_models_[(a, b)] = LGBMRegressor(**dp).fit(
                    X[m], rank_gauss(d) if self.rank_targets else d,
                    sample_weight=_delta_weights(d))
        if self.actives_weight > 0:
            for cell in CELLS:
                t = np.asarray(y[cell], float)
                m = np.isfinite(t) & (t > 0)
                w = _sample_weights(t[m])
                at = rank_gauss(t[m]) if self.rank_targets else t[m]
                ap = self.actives_params_cell_[cell]
                mdl = LGBMRegressor(**ap).fit(X[m], at, sample_weight=w)
                self.actives_models_[cell] = mdl
                g = None if groups is None else np.asarray(groups)[m]
                self.actives_stats_[cell] = self._actives_stats(X[m], at, w, mdl, g, ap)
        if self.hepa_classifier_weight > 0:
            t = np.asarray(y["hepa"], float)
            m = np.isfinite(t)
            # The sign is the label the detection block reads, so the classifier
            # is fitted on it directly, at full weight: down-weighting the noise
            # band would be down-weighting precisely the rows whose sign is the
            # question. The noise band is handled by the regression heads.
            self.hepa_clf_ = LGBMClassifier(**HEPA_CLF_PARAMS).fit(
                X[m], (t[m] > 0).astype(int))
            lg = self._hepa_logit(X)
            self.hepa_clf_stats_ = (float(lg.mean()), float(lg.std()) or 1.0)
        return self

    def _hepa_logit(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.hepa_clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        direct = {c: self.cell_models_[c].predict(X) for c in CELLS}
        if self.delta_weight <= 0:
            return self._add_hepa_clf(X, self._add_actives(X, direct))
        # Reconcile: keep the mean level from the direct heads, but let the
        # delta heads set the spread between cell types.
        deltas = {p: self.delta_models_[p].predict(X) for p in PAIRS}
        level = np.mean([direct[c] for c in CELLS], axis=0)
        # Least-squares solution for offsets whose pairwise differences match
        # the predicted deltas and whose mean is zero.
        offs = {
            "mtubes": (deltas[("mtubes", "tcell")] + deltas[("mtubes", "hepa")]) / 3,
            "tcell": (-deltas[("mtubes", "tcell")] + deltas[("tcell", "hepa")]) / 3,
            "hepa": (-deltas[("mtubes", "hepa")] - deltas[("tcell", "hepa")]) / 3,
        }
        out = {}
        for c in CELLS:
            w = self.delta_weight
            if c == "hepa" and self.hepa_delta_weight is not None:
                w = self.hepa_delta_weight
            out[c] = (1 - w) * direct[c] + w * (level + offs[c])
        return self._add_hepa_clf(X, self._add_actives(X, out))

    def _actives_stats(self, Xa: pd.DataFrame, target: np.ndarray, w: np.ndarray,
                       mdl: LGBMRegressor, groups: np.ndarray | None,
                       params: dict | None = None) -> tuple[float, float]:
        """Mean and sd of the actives head's predictions, taken out of fold.

        Everything here is already restricted to that cell type's active rows,
        and `target` is the same transformed target the head itself was fitted
        on. Both matter: the z-score added at `actives_weight` has to sit on the
        scale the weight was chosen against, and before this was fixed the fold
        models were fitted on the raw log2 while the head they standardise was
        fitted on `rank_gauss` of it, so mu and sd came from a different target
        space entirely. The population is the active rows in both branches --
        taking the fallback over the whole frame, including rows this head was
        never fitted for, made the two branches non-comparable.

        Taking the statistics in sample -- predicting the very rows the head was
        just fitted on -- overstates the spread, which is the reason for the
        folds. They are grouped by homology cluster where groups are available,
        because a random split puts near-identical sequences on both sides and
        gives back the in-sample spread it was meant to avoid.
        """
        k = max(2, int(self.actives_stat_splits))
        n = len(Xa)
        if self.actives_stat_splits < 2 or n < 3 * k:
            raw = mdl.predict(Xa)
            return float(raw.mean()), float(raw.std()) or 1.0
        seed = self.params_.get("random_state", SEED)
        if groups is not None and len(np.unique(groups)) >= k:
            folds = list(GroupKFold(n_splits=k).split(Xa, groups=groups))
        else:
            folds = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(Xa))
        preds = np.empty(n)
        for tr, te in folds:
            sub = LGBMRegressor(**(params or self.actives_params_)).fit(
                Xa.iloc[tr], target[tr], sample_weight=w[tr])
            preds[te] = sub.predict(Xa.iloc[te])
        return float(preds.mean()), float(preds.std()) or 1.0

    def _add_actives(self, X: pd.DataFrame, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.actives_weight <= 0:
            return out
        for c in CELLS:
            mu, sd = self.actives_stats_[c]
            z = (self.actives_models_[c].predict(X) - mu) / sd
            out[c] = out[c] + self.actives_weight * z
        return out

    def _add_hepa_clf(self, X: pd.DataFrame,
                      out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Add the hepa detection classifier's standardised logit to hepa alone.

        Every block reads the same one number per cell type, so this cannot buy
        S1 without also moving S2 and S3; both are measured rather than assumed.
        The standardisation is fitted at training time for the same reason the
        actives heads' is -- a prediction must not depend on which other rows
        happen to share the benchmark file.
        """
        if self.hepa_classifier_weight <= 0 or self.hepa_clf_ is None:
            return out
        mu, sd = self.hepa_clf_stats_
        out["hepa"] = out["hepa"] + self.hepa_classifier_weight * (
            (self._hepa_logit(X) - mu) / sd)
        return out
