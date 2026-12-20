"""TabPFN standing in for LightGBM inside our own heads.

Same 107 features, same masks, same rank transform. Only the estimator family
changes, which is the whole point: anything else moving would confound the
comparison.

One forced asymmetry, handled by removing it from BOTH arms rather than leaving
it in one. TabPFN v2.2.1 has no `sample_weight` on `fit` -- it arrives in the
10.x line, which needs a Prior Labs licence token and so is not available here
-- so the noise-band down-weighting cannot be applied to it. The comparison is
therefore run with that down-weighting off on both sides: `DirectHeads` takes
the estimator as an argument and is one code path for LightGBM and for TabPFN.
The production baseline keeps its weighting and is reported separately, as the
thing we actually ship.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ires.data import CELLS
from ires.model import PAIRS, rank_gauss, _sample_weights, _delta_weights
from ires.seed import SEED

N_EST = 1          # TabPFN ensemble members. 4 costs 3x the time for nothing
                   # measurable at this size; see notes in the report.


def _reg(**kw):
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(n_estimators=N_EST, device="cpu", random_state=SEED,
                           ignore_pretraining_limits=True, **kw)


def _clf(**kw):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(n_estimators=N_EST, device="cpu", random_state=SEED,
                            ignore_pretraining_limits=True, **kw)


def _lgbm(**kw):
    from lightgbm import LGBMRegressor
    from ires.model import PARAMS
    return LGBMRegressor(**{**PARAMS, **kw})


class DirectHeads:
    """Three direct heads on log2 activity and nothing else.

    `make` builds the estimator, so LightGBM and TabPFN travel the identical
    code path: same mask, same rank transform, same absence of sample weights.
    This is the clean like-for-like, and the only arm pair from which a
    statement about the estimator family may be read.
    """

    def __init__(self, make, rank_targets: bool = True):
        self.make = make
        self.rank_targets = rank_targets
        self.models_: dict[str, object] = {}

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray], groups=None):
        for cell in CELLS:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t)
            target = rank_gauss(t[m]) if self.rank_targets else t[m]
            self.models_[cell] = self.make().fit(X[m], target)
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        return {c: np.asarray(self.models_[c].predict(X), float) for c in CELLS}


class TabPFNFull:
    """Our production architecture with every estimator replaced by TabPFN:
    three direct heads, three delta heads, three actives-only heads and the
    hepa detection classifier. Blend weights and the actives standardisation
    follow `ires.model` exactly."""

    def __init__(self, delta_weight: float = 0.35, actives_weight: float = 0.2,
                 hepa_classifier_weight: float = 0.30, rank_targets: bool = True,
                 actives_stat_splits: int = 3, make_reg=None, make_clf=None):
        # One architecture, either estimator family. Defaults keep every
        # TabPFN number already published by this class unchanged.
        self._reg = make_reg or _reg
        self._clf = make_clf or _clf
        self.delta_weight = delta_weight
        self.actives_weight = actives_weight
        self.hepa_classifier_weight = hepa_classifier_weight
        self.rank_targets = rank_targets
        self.actives_stat_splits = actives_stat_splits
        self.cell_models_: dict[str, object] = {}
        self.delta_models_: dict[tuple, object] = {}
        self.actives_models_: dict[str, object] = {}
        self.actives_stats_: dict[str, tuple] = {}
        self.hepa_clf_ = None
        self.hepa_clf_stats_ = (0.0, 1.0)

    def fit(self, X, y, groups=None):
        from sklearn.model_selection import GroupKFold, KFold
        for cell in CELLS:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t)
            target = rank_gauss(t[m]) if self.rank_targets else t[m]
            self.cell_models_[cell] = self._reg().fit(
                X[m], target)        # v2.2.1 takes no sample_weight
        if self.delta_weight > 0:
            for a, b in PAIRS:
                ta, tb = np.asarray(y[a], float), np.asarray(y[b], float)
                m = np.isfinite(ta) & np.isfinite(tb)
                d = (ta - tb)[m]
                self.delta_models_[(a, b)] = self._reg().fit(
                    X[m], rank_gauss(d) if self.rank_targets else d)
        if self.actives_weight > 0:
            for cell in CELLS:
                t = np.asarray(y[cell], float)
                m = np.isfinite(t) & (t > 0)
                w = _sample_weights(t[m])
                at = rank_gauss(t[m]) if self.rank_targets else t[m]
                Xa = X[m]
                mdl = self._reg().fit(Xa, at)
                self.actives_models_[cell] = mdl
                g = None if groups is None else np.asarray(groups)[m]
                self.actives_stats_[cell] = self._actives_stats(Xa, at, w, mdl, g)
        if self.hepa_classifier_weight > 0:
            t = np.asarray(y["hepa"], float)
            m = np.isfinite(t)
            self.hepa_clf_ = self._clf().fit(X[m], (t[m] > 0).astype(int))
            lg = self._hepa_logit(X)
            self.hepa_clf_stats_ = (float(lg.mean()), float(lg.std()) or 1.0)
        return self

    def _actives_stats(self, Xa, target, w, mdl, groups):
        from sklearn.model_selection import GroupKFold, KFold
        k = max(2, int(self.actives_stat_splits))
        n = len(Xa)
        if self.actives_stat_splits < 2 or n < 3 * k:
            raw = mdl.predict(Xa)
            return float(raw.mean()), float(raw.std()) or 1.0
        if groups is not None and len(np.unique(groups)) >= k:
            folds = list(GroupKFold(n_splits=k).split(Xa, groups=groups))
        else:
            folds = list(KFold(n_splits=k, shuffle=True, random_state=SEED).split(Xa))
        preds = np.empty(n)
        for tr, te in folds:
            sub = self._reg().fit(Xa.iloc[tr], target[tr])
            preds[te] = sub.predict(Xa.iloc[te])
        return float(preds.mean()), float(preds.std()) or 1.0

    def _hepa_logit(self, X):
        p = np.clip(self.hepa_clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, X):
        direct = {c: np.asarray(self.cell_models_[c].predict(X), float) for c in CELLS}
        if self.delta_weight <= 0:
            out = direct
        else:
            deltas = {p: np.asarray(self.delta_models_[p].predict(X), float)
                      for p in PAIRS}
            level = np.mean([direct[c] for c in CELLS], axis=0)
            offs = {
                "mtubes": (deltas[("mtubes", "tcell")] + deltas[("mtubes", "hepa")]) / 3,
                "tcell": (-deltas[("mtubes", "tcell")] + deltas[("tcell", "hepa")]) / 3,
                "hepa": (-deltas[("mtubes", "hepa")] - deltas[("tcell", "hepa")]) / 3,
            }
            w = self.delta_weight
            out = {c: (1 - w) * direct[c] + w * (level + offs[c]) for c in CELLS}
        if self.actives_weight > 0:
            for c in CELLS:
                mu, sd = self.actives_stats_[c]
                raw = np.asarray(self.actives_models_[c].predict(X), float)
                out[c] = out[c] + self.actives_weight * ((raw - mu) / sd)
        if self.hepa_classifier_weight > 0 and self.hepa_clf_ is not None:
            mu, sd = self.hepa_clf_stats_
            out["hepa"] = out["hepa"] + self.hepa_classifier_weight * (
                (self._hepa_logit(X) - mu) / sd)
        return out


class _FrameAdapter:
    """TabICL's `fit` takes arrays, not frames. Thin wrapper so `DirectHeads`
    stays ONE code path across all three estimator families -- the moment a
    family gets its own branch, the comparison stops being a clean swap."""

    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y):
        self.inner.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return np.asarray(self.inner.predict(np.asarray(X, dtype=float)), dtype=float)


def _tabicl(**kw):
    """TabICL, the other pretrained in-context tabular model (Soda/Inria,
    BSD 3-Clause -- no attribution banner and no naming requirement, which is
    the whole reason it is worth measuring).

    Like TabPFN v2.2.1 it has no `sample_weight` on `fit`, so the same
    both-arms-unweighted comparison applies and nothing extra has to be
    stripped. n_estimators is left at 1 to match what every TabPFN number here
    was measured with; its own default is 8.

    Caveat recorded rather than assumed: its pretraining covered roughly 2-100
    features and we are at 107, i.e. just outside the range.
    """
    from tabicl import TabICLRegressor
    return _FrameAdapter(TabICLRegressor(n_estimators=N_EST, device="cpu",
                                         random_state=SEED, **kw))


def _tabicl_clf(**kw):
    """TabICL's classifier, for the hepa detection head."""
    from tabicl import TabICLClassifier
    return _FrameAdapterClf(TabICLClassifier(n_estimators=N_EST, device="cpu",
                                             random_state=SEED, **kw))


class _FrameAdapterClf(_FrameAdapter):
    """As `_FrameAdapter`, plus the probability call the hepa head needs."""

    def fit(self, X, y):
        self.inner.fit(np.asarray(X, dtype=float), np.asarray(y))
        return self

    def predict_proba(self, X):
        return np.asarray(self.inner.predict_proba(np.asarray(X, dtype=float)),
                          dtype=float)
