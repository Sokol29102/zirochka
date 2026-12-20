"""TabPFN standing in for LightGBM inside our architecture, plus the per-cell
hybrid that is the best configuration measured (see notes/tabpfn.md).

Built with PriorLabs-TabPFN. TabPFN v2 and its checkpoints are distributed under
the Prior Labs License 1.1 (Apache 2.0 plus an attribution clause); a verbatim
copy is in LICENSE-PriorLabs-TabPFN.txt at the repository root.

Nothing in this module is reached unless a caller asks for it. `ires.model` is
untouched and the LightGBM path stays bit-identical, which matters because this
project's measurement protocol depends on an unchanged arm staying comparable.

Two design points worth knowing before changing anything here:

* **The weights are not pickled.** A fitted TabPFN holds a ~71 MB checkpoint,
  and there are ten estimators in the full architecture. Fitting is cheap -- 2.2 s
  on all 1686 rows, because it mostly just stores the context -- so this class
  pickles the training frame and rebuilds its estimators on demand instead.
  `__getstate__` drops them; `_ensure` puts them back. A saved model is therefore
  a few hundred kilobytes and loads without the network.
* **No sample weights.** TabPFN v2.2.1 has no `sample_weight` on `fit` (it
  arrives in the 10.x line, which requires a Prior Labs account token). The
  noise-band down-weighting that `ires.model` applies cannot be given to it. That
  is a real asymmetry and it is why the published comparison removes the
  weighting from both arms; see notes/tabpfn.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .data import CELLS
from .model import PAIRS, IresModel, rank_gauss
from .seed import SEED

#: TabPFN ensemble members per estimator. 1 is what every published number on
#: this project was measured with; 4 (the library default) costs three times the
#: time and is unmeasured here.
N_ESTIMATORS = 1

#: Checked on this machine: with the checkpoints already in the TabPFN cache a
#: full fit and predict runs with HF_HUB_OFFLINE=1, so a submission does not
#: need the network. Relocate the cache with TABPFN_MODEL_CACHE_DIR, and set
#: TABPFN_DISABLE_TELEMETRY=1 -- the package otherwise posts usage events.
OFFLINE_NOTE = "requires the TabPFN checkpoint cache; no network at inference"


def _reg():
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(n_estimators=N_ESTIMATORS, device="cpu",
                           random_state=SEED, ignore_pretraining_limits=True)


def _clf():
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(n_estimators=N_ESTIMATORS, device="cpu",
                            random_state=SEED, ignore_pretraining_limits=True)


@dataclass
class TabPFNIresModel:
    """Our production architecture with every estimator replaced by TabPFN.

    Three direct heads, three delta heads, three actives-only heads and the hepa
    detection classifier, with the same masks, the same rank transform, the same
    reconciliation algebra and the same standardisation as `ires.model`. Measured
    at +2.053 against the production baseline, positive on all three partitions.
    """

    delta_weight: float = 0.35
    actives_weight: float = 0.2
    hepa_classifier_weight: float = 0.30
    rank_targets: bool = True
    actives_stat_splits: int = 3

    def __post_init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.cell_models_: dict = {}
        self.delta_models_: dict = {}
        self.actives_models_: dict = {}
        self.actives_stats_: dict = {}
        self.hepa_clf_ = None
        self.hepa_clf_stats_ = (0.0, 1.0)
        self._fitted = False

    # -- persistence ------------------------------------------------------
    # The estimators are derived data: they are the training frame plus a
    # checkpoint. Keeping them out of the pickle is what makes a saved model
    # small enough to ship.

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for k in ("cell_models_", "delta_models_", "actives_models_", "hepa_clf_"):
            state[k] = {} if k != "hepa_clf_" else None
        state["_fitted"] = False
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def _ensure(self) -> None:
        """Rebuild the estimators from the stored context, once.

        `with_stats=False` is the point of this path. The actives-head
        standardisation and the hepa logit's mean and sd are *results*, not
        estimators, and they survive the pickle -- so recomputing them on load
        would be both wasteful and wrong-headed: the out-of-fold statistics must
        stay exactly the ones the weights were chosen against. Recomputing them
        was also what made loading slow: between them they predict over the full
        1686-row training frame several times, which is minutes on CPU, against
        seconds for the fits themselves.
        """
        if self._fitted:
            return
        if getattr(self, "X_", None) is None:
            raise RuntimeError("TabPFNIresModel was never fitted")
        self._fit_estimators(self.X_, self.y_, self.groups_, with_stats=False)
        self._fitted = True

    # -- fitting ----------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: dict, groups: np.ndarray | None = None):
        self._reset()
        self.X_ = X.copy()
        self.y_ = {c: np.asarray(y[c], float).copy() for c in CELLS}
        self.groups_ = None if groups is None else np.asarray(groups).copy()
        self._fit_estimators(self.X_, self.y_, self.groups_)
        self._fitted = True
        return self

    def _fit_estimators(self, X, y, groups, with_stats: bool = True) -> None:
        for cell in CELLS:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t)
            target = rank_gauss(t[m]) if self.rank_targets else t[m]
            self.cell_models_[cell] = _reg().fit(X[m], target)
        if self.delta_weight > 0:
            for a, b in PAIRS:
                ta, tb = np.asarray(y[a], float), np.asarray(y[b], float)
                m = np.isfinite(ta) & np.isfinite(tb)
                d = (ta - tb)[m]
                self.delta_models_[(a, b)] = _reg().fit(
                    X[m], rank_gauss(d) if self.rank_targets else d)
        if self.actives_weight > 0:
            for cell in CELLS:
                t = np.asarray(y[cell], float)
                m = np.isfinite(t) & (t > 0)
                at = rank_gauss(t[m]) if self.rank_targets else t[m]
                Xa = X[m]
                mdl = _reg().fit(Xa, at)
                self.actives_models_[cell] = mdl
                if with_stats:
                    g = None if groups is None else np.asarray(groups)[m]
                    self.actives_stats_[cell] = self._actives_stats(Xa, at, mdl, g)
        if self.hepa_classifier_weight > 0:
            t = np.asarray(y["hepa"], float)
            m = np.isfinite(t)
            self.hepa_clf_ = _clf().fit(X[m], (t[m] > 0).astype(int))
            if with_stats:
                lg = self._hepa_logit(X)
                self.hepa_clf_stats_ = (float(lg.mean()), float(lg.std()) or 1.0)

    def _actives_stats(self, Xa, target, mdl, groups) -> tuple:
        """Out-of-fold mean and sd of the actives head, grouped by homology
        cluster where groups are available -- the same reasoning as in
        `ires.model`: in-sample spread overstates it, and a random split puts
        near-identical sequences on both sides and gives that spread back."""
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
            preds[te] = _reg().fit(Xa.iloc[tr], target[tr]).predict(Xa.iloc[te])
        return float(preds.mean()), float(preds.std()) or 1.0

    # -- prediction -------------------------------------------------------

    def _hepa_logit(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.hepa_clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, X: pd.DataFrame) -> dict:
        self._ensure()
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


#: The best configuration measured on this project: TabPFN's full architecture
#: on mtubes and tcell, LightGBM on hepa. 39.923/75 against the production
#: baseline's 37.770, +2.152, positive on every partition.
#:
#: Hepatocytes stay on LightGBM because they are the one cell type where TabPFN
#: loses. That margin is small (+0.100 mean, one partition at +0.015, i.e.
#: inside the +-0.46 between-partition band), so it is kept as corroboration of
#: an already-established finding -- hepa is a different estimation problem,
#: which is why it has a classifier of its own -- and not as a gain of its own.
BEST_SOURCES = {"mtubes": "tabpfn", "tcell": "tabpfn", "hepa": "lgbm"}


@dataclass
class HybridModel:
    """Each cell type's prediction taken from whichever estimator won on it.

    Both underlying models are fitted on the same rows; only the selection at
    predict time differs. Predictions are taken raw, on each model's own scale,
    because that is how the configuration was measured: the calibration step
    afterwards shifts each cell type onto kappa_c and shrinks all three by one
    shared lambda, which is what makes two differently-scaled sources
    comparable. Standardising the columns first was also measured and costs the
    LightGBM arm 0.530 on its own, so it is not done here.
    """

    sources: dict = field(default_factory=lambda: dict(BEST_SOURCES))
    lgbm: IresModel | None = None
    tabpfn: TabPFNIresModel | None = None

    def __post_init__(self) -> None:
        unknown = {c: s for c, s in self.sources.items() if s not in ("lgbm", "tabpfn")}
        if unknown:
            raise ValueError(f"sources must be 'lgbm' or 'tabpfn': {unknown}")
        missing = set(CELLS) - set(self.sources)
        if missing:
            raise ValueError(f"sources is missing cell types: {sorted(missing)}")

    def fit(self, X: pd.DataFrame, y: dict, groups: np.ndarray | None = None):
        want = set(self.sources.values())
        if "lgbm" in want:
            if self.lgbm is None:
                from .model import IresModel as _M
                self.lgbm = _M(0.35, 0.2, rank_targets=True, delta_objective="huber",
                               hepa_classifier_weight=0.30)
            self.lgbm.fit(X, y, groups=groups)
        if "tabpfn" in want:
            if self.tabpfn is None:
                self.tabpfn = TabPFNIresModel()
            self.tabpfn.fit(X, y, groups=groups)
        return self

    def predict(self, X: pd.DataFrame) -> dict:
        cache: dict = {}
        for name in set(self.sources.values()):
            cache[name] = getattr(self, name).predict(X)
        return {c: np.asarray(cache[self.sources[c]][c], float) for c in CELLS}
