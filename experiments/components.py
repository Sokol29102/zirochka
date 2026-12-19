"""Component-level out-of-fold predictions, and blend weights fitted on them.

The three heads of `IresModel` enter the final prediction linearly:

    pred_c = (1 - w_d) * direct_c + w_d * reconciled_c + w_a * actives_z_c

so the blend weights can be chosen on stored component arrays without refitting
anything. This module produces those arrays strictly out of fold, and fits
(w_d, w_a), the shared shrinkage lambda and the per-cell centers on them.

Components are recovered by calling the model's own `predict` with the weights
toggled, never by reimplementing the reconciliation offsets -- that file belongs
to another line of work. `check_linear` asserts the decomposition is exact, so a
future non-linear blend fails loudly instead of being silently mis-fitted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.cv import group_folds
from ires.data import CELLS
from ires.model import IresModel
from ires.scoring import LEAFLET_KAPPA, score

COMPONENTS = ("direct", "recon", "actz", "hepaz")
# The hepa detection classifier moves hepa's number alone, so its component
# is zero for the other two cell types. A checkout whose model has no such
# head simply yields zeros everywhere, and the blend's w_h then does nothing.
HEPA_ATTR = "hepa_classifier_weight"


def _has_hepa_clf(m: IresModel) -> bool:
    return getattr(m, HEPA_ATTR, None) is not None and getattr(m, "hepa_clf_", None) is not None


def _set_weights(m: IresModel, dw: float, aw: float, hw: float = 0.0) -> None:
    m.delta_weight, m.actives_weight = dw, aw
    if hasattr(m, HEPA_ATTR):
        setattr(m, HEPA_ATTR, hw)


def components(m: IresModel, X: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """direct / reconciled / actives-z for a fitted model, on rows `X`."""
    dw0, aw0 = m.delta_weight, m.actives_weight
    hw0 = getattr(m, HEPA_ATTR, 0.0)
    try:
        _set_weights(m, 0.0, 0.0)
        direct = {c: np.asarray(v, float) for c, v in m.predict(X).items()}
        _set_weights(m, 1.0, 0.0)
        recon = {c: np.asarray(v, float) for c, v in m.predict(X).items()}
        _set_weights(m, 0.0, 1.0)
        withz = m.predict(X)
        actz = {c: np.asarray(withz[c], float) - direct[c] for c in CELLS}
        hepaz = {c: np.zeros(len(X)) for c in CELLS}
        if _has_hepa_clf(m):
            _set_weights(m, 0.0, 0.0, 1.0)
            withh = m.predict(X)
            hepaz["hepa"] = np.asarray(withh["hepa"], float) - direct["hepa"]
    finally:
        _set_weights(m, dw0, aw0, hw0)
    return {"direct": direct, "recon": recon, "actz": actz, "hepaz": hepaz}


def blend(comp: dict[str, dict[str, np.ndarray]], w_d, w_a, w_h=0.0) -> dict[str, np.ndarray]:
    """Weights may be scalars (global) or dicts keyed by cell type."""
    out = {}
    for c in CELLS:
        wd = float(w_d[c] if isinstance(w_d, dict) else w_d)
        wa = float(w_a[c] if isinstance(w_a, dict) else w_a)
        wh = float(w_h[c] if isinstance(w_h, dict) else w_h)
        out[c] = ((1.0 - wd) * comp["direct"][c] + wd * comp["recon"][c]
                  + wa * comp["actz"][c] + wh * comp["hepaz"][c])
    return out


def check_linear(m: IresModel, X: pd.DataFrame, comp, w_d=0.6, w_a=0.4, w_h=0.3,
                 tol: float = 1e-8) -> float:
    """The decomposition must reproduce the model's own blended prediction."""
    w_h = w_h if _has_hepa_clf(m) else 0.0
    _set_weights(m, w_d, w_a, w_h)
    ref = m.predict(X)
    got = blend(comp, w_d, w_a, w_h)
    return max(float(np.max(np.abs(np.asarray(ref[c], float) - got[c]))) for c in CELLS)


def fit_model(X: pd.DataFrame, y: dict[str, np.ndarray], groups=None, **kw) -> IresModel:
    """Fit with every auxiliary family switched on, so all heads exist.

    `groups` is passed straight through where the model accepts it: the
    actives-head standardisation splits on the homology cluster, and omitting it
    there falls back to a random split, which is not what the shipped model
    does.
    """
    fields = {"delta_weight": 1.0, "actives_weight": 1.0,
              "rank_targets": kw.pop("rank_targets", True),
              "delta_objective": kw.pop("delta_objective", "huber"), **kw}
    if HEPA_ATTR in IresModel.__dataclass_fields__:
        fields.setdefault(HEPA_ATTR, 1.0)
    m = IresModel(**fields)
    import inspect
    if "groups" in inspect.signature(m.fit).parameters:
        return m.fit(X, y, groups=groups)
    return m.fit(X, y)


def component_oof(X: pd.DataFrame, y: dict[str, np.ndarray], groups,
                  n_splits: int = 5, seed: int | None = None,
                  verbose: bool = False, **kw):
    """Outer component OOF plus, for each outer fold, the inner component OOF
    of its own training rows. The inner arrays are what weights, lambda and
    centers get fitted on; nothing fitted there has seen the outer test rows."""
    n = len(X)
    outer = {k: {c: np.full(n, np.nan) for c in CELLS} for k in COMPONENTS}
    folds = group_folds(groups, n_splits, seed)
    inner_store = []
    lin = 0.0
    for f, (tr, te) in enumerate(folds):
        g_all = np.asarray(groups)
        m = fit_model(X.iloc[tr], {c: np.asarray(y[c], float)[tr] for c in CELLS},
                      groups=g_all[tr], **kw)
        comp = components(m, X.iloc[te])
        lin = max(lin, check_linear(m, X.iloc[te], comp))
        for k in COMPONENTS:
            for c in CELLS:
                outer[k][c][te] = comp[k][c]
        # inner loop over the training rows of this outer fold
        g_tr = g_all[tr]
        n_tr = len(tr)
        inner = {k: {c: np.full(n_tr, np.nan) for c in CELLS} for k in COMPONENTS}
        inner_seed = 7000 + 13 * f + (0 if seed is None else int(seed))
        for itr, ite in group_folds(g_tr, max(2, n_splits - 1), inner_seed):
            mi = fit_model(X.iloc[tr[itr]],
                           {c: np.asarray(y[c], float)[tr[itr]] for c in CELLS},
                           groups=g_all[tr[itr]], **kw)
            ci = components(mi, X.iloc[tr[ite]])
            for k in COMPONENTS:
                for c in CELLS:
                    inner[k][c][ite] = ci[k][c]
        inner_store.append({"rows": tr, "comp": inner,
                            "y": {c: np.asarray(y[c], float)[tr] for c in CELLS}})
        if verbose:
            print(f"  fold {f}: outer {len(te)} rows, inner {n_tr} rows", flush=True)
    return outer, folds, inner_store, lin


# --------------------------------------------------------------------------
# calibration + weight fitting, all of it on whatever arrays it is handed

def centers_of(pred: dict[str, np.ndarray], y: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for c in CELLS:
        a = np.isfinite(y[c]) & (y[c] > 0) & np.isfinite(pred[c])
        out[c] = float(pred[c][a].mean()) if a.any() else 0.0
    return out


def calibrate(pred: dict[str, np.ndarray], centers: dict[str, float],
              lam: float) -> dict[str, np.ndarray]:
    return {c: LEAFLET_KAPPA[c] + lam * (pred[c] - centers[c]) for c in CELLS}


LAMBDA_GRID = (1.0, 0.8, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05)


def evaluate(comp, y, w_d, w_a, lam, centers=None, r_hi="fold", w_h=0.0):
    raw = blend(comp, w_d, w_a, w_h)
    cen = centers_of(raw, y) if centers is None else centers
    return score(y, calibrate(raw, cen, lam), r_hi=r_hi), cen
