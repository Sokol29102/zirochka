"""The organizers' scoring, reimplemented from Submission/scoring_leaflet.pdf.

Blocks: S1 adjusted AUPRC (21), S2 Spearman on true actives (18),
S3 double-capped log2 RMSE on true actives (15), S4 cell-type discrimination (21).

One deliberate difference from the leaflet, for LOCAL use only: `r_hi`.
The leaflet's R_hi was computed on the benchmark actives and is tighter than
anything we can reproduce from the training split (leaflet 0.4911/0.6976/0.3858
vs 0.6614/0.7677/0.4345 from training actives), because the leaflet's was
computed on the benchmark actives while K is the training actives' mean. Scoring
a local fold with the leaflet constants therefore understates S3 badly: at the
current model it puts mtubes and tcell at a flat zero and returns 0.24-0.32, all
of it hepa, against 1.48-1.63 in fold mode. Tuning on the leaflet-mode total
tunes hepa alone. Pass `r_hi="fold"` to recompute it on the fold being scored;
pass `r_hi="leaflet"` only when you want the pessimistic official-constant
number, and do not read a local zero as S3 being out of reach.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .data import CELLS

R_LO = 0.1247
LEAFLET_R_HI = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
LEAFLET_KAPPA = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}
PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


@dataclass
class Score:
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0
    s4: float = 0.0
    detail: dict = field(default_factory=dict)

    @property
    def total(self) -> float:
        return self.s1 + self.s2 + self.s3 + self.s4

    def __str__(self) -> str:
        return (f"S1 {self.s1:5.2f}/21  S2 {self.s2:5.2f}/18  "
                f"S3 {self.s3:5.2f}/15  S4 {self.s4:5.2f}/21  = {self.total:5.2f}/75")


def score(y_true: dict[str, np.ndarray], y_pred: dict[str, np.ndarray],
          r_hi: str | dict[str, float] = "fold") -> Score:
    """`y_true`/`y_pred` are log2 activities per cell type; NaN marks unmeasured."""
    out = Score()
    for cell in CELLS:
        yt, yp = np.asarray(y_true[cell], float), np.asarray(y_pred[cell], float)
        m = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[m], yp[m]
        if yt.size == 0:
            continue
        active = yt > 0
        pi = active.mean()

        # Block 1 -- adjusted AUPRC over all benchmark sequences.
        if 0 < pi < 1:
            auprc = average_precision_score(active, yp)
            s1 = 7 * _clip01((auprc - pi) / (1 - pi))
        else:
            auprc, s1 = float("nan"), 0.0
        out.s1 += s1

        # Blocks 2 and 3 -- true actives only.
        if active.sum() >= 3:
            rho = spearmanr(yt[active], yp[active]).statistic
            rho = 0.0 if not np.isfinite(rho) else rho
            s2 = 6 * _clip01(rho)
            rmse = float(np.sqrt(np.mean((yp[active] - yt[active]) ** 2)))
            if r_hi == "leaflet":
                hi = LEAFLET_R_HI[cell]
            elif r_hi == "fold":
                # RMSE of the constant predictor kappa on this fold's actives,
                # kappa itself taken from the leaflet (it does reproduce exactly).
                hi = float(np.sqrt(np.mean((LEAFLET_KAPPA[cell] - yt[active]) ** 2)))
            else:
                hi = float(r_hi[cell])
            s3 = 5 * _clip01((hi - rmse) / (hi - R_LO)) if hi > R_LO else 0.0
        else:
            rho, rmse, hi, s2, s3 = float("nan"), float("nan"), float("nan"), 0.0, 0.0
        out.s2 += s2
        out.s3 += s3
        out.detail[cell] = {"n": int(yt.size), "pi": float(pi), "auprc": float(auprc),
                            "rho_active": float(rho), "rmse": float(rmse), "r_hi": float(hi),
                            "s1": s1, "s2": s2, "s3": s3}

    # Block 4 -- Spearman of predicted vs measured delta-log2, over the three pairs.
    rhos = []
    for a, b in PAIRS:
        ta, tb = np.asarray(y_true[a], float), np.asarray(y_true[b], float)
        pa, pb = np.asarray(y_pred[a], float), np.asarray(y_pred[b], float)
        m = np.isfinite(ta) & np.isfinite(tb) & np.isfinite(pa) & np.isfinite(pb)
        if m.sum() < 3:
            continue
        r = spearmanr(ta[m] - tb[m], pa[m] - pb[m]).statistic
        r = 0.0 if not np.isfinite(r) else float(r)
        rhos.append(r)
        out.detail[f"delta_{a}_{b}"] = {"n": int(m.sum()), "rho": r}
    if rhos:
        out.s4 = 21 * _clip01(float(np.mean(rhos)))
    return out


def constant_baseline(y_true: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Predict kappa_c everywhere. This is the floor the leaflet defines:
    a submission that does not beat it scores zero on S3 (and zero on S4, since
    every predicted delta is then a constant)."""
    n = len(next(iter(y_true.values())))
    return {c: np.full(n, LEAFLET_KAPPA[c]) for c in CELLS}
