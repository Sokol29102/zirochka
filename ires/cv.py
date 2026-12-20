"""Grouped cross-validation. The grouping key is `cluster` and nothing else:
sequence-identity clusters share homology, so a random split leaks.

The headline number is the *pooled* score: every row is predicted once, by the
fold that held it out, and `scoring.score` is called once on all of them. That
is how the benchmark is scored -- one file, one metric -- and it is steadier
than averaging five folds, because `mtubes` has only 207 actives in total and a
Spearman over ~41 of them per fold is mostly noise.

`cv_report` adds two diagnostics that the pooled number alone cannot give:

* **per-fold spread.** The pooled score is a single number with no error bar.
  The fold-to-fold standard deviation is the scale on which to read a claimed
  improvement: measured at 0.71 points for `gbm`, so a change worth less than
  that is not distinguishable from noise without a paired or multi-seed check.
* **a scale flag.** Pooling five models' outputs into one ranking assumes they
  are on a comparable scale; if one fold is systematically shifted, S1 and S4
  are distorted. Re-scoring with each fold z-scored separately says how much of
  the pooled score depends on that assumption. A small gap means the pooled
  number is trustworthy. It is a flag, not a fix: z-scoring *as the headline*
  is worse (33.79 vs 34.82 for `gbm`), because the between-fold differences in
  level are partly real signal, not drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import CELLS
from .scoring import Score, score


def oof_predictions(X: pd.DataFrame, y: dict[str, np.ndarray], groups, model_factory,
                    n_splits: int = 5, with_folds: bool = False,
                    cells: tuple[str, ...] | None = None):
    """Out-of-fold predictions. With `with_folds`, also return the fold index of
    every row, which `cv_report` needs and nothing else does.

    `cells` restricts both what is handed to `fit` and what is read back from
    `predict` -- ("hepa",) cross-validates the bonus specialist. The restriction
    has to happen here and not only in the scorer: the bonus rule is about the
    training set, so the other cell types' labels must not reach the model."""
    cells = tuple(cells) if cells is not None else CELLS
    n = len(X)
    oof = {c: np.full(n, np.nan) for c in cells}
    fold_id = np.full(n, -1, dtype=int)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, groups=groups)):
        m = model_factory().fit(X.iloc[tr], {c: np.asarray(y[c], float)[tr] for c in cells})
        p = m.predict(X.iloc[te])
        for c in cells:
            oof[c][te] = p[c]
        fold_id[te] = k
    return (oof, fold_id) if with_folds else oof


def cv_score(X, y, groups, model_factory, n_splits: int = 5,
             r_hi: str = "fold",
             cells: tuple[str, ...] | None = None) -> tuple[Score, dict[str, np.ndarray]]:
    oof = oof_predictions(X, y, groups, model_factory, n_splits, cells=cells)
    return score(y, oof, r_hi=r_hi, cells=cells), oof


def zscore_by_fold(pred: dict[str, np.ndarray], fold_id: np.ndarray) -> dict[str, np.ndarray]:
    """Standardise each fold's predictions separately, per cell type."""
    out = {c: np.full(len(fold_id), np.nan) for c in pred}
    for c in pred:
        v = np.asarray(pred[c], float)
        for k in np.unique(fold_id[fold_id >= 0]):
            m = fold_id == k
            sd = np.nanstd(v[m])
            out[c][m] = (v[m] - np.nanmean(v[m])) / (sd if sd > 0 else 1.0)
    return out


@dataclass
class CvReport:
    """`pooled` is the number to report; the rest says how much to trust it."""
    pooled: Score
    per_fold: list[Score] = field(default_factory=list)
    pooled_zscored: Score | None = None
    fold_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def fold_mean(self) -> float:
        return float(np.mean([s.total for s in self.per_fold])) if self.per_fold else float("nan")

    @property
    def fold_std(self) -> float:
        return float(np.std([s.total for s in self.per_fold])) if self.per_fold else float("nan")

    @property
    def scale_gap(self) -> float:
        """Points between the pooled score and the fold-z-scored one. Large means
        the folds are not on a comparable scale and the pooled number is shaky."""
        if self.pooled_zscored is None:
            return float("nan")
        return abs(self.pooled.total - self.pooled_zscored.total)

    def __str__(self) -> str:
        lines = [f"pooled                 {self.pooled}",
                 f"per-fold               {self.fold_mean:5.2f} +/- {self.fold_std:.2f}"
                 f"  (noise floor: a change under ~{self.fold_std:.2f} is not measurable here)"]
        for k, s in enumerate(self.per_fold):
            lines.append(f"   fold {k}             {s}")
        if self.pooled_zscored is not None:
            # The 2-point threshold was read off the 75-point scale; on the
            # 18-point bonus scale the same drift is worth proportionally less.
            tol = 2.0 * self.pooled.max_total / 75.0
            lines.append(f"pooled, fold-z-scored  {self.pooled_zscored.total:5.2f}"
                         f"/{self.pooled.max_total:.0f}"
                         f"   scale gap {self.scale_gap:.2f}"
                         f"  ({'folds share a scale' if self.scale_gap < tol else 'FOLDS DRIFTED - pooled score is unreliable'})")
        for c, st in self.fold_stats.items():
            lines.append(f"   {c:7s} fold means {st['means']}  spread {st['spread']:.3f}"
                         f" = {st['spread_rel']:.0%} of sd")
        return "\n".join(lines)


def cv_report(X, y, groups, model_factory, n_splits: int = 5,
              r_hi: str = "fold",
              cells: tuple[str, ...] | None = None,
              points: tuple[float, float, float] | None = None
              ) -> tuple[CvReport, dict[str, np.ndarray], np.ndarray]:
    """Pooled score plus the two diagnostics. Returns (report, oof, fold_id)."""
    cells = tuple(cells) if cells is not None else CELLS
    oof, fold_id = oof_predictions(X, y, groups, model_factory, n_splits,
                                   with_folds=True, cells=cells)
    rep = CvReport(pooled=score(y, oof, r_hi=r_hi, cells=cells, points=points))

    for k in range(n_splits):
        m = fold_id == k
        if not m.any():
            continue
        rep.per_fold.append(score({c: np.asarray(y[c], float)[m] for c in cells},
                                  {c: oof[c][m] for c in cells}, r_hi=r_hi,
                                  cells=cells, points=points))

    rep.pooled_zscored = score(y, zscore_by_fold(oof, fold_id), r_hi=r_hi,
                               cells=cells, points=points)

    for c in cells:
        means = [float(np.nanmean(oof[c][fold_id == k])) for k in range(n_splits)]
        sd = float(np.nanstd(oof[c]))
        spread = max(means) - min(means)
        rep.fold_stats[c] = {"means": [round(v, 3) for v in means], "spread": spread,
                             "spread_rel": spread / sd if sd > 0 else float("nan")}
    return rep, oof, fold_id
