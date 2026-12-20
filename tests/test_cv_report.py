"""Guards on the cross-validation diagnostics in `ires.cv`.

The pooled score is the number we report. These tests pin the two properties
that make the extra diagnostics worth printing rather than merely decorative:
the pooled score must stay exactly what it was before the diagnostics existed,
and the scale flag must actually fire when the folds are pushed apart.

Synthetic data, no organizers' files, no network.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ires.cv import cv_report, cv_score, oof_predictions, zscore_by_fold
from ires.data import CELLS
from ires.features import featurize
from ires.models import build

from test_inference_roundtrip import _fake_training_frame


@pytest.fixture(scope="module")
def fitted():
    df = _fake_training_frame(n=180, seed=3)
    y = {c: df[f"log2_{c}"].to_numpy(float) for c in CELLS}
    X = featurize(df["sequence"])
    groups = df["cluster"].to_numpy()
    rep, oof, fold_id = cv_report(X, y, groups, build("gbm"), n_splits=3)
    return rep, oof, fold_id, X, y, groups


def test_pooled_matches_cv_score(fitted):
    """The report must not change the headline number, only add context."""
    rep, _, _, X, y, groups = fitted
    plain, _ = cv_score(X, y, groups, build("gbm"), n_splits=3)
    assert rep.pooled.total == pytest.approx(plain.total)
    for block in ("s1", "s2", "s3", "s4"):
        assert getattr(rep.pooled, block) == pytest.approx(getattr(plain, block))


def test_every_row_predicted_exactly_once(fitted):
    """Each fold id is set once, so the pooled score uses no row twice."""
    _, oof, fold_id, X, _, _ = fitted
    assert (fold_id >= 0).all()
    assert len(fold_id) == len(X)
    assert set(np.unique(fold_id)) == {0, 1, 2}


def test_per_fold_scores_present_and_finite(fitted):
    rep = fitted[0]
    assert len(rep.per_fold) == 3
    assert np.isfinite(rep.fold_mean) and np.isfinite(rep.fold_std)
    assert rep.fold_std >= 0


def test_zscore_by_fold_standardises_each_fold():
    fold_id = np.repeat([0, 1, 2], 40)
    rng = np.random.default_rng(0)
    pred = {c: rng.normal(5 * i, 2 + i, 120) for i, c in enumerate(CELLS)}
    z = zscore_by_fold(pred, fold_id)
    for c in CELLS:
        for k in range(3):
            m = fold_id == k
            assert z[c][m].mean() == pytest.approx(0, abs=1e-9)
            assert z[c][m].std() == pytest.approx(1, abs=1e-9)


def test_scale_gap_is_small_when_folds_agree(fitted):
    """Folds fitted the same way share a scale, so the flag must stay quiet."""
    rep = fitted[0]
    assert rep.scale_gap < 5.0


def test_scale_gap_grows_when_a_fold_is_shifted(fitted):
    """The flag has to be sensitive to the thing it claims to detect: shift one
    fold's predictions far from the rest and the gap must widen."""
    rep, oof, fold_id, _, y, _ = fitted
    from ires.scoring import score

    drifted = {c: np.array(v, float) for c, v in oof.items()}
    for c in CELLS:
        drifted[c][fold_id == 0] += 25.0
    gap_before = rep.scale_gap
    gap_after = abs(score(y, drifted).total
                    - score(y, zscore_by_fold(drifted, fold_id)).total)
    assert gap_after > gap_before


def test_frame_for_model_routes_each_model():
    """`scripts/train.py` and `scripts/evaluate.py` share this one choice, so a
    model is never measured on an input its author did not expect."""
    from ires.features import frame_for_model

    df = _fake_training_frame(n=60, seed=7)
    tabular = frame_for_model(df, "gbm")
    assert tabular.shape[0] == len(df) and tabular.shape[1] > 1
    assert "sequence" not in tabular.columns
    for name in ("cnn", "ridge"):
        raw = frame_for_model(df, name)
        assert list(raw.columns) == ["sequence"]
        assert len(raw) == len(df)


def test_oof_predictions_default_signature_unchanged():
    """`with_folds` is opt-in: existing callers keep getting a bare dict."""
    df = _fake_training_frame(n=120, seed=5)
    y = {c: df[f"log2_{c}"].to_numpy(float) for c in CELLS}
    X = featurize(df["sequence"])
    out = oof_predictions(X, y, df["cluster"].to_numpy(), build("gbm"), n_splits=3)
    assert isinstance(out, dict) and set(out) == set(CELLS)
