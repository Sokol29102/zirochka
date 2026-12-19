"""Guards on the things that would silently cost points.

Run with `python -m pytest tests/ -q` from the repository root. None of these
need the organizers' data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ires.data import CELLS, FORBIDDEN_FEATURES
from ires.features import featurize
from ires.models import MODELS, build, needs_sequences
from ires.models.base import check_predictions
from ires.scoring import LEAFLET_KAPPA, R_LO, constant_baseline, score


def _synthetic(n: int = 400, seed: int = 0):
    """Labels with a real signal, plus NaNs in hepa like the real data."""
    rng = np.random.default_rng(seed)
    y = {}
    for i, cell in enumerate(CELLS):
        v = rng.normal(-1.0 + i, 2.0, n)
        if cell == "hepa":
            v[rng.choice(n, 20, replace=False)] = np.nan
        y[cell] = v
    return y


def test_constant_kappa_scores_zero():
    """The leaflet defines R_hi as the constant predictor's own error, so the
    constant baseline must score exactly 0 on every block."""
    y = _synthetic()
    s = score(y, constant_baseline(y))
    assert s.total == pytest.approx(0.0, abs=1e-9)


def test_perfect_prediction_scores_full_marks():
    y = _synthetic()
    s = score(y, {c: np.nan_to_num(y[c]) for c in CELLS})
    assert s.total == pytest.approx(75.0, abs=1e-6)


def test_score_is_invariant_to_a_shared_positive_rescaling():
    """S1, S2 and S4 are rank-based; a single shared scale cannot change S4
    either, because every pairwise delta is multiplied by the same number.
    This is why calibration shifts per cell type but shrinks by one lambda."""
    y = _synthetic()
    pred = {c: np.nan_to_num(y[c]) + 0.3 for c in CELLS}
    base = score(y, pred)
    scaled = score(y, {c: 2.0 * pred[c] for c in CELLS})
    assert scaled.s1 == pytest.approx(base.s1)
    assert scaled.s2 == pytest.approx(base.s2)
    assert scaled.s4 == pytest.approx(base.s4)


def test_cluster_is_forbidden_as_a_feature():
    """cluster_id was numbered by descending hepa activity: Spearman -0.997
    against per-cluster mean log2_hepa. It is the CV grouping key only."""
    assert "cluster" in FORBIDDEN_FEATURES
    for col in ("guid", "length"):
        # length is a legitimate feature; guid must never be one
        assert (col in FORBIDDEN_FEATURES) == (col == "guid")


def test_featurize_is_deterministic_and_numeric():
    seqs = ["ACGT" * 100, "GGCCAATT" * 60, "A" * 350]
    a, b = featurize(seqs), featurize(seqs)
    assert a.shape[0] == 3 and a.shape[1] > 50
    assert np.isfinite(a.to_numpy()).all()
    assert (a.to_numpy() == b.to_numpy()).all()


def test_noise_band_constant_matches_the_leaflet():
    assert R_LO == pytest.approx(0.1247)
    assert set(LEAFLET_KAPPA) == set(CELLS)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_builds_and_declares_its_input(name):
    factory = build(name)
    assert callable(factory)
    assert isinstance(needs_sequences(name), bool)


def test_check_predictions_rejects_non_finite():
    good = {c: np.zeros(5) for c in CELLS}
    check_predictions(good, 5, CELLS)
    bad = {c: np.zeros(5) for c in CELLS}
    bad["hepa"][2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        check_predictions(bad, 5, CELLS)
