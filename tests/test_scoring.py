"""Guards on the things that would silently cost points.

Run with `python -m pytest tests/ -q` from the repository root. None of these
need the organizers' data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ires.data import CELLS, FORBIDDEN_FEATURES, SUBMISSION_COLS
from ires.features import featurize
from ires.models import MODELS, build, needs_sequences
from ires.models.base import check_predictions
from ires.scoring import (LEAFLET_KAPPA, R_LO, constant_baseline, score,
                          score_frame, score_submission, to_log2)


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


def _truth_and_pred(n: int = 400, seed: int = 0):
    """Truth plus a correlated prediction, for tests that need both."""
    y = _synthetic(n, seed)
    rng = np.random.default_rng(seed + 100)
    p = {c: np.nan_to_num(y[c]) + rng.normal(0, 0.8, n) for c in CELLS}
    return y, p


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


# --------------------------------------------------------------------------
# The universal entry points: subsets, frames and files.
# --------------------------------------------------------------------------

def _frames(n: int = 120, seed: int = 3):
    """A truth frame and a prediction frame in submission format."""
    rng = np.random.default_rng(seed)
    guid = [f"g{i:04d}" for i in range(n)]
    truth = pd.DataFrame({"guid": guid, "sequence": ["ACGT"] * n})
    pred = pd.DataFrame({"guid": guid, "sequence": ["ACGT"] * n})
    for i, cell in enumerate(CELLS):
        t = rng.normal(-1.0 + i, 2.0, n)
        truth[f"rel_{cell}"] = 2.0 ** t
        pred[f"rel_{cell}"] = 2.0 ** (t + rng.normal(0, 0.8, n))
    return truth[list(SUBMISSION_COLS)], pred[list(SUBMISSION_COLS)]


def test_scoring_a_subset_drops_s4_and_shrinks_the_maximum():
    """The bonus is a single-cell-type model scored on the same metrics minus S4.
    Reporting 15 of 75 instead of 15 of 18 would understate it fourfold."""
    y, p = _truth_and_pred()
    full = score(y, p)
    assert full.max_total == 75
    assert full.s4_scored

    one = score(y, p, cells=("hepa",))
    assert one.cells == ("hepa",)
    assert not one.s4_scored
    assert one.s4 == 0.0
    assert one.max_total == 18  # 7 + 6 + 5
    assert "/18" in str(one) and "n/a" in str(one)

    # the per-cell-type numbers must not change with the company they keep
    assert one.detail["hepa"]["s1"] == pytest.approx(full.detail["hepa"]["s1"])
    assert one.detail["hepa"]["s2"] == pytest.approx(full.detail["hepa"]["s2"])

    two = score(y, p, cells=("mtubes", "tcell"))
    assert two.s4_scored and two.max_total == 21 + 2 * (7 + 6 + 5)


def test_unknown_or_missing_cell_types_raise():
    y, p = _truth_and_pred()
    with pytest.raises(ValueError, match="unknown cell"):
        score(y, p, cells=("liver",))
    with pytest.raises(ValueError, match="no cell types"):
        score(y, p, cells=())
    with pytest.raises(ValueError, match="missing cell types"):
        score({"hepa": y["hepa"]}, p, cells=("mtubes",))


def test_score_frame_joins_on_guid_not_on_row_order():
    """A submission sorted differently from the truth has the right shape and the
    right columns and would score like noise if matched by position."""
    truth, pred = _frames()
    ordered = score_frame(truth, pred)
    shuffled = score_frame(truth, pred.sample(frac=1.0, random_state=11))
    assert shuffled.total == pytest.approx(ordered.total)
    assert ordered.detail["join"]["matched"] == len(truth)


def test_score_frame_rejects_duplicate_ids_and_disjoint_ids():
    truth, pred = _frames()
    with pytest.raises(ValueError, match="duplicate guid"):
        score_frame(truth, pd.concat([pred, pred.iloc[:1]], ignore_index=True))

    other = pred.copy()
    other["guid"] = other["guid"] + "_x"
    with pytest.raises(ValueError, match="no rows in common"):
        score_frame(truth, other)


def test_score_frame_scores_only_the_intersection_and_reports_it():
    truth, pred = _frames()
    out = score_frame(truth, pred.iloc[:80])
    assert out.detail["join"] == {"matched": 80, "truth_only": 40, "pred_only": 0}


def test_to_log2_turns_rejected_ratios_into_nan_not_minus_infinity():
    """A zero ratio has no log2. As -inf it would poison every mean it touches,
    and the block would report a number instead of excluding the row."""
    out = to_log2({"hepa": np.array([1.0, 0.0, -2.0, np.inf, np.nan, 4.0])})["hepa"]
    assert np.isfinite(out[[0, 5]]).all()
    assert out[0] == pytest.approx(0.0) and out[5] == pytest.approx(2.0)
    assert np.isnan(out[[1, 2, 3, 4]]).all()


def test_score_submission_reads_the_file_we_would_hand_in(tmp_path):
    truth, pred = _frames()
    tpath, spath = tmp_path / "truth.csv", tmp_path / "submission_test.csv"
    truth.to_csv(tpath, index=False)
    pred.to_csv(spath, index=False)

    out = score_submission(spath, tpath)
    assert out.total == pytest.approx(score_frame(truth, pred).total)

    bad = tmp_path / "bad.csv"
    pred.drop(columns=["rel_hepa"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="submission columns"):
        score_submission(bad, tpath)


def test_as_dict_round_trips_through_json():
    """The CLI writes --json, so every field has to be JSON-serialisable."""
    y, p = _truth_and_pred()
    payload = json.loads(json.dumps(score(y, p).as_dict()))
    assert payload["max_total"] == 75
    assert set(payload["cells"]) == set(CELLS)
