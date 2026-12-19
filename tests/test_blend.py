"""Guards on the blending helpers in `scripts/blend.py`.

The claim the script rests on is that centring each cell type is free: it is a
shift, so S1, S2 and S4 cannot move, which is what makes models fitted on
different scales blendable without throwing their magnitudes away. If that
stopped holding, every blend number would quietly become a comparison between
differently scaled things.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import blend
from ires.data import CELLS
from ires.scoring import score


@pytest.fixture
def truth_and_pred():
    rng = np.random.default_rng(11)
    n = 300
    y = {c: rng.normal(0, 1.4, n) for c in CELLS}
    pred = {c: y[c] + rng.normal(0, 1.0, n) for c in CELLS}
    return y, pred


def test_centring_leaves_s1_s2_s4_untouched(truth_and_pred):
    y, pred = truth_and_pred
    shifted = {c: v + 7.5 * (i + 1) for i, (c, v) in enumerate(pred.items())}
    before, after = score(y, pred), score(y, blend.centre(shifted))
    for block in ("s1", "s2", "s4"):
        assert getattr(after, block) == pytest.approx(getattr(before, block))


def test_centring_sets_each_cell_mean_to_zero(truth_and_pred):
    _, pred = truth_and_pred
    for v in blend.centre(pred).values():
        assert np.nanmean(v) == pytest.approx(0, abs=1e-12)


def test_ranks_keep_order_and_drop_magnitude(truth_and_pred):
    _, pred = truth_and_pred
    r = blend.to_ranks(pred)
    for c in CELLS:
        assert np.array_equal(np.argsort(r[c]), np.argsort(pred[c]))
        assert r[c].min() == pytest.approx(0) and r[c].max() == pytest.approx(1)


def test_a_blend_with_weight_one_is_the_model_itself(truth_and_pred):
    _, pred = truth_and_pred
    other = {c: -v for c, v in pred.items()}
    mixed = blend.mix([pred, other], (1.0, 0.0))
    for c in CELLS:
        assert np.allclose(mixed[c], pred[c])


def test_identical_models_have_residual_correlation_one(truth_and_pred):
    y, pred = truth_and_pred
    a = blend.residual_vector(pred, y)
    b = blend.residual_vector({c: v + 3.0 for c, v in pred.items()}, y)
    m = np.isfinite(a) & np.isfinite(b)
    assert np.corrcoef(a[m], b[m])[0, 1] == pytest.approx(1.0, abs=1e-9)


def test_load_oof_rejects_a_file_missing_a_cell_type(tmp_path):
    p = tmp_path / "broken.npz"
    np.savez(p, oof_mtubes=np.zeros(5), oof_tcell=np.zeros(5))
    with pytest.raises(ValueError, match="oof_hepa"):
        blend.load_oof(p)
