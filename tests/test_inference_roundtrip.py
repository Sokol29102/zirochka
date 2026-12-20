"""End-to-end guard on the thing most likely to break on submission day.

On the day we get an unlabelled benchmark, run `scripts/predict.py` on it, and
submit the result. There is no second attempt, and the failure modes are dull:
a column order that drifted, a non-positive ratio, a NaN from a sequence the
featuriser had not seen, a model artefact missing a key. This test drives the
whole chain on synthetic data -- train, freeze, predict, validate -- so those
break here rather than at 11:45.

No organizers' data and no network. Runs in a few seconds.
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ires.calibrate import apply_calibration, fit_calibration, to_ratio
from ires.cv import oof_predictions
from ires.data import CELLS, REL_COLS, SUBMISSION_COLS
from ires.features import featurize
from ires.models import build
from ires.seed import SEED


def _fake_sequences(n: int, rng: np.random.Generator) -> list[str]:
    """Lengths spanning the real 300-1000 nt range, varied GC."""
    seqs = []
    for _ in range(n):
        length = int(rng.integers(300, 1001))
        gc = rng.uniform(0.35, 0.60)
        probs = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
        seqs.append("".join(rng.choice(list("ACGT"), size=length, p=probs)))
    return seqs


def _fake_training_frame(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seqs = _fake_sequences(n, rng)
    lengths = np.array([len(s) for s in seqs], float)
    df = pd.DataFrame({
        "guid": [f"g{i:04d}" for i in range(n)],
        "sequence": seqs,
        "length": lengths.astype(int),
        # several sequences per cluster, as in the real data
        "cluster": rng.integers(0, n // 3, n),
    })
    for i, cell in enumerate(CELLS):
        signal = (lengths - lengths.mean()) / lengths.std()
        df[f"log2_{cell}"] = signal * (1.0 - i) + rng.normal(0, 1.2, n) - 0.5
    # mimic the 88 rows with no hepatocyte measurement
    df.loc[rng.choice(n, 12, replace=False), "log2_hepa"] = np.nan
    return df


@pytest.fixture(scope="module")
def artefact(tmp_path_factory) -> Path:
    """Train a small gbm on synthetic data and freeze it like train.py does."""
    df = _fake_training_frame()
    y = {c: df[f"log2_{c}"].to_numpy(float) for c in CELLS}
    X = featurize(df["sequence"])
    factory = build("gbm")
    oof = oof_predictions(X, y, df["cluster"].to_numpy(), factory, n_splits=3)
    centers, lam = fit_calibration(oof, y)
    model = factory().fit(X, y)

    path = tmp_path_factory.mktemp("model") / "final.pkl"
    with path.open("wb") as fh:
        pickle.dump({"model": model, "centers": centers, "lambda": lam,
                     "seed": SEED, "model_name": "gbm",
                     "feature_names": list(X.columns)}, fh)
    return path


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    """A benchmark template: guid and sequence filled, predictions empty."""
    rng = np.random.default_rng(99)
    seqs = _fake_sequences(40, rng)
    df = pd.DataFrame({"guid": [f"b{i:04d}" for i in range(len(seqs))],
                       "sequence": seqs})
    for col in REL_COLS:
        df[col] = ""
    path = tmp_path_factory.mktemp("template") / "template.csv"
    df[list(SUBMISSION_COLS)].to_csv(path, index=False)
    return path


def test_predict_script_produces_a_valid_submission(artefact, template, tmp_path):
    out = tmp_path / "submission_test.csv"
    run = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "predict.py"),
         "--model", str(artefact), "--template", str(template), "--out", str(out)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert run.returncode == 0, f"predict.py failed:\n{run.stdout}\n{run.stderr}"
    assert out.exists()

    sub = pd.read_csv(out)
    original = pd.read_csv(template, dtype=str)

    assert list(sub.columns) == list(SUBMISSION_COLS)
    assert len(sub) == len(original)
    # guid and sequence are carried through unchanged -- the scorer joins on them
    assert sub["guid"].tolist() == original["guid"].tolist()
    assert sub["sequence"].tolist() == original["sequence"].tolist()

    for col in REL_COLS:
        values = sub[col].to_numpy(float)
        assert np.isfinite(values).all(), f"{col}: non-finite ratio"
        assert (values > 0).all(), f"{col}: ratio <= 0 would be rejected"


def test_validate_script_accepts_that_submission(artefact, template, tmp_path):
    out = tmp_path / "submission_ok.csv"
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "predict.py"),
         "--model", str(artefact), "--template", str(template), "--out", str(out)],
        cwd=REPO, check=True, capture_output=True, text=True,
    )
    run = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "validate_submission.py"),
         str(out), "--template", str(template)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert run.returncode == 0, f"validator rejected a good submission:\n{run.stdout}\n{run.stderr}"


def test_validator_rejects_a_non_positive_ratio(artefact, template, tmp_path):
    """The guard has to actually guard: zero is the classic rejection."""
    out = tmp_path / "submission_bad.csv"
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "predict.py"),
         "--model", str(artefact), "--template", str(template), "--out", str(out)],
        cwd=REPO, check=True, capture_output=True, text=True,
    )
    sub = pd.read_csv(out)
    sub.loc[0, "rel_mtubes"] = 0.0
    sub.to_csv(out, index=False)

    run = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "validate_submission.py"),
         str(out), "--template", str(template)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert run.returncode != 0, "validator accepted a zero ratio"


def test_to_ratio_never_emits_zero_or_inf():
    """to_ratio is the last thing between a log2 prediction and a rejection."""
    log2 = {c: np.array([-50.0, -1.0, 0.0, 1.0, 50.0, 500.0]) for c in CELLS}
    ratios = to_ratio(log2)
    for cell in CELLS:
        assert np.isfinite(ratios[cell]).all(), f"{cell}: non-finite"
        assert (ratios[cell] > 0).all(), f"{cell}: non-positive"


def test_calibration_round_trips_through_the_artefact(artefact):
    """A frozen artefact must carry everything predict.py reads from it."""
    with artefact.open("rb") as fh:
        art = pickle.load(fh)
    for key in ("model", "centers", "lambda", "seed", "feature_names"):
        assert key in art, f"artefact is missing {key!r}"

    rng = np.random.default_rng(7)
    X = featurize(_fake_sequences(10, rng))[art["feature_names"]]
    log2 = art["model"].predict(X)
    calibrated = apply_calibration(log2, art["centers"], art["lambda"])
    for cell in CELLS:
        assert np.isfinite(calibrated[cell]).all()


# --- bonus task: the single-cell-type specialist ------------------------------
#
# The bonus rule is about the *training set*: only the specified cell type's
# MPRA data may go into it. That is not something a reviewer can see in a CSV,
# so it has to be a property of the code, and these tests are what hold it.

@pytest.fixture(scope="module")
def bonus_artefact(tmp_path_factory) -> Path:
    """Freeze a hepa-only specialist the way `train.py --only-cell hepa` does."""
    from ires.calibrate import fit_single_cell_calibration

    cells = ("hepa",)
    df = _fake_training_frame()
    y = {c: df[f"log2_{c}"].to_numpy(float) for c in cells}
    X = featurize(df["sequence"])
    factory = build("gbm", cells=cells)
    oof = oof_predictions(X, y, df["cluster"].to_numpy(), factory, n_splits=3, cells=cells)
    centers, lam = fit_single_cell_calibration(oof, y, "hepa")
    model = factory().fit(X, y)

    path = tmp_path_factory.mktemp("bonus") / "bonus_hepa.pkl"
    with path.open("wb") as fh:
        pickle.dump({"model": model, "centers": centers, "lambda": lam,
                     "seed": SEED, "model_name": "gbm", "cells": list(cells),
                     "only_cell": "hepa", "feature_names": list(X.columns)}, fh)
    return path


def test_specialist_never_sees_another_cell_types_labels():
    """The bonus rule, as a test: fitting must not touch mtubes or tcell, even
    when they are handed over. A dict with only `hepa` in it is the proof --
    anything reading another cell type raises KeyError here."""
    df = _fake_training_frame()
    X = featurize(df["sequence"])
    model = build("gbm", cells=("hepa",))().fit(
        X, {"hepa": df["log2_hepa"].to_numpy(float)})
    assert set(model.cell_models_) == {"hepa"}
    assert model.delta_models_ == {}, "a delta head reads a second cell type"
    assert set(model.predict(X)) == {"hepa"}


def test_specialist_submission_is_valid_and_constant_outside_its_column(
        bonus_artefact, template, tmp_path):
    """The file still has three columns, so the validator accepts it, but the
    two it did not predict are a visible constant rather than a quiet guess."""
    out = tmp_path / "submission_bonus.csv"
    run = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "predict.py"),
         "--model", str(bonus_artefact), "--template", str(template), "--out", str(out)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert run.returncode == 0, f"predict.py failed:\n{run.stdout}\n{run.stderr}"

    sub = pd.read_csv(out)
    assert list(sub.columns) == list(SUBMISSION_COLS)
    assert sub["rel_hepa"].nunique() > 1, "the predicted column is constant"
    for cell in ("mtubes", "tcell"):
        assert sub[f"rel_{cell}"].nunique() == 1, f"rel_{cell} should be the kappa filler"

    check = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "validate_submission.py"),
         str(out), "--template", str(template)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert check.returncode == 0, f"validator rejected it:\n{check.stdout}\n{check.stderr}"


def test_single_cell_score_is_out_of_18_not_75():
    """Reporting a specialist as x/75 would understate it fourfold, and S4 has
    no pair to be computed from."""
    from ires.scoring import score

    y = {"hepa": np.array([-1.0, 0.5, 1.0, 2.0, 1.5, -0.3])}
    p = {"hepa": np.array([-0.8, 0.4, 1.2, 1.9, 1.4, -0.1])}
    s = score(y, p, cells=("hepa",))
    assert s.max_total == 18
    assert not s.s4_scored and s.s4 == 0.0


def test_bonus_weights_are_not_the_main_weights_halved():
    """The bonus pays 3/3/3, the main task 7/6/5. Halving the main total is
    close enough to look right and wrong enough to misreport the score, so the
    weights are a parameter rather than a division."""
    from ires.scoring import BONUS_POINTS, MAIN_POINTS, score

    rng = np.random.default_rng(3)
    truth = rng.normal(0.3, 1.0, 200)
    pred = truth + rng.normal(0, 0.8, 200)
    y, p = {"hepa": truth}, {"hepa": pred}

    main = score(y, p, cells=("hepa",), points=MAIN_POINTS)
    bonus = score(y, p, cells=("hepa",), points=BONUS_POINTS)

    assert main.max_total == 18 and bonus.max_total == 9
    # Same blocks, same predictions, different weights -- so halving the main
    # total does NOT reproduce the bonus total.
    assert abs(bonus.total - main.total / 2) > 1e-6
    for got, want in ((bonus.s1, 3.0), (bonus.s2, 3.0), (bonus.s3, 3.0)):
        assert got <= want + 1e-9
