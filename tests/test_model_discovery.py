"""Guards on discovering a model by filename.

A model is meant to be one new file: drop `ires/models/<name>.py` publishing
`MODEL = YourModel` and `--model <name>` works. The failure that matters is the
silent one -- a file that is found but wired up wrong -- so these tests check
that the errors say what to fix, and that a discovered model really is built
fresh per fold like the builtins are.

The temporary model is written to a tmp directory appended to the package's
`__path__`, never into the source tree: a test that leaves a file in
`ires/models/` would change `MODELS` for every later run.
"""
from __future__ import annotations

import importlib
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import ires.models as models
from ires.data import CELLS

TOY = textwrap.dedent('''
    """A model that predicts a constant, to test wiring and nothing else."""
    import numpy as np
    from ires.data import CELLS

    class ToyModel:
        instances = 0

        def __init__(self, value=0.5):
            self.value = value
            ToyModel.instances += 1

        def fit(self, X, y):
            self.n_cols_ = X.shape[1]
            return self

        def predict(self, X):
            return {c: np.full(len(X), self.value) for c in CELLS}

    MODEL = ToyModel
''')


@pytest.fixture
def plugin_dir(tmp_path):
    """Make `tmp_path` a second home for `ires.models`, then undo it."""
    models.__path__.append(str(tmp_path))
    importlib.invalidate_caches()
    yield tmp_path
    models.__path__.remove(str(tmp_path))
    for name in [m for m in sys.modules if m.startswith("ires.models.toy")]:
        del sys.modules[name]
    importlib.invalidate_caches()


def _write(plugin_dir: Path, name: str, body: str) -> None:
    (plugin_dir / f"{name}.py").write_text(body, encoding="utf-8")
    importlib.invalidate_caches()


def test_builtins_still_resolve_without_discovery():
    """The submission path must not start depending on a directory scan."""
    assert models.BUILTIN_MODELS == ("gbm", "cnn", "ridge")
    for name in models.BUILTIN_MODELS:
        assert callable(models.build(name))


def test_discovery_lists_models_and_nothing_else():
    """`base.py` and `__init__.py` live here too and are not models."""
    found = models.discovered_models()
    assert "base" not in found and "__init__" not in found
    assert not set(found) & set(models.BUILTIN_MODELS)
    assert models.MODELS[:3] == models.BUILTIN_MODELS


def test_a_dropped_file_is_built_and_runs(plugin_dir):
    _write(plugin_dir, "toy", TOY)
    factory = models.build("toy")
    X = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0)})
    y = {c: np.random.default_rng(0).normal(size=10) for c in CELLS}

    first, second = factory(), factory()
    assert first is not second, "cv needs a fresh model per fold"

    pred = first.fit(X, y).predict(X)
    assert set(pred) == set(CELLS)
    assert all(np.isfinite(v).all() and len(v) == len(X) for v in pred.values())


def test_kwargs_reach_a_discovered_model(plugin_dir):
    _write(plugin_dir, "toy", TOY)
    X = pd.DataFrame({"a": np.arange(4.0)})
    y = {c: np.zeros(4) for c in CELLS}
    pred = models.build("toy", value=3.25)().fit(X, y).predict(X)
    assert pred["hepa"][0] == pytest.approx(3.25)


def test_needs_sequences_defaults_to_tabular_and_can_be_declared(plugin_dir):
    _write(plugin_dir, "toy", TOY)
    assert models.needs_sequences("toy") is False
    _write(plugin_dir, "toyseq", TOY + "\nNEEDS_SEQUENCES = True\n")
    assert models.needs_sequences("toyseq") is True
    assert models.needs_sequences("gbm") is False
    assert models.needs_sequences("cnn") is True


def test_missing_model_names_the_file_to_create():
    with pytest.raises(ValueError, match=r"ires/models/nope\.py"):
        models.build("nope")


def test_file_without_MODEL_says_what_to_add(plugin_dir):
    _write(plugin_dir, "toy", "class Half:\n    pass\n")
    with pytest.raises(ValueError, match="MODEL = YourModel"):
        models.build("toy")


def test_MODEL_must_be_a_class_not_an_instance(plugin_dir):
    _write(plugin_dir, "toy", TOY + "\nMODEL = ToyModel()\n")
    with pytest.raises(ValueError, match="must be the class"):
        models.build("toy")
