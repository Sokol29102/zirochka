"""The deliverables name environment.yml, so the repo ships three dependency
files: pyproject.toml (the installable package), environment.yml (conda) and
requirements.txt (pip). Three files that must agree is three chances to edit one
and forget the others, and the failure surfaces as a version skew nobody can
reproduce. These tests make that a red suite instead.

Also checks the two conditions the organizers state outright: a fixed seed, and
an inference script that takes a submission-formatted CSV without predictions
and writes the submission format.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CORE = ("numpy", "scipy", "pandas", "scikit-learn", "lightgbm")


def _pyproject_core() -> dict[str, str]:
    """Read [project].dependencies without tomllib, which is 3.11+ (this repo
    supports 3.10) and without adding a tomli dependency just for one test."""
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.M | re.S)
    assert block, "could not find [project].dependencies in pyproject.toml"
    return dict(m.groups() for m in
                re.finditer(r'"([A-Za-z0-9_.\-]+)==([^"]+)"', block.group(1)))


def _pinned(path: Path) -> dict[str, str]:
    """Every `name==version` in a file, ignoring comments."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().lstrip("- ").strip()
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([0-9][^\s]*)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def test_core_pins_agree_across_the_three_dependency_files():
    pyproject = _pyproject_core()
    assert set(pyproject) == set(CORE), "core dependency set changed"

    for name in ("environment.yml", "requirements.txt"):
        pins = _pinned(REPO / name)
        for package, version in pyproject.items():
            assert package in pins, f"{name} is missing {package}"
            assert pins[package] == version, (
                f"{name} pins {package}=={pins[package]}, "
                f"pyproject.toml pins {version}"
            )


def test_environment_yml_installs_the_package():
    """Otherwise `conda env create` leaves `import ires` broken."""
    text = (REPO / "environment.yml").read_text(encoding="utf-8")
    assert re.search(r"^\s*-\s*-e\s+\.\s*$", text, re.M), \
        "environment.yml does not install the package (`-e .`)"


def test_the_seed_is_fixed_and_every_entry_point_sets_it():
    from ires.seed import SEED

    assert isinstance(SEED, int)
    for script in ("train.py", "predict.py", "evaluate.py"):
        text = (REPO / "scripts" / script).read_text(encoding="utf-8")
        assert "set_global_seed()" in text, f"{script} does not set the seed"


def test_predict_script_documents_the_required_interface():
    """Deliverable 2: an inference script taking a submission-formatted CSV
    without predictions and writing the submission format."""
    from ires.data import SUBMISSION_COLS

    assert list(SUBMISSION_COLS) == [
        "guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"
    ], "submission columns no longer match the organizers' format"

    run = subprocess.run([sys.executable, str(REPO / "scripts" / "predict.py"), "--help"],
                         cwd=REPO, capture_output=True, text=True)
    assert run.returncode == 0
    for flag in ("--model", "--template", "--out"):
        assert flag in run.stdout, f"predict.py lost {flag}"
