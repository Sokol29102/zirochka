"""Loading the organizer files. Nothing here looks at labels except to return them."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

CELLS = ("mtubes", "tcell", "hepa")
REL_COLS = tuple(f"rel_{c}" for c in CELLS)
LOG2_COLS = tuple(f"log2_{c}" for c in CELLS)
SUBMISSION_COLS = ("guid", "sequence", *REL_COLS)

# Columns the model must never see. `cluster` is the worst: cluster ids were
# assigned in descending hepa activity, Spearman(cluster_id, mean log2_hepa)
# = -0.997, so it is a near-perfect label leak. It is the CV grouping key only.
FORBIDDEN_FEATURES = (
    "cluster", "guid", "sequence",
    *REL_COLS, *LOG2_COLS,
    "active_mtubes", "active_tcell", "active_hepa",
    "n_celltypes_active", "n_celltypes_measured",
)


def load_train(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    expected = {"guid", "sequence", "length", "cluster", *REL_COLS, *LOG2_COLS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"training file is missing columns: {sorted(missing)}")
    if df["guid"].duplicated().any():
        raise ValueError("training file has duplicate guids")
    return df


def load_template(path: str | Path) -> pd.DataFrame:
    """The blank submission template. May have fewer rows than the real benchmark
    (the local template has 270 rows; the scoring leaflet states N = 430), so
    nothing downstream may assume a row count."""
    df = pd.read_csv(path, dtype=str).fillna("")
    if list(df.columns) != list(SUBMISSION_COLS):
        raise ValueError(f"template columns are {list(df.columns)}, expected {list(SUBMISSION_COLS)}")
    return df
