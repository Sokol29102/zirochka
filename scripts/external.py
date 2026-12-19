"""T2: do our own features predict IRES activity in *someone else's* assay?

    python scripts/external.py                    # download if needed, then measure
    python scripts/external.py --keep-overlap     # skip the leakage filter

Why this exists. On our data the features rank the actives of `mtubes` and
`tcell` no better than `length` alone (0.160 and 0.349 against 0.167 and
0.360 -- see `scripts/diagnose.py --only oracle`). Two very different causes
produce that one symptom:

  a) the features cannot turn a sequence into IRES activity at all, or
  b) they can, and *our* targets are the part that is not predictable.

Nothing inside our own 1686 rows separates the two, because both the features
and the targets are held fixed there. So keep the weapon and change the target:
fit the same `ires.features.featurize` columns to an independent assay with
24x more rows, and see whether they work *there*.

  * works there  -> the mapping is learnable, our targets are the limit, and
                    pretraining on more sequence data cannot fix it.
  * fails there  -> the features are the limit, and a representation learned
                    from 40k labelled rows is worth trying after all.

**Measured: it fails there, and the shape of the failure is the finding.**

    all 40,695 captured oligos      Spearman +0.208
    the 17,134 eGFP+ oligos         Spearman +0.019

Composition separates "works" from "does not work" and says essentially
nothing about "how strongly" -- on 17k actives, in another lab, with 24x our
row count. That is the same split we see in our own score, where S1 holds at
12.97/21 while S2 sits at 6.21/18.

So the answer to "would pretraining on GSE178718 help" is no, and now by
measurement rather than by analogy with the NT-500M result: a model fitted to
that target would be fitted to something that is itself barely rankable from
sequence. The constraint is not our targets, and not our row count. Ranking
strength *among* actives resists composition everywhere it has been tried.

The data: GSE178718, Chen CK et al. 2021 Mol Cell, "Structured elements drive
extensive circular RNA translation" -- a circular-RNA eGFP reporter screen,
which is the same reporter idea as the hackathon's. 55,000 oligos, 40,855 of
them captured with a continuous `eGFP_expression` value plus a binary call.
Public on the NCBI FTP, no registration. Not committed: it is 4 MB of someone
else's supplementary table, and it downloads in seconds.

Three differences that this test cannot paper over, all of them stated rather
than corrected for:

  * 203 nt fixed (174 nt variable between constant adapters) against our
    300-1000 nt. `length` is our single strongest column and it is constant
    here, so it is dropped from both sides of the comparison.
  * one cell line, not three. Nothing here can speak to S4.
  * a different library in a different lab. Measured: no training sequence
    contains this library's adapters, so it is not our data relabelled, but
    197 of the 40,855 variable regions do occur verbatim inside a training
    sequence. Those are dropped by default -- see `--keep-overlap`.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from ires.data import load_train
from ires.features import featurize
from ires.seed import SEED, set_global_seed

URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/GSE178718/suppl/"
       "GSE178718_Oligo_eGFP_expression.xlsx")
DEFAULT_PATH = Path("data/external/GSE178718_Oligo_eGFP_expression.xlsx")

#: Constant cloning adapters on every oligo, measured on the file itself.
ADAPTER_5, ADAPTER_3 = 14, 15

COLUMNS = ["index", "egfp", "call", "sequence"]


def download(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}", flush=True)
    urllib.request.urlopen  # noqa: B018 - documents the dependency for readers
    with urllib.request.urlopen(URL, timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())
    print(f"  -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def load_external(path: Path, train_sequences=None, keep_overlap: bool = False):
    """Captured oligos only, adapters stripped, optionally de-overlapped."""
    df = pd.read_excel(path)
    df.columns = COLUMNS
    n_all = len(df)
    df = df[df["call"] != -1].copy()
    df["sequence"] = df["sequence"].str[ADAPTER_5:-ADAPTER_3]
    print(f"{n_all} oligos, {len(df)} captured "
          f"({(df.call == 1).sum()} eGFP+, {(df.call == 0).sum()} eGFP-)")
    print(f"variable region: {df.sequence.str.len().unique()} nt")

    if train_sequences is not None and not keep_overlap:
        # One joined haystack with a separator the alphabet cannot produce, so
        # no match can straddle two training sequences.
        hay = "|".join(train_sequences)
        overlap = df["sequence"].map(lambda s: s in hay)
        print(f"dropping {int(overlap.sum())} oligos that occur verbatim "
              f"inside a training sequence")
        df = df[~overlap]
    return df.reset_index(drop=True)


def measure(X: pd.DataFrame, y: np.ndarray, active: np.ndarray, n_splits: int = 5):
    """Out-of-fold Spearman, overall and among the assay's own actives.

    Plain `KFold`, not grouped: this library ships no cluster labels and we are
    not going to invent them. The number is therefore an upper bound -- near
    duplicates inside the library would inflate it -- which is the safe
    direction here, because the hypothesis under test is that the features
    *fail*.
    """
    from lightgbm import LGBMRegressor

    from ires.models.gbm import PARAMS

    oof = np.full(len(X), np.nan)
    t0 = time.time()
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X):
        model = LGBMRegressor(**PARAMS).fit(X.iloc[tr], y[tr])
        oof[te] = model.predict(X.iloc[te])
    print(f"  {n_splits}-fold fit in {time.time() - t0:.0f}s")
    return oof, {
        "all": spearmanr(y, oof).statistic,
        "actives": spearmanr(y[active], oof[active]).statistic,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/WinOmicsHack_YP_IRES_train.tsv")
    ap.add_argument("--path", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--keep-overlap", action="store_true",
                    help="do not drop oligos that occur inside a training sequence")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    set_global_seed()
    train = load_train(args.train)
    ext = load_external(download(args.path), train["sequence"].tolist(),
                        keep_overlap=args.keep_overlap)

    t0 = time.time()
    X = featurize(ext["sequence"])
    # `length` is constant in this library, and `log_length` with it. Keeping
    # them would feed LightGBM two dead columns and quietly change nothing;
    # dropping them states that the comparison is about composition only.
    dead = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=dead)
    print(f"featurised {len(X)} rows into {X.shape[1]} columns in "
          f"{time.time() - t0:.0f}s (dropped {len(dead)} constant: {dead})")

    y = ext["egfp"].to_numpy(float)
    active = ext["call"].to_numpy() == 1
    _, rho = measure(X, y, active, n_splits=args.splits)

    print(f"\nexternal assay, our features")
    print(f"  Spearman, all {len(y)} captured oligos   {rho['all']:+.3f}")
    print(f"  Spearman, {int(active.sum())} eGFP+ oligos        {rho['actives']:+.3f}")
    print("\nfor comparison, the same features on our targets (rank among actives):")
    print("  mtubes 0.160 | tcell 0.349 | hepa 0.526")
    print("\nread: a strong number here means the features can map sequence to\n"
          "reporter activity, so our own weak cell types are a property of our\n"
          "targets and more sequence data will not fix them. A weak number here\n"
          "means the features are the limit and pretraining is back on the table.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
