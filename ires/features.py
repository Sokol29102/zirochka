"""Sequence features. Deliberately cheap and deterministic: no network, no
external binaries, so the frozen inference run cannot fail on a missing tool.

Every feature is a function of the sequence alone. Nothing here may touch
`cluster` or any measured column (see data.FORBIDDEN_FEATURES).
"""
from __future__ import annotations

from itertools import product
import numpy as np
import pandas as pd

BASES = "ACGT"
STOPS = ("TAA", "TAG", "TGA")


def _kmer_names(k: int) -> list[str]:
    return ["".join(p) for p in product(BASES, repeat=k)]


def _kmer_freqs(seq: str, k: int) -> np.ndarray:
    names = _kmer_names(k)
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros(len(names))
    for i in range(len(seq) - k + 1):
        j = idx.get(seq[i:i + k])
        if j is not None:
            out[j] += 1
    total = out.sum()
    return out / total if total else out


def _gc(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def _longest_run(seq: str, base: str) -> int:
    best = run = 0
    for ch in seq:
        run = run + 1 if ch == base else 0
        best = max(best, run)
    return best


def _polypyrimidine(seq: str) -> tuple[float, int]:
    """Polypyrimidine tracts are the classic PTBP1 handle in type I/II IRES."""
    best = run = 0
    tracts = 0
    for ch in seq:
        if ch in "CT":
            run += 1
        else:
            if run >= 8:
                tracts += 1
            best = max(best, run)
            run = 0
    if run >= 8:
        tracts += 1
    best = max(best, run)
    return best / len(seq) if seq else 0.0, tracts


def _hairpin_proxy(seq: str, window: int = 80, step: int = 40) -> tuple[float, float]:
    """Cheap stand-in for folding energy: per-window excess of complementary
    pairs over what base composition alone would give. Correlates with
    structure without needing ViennaRNA at inference time."""
    comp = {"A": "T", "T": "A", "G": "C", "C": "G"}
    scores = []
    for s in range(0, max(1, len(seq) - window + 1), step):
        w = seq[s:s + window]
        if len(w) < 20:
            continue
        rc = "".join(comp.get(c, "N") for c in reversed(w))
        half = len(w) // 2
        match = sum(1 for a, b in zip(w[:half], rc[:half]) if a == b)
        gc = _gc(w)
        scores.append(match / half - (gc ** 2 + (1 - gc) ** 2) / 2)
    if not scores:
        return 0.0, 0.0
    return float(np.max(scores)), float(np.mean(scores))


def featurize_one(seq: str) -> dict[str, float]:
    seq = seq.upper().replace("U", "T")
    n = len(seq)
    f: dict[str, float] = {}

    f["length"] = n
    f["log_length"] = float(np.log(n))
    f["gc"] = _gc(seq)
    # Positional composition: IRES structure is concentrated near the 3' end,
    # just upstream of the start codon.
    f["gc_first100"] = _gc(seq[:100])
    f["gc_last100"] = _gc(seq[-100:])
    f["gc_last200"] = _gc(seq[-200:])
    f["gc_skew"] = f["gc_last100"] - f["gc_first100"]
    for b in BASES:
        f[f"frac_{b}"] = seq.count(b) / n if n else 0.0
        f[f"run_{b}"] = _longest_run(seq, b)

    ppt_frac, ppt_n = _polypyrimidine(seq)
    f["ppt_longest_frac"] = ppt_frac
    f["ppt_tracts"] = ppt_n

    # Distance from the 3' end to the last AUG, and stop-codon density: a real
    # IRES hands the ribosome a start codon.
    last_atg = seq.rfind("ATG")
    f["dist_last_atg"] = (n - last_atg) if last_atg >= 0 else n
    f["n_atg"] = seq.count("ATG")
    f["atg_per_kb"] = f["n_atg"] / n * 1000 if n else 0.0
    f["stop_density"] = sum(seq.count(s) for s in STOPS) / n * 1000 if n else 0.0

    hp_max, hp_mean = _hairpin_proxy(seq)
    f["hairpin_max"] = hp_max
    f["hairpin_mean"] = hp_mean

    for k in (1, 2, 3):
        for name, v in zip(_kmer_names(k), _kmer_freqs(seq, k)):
            f[f"k{k}_{name}"] = v
    return f


def featurize(sequences) -> pd.DataFrame:
    return pd.DataFrame([featurize_one(s) for s in sequences])


def frame_for_model(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """The input frame a model expects: tabular features for `gbm`, the raw
    `sequence` column for the sequence models, which encode it themselves.

    It lives here rather than in a script because `scripts/train.py` and
    `scripts/evaluate.py` both need it and must not disagree about it: two
    copies of this three-line choice is two chances to measure a model on an
    input its author never intended."""
    from .models import needs_sequences, needs_structure

    if needs_sequences(model):
        return df[["sequence"]].reset_index(drop=True)
    X = featurize(df["sequence"])
    if needs_structure(model):
        from .structure import fold_all
        st = fold_all(df["sequence"])
        X = pd.concat([X.reset_index(drop=True), st.reset_index(drop=True)], axis=1)
    return X
