"""Candidate features for the actives-ranking block: positional k-mers in the
two windows Gritsenko 2017 points at (about -50 and -150/-200 from the 3' end),
and composition/repeat descriptors of the start-codon neighbourhood.

Nothing here is wired into `features.featurize`. These are candidates under
measurement; a block joins the model only after the paired three-partition run.
"""
from __future__ import annotations

from itertools import product
import numpy as np
import pandas as pd

BASES = "ACGT"
STOPS = ("TAA", "TAG", "TGA")


def _names(k: int) -> list[str]:
    return ["".join(p) for p in product(BASES, repeat=k)]


def _freqs(seq: str, k: int) -> np.ndarray:
    names = _names(k)
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros(len(names))
    for i in range(len(seq) - k + 1):
        j = idx.get(seq[i:i + k])
        if j is not None:
            out[j] += 1
    t = out.sum()
    return out / t if t else out


#: Windows measured from the 3' end, i.e. from the start codon the construct
#: puts immediately downstream. (start, stop) as negative python slice bounds.
WINDOWS = {
    "w50": (-50, None),        # the proximal island
    "w200_50": (-200, -50),    # the distal island
}


def positional_kmers(seq: str, k: int) -> dict[str, float]:
    f = {}
    for wname, (a, b) in WINDOWS.items():
        w = seq[a:b] if b is not None else seq[a:]
        for name, v in zip(_names(k), _freqs(w, k)):
            f[f"p{k}_{wname}_{name}"] = v
    return f


def _orfs(seq: str) -> list[tuple[int, int]]:
    """(start, stop_exclusive) of every ATG..stop reading frame, stopless ORFs
    running to the 3' end."""
    out = []
    n = len(seq)
    for i in range(n - 2):
        if seq[i:i + 3] != "ATG":
            continue
        j = i
        while j + 3 <= n:
            if seq[j:j + 3] in STOPS:
                out.append((i, j + 3))
                break
            j += 3
        else:
            out.append((i, n))
    return out


def _kozak(seq: str, pos: int) -> float:
    """Kozak strength of the ATG at `pos`: purine at -3 and G at +4 are the two
    positions that carry almost all of the effect."""
    s = 0.0
    if pos - 3 >= 0 and seq[pos - 3] in "AG":
        s += 0.5
    if pos + 3 < len(seq) and seq[pos + 3] == "G":
        s += 0.5
    return s


def _tracts(seq: str, minlen: int = 6) -> list[tuple[int, int]]:
    out, run = [], 0
    for i, ch in enumerate(seq):
        if ch in "CT":
            run += 1
        else:
            if run >= minlen:
                out.append((i - run, i))
            run = 0
    if run >= minlen:
        out.append((len(seq) - run, len(seq)))
    return out


def composition(seq: str) -> dict[str, float]:
    """Not "is the element present" but how the elements are composed, spaced
    and repeated. Counts and positions of upstream AUGs, open reading frames
    and their phase, Kozak context, and the clustering of pyrimidine tracts
    rather than their bare fraction."""
    n = len(seq)
    f: dict[str, float] = {}

    atgs = [i for i in range(n - 2) if seq[i:i + 3] == "ATG"]
    f["uatg_n"] = len(atgs)
    f["uatg_last100"] = sum(1 for i in atgs if i >= n - 100)
    f["uatg_last200"] = sum(1 for i in atgs if i >= n - 200)
    # Phase relative to the construct's own start codon, which sits immediately
    # after the 3' end: an in-frame upstream AUG extends the protein, an
    # out-of-frame one competes with it.
    f["uatg_inframe"] = sum(1 for i in atgs if (n - i) % 3 == 0)
    f["uatg_inframe_frac"] = f["uatg_inframe"] / len(atgs) if atgs else 0.0
    f["kozak_last_atg"] = _kozak(seq, atgs[-1]) if atgs else 0.0
    f["kozak_best"] = max((_kozak(seq, i) for i in atgs), default=0.0)
    f["kozak_mean"] = float(np.mean([_kozak(seq, i) for i in atgs])) if atgs else 0.0

    orfs = _orfs(seq)
    lens = [b - a for a, b in orfs]
    f["orf_n"] = len(orfs)
    f["orf_max_len"] = max(lens, default=0)
    f["orf_max_frac"] = f["orf_max_len"] / n if n else 0.0
    f["orf_mean_len"] = float(np.mean(lens)) if lens else 0.0
    # uORFs that terminate before the 3' end are the ones that can reinitiate.
    closed = [(a, b) for a, b in orfs if b < n]
    f["uorf_closed_n"] = len(closed)
    f["uorf_closed_last200"] = sum(1 for a, _ in closed if a >= n - 200)
    f["orf_stopless_n"] = len(orfs) - len(closed)
    f["orf_to_end_max"] = max((b - a for a, b in orfs if b >= n), default=0)

    tr = _tracts(seq)
    f["ppt6_n"] = len(tr)
    f["ppt6_per_kb"] = len(tr) / n * 1000 if n else 0.0
    f["ppt6_last200"] = sum(1 for a, _ in tr if a >= n - 200)
    f["ppt6_total_frac"] = sum(b - a for a, b in tr) / n if n else 0.0
    if len(tr) >= 2:
        gaps = [tr[i + 1][0] - tr[i][1] for i in range(len(tr) - 1)]
        f["ppt6_gap_min"] = float(np.min(gaps))
        f["ppt6_gap_mean"] = float(np.mean(gaps))
        # Clustering: the spread of tract starts against a uniform scatter.
        starts = np.array([a for a, _ in tr], float) / n
        f["ppt6_spread"] = float(np.std(starts))
    else:
        f["ppt6_gap_min"] = f["ppt6_gap_mean"] = float(n)
        f["ppt6_spread"] = 0.0
    f["ppt6_dist_to_end"] = (n - tr[-1][1]) if tr else n
    # The Yn-Xm-AUG arrangement: a pyrimidine tract followed within ~25 nt by an AUG.
    f["yn_xm_atg"] = float(any(
        any(a2 - b <= 25 and a2 >= b for a2 in atgs) for _, b in tr))
    return f


def candidate_blocks(sequences) -> dict[str, pd.DataFrame]:
    seqs = [s.upper().replace("U", "T") for s in sequences]
    return {
        "p3": pd.DataFrame([positional_kmers(s, 3) for s in seqs]),
        "p4w": pd.DataFrame([{k: v for k, v in positional_kmers(s, 4).items()
                              if "w200_50" in k} for s in seqs]),
        "comp": pd.DataFrame([composition(s) for s in seqs]),
    }
