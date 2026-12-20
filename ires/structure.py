"""Secondary-structure descriptors from ViennaRNA, cached on disk.

RNA is a single strand that folds back on itself, and the shape it takes is a
function of the sequence that no count of substrings can reach: two positions
400 nt apart either pair or they do not, and `k3_ATG` cannot say which. That is
the one category of information our 107 columns provably lack -- every one of
them, and the Nucleotide Transformer embeddings too, is composition and local
context, and all of them rank the actives of `mtubes` and `tcell` no better
than `length` alone.

**Why the base-pair probabilities and not just the MFE.** Both RNA competitions
on Kaggle converged on the same input. OpenVaccine 2020 (6,043 sequences,
102-130 nt) was won with a graph network over the base-pair probability matrix
and with transformers that fold that matrix into the attention bias; Stanford
Ribonanza 2023 went the same way, first place being a transformer plus a
convnet over EternaFold probabilities. The matrix, not the scalar.

The reason is that `RNA.fold_compound.mfe()` returns the energy of the single
best fold, while the partition function sums over *all* folds weighted by their
energy. A sequence with one deep, certain structure and a sequence with fifty
shallow competing ones can share an MFE and behave completely differently. The
MFE is an argmax reported without its distribution.

We cannot use the matrix the way those solutions did -- they had thousands of
sequences and a label per nucleotide, we have 1686 rows and three scalars, and
a convnet on that loses by 12 points. So the matrix is reduced here to a few
dozen scalars that a tree model can split on, chosen so that each says
something the composition columns cannot:

* how much of the pairing is *long range* (`pair_span_*`, `longrange_*`). This
  is the heart of it. A hairpin 20 nt wide is visible to a k-mer window; a stem
  closing 400 nt is not.
* how *certain* the fold is (`ens_diversity`, `mfe_freq`, `entropy_*`). One
  deep structure versus many competing ones.
* where the pairing sits (`paired_first100`, `paired_last100`, `*_skew`). The
  3' end abuts the start codon, which is why `ires.features` already measures
  composition there.

Costs, measured on this machine: 0.24 s for the MFE and 0.54 s for the
partition function on a 504 nt sequence. About 22 minutes for the 1686 training
rows single-threaded, 6 minutes for a 430-row benchmark -- inside Sunday's
45-minute budget, but only just, so `fold_all` runs over a process pool and
every result is cached by sequence hash. Nothing recomputes a sequence twice,
across runs or across folds.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

#: Where fold results live between runs. Keyed by sequence hash, so the cache
#: stays valid when rows are reordered, filtered, or split into folds.
CACHE = Path("data/structure_cache.npz")

#: Window at each end, in nucleotides, for the positional pairing features.
EDGE = 100

#: A pair counts as long range beyond this span. 100 nt is well past anything a
#: k-mer of length 3 could register, and well inside our shortest sequence.
LONG_RANGE = 100

FEATURES = [
    "mfe", "mfe_per_nt", "ens_energy", "ens_energy_per_nt",
    "ens_diversity", "ens_diversity_per_nt",
    "paired_mean", "paired_frac50", "paired_frac90",
    "entropy_mean", "entropy_max",
    "paired_first100", "paired_last100", "paired_skew",
    "pair_span_mean", "pair_span_max", "pair_span_p90",
    "longrange_mass", "longrange_count_per_kb",
    "stem_count", "stem_len_mean", "stem_len_max",
]


def _key(seq: str) -> str:
    return hashlib.sha1(seq.encode()).hexdigest()


def fold_one(seq: str) -> dict[str, float]:
    """Fold a single sequence and reduce its pairing matrix to scalars.

    Imported inside the function so a worker process pays the import once and
    the module stays importable where ViennaRNA is not installed -- `gbm` must
    not acquire a hard dependency on it.
    """
    import RNA

    n = len(seq)
    fc = RNA.fold_compound(seq)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, ens = fc.pf()

    # bpp() is 1-indexed and upper triangular: bpp[i][j] for i < j.
    bpp = fc.bpp()
    pair_prob = np.zeros(n + 1)
    span_w, span_v, mass_long, n_long = 0.0, 0.0, 0.0, 0
    ent = np.zeros(n + 1)
    for i in range(1, n + 1):
        row = bpp[i]
        for j in range(i + 1, n + 1):
            p = row[j]
            if p <= 1e-6:
                continue
            pair_prob[i] += p
            pair_prob[j] += p
            span = j - i
            span_w += p * span
            span_v = max(span_v, span if p > 0.5 else 0.0)
            if span > LONG_RANGE:
                mass_long += p
                n_long += p > 0.5
            ent[i] -= p * np.log(p)
            ent[j] -= p * np.log(p)

    pp = np.clip(pair_prob[1:], 0.0, 1.0)
    total_mass = float(pp.sum()) / 2 or 1.0
    # Unpaired probability carries entropy too, or a fully paired and a fully
    # unpaired position would both read as certain.
    unp = 1.0 - pp
    with np.errstate(divide="ignore", invalid="ignore"):
        ent_full = ent[1:] - np.where(unp > 1e-9, unp * np.log(unp), 0.0)

    paired_bool = np.frombuffer(ss.encode(), dtype="S1") != b"."
    stems = _runs(paired_bool)

    return {
        "mfe": mfe,
        "mfe_per_nt": mfe / n,
        "ens_energy": ens,
        "ens_energy_per_nt": ens / n,
        # How much the whole ensemble sits below its single best fold: small
        # means one dominant structure, large means many competing ones.
        "ens_diversity": mfe - ens,
        # The classic "frequency of the MFE structure", exp((ens-mfe)/RT), is
        # not here: at these lengths it underflows to zero for every row, and
        # it is in any case a monotone function of ens_diversity, so it would
        # be a duplicate column that happens to be numerically dead.
        "ens_diversity_per_nt": (mfe - ens) / n,
        "paired_mean": float(pp.mean()),
        "paired_frac50": float((pp > 0.5).mean()),
        "paired_frac90": float((pp > 0.9).mean()),
        "entropy_mean": float(ent_full.mean()),
        "entropy_max": float(ent_full.max()),
        "paired_first100": float(pp[:EDGE].mean()),
        "paired_last100": float(pp[-EDGE:].mean()),
        "paired_skew": float(pp[-EDGE:].mean() - pp[:EDGE].mean()),
        "pair_span_mean": span_w / (total_mass * 2),
        "pair_span_max": span_v,
        "pair_span_p90": _span_quantile(bpp, n, 0.9),
        "longrange_mass": mass_long / total_mass,
        "longrange_count_per_kb": n_long / n * 1000,
        "stem_count": float(len(stems)),
        "stem_len_mean": float(np.mean(stems)) if stems else 0.0,
        "stem_len_max": float(max(stems)) if stems else 0.0,
    }


def _runs(mask: np.ndarray) -> list[int]:
    """Lengths of the consecutive True runs in `mask`."""
    out, run = [], 0
    for v in mask:
        if v:
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


def _span_quantile(bpp, n: int, q: float) -> float:
    """Probability-weighted quantile of pair span. Says whether the long-range
    mass is one big stem or a scatter of them."""
    spans, weights = [], []
    for i in range(1, n + 1):
        row = bpp[i]
        for j in range(i + 1, n + 1):
            p = row[j]
            if p > 1e-6:
                spans.append(j - i)
                weights.append(p)
    if not spans:
        return 0.0
    order = np.argsort(spans)
    s = np.asarray(spans)[order]
    w = np.cumsum(np.asarray(weights)[order])
    return float(s[np.searchsorted(w, q * w[-1])])


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def fold_all(sequences, cache: Path | None = CACHE, workers: int | None = None,
             verbose: bool = True) -> pd.DataFrame:
    """Structure features for every sequence, computed once and cached.

    Returns a frame aligned to `sequences` with `FEATURES` as columns.
    """
    seqs = [str(s).upper().replace("T", "U") for s in sequences]
    cache = Path(cache) if cache is not None else None
    store = _load_cache(cache) if cache else {}

    todo = sorted({s for s in seqs if _key(s) not in store})
    if todo:
        if verbose:
            print(f"folding {len(todo)} new sequences "
                  f"({len(seqs) - len(todo)} cached)", flush=True)
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for seq, feats in zip(todo, pool.map(fold_one, todo, chunksize=4)):
                store[_key(seq)] = np.array([feats[c] for c in FEATURES], dtype=float)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **store)
            if verbose:
                print(f"cache now holds {len(store)} sequences -> {cache}")

    rows = np.vstack([store[_key(s)] for s in seqs])
    return pd.DataFrame(rows, columns=[f"st_{c}" for c in FEATURES])
