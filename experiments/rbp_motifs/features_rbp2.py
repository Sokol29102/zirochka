"""Windowed RBP-motif features. Window placement follows Gritsenko et al. 2017,
which puts the predictive k-mer 'islands' near -50 and -150/-200 nt from the AUG,
not uniformly along the leader."""
from __future__ import annotations
import json, re
import numpy as np, pandas as pd

CELLS = ("mtubes", "tcell", "hepa")
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
         "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]", "K": "[GT]",
         "M": "[AC]", "B": "[CGT]", "D": "[AGT]", "H": "[ACT]", "V": "[ACG]",
         "N": "[ACGT]"}
# The best-evidenced ITAFs: each is named as an IRES trans-acting factor in the
# reviews, not merely present in ATtRACT.
ITAF10 = ["PTBP1", "PCBP1", "PCBP2", "HNRNPA1", "HNRNPC", "SSB",
          "HNRNPK", "ELAVL1", "SRSF1", "TIA1"]


def _rx(m): return "".join(IUPAC.get(c, re.escape(c)) for c in m)


def load_tables(workdir):
    mot = json.load(open(f"{workdir}/motifs.json"))
    expr = pd.read_csv(f"{workdir}/expr.tsv", sep="\t", index_col=0)
    pats = {g: re.compile("(?=(" + "|".join(_rx(m) for m in ms) + "))")
            for g, ms in mot["all"].items()}
    return pats, mot["itaf"], expr


def _slice(s, start, end):
    """Window given as nt upstream of the 3' end: (start, end) with start>end,
    e.g. (200, 0) is the last 200 nt, (200, 100) is -200..-100."""
    n = len(s)
    a = max(0, n - start)
    b = n - end if end else n
    return s[a:b]


def counts(sequences, pats, window):
    rows = []
    for s in sequences:
        s = s.upper().replace("U", "T")
        w = s if window is None else _slice(s, *window)
        kb = max(len(w), 1) / 1000.0
        rows.append({g: len(p.findall(w)) / kb for g, p in pats.items()})
    return pd.DataFrame(rows, columns=list(pats))


def weights(expr, genes):
    w = (2.0 ** expr.loc[genes, list(CELLS)] - 1.0).clip(lower=0.0)
    return w / w.sum(axis=0)


def block(sequences, workdir, window, tag, genes=None, aggregates=True, per_rbp=False):
    pats, itaf, expr = load_tables(workdir)
    genes = genes or itaf
    sub = {g: pats[g] for g in genes}
    cnt = counts(sequences, sub, window)
    out = {}
    if per_rbp:
        for g in genes:
            out[f"m{tag}_{g}"] = cnt[g].to_numpy()
    if aggregates:
        w = weights(expr, genes)
        L = {c: cnt.to_numpy() @ w[c].to_numpy() for c in CELLS}
        mean = sum(L.values()) / 3.0
        for c in CELLS:
            out[f"load{tag}_{c}"] = L[c]
            out[f"lean{tag}_{c}"] = L[c] - mean
    return pd.DataFrame(out)
