"""RBP-motif features, optionally weighted by cell-type expression.

Design note -- why per-RBP-times-expression columns are pointless.
A column  motif_count(rbp) * expr(rbp, cell)  is the motif count times a CONSTANT,
one constant per column. Gradient-boosted trees split on thresholds and are
invariant to any monotone rescaling of a single feature, so such a column gives
a cell's head exactly the splits the unweighted count gives. Expression can
only add information where it mixes RBPs: a weighted SUM over RBPs, whose
weights differ by cell type, is not a rescaling of anything the model already has.
Hence the features below are aggregates and contrasts, not per-RBP products.
"""
from __future__ import annotations
import json, re
import numpy as np, pandas as pd

CELLS = ("mtubes", "tcell", "hepa")
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
         "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]", "K": "[GT]",
         "M": "[AC]", "B": "[CGT]", "D": "[AGT]", "H": "[ACT]", "V": "[ACG]",
         "N": "[ACGT]"}


def _rx(motif: str) -> str:
    return "".join(IUPAC.get(c, re.escape(c)) for c in motif)


def load_tables(workdir: str):
    mot = json.load(open(f"{workdir}/motifs.json"))
    expr = pd.read_csv(f"{workdir}/expr.tsv", sep="\t", index_col=0)
    # one lookahead-joined regex per RBP, counting overlapping hits of any of its motifs
    pats = {g: re.compile("(?=(" + "|".join(_rx(m) for m in ms) + "))")
            for g, ms in mot["all"].items()}
    return pats, mot["itaf"], expr


def motif_counts(sequences, pats: dict, window: int | None) -> pd.DataFrame:
    """Hits per kb of the scanned window. window=None scans the whole sequence."""
    rows = []
    for s in sequences:
        s = s.upper().replace("U", "T")
        w = s if window is None else s[-window:]
        kb = len(w) / 1000.0
        rows.append({g: len(p.findall(w)) / kb for g, p in pats.items()})
    return pd.DataFrame(rows, columns=list(pats))


def _weights(expr: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    """Expression weights, normalised so each cell type's weights sum to 1.
    Linear CPM, not log: a 60-fold difference in HNRNPA1 between hepatocytes and
    the other two is the whole point, and the log would flatten it to a factor 2."""
    w = (2.0 ** expr.loc[genes, list(CELLS)]) - 1.0
    w = w.clip(lower=0.0)
    return w / w.sum(axis=0)


def rbp_features(sequences, workdir: str, mode: str = "load") -> pd.DataFrame:
    """mode 'counts' -> per-ITAF motif densities only (sequence-only, no expression)
       mode 'load'   -> expression-weighted aggregates and between-cell contrasts
       mode 'both'   -> both blocks"""
    pats, itaf, expr = load_tables(workdir)
    itaf_pats = {g: pats[g] for g in itaf}
    out = {}

    cnt_all_full = motif_counts(sequences, pats, None)
    cnt_all_200 = motif_counts(sequences, pats, 200)
    cnt_itaf_full = cnt_all_full[itaf]
    cnt_itaf_200 = cnt_all_200[itaf]

    if mode in ("counts", "both"):
        for g in itaf:
            out[f"mot_{g}"] = cnt_itaf_full[g].to_numpy()
            out[f"mot200_{g}"] = cnt_itaf_200[g].to_numpy()

    if mode in ("load", "both"):
        for tag, genes, cnt_f, cnt_2 in (
            ("itaf", itaf, cnt_itaf_full, cnt_itaf_200),
            ("all", list(pats), cnt_all_full, cnt_all_200),
        ):
            w = _weights(expr, genes)
            for win, cnt in (("", cnt_f), ("200", cnt_2)):
                L = {c: cnt.to_numpy() @ w[c].to_numpy() for c in CELLS}
                for c in CELLS:
                    out[f"load{win}_{tag}_{c}"] = L[c]
                mean = sum(L.values()) / 3.0
                for c in CELLS:
                    # the cell-specific part: how this sequence's motif content
                    # leans towards one cell type's RBP repertoire
                    out[f"lean{win}_{tag}_{c}"] = L[c] - mean
    return pd.DataFrame(out)
