"""Real RNA secondary-structure features, computed with ViennaRNA.

Everything here is a function of the sequence alone. The point is topology, not
a single MFE scalar: a lone MFE is largely a GC proxy (Spearman(GC, MFE) is
about -0.69 on this set), so what is extracted below is the shape of the fold --
which positions are paired and how confidently, what kind of loop each position
sits in, how long the helices are, how far the pairs reach -- plus the same
restricted to the last 200 nt before the start codon, where a positional effect
has already been measured on this dataset.
"""
from __future__ import annotations

import math
import numpy as np

# ViennaRNA is imported lazily, inside the one function that needs it. This
# module is NOT on the submission path -- nothing in `ires` imports it -- and
# the lazy import guarantees that importing it cannot break an inference run on
# a machine without ViennaRNA installed.  Install for experiments with:
#     pip install ViennaRNA==2.7.2

TAIL = 200          # window before the start codon that the brief points at
UNFOLD_WINDOWS = (30, 60)   # nt immediately upstream of the AUG


def _pair_table(ss: str) -> np.ndarray:
    """0-based partner index per position, -1 when unpaired."""
    pt = np.full(len(ss), -1, dtype=int)
    stack = []
    for i, ch in enumerate(ss):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            j = stack.pop()
            pt[i] = j
            pt[j] = i
    return pt


def _loop_types(ss: str, pt: np.ndarray) -> np.ndarray:
    """Per-position loop class.

    0 exterior, 1 stem (paired), 2 hairpin loop, 3 internal loop, 4 bulge,
    5 multiloop.  Classification of an unpaired stretch follows the standard
    definition: it is bounded by a closing pair and by however many pairs lie
    inside it -- none -> hairpin, one -> bulge if the stretch is on one side
    only, internal loop if both sides are unpaired, two or more -> multiloop.
    """
    n = len(ss)
    cls = np.zeros(n, dtype=np.int8)
    cls[pt >= 0] = 1

    # Walk every loop by its closing pair.  For each closing pair (i, j) collect
    # the pairs immediately enclosed; the unpaired positions between them belong
    # to that loop.
    for i in range(n):
        j = pt[i]
        if j <= i:
            continue
        inner = []
        k = i + 1
        while k < j:
            if pt[k] > k:
                inner.append((k, pt[k]))
                k = pt[k] + 1
            else:
                k += 1
        unpaired = [p for p in range(i + 1, j) if pt[p] < 0]
        if not unpaired:
            continue
        if len(inner) == 0:
            cls[unpaired] = 2                      # hairpin
        elif len(inner) == 1:
            a, b = inner[0]
            left = a - i - 1
            right = j - b - 1
            cls[unpaired] = 4 if (left == 0 or right == 0) else 3
        else:
            cls[unpaired] = 5                      # multiloop
    return cls


def _helices(pt: np.ndarray) -> list[int]:
    """Lengths of the stacked helices in the structure."""
    n = len(pt)
    out: list[int] = []
    seen = np.zeros(n, dtype=bool)
    for i in range(n):
        j = pt[i]
        if j <= i or seen[i]:
            continue
        run = 0
        a, b = i, j
        while a < b and pt[a] == b and not seen[a]:
            seen[a] = seen[b] = True
            run += 1
            a, b = a + 1, b - 1
        out.append(run)
    return out


def _hairpins(pt: np.ndarray) -> list[int]:
    """Sizes of the hairpin loops (number of unpaired nt in each)."""
    n = len(pt)
    out: list[int] = []
    for i in range(n):
        j = pt[i]
        if j <= i:
            continue
        if all(pt[k] < 0 for k in range(i + 1, j)):
            out.append(j - i - 1)
    return out


def _block(prefix: str, pt: np.ndarray, cls: np.ndarray, unpaired: np.ndarray,
           ent: np.ndarray, out: dict[str, float]) -> None:
    """Topology summary over whatever slice of the fold was handed in."""
    n = len(pt)
    if n == 0:
        return
    out[f"{prefix}paired_frac"] = float((pt >= 0).mean())
    for code, name in ((0, "ext"), (2, "hairpin"), (3, "internal"),
                       (4, "bulge"), (5, "multi")):
        out[f"{prefix}frac_{name}"] = float((cls == code).mean())
    out[f"{prefix}unpaired_mean"] = float(unpaired.mean())
    out[f"{prefix}unpaired_min"] = float(unpaired.min())
    out[f"{prefix}entropy_mean"] = float(ent.mean())
    out[f"{prefix}entropy_max"] = float(ent.max())
    # How confident the fold is: positions whose pairing state is nearly certain.
    out[f"{prefix}conf_paired_frac"] = float((unpaired < 0.1).mean())
    out[f"{prefix}conf_open_frac"] = float((unpaired > 0.9).mean())


def structure_one(seq: str) -> dict[str, float]:
    import RNA

    seq = seq.upper().replace("T", "U")
    n = len(seq)
    f: dict[str, float] = {}

    fc = RNA.fold_compound(seq)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, efe = fc.pf()                      # ensemble free energy

    f["mfe"] = float(mfe)
    f["mfe_per_nt"] = float(mfe) / n
    f["efe"] = float(efe)
    f["efe_per_nt"] = float(efe) / n
    # MFE minus ensemble energy: how much of the ensemble the MFE structure
    # actually represents.  Near zero means one dominant fold.
    f["mfe_minus_efe"] = float(mfe - efe)
    f["ens_diversity"] = float(fc.mean_bp_distance())
    f["ens_diversity_per_nt"] = f["ens_diversity"] / n

    pt = _pair_table(ss)
    cls = _loop_types(ss, pt)

    # Base-pair probabilities -> per-position unpaired probability (accessibility)
    # and positional pairing entropy.
    bpp = fc.bpp()
    pair_prob = np.zeros(n)
    ent = np.zeros(n)
    spans: list[float] = []
    span_weight = 0.0
    span_sum = 0.0
    for i in range(1, n + 1):
        row = bpp[i]
        for j in range(i + 1, n + 1):
            p = row[j]
            if p <= 0:
                continue
            pair_prob[i - 1] += p
            pair_prob[j - 1] += p
            ent[i - 1] -= p * math.log(p)
            ent[j - 1] -= p * math.log(p)
            span_sum += p * (j - i)
            span_weight += p
            spans.append(j - i)
    pair_prob = np.clip(pair_prob, 0.0, 1.0)
    unpaired = 1.0 - pair_prob
    # add the unpaired term to the entropy of each position
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.clip(unpaired, 1e-12, 1.0)
        ent = ent - u * np.log(u)

    f["bpp_mean"] = float(pair_prob.mean())
    f["bpp_span_mean"] = float(span_sum / span_weight) if span_weight else 0.0
    f["bpp_span_mean_rel"] = f["bpp_span_mean"] / n
    f["bpp_long_frac"] = (float(np.mean(np.asarray(spans) > 100))
                          if spans else 0.0)

    helices = _helices(pt)
    f["helix_n"] = float(len(helices))
    f["helix_max"] = float(max(helices)) if helices else 0.0
    f["helix_mean"] = float(np.mean(helices)) if helices else 0.0
    f["helix_per_kb"] = len(helices) / n * 1000

    hp = _hairpins(pt)
    f["hairpin_n"] = float(len(hp))
    f["hairpin_per_kb"] = len(hp) / n * 1000
    f["hairpin_size_mean"] = float(np.mean(hp)) if hp else 0.0
    f["hairpin_size_max"] = float(max(hp)) if hp else 0.0

    _block("g_", pt, cls, unpaired, ent, f)

    # The last TAIL nt, taken from the global fold so the context is real.
    k = min(TAIL, n)
    sl = slice(n - k, n)
    _block("t_", pt[sl], cls[sl], unpaired[sl], ent[sl], f)
    # Pairs in the tail that reach back outside it: long-range contacts that a
    # local fold of the tail alone would miss.
    tail_pt = pt[sl]
    reach = [(n - k + i) - tail_pt[i] for i in range(k)
             if tail_pt[i] >= 0 and tail_pt[i] < n - k]
    f["t_outreach_frac"] = len(reach) / k
    f["t_mfe_share"] = (sum(1 for i in range(n - k, n) if pt[i] >= 0)
                        / max(1, int((pt >= 0).sum())))

    # Unfolding energy of the window immediately upstream of the AUG: the free
    # energy cost of forcing those nt to be unpaired, i.e. what the scanning
    # ribosome has to pay to get in.
    for w in UNFOLD_WINDOWS:
        if n <= w + 10:
            f[f"open_cost_{w}"] = 0.0
            f[f"open_cost_{w}_per_nt"] = 0.0
            continue
        fcc = RNA.fold_compound(seq)
        for p in range(n - w + 1, n + 1):
            fcc.hc_add_up(p, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS)
        fcc.exp_params_rescale(mfe)
        _, efe_open = fcc.pf()
        f[f"open_cost_{w}"] = float(efe_open - efe)
        f[f"open_cost_{w}_per_nt"] = f[f"open_cost_{w}"] / w

    return f


def structure_names() -> list[str]:
    return list(structure_one("GCGCGCAAAAGCGCGC" * 8).keys())
