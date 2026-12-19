"""Compare out-of-fold predictions from different models, and blend them.

    python scripts/blend.py data/WinOmicsHack_YP_IRES_train.tsv
    python scripts/blend.py data/WinOmicsHack_YP_IRES_train.tsv --mode rank

Every model in this repo is scored on the same deterministic folds, so an OOF
array from one is directly comparable with -- and blendable against -- an OOF
array from another. Write one per model and drop it in `oof/`:

    python scripts/evaluate.py <train.tsv> --model mine --out oof/mine.npz

That is the whole protocol for three people working on different directions at
once: no shared code, no transferred ideas, just a 40 KB file each. This script
answers the question that decides whether a direction is worth another hour --
not "is my model better?" but "does my model add anything to the best one?"

Error correlation is the first thing to read. Two models that fail on the same
rows cannot help each other however good either is; a weaker model whose errors
are uncorrelated usually can.

Blending happens in log2 space after centring each model per cell type, which
is a shift, so S1, S2 and S4 are untouched by it while the scales are made
comparable -- a rank blend would do the same but throw away the magnitude S3 is
scored on. `--mode rank` is there to check that claim rather than trust it.

The weight grid is deliberately coarse. Weights are chosen on the same OOF the
blend is then scored on, so a fine grid would mostly fit noise: the fold-to-fold
spread is 0.71 points, and a published rank blend of these models was worth
+0.26.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from ires.calibrate import apply_calibration, fit_calibration
from ires.data import CELLS, load_train
from ires.scoring import score

#: Coarse on purpose; see the module docstring. (weight of the first model, ...)
PAIR_GRID = (1.0, 0.9, 0.8, 0.7, 0.5)


def load_oof(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        missing = [c for c in CELLS if f"oof_{c}" not in z]
        if missing:
            raise ValueError(f"{path.name} has no oof_{missing[0]}; "
                             "write it with `evaluate.py --out`")
        return {c: np.asarray(z[f"oof_{c}"], float) for c in CELLS}


def centre(pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Subtract each cell type's own mean. A per-cell shift leaves S1, S2 and S4
    exactly as they were, and puts models fitted on different scales on one."""
    return {c: v - np.nanmean(v) for c, v in pred.items()}


def to_ranks(pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rank within each cell type, scaled to [0, 1]. Keeps the ordering, drops
    every trace of magnitude."""
    out = {}
    for c, v in pred.items():
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        r = np.full(len(v), np.nan)
        order = np.argsort(np.argsort(v[ok]))
        r[ok] = order / max(ok.sum() - 1, 1)
        out[c] = r
    return out


def prepare(pred: dict[str, np.ndarray], mode: str) -> dict[str, np.ndarray]:
    return to_ranks(pred) if mode == "rank" else centre(pred)


def mix(preds: list[dict[str, np.ndarray]], weights) -> dict[str, np.ndarray]:
    return {c: sum(w * p[c] for w, p in zip(weights, preds)) for c in CELLS}


def residual_vector(pred: dict[str, np.ndarray], y: dict[str, np.ndarray]) -> np.ndarray:
    """Standardised residuals, concatenated over cell types, for correlating two
    models' failures. Standardising keeps a cell type with a wider spread from
    dominating the correlation."""
    parts = []
    for c in CELLS:
        p, t = np.asarray(pred[c], float), np.asarray(y[c], float)
        m = np.isfinite(p) & np.isfinite(t)
        r = np.full(len(p), np.nan)
        res = p[m] - np.nanmean(p[m]) - (t[m] - np.nanmean(t[m]))
        r[m] = res / (res.std() or 1.0)
        parts.append(r)
    return np.concatenate(parts)


def scored(pred, y, calibrate: bool):
    """Score a prediction, optionally after the S3 calibration train.py applies."""
    if not calibrate:
        return score(y, pred)
    centers, lam = fit_calibration(pred, y)
    return score(y, apply_calibration(pred, centers, lam))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train", help="path to the training tsv, for the labels")
    ap.add_argument("--dir", default="oof", help="directory of .npz files (default: oof)")
    ap.add_argument("--mode", default="value", choices=("value", "rank"),
                    help="value: centre and average in log2 (default). rank: average ranks")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="report raw scores only, without the S3 calibration")
    args = ap.parse_args()

    paths = sorted(Path(args.dir).glob("*.npz"))
    if not paths:
        print(f"no .npz in {args.dir}/ — write one with "
              f"`evaluate.py --model <name> --out {args.dir}/<name>.npz`")
        return 1

    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    cal = not args.no_calibrate

    names, raw = [], {}
    for p in paths:
        pred = load_oof(p)
        if len(pred[CELLS[0]]) != len(df):
            print(f"skipping {p.name}: {len(pred[CELLS[0]])} rows, training file has {len(df)}")
            continue
        names.append(p.stem)
        raw[p.stem] = pred

    if not names:
        return 1
    print(f"{len(names)} model(s) from {args.dir}/  mode={args.mode}  "
          f"calibrated={'yes' if cal else 'no'}\n")

    print("each model on its own")
    print(f"   {'model':14s} {'S1':>6s} {'S2':>6s} {'S3':>6s} {'S4':>6s} {'total':>7s}")
    singles = {}
    for n in names:
        s = scored(prepare(raw[n], args.mode), y, cal)
        singles[n] = s.total
        print(f"   {n:14s} {s.s1:6.2f} {s.s2:6.2f} {s.s3:6.2f} {s.s4:6.2f} {s.total:7.2f}")
    best = max(singles, key=singles.get)
    print(f"   best single: {best} at {singles[best]:.2f}\n")

    if len(names) > 1:
        print("error correlation  (high = same failures = a blend cannot help)")
        res = {n: residual_vector(raw[n], y) for n in names}
        print("   " + " " * 14 + "".join(f"{n[:9]:>10s}" for n in names))
        for a in names:
            row = ""
            for b in names:
                m = np.isfinite(res[a]) & np.isfinite(res[b])
                row += f"{np.corrcoef(res[a][m], res[b][m])[0, 1]:10.2f}"
            print(f"   {a:14s}{row}")
        print()

        print(f"pairs, best weighting of each  (grid {PAIR_GRID})")
        for a, b in itertools.combinations(names, 2):
            pa, pb = prepare(raw[a], args.mode), prepare(raw[b], args.mode)
            rows = [(w, scored(mix([pa, pb], (w, 1 - w)), y, cal).total) for w in PAIR_GRID]
            w, tot = max(rows, key=lambda t: t[1])
            alone = max(singles[a], singles[b])
            flag = "+" if tot - alone > 0.71 else " "
            print(f"   {a:12s} {w:4.2f} / {1-w:4.2f} {b:12s} {tot:7.2f}"
                  f"   vs best alone {alone:6.2f}  {tot - alone:+6.2f} {flag}")
        print("   + marks a gain above the 0.71-point fold-to-fold noise floor\n")

    if len(names) > 2:
        eq = [prepare(raw[n], args.mode) for n in names]
        s = scored(mix(eq, [1 / len(eq)] * len(eq)), y, cal)
        print(f"all {len(names)} equally weighted   {s.total:7.2f}"
              f"   vs best alone {singles[best]:6.2f}  {s.total - singles[best]:+6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
