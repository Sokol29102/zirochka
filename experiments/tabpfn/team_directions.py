"""Does any teammate's direction add anything to ours?

The team shares directions as out-of-fold predictions -- one `.npz` per model
holding `oof_mtubes`, `oof_tcell`, `oof_hepa` over all 1686 training rows, on
the folds `GroupKFold` with no random state gives. That is the same partition
this directory calls `None`, so their files and ours are directly comparable
without anything being re-run.

Collect the files first (they are spread across branches of the team repo, not
all on `main`):

    git show origin/models:oof/ernie.npz > <dir>/ernie.npz     # etc.

then:

    python team_directions.py <dir-of-npz> <train.tsv>

Why this exists rather than just running their `scripts/blend.py`: that script's
`PAIR_GRID` is the weight of the *first* model and stops at 0.5, and files load
alphabetically, so a pair containing the strongest model can only be explored
down to an even split. It cannot reach the region where the strong model
dominates, which is exactly the region that matters when asking whether a weaker
direction adds anything. Its printed pair rows for such a pair are therefore
uninformative rather than negative, and widening that grid below 0.5 would fix
it.

Blending follows their convention: centre each model per cell type (a shift,
so S1, S2 and S4 are untouched while differently-scaled models become
comparable), mix in log2, then calibrate.
"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np

from ires.data import CELLS, load_train
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration

#: The fold-to-fold noise floor their repo quotes for this comparison.
NOISE_FLOOR = 0.71
OURS = 'tabpfn'
GLOBAL_GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
PER_CELL_GRID = (0.1, 0.2, 0.3, 0.5)


def load(d: pathlib.Path, name: str):
    with np.load(d / f"{name}.npz") as z:
        return {c: np.asarray(z[f"oof_{c}"], float) for c in CELLS}


def centre(p):
    return {c: v - np.nanmean(v) for c, v in p.items()}


def main():
    d = pathlib.Path(sys.argv[1])
    df = load_train(sys.argv[2])
    y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}

    def sc(p):
        ce, lam = fit_calibration(p, y)
        return score(y, apply_calibration(p, ce, lam)).total

    names = sorted(p.stem for p in d.glob('*.npz'))
    if OURS not in names:
        raise SystemExit(f"{OURS}.npz not in {d}")
    others = [n for n in names if n != OURS]
    base = centre(load(d, OURS))
    b0 = sc(base)

    print("each direction alone")
    for n in names:
        print(f"   {n:10s} {sc(centre(load(d, n))):7.2f}")
    print(f"\nours ({OURS}) alone: {b0:.2f}; noise floor {NOISE_FLOOR}\n")

    print("error correlation against ours "
          "(low = different failures = a blend could help)")
    def resid(p):
        parts = []
        for c in CELLS:
            v, t = np.asarray(p[c], float), np.asarray(y[c], float)
            m = np.isfinite(v) & np.isfinite(t)
            r = np.full(len(v), np.nan)
            e = v[m] - np.nanmean(v[m]) - (t[m] - np.nanmean(t[m]))
            r[m] = e / (e.std() or 1.0)
            parts.append(r)
        return np.concatenate(parts)
    rb = resid(load(d, OURS))
    for n in others:
        ro = resid(load(d, n))
        m = np.isfinite(rb) & np.isfinite(ro)
        print(f"   {n:10s} {np.corrcoef(rb[m], ro[m])[0, 1]:5.2f}")

    print(f"\nblend weight swept freely (w = weight on the partner)")
    print(f"{'partner':>10s}  " + "  ".join(f"w={w:.2f}" for w in GLOBAL_GRID) +
          f"   {'best':>6s} {'gain':>7s}")
    best_any = -9e9
    for n in others:
        o = centre(load(d, n))
        row = [sc({c: (1 - w) * base[c] + w * o[c] for c in CELLS})
               for w in GLOBAL_GRID]
        i = int(np.argmax(row))
        gain = row[i] - b0
        best_any = max(best_any, gain)
        flag = "  <-- above the floor" if gain > NOISE_FLOOR else ""
        print(f"{n:>10s}  " + "  ".join(f"{v:6.2f}" for v in row) +
              f"   {row[i]:6.2f} {gain:+7.2f}{flag}")

    print(f"\none cell type at a time, in case a gain hides in just one")
    print(f"{'partner':>10s} {'cell':>7s}  " +
          "  ".join(f"w={w:.2f}" for w in PER_CELL_GRID) + f"   {'gain':>7s}")
    for n in others:
        o = centre(load(d, n))
        for c in CELLS:
            row = []
            for w in PER_CELL_GRID:
                mix = dict(base)
                mix[c] = (1 - w) * base[c] + w * o[c]
                row.append(sc(mix))
            gain = max(row) - b0
            best_any = max(best_any, gain)
            print(f"{n:>10s} {c:>7s}  " + "  ".join(f"{v:6.2f}" for v in row) +
                  f"   {gain:+7.2f}" + ("  <--" if gain > NOISE_FLOOR else ""))

    print(f"\nlargest gain anywhere in this sweep: {best_any:+.2f} "
          f"against a floor of {NOISE_FLOOR}")
    print("Weights are chosen on the same out-of-fold predictions they are then "
          "scored on,\nand this is one partition, so a gain would have to be "
          "large to be believed.\nA null, as here, is the safer direction for "
          "that bias to point.")


if __name__ == '__main__':
    main()
