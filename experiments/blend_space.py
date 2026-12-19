"""Screening the blend space on stored component OOF, with no refitting.

`blend_weights.py` searches w_d in [0,1] and w_a in [0,1], the shape the hand
tuning assumed. The blend is linear and the shared lambda absorbs any overall
scale, so the real parameter is a direction in the three-component space: w_d
above 1 (over-correcting past the delta heads) and a negative w_a are both
reachable and neither was ever tried.

This screens the wider grid on the pooled outer OOF. That is the leaky
direction -- weights and score come from the same rows -- so a win here is a
reason to spend a nested run on it, never a number to report.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import components as C
from blend_weights import WH_GRID, best_for_weights
from ires.data import CELLS

WD = np.round(np.arange(-0.4, 1.81, 0.1), 3)
WA = np.round(np.arange(-0.6, 1.21, 0.1), 3)


def load(path):
    z = np.load(path)
    comp = {k: {c: z[f"{k}_{c}"] for c in CELLS} for k in C.COMPONENTS}
    y = {c: z[f"y_{c}"] for c in CELLS}
    return comp, y


def main() -> int:
    for path in sys.argv[1:]:
        comp, y = load(path)
        print(f"== {Path(path).name}")
        has_hepa = bool(np.any(comp["hepaz"]["hepa"]))
        hand, lam_h, _, _, _ = best_for_weights(comp, y, 0.6, 0.4)
        print(f"   hand 0.6/0.4 at best lambda {lam_h}: {hand:.2f}"
              f"   (hepa classifier component present: {has_hepa})")
        # w_h is profiled on its own axis: it only touches hepa, so it does not
        # interact with w_d/w_a the way those two interact with each other.
        wh_best = 0.0
        if has_hepa:
            prof = []
            for wh in WH_GRID:
                t, _, _, _, _ = best_for_weights(comp, y, 0.6, 0.4, float(wh))
                prof.append((float(wh), t))
            wh_best = max(prof, key=lambda kv: kv[1])[0]
            print("   w_h profile at hand 0.6/0.4: "
                  + ", ".join(f"{w:.2f}:{t:.2f}" for w, t in prof))
        grid = np.full((len(WD), len(WA)), np.nan)
        best = (-np.inf, None, None, None)
        for i, wd in enumerate(WD):
            for j, wa in enumerate(WA):
                tot, lam, _, _, _ = best_for_weights(comp, y, float(wd), float(wa),
                                                     wh_best)
                grid[i, j] = tot
                if tot > best[0]:
                    best = (tot, float(wd), float(wa), lam)
        print(f"   best over wide grid: {best[0]:.2f} at w_d={best[1]:.1f} "
              f"w_a={best[2]:.1f} w_h={wh_best:.2f} lam={best[3]}  "
              f"(+{best[0]-hand:.2f} vs hand)")
        inside = grid[(WD >= 0) & (WD <= 1)][:, (WA >= 0) & (WA <= 1)].max()
        print(f"   best inside the [0,1]x[0,1] box: {inside:.2f}"
              f"  -> widening buys {best[0]-inside:+.2f}")
        # marginal profile at the best w_a, to see how flat the optimum is
        j = int(np.argmin(np.abs(WA - best[2])))
        prof = ", ".join(f"{wd:+.1f}:{grid[i, j]:.2f}" for i, wd in enumerate(WD)
                         if i % 2 == 0)
        print(f"   w_d profile at w_a={best[2]:.1f}: {prof}")
        i = int(np.argmin(np.abs(WD - best[1])))
        prof = ", ".join(f"{wa:+.1f}:{grid[i, j2]:.2f}" for j2, wa in enumerate(WA)
                         if j2 % 2 == 0)
        print(f"   w_a profile at w_d={best[1]:.1f}: {prof}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
