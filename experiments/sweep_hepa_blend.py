"""Are the hepa knobs and the corrected blend weights substitutes?

`notes/blend-weights.md` reports that the hepa detection classifier is worth
+0.30 / +0.28 / +0.21 at the hand-picked `delta 0.6 / actives 0.4`, and nothing
at the fitted `delta 0.35 / actives 0.2` -- both doing the same job of pulling
hepa's number away from what the shared heads want, so their gains must not be
added up. That claim decides whether the hepa work ships, so it is worth one
measurement on a single protocol.

Two reasons the two sets of numbers cannot be compared as they stand. The
substitution claim rests on a pair of pooled-OOF totals, which that same note
labels leaky and screening-only, and it is one number per configuration rather
than a paired difference over partitions. And both predate the actives-head
standardisation fix, which moved the baseline 37.79 -> 37.95 and which changes
precisely the component whose weight is under discussion.

So: both weight settings, with and without the hepa knobs, same three shuffled
partitions, paired, on the current head.

Usage: python experiments/sweep_hepa_blend.py <train.tsv>
"""
from __future__ import annotations

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from ires.calibrate import apply_calibration, fit_calibration
from ires.cv import oof_predictions
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.scoring import score
from ires.seed import SEED, set_global_seed

PARTITIONS = (SEED, SEED + 1, SEED + 2)
BASE = dict(rank_targets=True, delta_objective="huber")
HEPA = dict(hepa_delta_weight=0.30, hepa_classifier_weight=0.30)

VARIANTS = {
    # (delta_weight, actives_weight, hepa kwargs)
    "hand 0.6/0.4": (0.6, 0.4, {}),
    "hand + hepa knobs": (0.6, 0.4, HEPA),
    "fitted 0.35/0.2": (0.35, 0.2, {}),
    "fitted + clf only": (0.35, 0.2, {"hepa_classifier_weight": 0.30}),
    "fitted + hepa knobs": (0.35, 0.2, {"hepa_delta_weight": 0.15,
                                        "hepa_classifier_weight": 0.30}),
}


def hepa_blocks(s) -> float:
    d = s.detail["hepa"]
    return d["s1"] + d["s2"] + d["s3"]


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python experiments/sweep_hepa_blend.py <train.tsv>")
        return 2
    set_global_seed()
    df = load_train(sys.argv[1])
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    X = featurize(df["sequence"])
    groups = df["cluster"].to_numpy()

    out: dict[str, list] = {}
    for name, (dw, aw, kw) in VARIANTS.items():
        per = []
        for seed in PARTITIONS:
            t0 = time.time()
            oof = oof_predictions(X, y, groups,
                                  lambda dw=dw, aw=aw, kw=kw:
                                      IresModel(dw, aw, **BASE, **kw),
                                  5, seed=seed)
            centers, lam = fit_calibration(oof, y)
            s = score(y, apply_calibration(oof, centers, lam))
            per.append(s)
            print(f"  {name:22s} seed={seed} {s}  hepa {hepa_blocks(s):5.2f}/18"
                  f"  [{time.time()-t0:.0f}s]", flush=True)
        out[name] = per
        t = np.array([p.total for p in per])
        print(f"  -> {name}: {t.mean():.2f} +- {t.std(ddof=1):.2f}"
              f"   (hepa blocks {np.mean([hepa_blocks(p) for p in per]):.2f}/18)\n",
              flush=True)

    print("=== paired per-partition differences ===")
    print(f"  {'comparison':42s} {'per partition':20s} {'mean':>7s}")
    for a, b in (("hand + hepa knobs", "hand 0.6/0.4"),
                 ("fitted 0.35/0.2", "hand 0.6/0.4"),
                 ("fitted + clf only", "fitted 0.35/0.2"),
                 ("fitted + hepa knobs", "fitted 0.35/0.2"),
                 ("fitted + hepa knobs", "hand + hepa knobs")):
        d = np.array([p.total for p in out[a]]) - np.array([p.total for p in out[b]])
        print(f"  {a + ' vs ' + b:42s} {np.array2string(d, precision=2):20s} {d.mean():+7.2f}")
    print("\n  A difference under about one point is inside the between-fold spread.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
