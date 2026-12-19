"""Blend weights fitted against the real scorer on component-level OOF.

The weights in `scripts/train.py` (delta 0.6, actives 0.4, shrinkage 0.25) were
each picked by a small sweep against one pooled number. This fits them instead,
and does it nested: inside every outer fold the components of that fold's own
training rows are themselves produced out of fold, and the weights, the shared
lambda and the per-cell centers are chosen on those inner arrays alone. The
outer prediction is then honest for whatever the inner stage picked, selection
noise included -- which a sweep on the pooled OOF hides.

Rows reported
  hand/0.25        delta 0.6, actives 0.4, lambda 0.25, centers from inner OOF
  hand/fit-lam     same weights, lambda chosen on the inner OOF
  learned-global   (w_d, w_a, lambda) chosen on the inner OOF
  learned-percell  per-cell (w_d, w_a) by coordinate ascent, shared lambda
  pooled-oracle    weights fitted on the whole outer OOF, scored on it (leaky;
                   printed only to size the optimism a plain sweep carries)
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import components as C
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.scoring import (LEAFLET_KAPPA, LEAFLET_R_HI, R_LO, Score, score)
from ires.seed import set_global_seed

PARTS = [None, 101, 202]
WD_GRID = tuple(np.round(np.arange(0.0, 1.0001, 0.1), 3))
WA_GRID = tuple(np.round(np.arange(0.0, 1.0001, 0.1), 3))
# The hepa detection classifier's logit, added to hepa alone. Zero is in the
# grid, so a run on a checkout without that head costs one wasted column.
WH_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
LAM_GRID = C.LAMBDA_GRID


# ---------------------------------------------------------------- fast S3
# S1, S2 and S4 are invariant to the calibration: per cell it is
# kappa_c + lam * (x - center_c) with one shared positive lam, which is
# monotone within a cell and an affine map of every pairwise difference. So a
# lambda search only has to recompute S3.

def _s3_for_lambdas(raw, y, centers, lams, r_hi):
    tot = np.zeros(len(lams))
    for c in CELLS:
        yt = np.asarray(y[c], float)
        a = np.isfinite(yt) & np.isfinite(raw[c]) & (yt > 0)
        if a.sum() < 3:
            continue
        d = raw[c][a] - centers[c]
        t = yt[a]
        hi = (LEAFLET_R_HI[c] if r_hi == "leaflet"
              else float(np.sqrt(np.mean((LEAFLET_KAPPA[c] - t) ** 2))))
        if hi <= R_LO:
            continue
        for i, lam in enumerate(lams):
            rmse = float(np.sqrt(np.mean((LEAFLET_KAPPA[c] + lam * d - t) ** 2)))
            tot[i] += 5 * min(max((hi - rmse) / (hi - R_LO), 0.0), 1.0)
    return tot


def best_for_weights(comp, y, w_d, w_a, w_h=0.0, r_hi="fold"):
    """Total score at the best lambda, plus that lambda and the centers."""
    raw = C.blend(comp, w_d, w_a, w_h)
    cen = C.centers_of(raw, y)
    base = score(y, C.calibrate(raw, cen, 1.0), r_hi=r_hi)
    rest = base.s1 + base.s2 + base.s4
    s3 = _s3_for_lambdas(raw, y, cen, LAM_GRID, r_hi)
    i = int(np.argmax(s3))
    return rest + s3[i], float(LAM_GRID[i]), cen, rest, float(s3[i])


def fit_global(comp, y, r_hi="fold", wh_grid=WH_GRID):
    best = (-np.inf, None, None, None, None)
    for wd in WD_GRID:
        for wa in WA_GRID:
            for wh in wh_grid:
                tot, lam, cen, _, _ = best_for_weights(comp, y, float(wd), float(wa),
                                                       float(wh), r_hi)
                if tot > best[0]:
                    best = (tot, float(wd), float(wa), lam, float(wh))
    return {"total": best[0], "w_d": best[1], "w_a": best[2], "lam": best[3],
            "w_h": best[4]}


def fit_percell(comp, y, start, rounds: int = 3, r_hi="fold"):
    wd = {c: start["w_d"] for c in CELLS}
    wa = {c: start["w_a"] for c in CELLS}
    wh, best_tot, best_lam = start.get("w_h", 0.0), start["total"], start["lam"]
    for _ in range(rounds):
        moved = False
        for c in CELLS:
            for d in WD_GRID:
                for a in WA_GRID:
                    cand_d, cand_a = dict(wd), dict(wa)
                    cand_d[c], cand_a[c] = float(d), float(a)
                    tot, lam, _, _, _ = best_for_weights(comp, y, cand_d, cand_a,
                                                         wh, r_hi)
                    if tot > best_tot + 1e-9:
                        best_tot, best_lam, wd, wa = tot, lam, cand_d, cand_a
                        moved = True
        for h in WH_GRID:
            tot, lam, _, _, _ = best_for_weights(comp, y, wd, wa, float(h), r_hi)
            if tot > best_tot + 1e-9:
                best_tot, best_lam, wh = tot, lam, float(h)
                moved = True
        if not moved:
            break
    return {"total": best_tot, "w_d": wd, "w_a": wa, "lam": best_lam, "w_h": wh}


# ---------------------------------------------------------------- main run

# The reference row mirrors scripts/train.py, so "vs hand" always reads as
# "vs what the submission currently does". Override it with --ref.
REF = {"w_d": 0.35, "w_a": 0.2, "w_h": 0.30, "lam": 0.25}


def nested_run(X, y, g, seed, splits, log, **kw):
    t0 = time.time()
    outer, folds, inner, lin = C.component_oof(X, y, g, n_splits=splits,
                                               seed=seed, **kw)
    log(f"  components ready [{time.time()-t0:.0f}s], linearity {lin:.2e}")
    n = len(X)
    preds = {k: {c: np.full(n, np.nan) for c in CELLS}
             for k in ("hand", "handlam", "glob", "globhepa", "cell")}
    picks = []
    for f, (tr, te) in enumerate(folds):
        ic, iy = inner[f]["comp"], inner[f]["y"]
        ocomp = {k: {c: outer[k][c][te] for c in CELLS} for k in C.COMPONENTS}

        # 1. hand weights, hand lambda -- only the centers come from the inner OOF
        raw_i = C.blend(ic, REF["w_d"], REF["w_a"], REF["w_h"])
        cen_h = C.centers_of(raw_i, iy)
        hand_inner, lam_h, _, _, _ = best_for_weights(ic, iy, REF["w_d"],
                                                      REF["w_a"], REF["w_h"])
        # the hepa classifier on its own, hand weights otherwise
        gh = fit_global(ic, iy, wh_grid=WH_GRID)
        gl = fit_global(ic, iy, wh_grid=(0.0,))
        pc = fit_percell(ic, iy, gh)
        cen_g = C.centers_of(C.blend(ic, gl["w_d"], gl["w_a"], 0.0), iy)
        cen_gh = C.centers_of(C.blend(ic, gh["w_d"], gh["w_a"], gh["w_h"]), iy)
        cen_p = C.centers_of(C.blend(ic, pc["w_d"], pc["w_a"], pc["w_h"]), iy)

        for key, wd, wa, wh, lam, cen in (
                ("hand", REF["w_d"], REF["w_a"], REF["w_h"], REF["lam"], cen_h),
                ("handlam", REF["w_d"], REF["w_a"], REF["w_h"], lam_h, cen_h),
                ("glob", gl["w_d"], gl["w_a"], 0.0, gl["lam"], cen_g),
                ("globhepa", gh["w_d"], gh["w_a"], gh["w_h"], gh["lam"], cen_gh),
                ("cell", pc["w_d"], pc["w_a"], pc["w_h"], pc["lam"], cen_p)):
            cal = C.calibrate(C.blend(ocomp, wd, wa, wh), cen, lam)
            for c in CELLS:
                preds[key][c][te] = cal[c]
        picks.append({"fold": f, "lam_hand": lam_h,
                      "glob": {k: gl[k] for k in ("w_d", "w_a", "lam")},
                      "globhepa": {k: gh[k] for k in ("w_d", "w_a", "w_h", "lam")},
                      "cell": {"w_d": pc["w_d"], "w_a": pc["w_a"],
                               "w_h": pc["w_h"], "lam": pc["lam"]},
                      "inner_gain_global": gl["total"] - hand_inner,
                      "inner_gain_hepa": gh["total"] - gl["total"],
                      "inner_gain_percell": pc["total"] - gh["total"]})
        log(f"  fold {f}: lam_hand={lam_h}  global wd={gl['w_d']:.1f} wa={gl['w_a']:.1f} "
            f"lam={gl['lam']}  +hepa wh={gh['w_h']:.2f}  inner "
            f"{picks[-1]['inner_gain_global']:+.2f}/{picks[-1]['inner_gain_hepa']:+.2f}/"
            f"{picks[-1]['inner_gain_percell']:+.2f}")

    # leaky reference: weights fitted on the pooled outer OOF and scored there
    pooled = fit_global(outer, y)
    raw_o = C.blend(outer, pooled["w_d"], pooled["w_a"], pooled["w_h"])
    cen_o = C.centers_of(raw_o, y)
    preds["pooled"] = C.calibrate(raw_o, cen_o, pooled["lam"])
    return outer, folds, preds, picks, pooled


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--out", default="results/blend_weights.json")
    ap.add_argument("--parts", default="None,101,202",
                    help="comma-separated grouped-CV partition seeds")
    ap.add_argument("--params", default=None,
                    help="JSON overrides for the per-cell/delta head params")
    ap.add_argument("--actives-params", default=None,
                    help="JSON overrides for the actives head params")
    ap.add_argument("--no-rank-targets", action="store_true")
    ap.add_argument("--delta-objective", default="huber")
    ap.add_argument("--ref", default=None,
                    help="JSON for the reference row, e.g. "
                         '\'{"w_d": 0.6, "w_a": 0.4, "w_h": 0.0, "lam": 0.25}\'; '
                         "the default mirrors scripts/train.py")
    ap.add_argument("--features", default=None,
                    help="npz/parquet of a prebuilt feature frame, for a changed "
                         "feature set; default is ires.features.featurize")
    args = ap.parse_args()

    global PARTS
    PARTS = [None if p.strip() in ("None", "") else int(p)
             for p in args.parts.split(",")]
    kw = dict(rank_targets=not args.no_rank_targets,
              delta_objective=args.delta_objective)
    if args.params:
        kw["params"] = json.loads(args.params)
    if args.actives_params:
        kw["actives_params"] = json.loads(args.actives_params)

    if args.ref:
        REF.update(json.loads(args.ref))
    out = Path(args.out)
    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    if args.features:
        import pandas as pd
        X = (pd.read_parquet(args.features) if args.features.endswith(".parquet")
             else pd.DataFrame({k: v for k, v in np.load(args.features).items()}))
    else:
        X = featurize(df["sequence"])
    g = df["cluster"].to_numpy()
    print(f"features {X.shape}, {len(df)} rows, model kwargs {kw}", flush=True)
    print(f"reference row (scripts/train.py): {REF}", flush=True)

    rows, report = {}, []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    for seed in PARTS:
        log(f"partition seed={seed}")
        outer, folds, preds, picks, pooled = nested_run(X, y, g, seed,
                                                        args.splits, log, **kw)
        npz = out.parent / f"components_seed{seed}.npz"
        np.savez_compressed(npz, guid=df["guid"].to_numpy(),
                            **{f"{k}_{c}": outer[k][c] for k in C.COMPONENTS for c in CELLS},
                            **{f"pred_{k}_{c}": preds[k][c] for k in preds for c in CELLS},
                            **{f"y_{c}": y[c] for c in CELLS})
        log(f"    components -> {npz}")
        for key in ("hand", "handlam", "glob", "globhepa", "cell", "pooled"):
            sf = score(y, preds[key], r_hi="fold")
            sl = score(y, preds[key], r_hi="leaflet")
            rows.setdefault(key, []).append(
                {"seed": seed, "fold_total": sf.total, "leaflet_total": sl.total,
                 "s1": sf.s1, "s2": sf.s2, "s3_fold": sf.s3, "s3_leaflet": sl.s3,
                 "s4": sf.s4})
            log(f"    {key:9s} fold-R_hi {sf.total:6.2f}  leaflet {sl.total:6.2f}   {sf}")
        rows.setdefault("_picks", []).append({"seed": seed, "picks": picks,
                                              "pooled": pooled})

    log("")
    log("paired per-partition totals (fold-recomputed R_hi, internal tuning scale)")
    base = np.array([r["fold_total"] for r in rows["hand"]])
    for key in ("hand", "handlam", "glob", "globhepa", "cell", "pooled"):
        v = np.array([r["fold_total"] for r in rows[key]])
        d = v - base
        log(f"  {key:9s} {np.array2string(v, precision=2)} mean {v.mean():6.2f}"
            f"  vs hand {np.array2string(d, precision=2)} mean {d.mean():+.2f}")
    log("")
    log("headline (leaflet R_hi)")
    for key in ("hand", "handlam", "glob", "globhepa", "cell", "pooled"):
        v = np.array([r["leaflet_total"] for r in rows[key]])
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        log(f"  {key:9s} {np.array2string(v, precision=2)} mean {v.mean():6.2f} +- {sd:.2f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "log": report}, indent=1, default=float))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
