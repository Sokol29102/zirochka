"""Honest measurement of the structure features.

Same grouped CV as the repo, three shuffled partitions, paired per partition so
the comparison is not read off one split.  Baseline is the repo's 107 features;
the arm adds the 49 ViennaRNA topology features.
"""
import os, sys, time, argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "src"))
sys.path.insert(0, HERE)

from ires.calibrate import apply_calibration, fit_calibration
from ires.cv import oof_predictions, group_folds
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.scoring import score
from ires.seed import set_global_seed

STRUCT = os.path.join(HERE, "data", "struct_feats.csv")
PARTITIONS = (11, 23, 37)

DELTA_WEIGHT = 0.6
ACTIVES_WEIGHT = 0.4
HEPA_DELTA_WEIGHT = 0.30
HEPA_CLASSIFIER_WEIGHT = 0.30


COLSAMPLE = [None]


def build_model():
    if COLSAMPLE[0] is not None:
        from ires import model as _m
        _m.PARAMS["colsample_bytree"] = COLSAMPLE[0]
    return IresModel(DELTA_WEIGHT, ACTIVES_WEIGHT,
                     rank_targets=True, delta_objective="huber",
                     hepa_delta_weight=HEPA_DELTA_WEIGHT,
                     hepa_classifier_weight=HEPA_CLASSIFIER_WEIGHT)


def run(X, y, groups, seed, splits=5):
    oof = oof_predictions(X, y, groups, build_model, splits, seed=seed)
    centers, lam = fit_calibration(oof, y)
    cal = apply_calibration(oof, centers, lam)
    return score(y, cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--arms", default="base,struct")
    ap.add_argument("--colsample", type=float, default=None)
    args = ap.parse_args()

    COLSAMPLE[0] = args.colsample
    set_global_seed()
    df = load_train(args.train)
    y = {c: df[f"log2_{c}"].astype(float).to_numpy() for c in CELLS}
    groups = df["cluster"].to_numpy()

    Xb = featurize(df["sequence"])
    st = pd.read_csv(STRUCT)
    assert list(st["guid"]) == list(df["guid"]), "struct cache is out of order"
    st = st.drop(columns=["guid"])
    print(f"baseline {Xb.shape[1]} features, structure {st.shape[1]} features")

    arms = {
        "base": Xb,
        "struct": pd.concat([Xb, st], axis=1),
        # structure only, to see what the fold alone carries
        "structonly": st,
        # drop the fake structural feature the real ones replace
        # Chosen from the residual diagnostic: low r2 on GC+length AND a real
        # residual correlation with the targets.  Selected on the full set, so
        # this arm is optimistic by however much that selection is worth.
        "struct_small": pd.concat([Xb, st[[
            "open_cost_60", "open_cost_30", "helix_mean", "helix_max",
            "g_unpaired_min", "bpp_long_frac", "t_frac_internal",
            "t_frac_hairpin", "t_mfe_share", "g_frac_bulge",
        ]]], axis=1),
        "struct_tiny": pd.concat([Xb, st[[
            "open_cost_60", "helix_mean", "g_unpaired_min", "bpp_long_frac",
        ]]], axis=1),
        "struct_nohp": pd.concat(
            [Xb.drop(columns=["hairpin_max", "hairpin_mean"]), st], axis=1),
    }

    want = args.arms.split(",")
    res = {}
    for name in want:
        X = arms[name]
        tot = []
        for seed in PARTITIONS:
            t0 = time.time()
            s = run(X, y, groups, seed)
            tot.append(s.total)
            print(f"  {name:12s} seed {seed}: total {s.total:.2f}  "
                  f"S1 {s.s1:.2f} S2 {s.s2:.2f} S3 {s.s3:.2f} S4 {s.s4:.2f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
        res[name] = np.array(tot)
        print(f"  {name:12s} mean {res[name].mean():.2f} "
              f"+- {res[name].std(ddof=1):.2f}\n", flush=True)

    if "base" in res:
        for name, v in res.items():
            if name == "base":
                continue
            d = v - res["base"]
            print(f"paired {name} - base: {d.mean():+.2f}  per partition "
                  f"{np.array2string(d, precision=2)}")


if __name__ == "__main__":
    main()
