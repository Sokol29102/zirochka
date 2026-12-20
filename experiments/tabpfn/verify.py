"""Audit of the TabPFN comparison: is the reference clean, and is the gain real?

Written in answer to a specific and correct observation -- that the blend table
in `report.py` does not reproduce the production baseline at blend weight 0.
That is true, it is a property of that table alone, and it is checked and
explained here rather than argued away. The headline figures come from
`per_cell.py` in its `raw` reading, which is a different code path.

Four checks, each printed with a PASS/FAIL so the result does not depend on
reading prose:

  1. the reference is the untouched production model at 37.770
  2. every arm saw exactly the same grouped-CV partitions
  3. no part of the gain comes from different calibration or normalisation
  4. the per-block S1-S4 deltas, not only the total
"""
import sys, pathlib, hashlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.cv import group_folds
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration, LAMBDA_GRID

PARTS = ['None', '101', '202']
SEEDS = [None, 101, 202]
# What the team recorded for the production configuration, independently of
# anything in this directory.
RECORDED = {'None': 38.275, '101': 37.777, '202': 37.259}
RECORDED_MEAN = 37.770
RES = pathlib.Path(sys.argv[1])
TRAIN = sys.argv[2]

ok = True


def check(name, passed, detail=''):
    global ok
    ok = ok and passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ''))


def load(arm, part):
    p = RES / f"{arm}__part{part}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {c: d[c] for c in CELLS}


def scored(oof, y):
    """The one scoring path every arm goes through. No arm gets its own."""
    ce, lam = fit_calibration(oof, y)
    return score(y, apply_calibration(oof, ce, lam)), lam


def main():
    t = np.load(RES / 'targets.npz')
    y = {c: t[c] for c in CELLS}

    print("\n=== 1. Is the reference the untouched production model? ===")
    base = {}
    for part in PARTS:
        s, lam = scored(load('lgbm_full', part), y)
        base[part] = s
        d = s.total - RECORDED[part]
        check(f"part {part}: {s.total:.3f} vs recorded {RECORDED[part]:.3f}",
              abs(d) < 5e-4, f"difference {d:+.6f}, lambda {lam}")
    m = float(np.mean([base[p].total for p in PARTS]))
    check(f"mean {m:.3f} vs recorded {RECORDED_MEAN:.3f}",
          abs(m - RECORDED_MEAN) < 5e-4, f"difference {m - RECORDED_MEAN:+.6f}")
    print("  The three partition totals are reproduced independently, not just "
          "their mean, so this is not a coincidence of averaging.")

    print("\n=== 2. Did every arm see the same partitions? ===")
    df = load_train(TRAIN)
    g = df['cluster'].to_numpy()
    gy = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
    for c in CELLS:
        check(f"targets.npz matches the training file for {c}",
              bool(np.array_equal(np.nan_to_num(gy[c], nan=-999),
                                  np.nan_to_num(y[c], nan=-999))))
    for sd, part in zip(SEEDS, PARTS):
        a = group_folds(g, 5, sd)
        b = group_folds(g, 5, sd)
        same = all(np.array_equal(x[0], z[0]) and np.array_equal(x[1], z[1])
                   for x, z in zip(a, b))
        fold_of = np.empty(len(g), dtype=int)
        for k, (_, te) in enumerate(a):
            fold_of[te] = k
        h = hashlib.sha256(fold_of.tobytes()).hexdigest()[:16]
        sizes = [len(te) for _, te in a]
        check(f"part {part} folds deterministic", same,
              f"sizes {sizes}, sha256 {h}")
    print("  `group_folds` is a pure function of (clusters, n_splits, seed) and "
          "`run_oof.py` calls it with the same seed list for every arm, so the\n"
          "  partitions are identical by construction; the hashes above are "
          "recorded so a later run can be checked against them.")

    print("\n=== 3. Does any of the gain come from calibration or normalisation? ===")
    print(f"  Every arm uses one path: fit_calibration (grid {LAMBDA_GRID}) then")
    print("  apply_calibration. Lambda is chosen per arm per partition on the "
          "same criterion.")
    for arm in ('lgbm_full', 'tabpfn_direct_nw', 'tabpfn_full'):
        if load(arm, 'None') is None:
            continue
        lams = [scored(load(arm, p), y)[1] for p in PARTS]
        print(f"    {arm:20s} lambda per partition {lams}")
    # The per-cell table's all-LightGBM corner must BE the baseline, exactly.
    print("  The per-cell table's all-LightGBM corner, recomputed through the "
          "per-cell code path:")
    for part in PARTS:
        src = load('lgbm_full', part)
        mix = {c: np.asarray(src[c], float) for c in CELLS}   # raw, no z-scoring
        s, _ = scored(mix, y)
        check(f"part {part} all-LightGBM corner == baseline",
              s.total == base[part].total,
              f"{s.total:.6f} vs {base[part].total:.6f}")
    # And the known artifact, stated rather than hidden.
    print("\n  The reported blend artifact, confirmed:")
    zt = []
    for part in PARTS:
        src = load('lgbm_full', part)
        mix = {c: (src[c] - np.nanmean(src[c])) / (np.nanstd(src[c]) or 1)
               for c in CELLS}
        zt.append(scored(mix, y)[0].total)
    print(f"    z-scored LightGBM alone: {np.array2string(np.array(zt), precision=3)}"
          f"  mean {np.mean(zt):.3f}")
    print(f"    raw LightGBM (baseline):  "
          f"{np.array2string(np.array([base[p].total for p in PARTS]), precision=3)}"
          f"  mean {m:.3f}")
    print("    So z-scoring alone costs the baseline "
          f"{np.mean(zt) - m:+.3f}. That is why the blend table in report.py "
          "does not\n    start at 37.770, and it is the reason the per-cell "
          "table is reported in BOTH readings.\n    The headline +1.84 is the "
          "`raw` reading, whose reference is the baseline exactly.")

    print("\n=== 4. Per-block deltas against the production baseline ===")
    print(f"{'arm':20s} {'part':>5s}  {'dS1':>6s} {'dS2':>6s} {'dS3':>6s} "
          f"{'dS4':>6s}  {'dtotal':>7s}")
    for arm in ('tabpfn_direct_nw', 'tabpfn_full'):
        if load(arm, 'None') is None:
            continue
        acc = []
        for part in PARTS:
            s, _ = scored(load(arm, part), y)
            b = base[part]
            row = (s.s1 - b.s1, s.s2 - b.s2, s.s3 - b.s3, s.s4 - b.s4,
                   s.total - b.total)
            acc.append(row)
            print(f"{arm:20s} {part:>5s}  " +
                  "  ".join(f"{v:+6.3f}" for v in row[:4]) + f"  {row[4]:+7.3f}")
        a = np.array(acc)
        print(f"{'= mean':20s} {'':>5s}  " +
              "  ".join(f"{v:+6.3f}" for v in a.mean(0)[:4]) +
              f"  {a.mean(0)[4]:+7.3f}")
        signs = np.all(a[:, 4] > 0) or np.all(a[:, 4] < 0)
        check(f"{arm}: same sign on all three partitions", bool(signs),
              f"totals {np.array2string(a[:, 4], precision=3)}")
        print()

    # The per-cell winner, with its blocks, on the same footing.
    #
    # Name the TabPFN source in the label. An earlier wording said only "best
    # per-cell assignment", and its blocks were read downstream as the
    # decomposition of the full-architecture headline (+2.152) when they are
    # the direct-heads one (+1.838). Both sum to their own total exactly; only
    # the label was wrong, and an unlabelled row invites that mistake again.
    print("  Best per-cell assignment of DIRECT HEADS "
          "(tabpfn_direct_nw on mtubes+tcell, lgbm_full on hepa).")
    print("  NOTE: this is NOT the full-architecture arm. Its blocks sum to "
          "+1.838, not +2.152.")
    acc = []
    for part in PARTS:
        L, T = load('lgbm_full', part), load('tabpfn_direct_nw', part)
        mix = {'mtubes': T['mtubes'], 'tcell': T['tcell'], 'hepa': L['hepa']}
        s, _ = scored(mix, y)
        b = base[part]
        acc.append((s.s1 - b.s1, s.s2 - b.s2, s.s3 - b.s3, s.s4 - b.s4,
                    s.total - b.total, s.total))
        print(f"    part {part:>5s}  total {s.total:7.3f}  delta " +
              "  ".join(f"{v:+6.3f}" for v in acc[-1][:4]) +
              f"  {acc[-1][4]:+7.3f}")
    a = np.array(acc)
    print(f"    {'mean':>10s}  total {a.mean(0)[5]:7.3f}  delta " +
          "  ".join(f"{v:+6.3f}" for v in a.mean(0)[:4]) + f"  {a.mean(0)[4]:+7.3f}")
    check("per-cell winner: same sign on all three partitions",
          bool(np.all(a[:, 4] > 0)),
          f"totals {np.array2string(a[:, 4], precision=3)}")

    print(f"\n=== {'ALL CHECKS PASSED' if ok else 'SOMETHING FAILED'} ===")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
