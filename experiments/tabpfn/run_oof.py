"""Out-of-fold predictions per arm per partition, cached to disk.

Every arm sees the same three shuffled grouped-CV partitions (None, 101, 202)
and the same targets. Caching matters because scoring, calibration and blend
sweeps are then free: the expensive part is run once.

    python run_oof.py <train.tsv> <outdir> <arm> [arm ...]
"""
import sys, time, pathlib
HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / 'src'))
sys.path.insert(0, str(HERE.parent))
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.cv import group_folds
from ires.seed import set_global_seed

PARTS = [None, 101, 202]

ARMS = {
    # the real production baseline
    'lgbm_full':    lambda: IresModel(0.35, 0.2, rank_targets=True,
                                      delta_objective='huber',
                                      hepa_classifier_weight=0.30),
    # direct heads only -- the clean like-for-like against TabPFN
    'lgbm_direct':  lambda: IresModel(0.0, 0.0, rank_targets=True),
}


def arm_factory(name):
    if name in ARMS:
        return ARMS[name]
    import heads
    # The two `*_direct_nw` arms are the like-for-like pair: one code path, no
    # sample weights on either side, only the estimator swapped.
    if name == 'tabpfn_direct_nw':
        return lambda: heads.DirectHeads(heads._reg, rank_targets=True)
    if name == 'lgbm_direct_nw':
        return lambda: heads.DirectHeads(heads._lgbm, rank_targets=True)
    if name == 'tabicl_direct_nw':
        return lambda: heads.DirectHeads(heads._tabicl, rank_targets=True)
    if name == 'tabpfn_full':
        return lambda: heads.TabPFNFull()
    # Same architecture, the other family. If this lands near tabpfn_full the
    # Prior Labs licence question disappears, since TabICL is BSD 3-Clause.
    if name == 'tabicl_full':
        return lambda: heads.TabPFNFull(make_reg=heads._tabicl,
                                        make_clf=heads._tabicl_clf)
    raise SystemExit(f"unknown arm: {name}")


def main():
    train, outdir, *arms = sys.argv[1:]
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    set_global_seed()
    df = load_train(train)
    X = featurize(df['sequence'])
    g = df['cluster'].to_numpy()
    y = {c: df['log2_' + c].astype(float).to_numpy() for c in CELLS}
    np.savez(outdir / 'targets.npz', **y, cluster=g)
    for arm in arms:
        factory = arm_factory(arm)
        for sd in PARTS:
            tag = f"{arm}__part{sd}"
            path = outdir / f"{tag}.npz"
            if path.exists():
                print(f"  {tag}: cached", flush=True)
                continue
            t0 = time.time()
            oof = {c: np.full(len(X), np.nan) for c in CELLS}
            for k, (tr, te) in enumerate(group_folds(g, 5, sd)):
                m = factory().fit(X.iloc[tr],
                                  {c: np.asarray(y[c], float)[tr] for c in CELLS},
                                  groups=g[tr])
                p = m.predict(X.iloc[te])
                for c in CELLS:
                    oof[c][te] = p[c]
                print(f"    {tag} fold {k} done [{time.time()-t0:.0f}s]", flush=True)
            np.savez(path, **oof)
            print(f"  {tag}: written [{time.time()-t0:.0f}s]", flush=True)


if __name__ == '__main__':
    main()
