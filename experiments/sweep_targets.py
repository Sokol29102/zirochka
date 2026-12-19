"""Paired comparison across three partitions: rank targets, huber deltas, and
lambda chosen under the leaflet convention instead of the local one."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.cv import oof_predictions
from ires.scoring import score, LEAFLET_KAPPA
from ires.calibrate import fit_calibration, apply_calibration, LAMBDA_GRID
from ires.seed import set_global_seed
set_global_seed()
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
df=load_train(TRAIN)
y={c:df['log2_'+c].astype(float).to_numpy() for c in CELLS}
X=featurize(df['sequence']); g=df['cluster'].to_numpy()
PARTS=[None,101,202]
BEST={'num_leaves':255,'min_child_samples':5}
res={}

def run(name, **kw):
    tot=[]; oofs=[]
    for sd in PARTS:
        t0=time.time()
        o=oof_predictions(X,y,g,lambda kw=kw: IresModel(0.6,0.4,params=BEST,**kw),seed=sd)
        ce,lam=fit_calibration(o,y); s=score(y,apply_calibration(o,ce,lam))
        tot.append(s.total); oofs.append(o)
        print(f"  {name:24s} part={str(sd):4s} {s.total:6.3f} (lam {lam}) [{time.time()-t0:.0f}s]",flush=True)
    res[name]=(np.array(tot),oofs)
    print(f"= {name:26s} {np.mean(tot):6.3f} +- {np.std(tot,ddof=1):5.3f}\n",flush=True)

run('baseline')
run('rank targets', rank_targets=True)
run('huber deltas', delta_objective='huber')
run('rank + huber', rank_targets=True, delta_objective='huber')

base=res['baseline'][0]
print('paired differences against baseline, per partition:')
for k,(v,_) in res.items():
    if k=='baseline': continue
    d=v-base
    print(f"  {k:24s} {np.array2string(d,precision=3)}  mean {d.mean():+.3f}")

print('\nlambda under both conventions, baseline OOF of partition 1:')
o=res['baseline'][1][0]
ce,_=fit_calibration(o,y)
for lam in LAMBDA_GRID:
    cal=apply_calibration(o,ce,lam)
    sf=score(y,cal,r_hi='fold'); sl=score(y,cal,r_hi='leaflet')
    print(f"  lam {lam:<5} S3_fold {sf.s3:5.3f}  S3_leaflet {sl.s3:5.3f}")
