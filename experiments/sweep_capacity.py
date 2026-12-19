"""Two lanes, paired over three partitions, on top of the rank+huber base:
   1. min_child_samples sweep at fixed num_leaves=255 (isolate the real capacity knob)
   2. drop the two hairpin proxy features"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from ires.data import CELLS, load_train
from ires.features import featurize
from ires.model import IresModel
from ires.cv import oof_predictions
from ires.scoring import score
from ires.calibrate import fit_calibration, apply_calibration
from ires.seed import set_global_seed
set_global_seed()
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'Data/WinOmicsHack_YP_IRES_train.tsv'
df=load_train(TRAIN)
y={c:df['log2_'+c].astype(float).to_numpy() for c in CELLS}
Xfull=featurize(df['sequence']); g=df['cluster'].to_numpy()
Xnohp=Xfull.drop(columns=['hairpin_max','hairpin_mean'])
PARTS=[None,101,202]
KW=dict(rank_targets=True, delta_objective='huber')
res={}

def run(name, X, params):
    tot=[]
    for sd in PARTS:
        t0=time.time()
        o=oof_predictions(X,y,g,lambda: IresModel(0.6,0.4,params=params,**KW),seed=sd)
        ce,lam=fit_calibration(o,y); s=score(y,apply_calibration(o,ce,lam))
        tot.append(s.total)
        print(f"  {name:28s} part={str(sd):4s} {s.total:6.3f} (lam {lam}) [{time.time()-t0:.0f}s]",flush=True)
    res[name]=np.array(tot)
    print(f"= {name:30s} {np.mean(tot):6.3f} +- {np.std(tot,ddof=1):5.3f}\n",flush=True)

print('LANE 1: min_child_samples at num_leaves=255\n',flush=True)
for mcs in [1,2,3,5,8,12,20]:
    run(f'mcs={mcs}', Xfull, {'num_leaves':255,'min_child_samples':mcs})

print('LANE 2: drop hairpin features (mcs=5)\n',flush=True)
run('no hairpin', Xnohp, {'num_leaves':255,'min_child_samples':5})

print('paired differences against mcs=5, per partition:')
base=res['mcs=5']
for k,v in res.items():
    if k=='mcs=5': continue
    d=v-base
    print(f"  {k:28s} {np.array2string(d,precision=3)}  mean {d.mean():+.3f}")
