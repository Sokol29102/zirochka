"""Fold every training sequence on all cores and cache the result."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(HERE, "data", "struct_feats.csv")


def work(args):
    guid, seq = args
    from ires.structure import structure_one
    f = structure_one(seq)
    f["guid"] = guid
    return f


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = pd.read_csv(sys.argv[1], sep="\t")
    jobs = list(zip(df["guid"], df["sequence"]))
    # longest first so the tail of the run is not one 1000-nt sequence alone
    jobs.sort(key=lambda t: -len(t[1]))
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for i, r in enumerate(ex.map(work, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0:
                el = time.time() - t0
                print(f"{i}/{len(jobs)}  {el:.0f}s  eta {el/i*(len(jobs)-i):.0f}s",
                      flush=True)
    out = pd.DataFrame(rows).set_index("guid").loc[df["guid"]].reset_index()
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}  {out.shape}  in {time.time()-t0:.0f}s")
