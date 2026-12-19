"""Build (a) per-cell-type RBP expression in log2 CPM, (b) the human ATtRACT motif
table restricted to RBPs we can both see a motif for and measure expression of."""
import pathlib, re, json, subprocess, zipfile, io, urllib.request
import numpy as np, pandas as pd

import sys
_HERE = pathlib.Path(__file__).resolve().parent
# Organizer extension dataset; pass its directory as argv[1] if it is elsewhere.
EXT = sys.argv[1] if len(sys.argv) > 1 else "Extension datasets/extension_rnaseq"
OUT = str(_HERE / "data")
DB = str(_HERE / "attract")
ATTRACT_URL = "https://attract.cnic.es/attract/static/ATtRACT.zip"

if not pathlib.Path(f"{DB}/ATtRACT_db.txt").exists():
    pathlib.Path(DB).mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ATTRACT_URL, timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DB)
    print(f"downloaded ATtRACT to {DB}")

# ---- expression -------------------------------------------------------------
gi = pd.read_csv(f"{EXT}/gene_info.tsv", sep="\t", dtype={"GeneID": str})
gi = gi.dropna(subset=["symbol"])
meta = pd.read_csv(f"{EXT}/sample_metadata.tsv", sep="\t")
cell_of = dict(zip(meta.sample_id, meta.cell_type))
CELLMAP = {"myotubes": "mtubes", "cd8_tcells": "tcell", "hepatocytes": "hepa"}

cnt = pd.read_csv(f"{EXT}/counts_all_celltypes.tsv", sep="\t", dtype={"GeneID": str})
cnt = cnt.set_index("GeneID")
# CPM per sample (library size differs 10-71M between series), then mean per cell type
cpm = cnt / cnt.sum(axis=0) * 1e6
expr = {}
for gsm_cell, short in CELLMAP.items():
    cols = [s for s in cpm.columns if cell_of.get(s) == gsm_cell]
    expr[short] = np.log2(cpm[cols].mean(axis=1) + 1.0)
expr = pd.DataFrame(expr)
expr = expr.join(gi.set_index("GeneID")["symbol"], how="inner")
# 239 symbols map to >1 GeneID: keep the most-expressed row for a symbol
expr["_m"] = expr[["mtubes", "tcell", "hepa"]].mean(axis=1)
expr = expr.sort_values("_m", ascending=False).drop_duplicates("symbol")
expr = expr.set_index("symbol")[["mtubes", "tcell", "hepa"]]

# ---- motifs -----------------------------------------------------------------
db = pd.read_csv(f"{DB}/ATtRACT_db.txt", sep="\t", dtype=str)
db = db[db.Organism == "Homo_sapiens"].copy()
db["Motif"] = db.Motif.str.upper().str.replace("U", "T", regex=False)
db["Len"] = db.Len.astype(int)
# Qscore: ATtRACT flags low-confidence motifs; keep only clean numeric scores
db["Q"] = pd.to_numeric(db.Score.str.replace("*", "", regex=False), errors="coerce")
db = db[(db.Len >= 5) & (db.Len <= 8)]
mot = (db.groupby("Gene_name")["Motif"].apply(lambda s: sorted(set(s)))).to_dict()

shared = sorted(set(mot) & set(expr.index))
print(f"human RBPs with motifs: {len(mot)}; also measured: {len(shared)}")

ITAF = """PTBP1 PTBP2 PCBP1 PCBP2 HNRNPA1 HNRNPA2B1 HNRNPC HNRNPD HNRNPF HNRNPH1
HNRNPK HNRNPL HNRNPM SSB ELAVL1 RBM4 SRSF1 SRSF9 DAZAP1 PABPC1 YBX1 TIA1 TIAL1
SYNCRIP KHDRBS1 CSDE1 QKI IGF2BP1 TARDBP FUS MSI1 CPEB1 CNBP G3BP1 ZRANB2""".split()
itaf_shared = [g for g in ITAF if g in shared]
print(f"curated ITAFs with motif + expression: {len(itaf_shared)} -> {itaf_shared}")
print("curated ITAFs missing:", [g for g in ITAF if g not in shared])

json.dump({"all": {g: mot[g] for g in shared},
           "itaf": itaf_shared},
          open(f"{OUT}/motifs.json", "w"), indent=0)
expr.loc[shared].to_csv(f"{OUT}/expr.tsv", sep="\t", float_format="%.6f")
print(expr.loc[itaf_shared].round(2).to_string())
