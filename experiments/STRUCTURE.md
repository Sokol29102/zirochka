# Real RNA secondary structure: measured and rejected

Folded all 1686 training sequences with ViennaRNA 2.7.2 and added the topology
to the feature frame. Every variant loses. ViennaRNA is **not** a dependency of
this project: `src/ires/structure.py` is imported by nothing on the inference
path and imports `RNA` lazily, so a machine without it runs the submission fine.

## What was computed

Not a single MFE scalar -- a lone MFE is mostly a GC proxy (see below) -- but 49
features of the fold itself:

- MFE, ensemble free energy, the gap between them, ensemble diversity
- base-pair probabilities from the partition function, per-position accessibility
  (unpaired probability) and per-position pairing entropy
- fraction of positions in stems, hairpin loops, internal loops, bulges,
  multiloops and the exterior loop
- helix count and lengths, hairpin count and sizes, pair spans, long-range pair
  fraction
- all of the loop/accessibility block again restricted to the **last 200 nt**
  before the start codon, plus how far pairs in that window reach outside it
- the unfolding energy of the 30 nt and 60 nt window immediately upstream of the
  AUG: the free-energy cost of constraining those nt to be unpaired, i.e. what a
  scanning ribosome has to pay to get in

## Result

Paired over the same three shuffled grouped-CV partitions as every other
experiment here. Baseline is the 107 existing features, 38.26 +- 0.47,
reproduced bit-identically across two separate runs.

| arm | mean | change | per partition |
|---|---|---|---|
| baseline, 107 features | 38.26 | -- | -- |
| + all 49 structure features | 37.65 | **-0.61** | -0.49, -0.55, -0.81 |
| + 49, minus the two hairpin proxies | 37.88 | -0.38 | -0.15, -0.47, -0.52 |
| + the 10 best by residual diagnostic | 37.97 | -0.30 | +0.16, -0.63, -0.41 |
| + the 4 best | 37.99 | -0.28 | -0.12, -0.45, -0.26 |

Negative in 11 of the 12 partition-by-arm cells. The loss scales with how many
features are added, which is what dilution at `colsample_bytree=0.6` looks like,
not signal. The 10- and 4-feature arms were selected on the full training set by
the diagnostic below, so they are optimistic by however much that selection is
worth -- and they still lose.

## Why it is zero

`open_cost_60`, the unfolding energy of the 60 nt before the start codon, looked
like the one real find. It is nearly orthogonal to composition -- r2 of 0.096 on
GC and length -- and its residual correlates -0.304 with mtubes and -0.307 with
tcell, stronger than anything in the current feature set, and in the direction
biology predicts: a harder entry window means less activity.

Then predict it out of fold from the existing 107 features (ridge, same grouped
folds). It is reconstructed to R2 = 0.40, and the residual -- the part the
k-mers cannot see -- correlates **+0.010 / +0.010 / +0.013** with the three
targets. The k-mers already span exactly its predictive part; what is left is
noise. Only `g_unpaired_min` keeps a genuine leftover (+0.192 / +0.183) and it
did not convert into score.

This is the same pattern as the other rejected biological features: the feature
is real, the mechanism is real, and a 3-mer frequency table has already
reconstructed it.

## Two things worth keeping from this

1. **`hairpin_max` and `hairpin_mean` are not structural features.** Spearman
   against the true MFE per nucleotide is -0.082 and -0.077; plain GC reaches
   -0.835. They measure composition, under a structural name.
2. **A raw MFE would not have been worth adding either.** It is 90.5 % explained
   by GC and length, and its correlation with the targets drops from -0.42 to
   -0.05 once those two are regressed out.

## Cost, and why no GPU

Folding is O(n^3) dynamic programming whose cells depend on their neighbours, so
it does not vectorise onto a GPU and ViennaRNA is CPU-only. The parallelism is
across sequences: 1686 sequences, 300-1000 nt, took 594 s on 14 cores.

## Reproducing

    pip install ViennaRNA==2.7.2
    python experiments/structure_fold.py       Data/WinOmicsHack_YP_IRES_train.tsv
    python experiments/structure_diagnostic.py Data/WinOmicsHack_YP_IRES_train.tsv
    python experiments/structure_why_zero.py   Data/WinOmicsHack_YP_IRES_train.tsv
    python experiments/structure_features.py   Data/WinOmicsHack_YP_IRES_train.tsv \
        --arms base,struct,struct_nohp,struct_small,struct_tiny

The folded cache is committed at `experiments/data/struct_feats.csv`, so the
three diagnostic and scoring scripts run without ViennaRNA and without the
10-minute fold.
