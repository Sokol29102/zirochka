# RBP binding motifs weighted by cell-type expression

Measured 2026-12-19 against commit `f431679`, on the production configuration
(`DELTA_WEIGHT=0.35`, `ACTIVES_WEIGHT=0.2`, `rank_targets`, huber deltas,
`HEPA_CLASSIFIER_WEIGHT=0.30`). **Verdict: not a gain, and not marginal.** Every
lane loses on every partition — the first direction measured here where the sign
is unanimous. Nothing from this note is enabled anywhere in the pipeline;
`src/ires/features.py` is untouched and still returns the same 107 columns.

## The idea, and why it was worth measuring

Our 107 features are a function of the sequence alone, so they are **identical
for all three cell types**. Every difference the model predicts between myotubes,
T cells and hepatocytes comes from the three heads having different targets, not
from any feature saying something cell-specific. IRES activity, though, is
supposed to depend on which IRES trans-acting factors (ITAFs) a cell actually
has: the same leader in a cell with no hnRNP A1 is not the same substrate.

The organizers' `Extension datasets/extension_rnaseq/` gives bulk RNA-seq for
exactly the three cell types. Crossing it with a database of RBP binding motifs
would give the first genuinely cell-type-specific feature in the model.

## Design: why per-RBP products are mathematically pointless

The obvious encoding — one column per RBP, `motif_count(rbp) * expression(rbp,
cell)` — is worthless, and this is worth stating because it is easy to ship by
accident. That column is the motif count times **one constant**. Gradient-boosted
trees split on thresholds and are invariant to any monotone rescaling of a single
feature, so a cell's head gets exactly the splits the unweighted count gives.
Multiplying by expression changes nothing it can see.

Expression can only add information where it **mixes RBPs**: a weighted sum over
RBPs whose weights differ by cell type is not a rescaling of anything the model
already has. So the features here are aggregates and contrasts:

- `load_{cell}` = `sum_rbp motif_density(rbp) * w(rbp, cell)`, with `w` the
  linear-CPM expression normalised to sum to 1 over the RBPs in the block.
  Linear CPM, not log: a 60-fold hepatocyte deficit in hnRNP A1 is the whole
  point, and the log flattens it to a factor of two.
- `lean_{cell}` = `load_{cell}` minus the mean over the three cell types — the
  pure cell-specificity part, i.e. how far this sequence's motif content leans
  towards one cell type's RBP repertoire.

## Motifs and expression

Motifs from **ATtRACT** (`prep_rbp.py` downloads it; 3256 human entries, 160
RBPs). It already subsumes CISBP-RNA (1013 human entries) and the Ray et al. 2013
RNAcompete motifs (678 entries), so no separate download is needed. Restricted to
length 5-8; IUPAC codes expanded to a regex, overlapping hits counted, expressed
per kb of the scanned window. A curated set of 31 RBPs named as ITAFs in the
reviews is used for the `itaf` blocks; `all` uses all 144 RBPs that have both a
motif and a measurable expression.

Counts are raw CPM averaged within cell type, then `log2(CPM+1)`:

| RBP | myotubes | T cells | hepatocytes |
|---|---:|---:|---:|
| HNRNPA1 | 8.82 | 10.10 | **4.18** |
| TIA1 | 6.76 | 6.46 | **2.55** |
| ZRANB2 | 6.91 | 6.99 | **1.51** |
| PTBP1 | 6.93 | 6.35 | **7.89** |
| SRSF9 | 5.49 | 4.98 | **7.58** |
| QKI | **7.68** | 5.51 | 6.00 |

The weight vector really does differ between cell types, and in the direction the
literature would expect. The feature still does not pay.

## Numbers

Paired against the same base run on the same three shuffled partitions
(`None, 101, 202`), scored after calibration, `r_hi` mode `fold`:

| lane | columns | what it adds | per partition | mean |
|---|---:|---|---|---:|
| **base** | 0 | the 107 features | 38.275 / 37.777 / 37.259 | **37.770** |
| `mot200` | 31 | per-ITAF motif densities, last 200 nt | -0.520 / -0.141 / -0.227 | **-0.296** |
| `lean200` | 3 | the three between-cell contrasts, nothing else | -0.682 / -0.210 / -0.354 | **-0.415** |
| `win100` | 6 | aggregates on the last 100 nt | -0.779 / -0.310 / -0.349 | **-0.479** |
| `win200` | 12 | aggregates + contrasts, `itaf` and `all`, last 200 nt | -0.677 / -0.479 / -0.752 | **-0.636** |

Fold-to-fold noise is about +/- 1.2 points and partition-to-partition about
+/- 0.46, so `mot200` is at the edge of the band and the rest are outside it. The
magnitudes are not the point: **12 of 12 paired comparisons are negative.** A
feature that did nothing would scatter around zero.

Three further lanes were launched before the picture was clear and are recorded
for completeness rather than because they can change the verdict: `win2x` (two
disjoint windows, -200..-100 and -100..0), `itaf10` (the ten best-evidenced ITAFs
only) and `global` (whole-sequence, the negative control). See the table update
at the bottom of this note.

## Why it loses — the same mechanism as the folding experiment

It is not feature dilution. `lean200` adds **three** columns to 107 and still
loses 0.42. The columns are not inert, they are actively worse than what they
displace.

The redundancy probe (`probe.py`) explains it. Each candidate feature was
regressed out-of-fold on the 107 existing features with a plain LightGBM, on the
same grouped folds:

| candidate | oof Spearman vs the 107 | R^2 |
|---|---:|---:|
| `mot_PTBP1` (whole sequence) | **+0.961** | 0.874 |
| `mot_TIA1` (whole sequence) | **+0.927** | 0.877 |
| `lean_itaf_mtubes` | +0.823 | 0.709 |
| `mot200_PTBP1` | +0.645 | 0.474 |
| `lean200_all_hepa` | +0.495 | 0.276 |
| `mot200_SSB` | +0.336 | 0.282 |
| `mot200_PCBP2` | +0.252 | 0.120 |

A PTBP1 motif count over the whole leader is reproducible from the existing
features at rho 0.96. That is not a coincidence: PTBP1's motifs are pyrimidine
tracts, and `ppt_longest_frac`, `ppt_tracts`, `frac_C`, `frac_T` and the 64
triplets already measure pyrimidine content, on 619 nt instead of a handful of
windows, so they estimate it far better. The predictive part of the new feature
is already in the model in a better-estimated form; what is left over it is
mostly noise. A column with univariate |rho| ~ 0.3 then wins splits away from a
better feature and costs points.

This is the third time the same mechanism has decided an experiment here, and it
is now the cheapest thing to check first:

- true secondary structure via ViennaRNA: **-0.61**, because the k-mers already
  reproduce its predictive part;
- the Fan 2022 circRNA hexamer dictionary: zero globally, rho +0.27/+0.26 only
  when restricted to the last 200 nt;
- RBP motifs: this note.

**Rule of thumb, from these three:** before spending an hour of CV on a new
sequence feature, regress it out-of-fold on the 107 and look at rho. Above about
0.7 it is already known and the run is not worth starting.

## The literature said so first

Two papers predicted both the result and the reason, and are worth citing rather
than rediscovering:

- **Gritsenko et al. 2017, PLoS Comput Biol** ([PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158)),
  the closest published work to ours: k-mer models on the Weingarten-Gabbay
  bicistronic library. Its most predictive k-mers are poly-U and pyrimidine C/U
  tracts, which the authors match to hnRNP C1/C2, PCBP1/2 and PTBP1 motifs — i.e.
  our k-mer features are *already* a motif model, learned from data instead of
  copied from a database. It reports the effect is strongest in positional
  "islands" near -50 and -150/-200 nt from the AUG rather than uniformly, which
  is why every lane here is windowed. And it reports structural features at
  R^2 < 0.02 with no gain over k-mers alone — the same finding as our ViennaRNA
  result, from different data. Its ceiling on native sequences is R^2 = 0.18,
  Pearson 0.43, Spearman ~0.30.
- **Dominguez et al. 2018, Mol Cell** ([PMC6062212](https://pmc.ncbi.nlm.nih.gov/articles/PMC6062212)),
  78 human RBPs by RNA Bind-n-Seq. It finds "extensive preferences for contextual
  features distinct from short linear RNA motifs" — spaced bipartite motifs,
  flanking nucleotide composition and local structure, with most RBPs favouring
  *reduced* base-pairing over the motif itself. Its direct warning for a scan like
  ours: RBPs "appear to bind to only a subset of cognate motifs in expressed
  transcripts". Counting 5-8-mers in a 619 nt leader over-predicts real sites by
  orders of magnitude, and that excess is the noise we measured.

On ITAF biology, the reviews
([Godet et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412753/),
[Viruses 2022](https://www.mdpi.com/1999-4915/14/2/188/xml)) are also a warning
against the obvious refinement of signing the aggregate by activator vs
repressor: hnRNP A1 activates the FGF2 and SREBP-1 IRESs and inhibits APAF1 and
XIAP. The sign is context-dependent, so there is no defensible direction to
assign.

## Caveats on the expression data, independent of the result

These hold whether or not the feature had worked, and belong in any presentation
that mentions this direction:

- **One GEO series per cell type.** Myotubes are GSE81965, hepatocytes GSE146023,
  CD8+ T cells GSE245739. Cell type is therefore fully confounded with study,
  donor panel, culture protocol and sequencing depth (41-71 M vs 10-13 M vs
  16-21 M assigned reads). Any between-cell-type contrast is partly a
  between-study contrast and nothing in the data separates the two.
- **Three to five samples per cell type**, one condition each, so a gene's
  expression in a cell type is a mean over very few replicates.
- **mRNA is not protein.** Transcript abundance is not protein concentration, and
  protein concentration is not site occupancy, which is what a motif's effect
  actually scales with. Two inferential steps sit between the weight and the
  thing it stands for.
- The organizers say so themselves: the README calls the dataset qualitative and
  states plainly that it is "not a quantitative resource".

A negative result under these caveats does not prove that cell-type-specific ITAF
availability is irrelevant to IRES activity. It shows that *this* proxy for it,
on *this* training set, with *these* 107 features already present, costs points.

## Reproducing

```
python experiments/rbp_motifs/prep_rbp.py "Extension datasets/extension_rnaseq"
python experiments/rbp_motifs/probe.py Data/WinOmicsHack_YP_IRES_train.tsv
python experiments/rbp_motifs/exp_rbp.py Data/WinOmicsHack_YP_IRES_train.tsv
python experiments/rbp_motifs/exp_rbp2.py Data/WinOmicsHack_YP_IRES_train.tsv
```

`prep_rbp.py` downloads ATtRACT and writes `data/motifs.json` and `data/expr.tsv`;
both are committed, so the experiments run offline and the numbers above
reproduce without the network. One known blemish in the committed tables: the 78
ATtRACT rows flagged `Mutated=yes` were not excluded, 2.4% of the human entries.
It was not worth re-running an hour of CV to remove them given the margin, but a
clean rebuild should filter on that column.
