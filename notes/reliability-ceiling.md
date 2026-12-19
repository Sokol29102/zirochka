# What the assay's own noise allows: the ceiling on S2 and S3

Question for the jury: our 36.6/75 is not 75, so how much of the remainder is
even reachable? If the luciferase readout carries measurement error, no model
can rank more sharply than that error allows, and the honest comparison is
against that ceiling rather than against a perfect score.

Short answer: **measurement noise is not what is holding us back.** On the
organizers' own noise figure the S2 ceiling is 17.56/18, and on a deliberately
pessimistic estimate taken from the data itself it is 15.22/18. We are at
6.88/18. The gap is not noise -- it is how little of IRES strength is
predictable from sequence alone in this design.

## What the data does and does not contain

All 19 columns of `Data/WinOmicsHack_YP_IRES_train.tsv` were checked:
`guid, sequence, length, cluster, rel_*, log2_*, active_*, n_celltypes_active,
n_celltypes_measured, organism, approx_organism, family, taxonomy`. There is
**no replicate column, no standard error, no confidence interval and no
per-replicate value**, and no two rows share a sequence (0 exact duplicates).
So the measurement error has to be estimated indirectly. Two routes, which
bracket the answer.

## Route A -- the organizers' own noise band

The scoring leaflet sets `R_lo = 0.1247` log2 units as the band inside which a
change is not called significant; that is their own statement about the assay's
spread (15 % RSD over n = 3 replicates). Treat it as sigma of one reported
measurement. With `y = truth + error`, reliability is
`1 - sigma^2 / var(y)`, and the best correlation any predictor can reach
against the OBSERVED label is its square root.

| cell | n active | sd of log2 among actives | reliability | r_max | S2 cap | S2 now |
|---|---|---|---|---|---|---|
| mtubes | 207 | 0.663 | 0.965 | 0.982 | 5.89 | 1.25 |
| tcell | 300 | 0.769 | 0.974 | 0.987 | 5.92 | 2.35 |
| hepa | 895 | 0.435 | 0.918 | 0.958 | 5.75 | 3.27 |

**S2 ceiling 17.56/18, achieved 6.88/18.**

## Route B -- the data's own number, from homology clusters

76 clusters hold more than one member (240 rows, 483 within-cluster pairs).
For the 63 pairs at >= 90 % identity over their shared 3' end, the implied
single-measurement sd is **0.299 / 0.297 / 0.301** log2 for mtubes / tcell /
hepa -- remarkably consistent across the three cell types, which is what a
genuine assay-noise figure should look like.

The control that makes this number meaningful: the same statistic over random
pairs of unrelated rows is **2.693 / 2.762 / 1.125**. Near-identical sequences
agree about nine times more tightly than unrelated ones, so the statistic is
measuring something real and not just the spread of the label.

This 0.30 is an **upper** bound on noise, because sequences that are 10 %
divergent genuinely differ, and that real difference is inside the spread.
Only one pair in the whole set reaches 95 % identity, so the estimate cannot be
tightened on this data. Using 0.30 as if it were all noise:

| cell | reliability | r_max | S2 cap |
|---|---|---|---|
| mtubes | 0.795 | 0.892 | 5.35 |
| tcell | 0.848 | 0.921 | 5.52 |
| hepa | 0.524 | 0.724 | 4.34 |

**S2 ceiling 15.22/18** on the pessimistic route. Hepatocytes lose the most, as
expected: their target sd is 0.435 against 0.663 and 0.769, so the same
absolute noise eats a far larger share of a tighter target.

## S3 is not noise-limited by construction

S3 awards full marks at `RMSE = R_lo`. A predictor accurate up to the
measurement error has exactly `RMSE = sigma = R_lo`, so
`5 * (R_hi - R_lo) / (R_hi - R_lo) = 5.00` for every cell type, under the
leaflet's R_hi of 0.4911 / 0.6976 / 0.3858. The organizers built the noise
floor into the formula as the cap. **S3 ceiling 15/15.** Our S3 is ~1.5/15,
and that is a ranking-and-spread problem, not a noise problem.

## What this means for the answer to "why not more"

The ceiling argument does not excuse the gap, so the honest framing is the
other one. Of the four blocks, S1 and S4 are where sequence does carry signal
and where we score (13.3/21 and 16.0/21). S2 and S3 ask how strong an IRES is
among those that already work at all -- a quantity that in this library is
mostly not written in the 300-1000 nt we are given. Every direction that tried
to find it in the sequence has now come back empty: real folding energetics
(-0.61), global hexamers (zero), positional k-mers in the start-codon windows
(zero, with the window control), RBP motifs weighted by cell-type expression,
protein language-model embeddings (harmful), eight ranking objectives (all
<= 0), calibration and ensemble weights (both exhausted).

What the assay does not hand over is the cellular context: ITAF and RBP
abundance in each cell type, the competing uORF landscape of the host
transcriptome, the circularisation junction. Those are measurable, and they
are the right next experiment -- not another feature of the same 1000 letters.

## Reproduce

    python experiments/reliability_ceiling.py <path>/WinOmicsHack_YP_IRES_train.tsv

Outputs `results/reliability_ceiling.json` and `results/cluster_pairs.csv`.
