# A custom objective is not the lever: eight measured variants, all at or below zero

The premise was sound: 60 of the 75 points read only ranks (S1 21, S2 18,
S4 21), only S3's 15 read the value, and yet every head minimises squared error
on a target whose lower tail reaches -8.5 — most of the gradient is spent
separating rows no block distinguishes. Switching to rank-gaussian targets had
already paid. The obvious next step was to optimise order directly.

It does not pay. Eight variants, every one of them at or below the baseline.

## Protocol

Three shuffled grouped-CV partitions (`seed = None, 101, 202`, grouping key
`cluster`), calibration refitted on each partition's OOF, paired per-partition
differences against the same baseline. `fazbear` HEAD (bb94b27) as baseline:
rank targets, huber deltas, `hepa_delta_weight=0.30`,
`hepa_classifier_weight=0.30`. Fold spread is about +/- 1.2 points, so a single
partition says nothing; the sign across all three is what matters.
`NJOBS=8` throughout, baseline included, so the comparison is internally
consistent (see the note on thread counts below).

Baseline: **37.53 +- 0.46** (leaflet R_hi: 36.34).
S1 13.11, S2 6.99, S3 1.58, S4 15.86.

## Results

Paired difference in total against the baseline, per partition:

| variant | head | total | d per partition | mean | dS1 | dS2 | dS3 | dS4 |
|---|---|---|---|---|---|---|---|---|
| actives flat | actives-only | 37.43 | -0.03 / -0.10 / -0.19 | **-0.11** | -0.05 | -0.02 | -0.01 | -0.02 |
| actives gap | actives-only | 37.45 | +0.09 / -0.09 / -0.26 | **-0.09** | -0.11 | +0.05 | +0.03 | -0.05 |
| actives lambda | actives-only | 37.36 | -0.14 / -0.08 / -0.30 | **-0.17** | -0.21 | +0.02 | +0.08 | -0.06 |
| deltas flat | three delta heads | 37.26 | -0.32 / -0.27 / -0.24 | **-0.28** | -0.07 | -0.17 | -0.10 | +0.06 |
| cells composite | per-cell heads | 37.23 | +0.03 / -0.45 / -0.48 | **-0.30** | -0.03 | -0.03 | -0.09 | -0.14 |
| composite lvl3 | per-cell heads | 36.79 | -0.39 / -0.86 / -0.98 | **-0.75** | -0.32 | -0.13 | -0.10 | -0.20 |
| composite raw | per-cell heads | 37.07 | -0.17 / -0.59 / -0.64 | **-0.47** | -0.05 | -0.17 | -0.17 | -0.06 |
| composite raw3 | per-cell heads | 36.73 | -0.51 / -1.00 / -0.91 | **-0.81** | -0.26 | -0.22 | -0.21 | -0.12 |

What the variants are: `flat` weights every pair equally (the honest Spearman
surrogate), `gap` weights by |dy| (only pairs the assay resolves), `lambda` is
LambdaRank's |dNDCG| (the top of the list, which is what AUPRC rewards),
`composite` sums cross-threshold pairs (S1) + within-active pairs (S2) +
squared error on the actives alone (S3) into one gradient, `raw` fits that
composite on raw log2 instead of the rank-gaussian target so its squared-error
term is in the units S3 actually measures, and `lvl3` triples the weight of
that squared-error term.

## What this says

1. **The loss is not what is binding.** Not one variant is above zero on the
   mean, and the two that touch zero do it by sitting inside fold noise, not by
   winning. The ordering is the tell: the further a variant moves from the
   current setup, the worse it does, monotonically (-0.09 for the mildest,
   -0.81 for `composite raw3`, which replaces both the loss and the target
   scale). That is the shape of a model already at a local optimum its
   objective is not holding back.

2. **The rank-gaussian transform had already collected this gain.** That is
   why it paid (+0.21) and why nothing is left: after the transform, squared
   error on a uniformly spread target is itself a decent surrogate for order,
   and an explicit pairwise loss is a second parameterisation of the same
   thing. The two cannot both be worth +0.2.

3. **S2 is a signal problem, not a loss problem.** It is the weakest block
   (6.99 of 18, i.e. mean rho about 0.39 on the actives) and it was the direct
   target of the first three variants, fitted on exactly the rows it scores,
   with the exact pairwise surrogate of the statistic it computes. It moved by
   -0.02, +0.05, +0.02. The trees have nothing left to tell actives apart with;
   the next point of S2 has to come from features, not from a gradient.

4. **The one block that moved is the one with its own head.** `deltas flat`
   is the only variant whose target block improved at all (S4 +0.06, inside
   noise) and it still lost 0.28 overall, because the delta heads are
   reconciled with the direct heads *by value* and a ranking loss fixes no
   scale. Mapping the head back onto the delta target's mean and sd recovers
   the units but not the information.

5. **Weighting the squared-error term up makes it worse still**: `lvl3`
   triples it and loses 0.75, `raw3` does both and loses 0.81, each worse than
   its own milder version on every partition. The dose-response runs the wrong
   way throughout, which is what rules out "the right idea, wrongly tuned".

6. **Aiming the squared-error term at S3 makes S3 worse** (`composite raw`
   dS3 -0.17, `composite raw3` -0.21), which is the clearest single result
   here. S3 is 1.58 of 15 not because the heads fit the wrong quantity but
   because the shared calibration lambda (0.2-0.25) shrinks almost all the
   spread away; a head that fits active values better still goes through that
   shrinkage. S3 is a calibration problem.

## Side note on thread counts

An earlier claim here that `n_jobs=4` was pathologically slow did not survive
re-measurement and has been withdrawn: interleaved 1/8/4/1/4/8, two repeats,
hepa 1598 rows gives 18.8/18.7 s at 1, 10.6/10.1 s at 4, 9.6/9.2 s at 8, so the
repo default is right and `n_jobs=1` is about twice as slow. One narrower
finding does hold: on the rank-gaussian mtubes target, `n_jobs=8` differs from
1 and 4 by 7.86e-3 reproducibly, while `n_jobs=4` is bit-identical to 1 — tied
split gains broken differently at `min_child_samples=2`. Rank-target runs are
only bit-reproducible at a fixed thread count.

## Reproducing

    NJOBS=8 python experiments/sweep_rank_objective.py <train.tsv> baseline "actives flat" ...

One partition costs 165 s for the baseline and 750-1000 s for a variant that
replaces the per-cell heads, since those heads are fitted twice (`RankIresModel`
refits after `IresModel.fit` so that this experiment could not conflict with
the parallel work in `model.py`) and the pairwise gradient costs 36 ms an
iteration at n = 1348.
