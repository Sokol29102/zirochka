# Does measurement reliability bound block S2?

**Answer: no, and not by a wide margin -- but read this as a sensitivity
analysis, not as a measured ceiling.** Under the organizers' own noise
assumption a perfect predictor of true activity scores **74.07/75**, and its
Spearman among true actives is **0.969 / 0.981 / 0.949** (mtubes / tcell /
hepa). We reach 0.198 / 0.404 / 0.522. Label noise accounts for essentially
none of that gap.

This is an **estimate under an assumption, not a measurement.** The training
table publishes one aggregated ratio per cell type and no replicate-level
values, so the assumed variability cannot be tested from it. That is why
everything below is run over a ladder of noise levels rather than at one, and
why the inverse question is asked as well.

Reproduce (no GPU, no network, no model files):

```powershell
python -B experiments\tabpfn\noise_ceiling.py <train.tsv>
python -B experiments\tabpfn\required_noise.py <train.tsv>
```

## Method

The measured log2 activity is treated as `y = t + e`, with `t` the true
activity and `e ~ N(0, sigma^2)` independent of it. Then `Var(t) = Var(y) -
sigma^2`, so `t` is `y` shrunk toward its mean by `k = sqrt(1 - sigma^2 /
Var(y))`. A fresh draw `y' = t + e` is the label a benchmark would carry, and
`score(y_true=y', y_pred=t)` is our own scorer asked what a perfect model gets.
Active rows are selected on `y'` -- on the noisy value, exactly as the scoring
does -- so the selection-on-noise effect is inside the number. 400 redraws.

The repo's `R_LO = 0.1247` already *is* this noise level under one reading:
`log2(e) * 0.15 / sqrt(3) = 0.1249`, i.e. 15 % RSD averaged over three
replicates with the reference taken as exact.

## Ceiling of a perfect predictor, by what the 15 % RSD is taken to mean

| Reading of the assumption | sigma (log2) | total, `r_hi=fold` | rho_active mtubes / tcell / hepa |
|---|---:|---:|---|
| mean of 3, reference exact | 0.125 | 74.07 +- 0.08 | 0.969 / 0.981 / 0.949 |
| mean of 3, reference as noisy | 0.177 | 71.70 +- 0.17 | 0.943 / 0.965 / 0.904 |
| single replicate, reference exact | 0.216 | 69.76 +- 0.22 | 0.920 / 0.950 / 0.864 |
| single replicate, reference noisy | 0.306 | 65.23 +- 0.34 | 0.862 / 0.910 / 0.762 |

`r_hi=leaflet` gives 74.06 / 71.23 / 68.91 / 63.40 on the same ladder.

Even at the most pessimistic reading -- a single replicate against a reference
measured no better, 2.5x the assumed noise -- the attainable rho is 0.86 / 0.91
/ 0.76. Our 0.198 / 0.404 / 0.522 sits far below every row of this table.

## The inverse question

How noisy would the assay have to be for label noise **alone** to produce the
rho we observe?

| cell | observed rho | required sigma | implied RSD | vs assumed 15 % |
|---|---:|---:|---:|---:|
| mtubes | 0.198 | >= 2.00 | >= 240 % | >= 16x |
| tcell | 0.404 | 1.28 | 153 % | 10x |
| hepa | 0.522 | 0.53 | 64 % | 4x |

The mtubes row is reported as a bound because the bisection ran into its own
search ceiling at `sigma = 2.0`; the true figure is higher. An RSD of 64 % is
already not an assay anyone would publish, and 240 % is not a measurement at
all.

## A check that does not use the assumption

For two rows in one homology cluster, `Var(y_i - y_j) = Var(t_i - t_j) +
2 sigma^2`. The first term is non-negative, so `sqrt(Var(within)/2)` is an
**upper** bound on sigma -- a cluster holds similar sequences, not identical
ones, and any real activity difference inflates it. (The coordinator's framing
had this as a lower bound on noise; it is the other direction, which is the
direction that helps here.) There are no exact duplicate sequences in the
table, so the bound cannot be driven tight; it is reported against sequence
identity instead.

| identity | pairs | mtubes | tcell | hepa |
|---|---:|---:|---:|---:|
| all | 483 | 0.389 | 0.265 | 0.414 |
| >= 0.90 | 244 | 0.278 | 0.267 | 0.278 |
| >= 0.95 | 8 | 0.136 | 0.118 | 0.199 |

Identity tops out at 0.975, and the >= 0.95 band holds 8 pairs, so that row is
indicative and nothing more. It is worth stating anyway: as sequences get more
alike the bound falls toward the assumed 0.125 rather than away from it, which
is the direction that corroborates the assumption. Taking the >= 0.90 row at
face value as sigma itself -- the most adverse honest reading, and an
over-reading, since much of that spread is real -- still only reaches the
bottom row of the ceiling table.

## What this does and does not establish

It establishes that, under the organizers' assumption and under every
pessimistic variant of it we can construct, replicate-level measurement
reliability does not place a binding upper bound on block S2. The constraint is
how much of IRES activity is predictable **from sequence alone at this sample
size**, not how well the activity was measured.

It does not establish an error rate, a count of mislabelled rows, or a
confidence interval for any single measurement. Nor are the inverse figures --
the RSD that label noise alone would need in order to explain the observed
correlation, quoted as 4x to 16x the assumed 15 % -- to be read literally. They
are what the *same* assumed model implies when it is run backwards, so they
inherit every one of its assumptions; their force is that the shortfall is an
order of magnitude away from the assumption, not that the assay's true RSD is
some particular multiple. The model assumes the noise is
additive on log2, Gaussian, independent of activity and independent between
rows. A systematic error -- batch, plasmid prep, position on the plate -- breaks
the independence assumption and would lower the real ceiling, and nothing in
the published table can rule one out. The one question worth putting to the
organizers is still the one in `FOR_CLAUDE.md`: was the 15 % measured or
assumed, were the repeats technical or biological, and does it include the
reference.

## Cross-check against the independent run on the other machine

`notes/reliability-ceiling.md` answers the same question from the other
direction, and the two were run without knowledge of each other. They agree
closely enough that the agreement is itself evidence:

| | that note | this note |
|---|---|---|
| organizers' own noise figure | S2 cap 17.56/18, r_max 0.982 / 0.987 / 0.958 | S2 cap 17.39/18, rho 0.969 / 0.981 / 0.949 |
| pessimistic, from cluster spread | S2 cap **15.22/18** | at sigma 0.306: S2 cap **15.20/18** |

The small shortfall in the first row is expected and is the one methodological
difference worth keeping: this note selects the active set on the *redrawn
noisy* value, as the scoring does, so the noise enters the selection as well as
the ranking. That costs about 0.013 of rho. The second row lands on the same
number to two decimals by two different routes.

What this note adds on top of that one: the inverse question (what RSD would be
needed to explain the observed rho -- 4x to 16x the assumed one), the ceiling on
all four blocks in the scorer's own units rather than S2 alone, the ladder over
four readings of "15 % RSD", and the correction that within-cluster spread is an
upper bound on sigma rather than a lower one.

## Independent corroboration from the literature

*Added 2026-12-20. Corroboration of the pattern, not evidence about IRES.*

Schlusser, Gonzalez, Pandey and Zavolan, **"Current limitations in predicting
mRNA translation with deep learning models"**, *Genome Biology* 25, article 227,
2024, doi
[10.1186/s13059-024-03369-6](https://doi.org/10.1186/s13059-024-03369-6),
reports four things that line up with what this project measured independently:

* deep models performed well *within* their original experimental dataset and
  generalised poorly to other datasets;
* increasing architectural complexity did not resolve the generalisation gap;
* simple linear models matched deep models on cross-system prediction;
* **high measurement reproducibility did not imply cross-system
  predictability** -- which is the same dissociation this note reaches from the
  other side, that the assay's own reproducibility does not bound what a
  sequence model can achieve.

Two limits on how far this may be carried. It concerns **conventional
cap-dependent translation, not IRES-mediated initiation**, so it corroborates a
pattern rather than establishing an IRES-specific mechanism. And it is evidence
about transfer *between experimental systems*, whereas our grouped CV measures
transfer between homology clusters inside one system -- the related question, not
the same one. Cite it as independent support for the interpretation that
reliable measurements, strong models and extensive feature engineering do not
together establish that a sequence-to-activity relationship will generalise.
Do not cite it as a result of ours.
