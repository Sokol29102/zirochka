# Positional k-mers in the start-codon windows: measured, rejected

Direction: the one remaining lever is Spearman among true actives (S2, and
through the same number S3). Two independent hints said the signal might be
POSITIONAL rather than global -- our own Fan 2022 hexamers scored nothing over
the whole sequence but survived at rho +0.27/+0.26 when counted in the last
200 nt, and Gritsenko 2017 reports "islands" of effect at roughly -50 and
-150/-200 nt from the start codon. So: count k-mers in those windows alone.

Answer: no. Four blocks, three shuffled grouped-CV partitions each, paired
against the production baseline -- all of them zero or negative, and a control
window shows the windowing itself does nothing.

## Baseline

`IresModel(0.35, 0.2, rank_targets=True, delta_objective='huber',
hepa_classifier_weight=0.30)`, calibration centers fitted, lambda fixed at the
production 0.25, partitions `[None, 101, 202]`.

| | total | rho_active mtubes | tcell | hepa |
|---|---|---|---|---|
| base (107 features) | 37.611 +- 0.304 | +0.209 | +0.392 | +0.545 |

## Candidate blocks

Windows are offsets from the 3' end, which is where the construct puts the
start codon.

- `comp` (25 cols) -- not presence of elements but their composition: upstream
  AUG counts and phase relative to the start codon, Kozak context, ORF counts,
  lengths and stopless ORFs, pyrimidine-tract count, spacing, minimum gap and
  clustering rather than their bare fraction.
- `p3` (128 cols) -- trinucleotide frequencies in `-50..end` and `-200..-50`.
- `p4w` (256 cols) -- tetranucleotide frequencies in `-200..-50`.
- `p4w_top` (15 cols) -- the subset of `p4w` that cleared both screens below.

Paired differences against base, per partition:

| block | total per partition | mean | d rho mtubes | tcell | hepa |
|---|---|---|---|---|---|
| `+comp` | +0.181 / -0.154 / -0.135 | **-0.036** | -0.009 | +0.001 | +0.002 |
| `+p3` | -0.113 / -0.284 / -0.368 | **-0.255** | -0.015 | -0.007 | +0.004 |
| `+p4w` | +0.103 / -0.267 / +0.000 | **-0.055** | -0.019 | +0.005 | +0.011 |
| `+p4w_top` | -0.069 / +0.117 / -0.288 | **-0.080** | -0.009 | -0.001 | +0.003 |

Nothing reaches a tenth of the +-1.2 between-fold spread, and no block has a
consistent sign across the three partitions. `experiments/sweep_poskmer.py`,
log in `results/sweep_poskmer.log`.

## Why the univariate screen looked promising, and why it was not

`experiments/screen_candidates.py` ranks every candidate column by Spearman
against log2 among that cell type's actives, then asks how much of the
candidate the existing 107 features already reproduce out of fold. Fifteen
tetramers cleared both gates -- |rho| up to 0.282 among actives, out-of-fold
R^2 from the existing features 0.15-0.40 (`results/screen_univariate.csv`,
`results/screen_redundancy.csv`).

That is not as strong as it looks. Over 207 mtubes actives the standard error
of a Spearman is about 1/sqrt(206) = 0.070, and the screen ran 768 tests
(256 tetramers x 3 cell types). Under the null the largest of 768 draws sits
near 3.4 SE, i.e. |rho| ~ 0.24 -- which is where the top of the table is. The
screen therefore could not distinguish the block from noise, and the paired
run confirms it is noise: `+p4w_top` scores -0.080.

Two further cautions worth recording. The top-15 selection used all 1686 rows,
including the rows that later served as CV test folds, so `+p4w_top` is
optimistically biased and still lost. And a block of hundreds of columns
dilutes `colsample_bytree=0.6`, which is part of why `+p3` is the worst lane.

## The control that settles it

If the -200..-50 tetramers helped because of WHERE they are, the same alphabet
counted further upstream must help less. `experiments/sweep_windows.py` runs
four windows of the identical 256-column tetramer block:

| window | total | rho_active mtubes | tcell | hepa |
|---|---|---|---|---|
| base | 37.611 | +0.209 | +0.392 | +0.545 |
| `-200..-50` (the candidate) | 37.556 | +0.190 | +0.397 | +0.556 |
| `-400..-200` (control, upstream) | 37.599 | +0.189 | +0.385 | +0.553 |
| `-50..end` (the proximal island) | 37.556 | +0.195 | +0.379 | +0.552 |
| whole sequence (control, global) | 37.366 | +0.157 | +0.405 | +0.548 |

Paired means against base: `-200..-50` **-0.055**, `-400..-200` **-0.012**,
`-50..end` **-0.055**, global **-0.244**. The upstream control window is
indistinguishable from the candidate window.
Whatever these columns contribute, it has nothing to do with the position of
the window relative to the start codon. Log in `results/sweep_windows.log`.

## Standing

Nothing from this direction enters the model. `src/ires/poskmer.py` is kept as
the measured-and-rejected record, is imported by nothing in `src/`, and the
production feature set stays at 107.

This is the third independent confirmation of the same shape of result: local
sequence motifs, however they are counted, are already inside the existing
k-mer and composition features. See also the global Fan hexamers (zero) and
the real ViennaRNA folding features (-0.61).

## Sources

- Gritsenko et al. 2017, *Sequence features of viral and human IRES predict
  their activity*, PLoS Comput Biol 13(9):e1005734 -- the -50 and -150/-200
  "islands" this direction was testing.
- Fan et al. 2022 hexamer set -- measured globally in an earlier run, zero.
