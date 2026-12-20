# S3 lives in calibration, and calibration is already at its optimum

Block S3 (double-capped log2 RMSE among true actives, 15 points) returns 1.5 of
15 in `r_hi="fold"` and 0.3 of 15 under the leaflet's own constants. That is the
largest unclaimed block in the score, so the whole S4-preserving calibration
family was enumerated and measured rather than swept.

Everything below is paired over the same three shuffled grouped-CV partitions
(`group_folds(..., seed=0/1/2`), 5 folds each). Calibration parameters are
fitted on the four other folds and applied to the held-out one, so no fold is
scored with a constant chosen on its own labels. Between-fold spread is about
+-1.2 points; nothing here comes close to it.

## What the family is

`score()` reads one number per cell type, so a calibration must not disturb the
other three blocks. Writing the blend's prediction as a cell-invariant level
plus a cell-varying part,

    A_i      = mean over the three cell types of P_ic
    B_ic     = P_ic - A_i                       (sums to zero across cell types)
    pred_ic  = b_c + alpha * A_i + beta * B_ic

the pairwise deltas S4 scores are `(b_c - b_c') + beta * (B_ic - B_ic')`. The
level cancels and the offsets are constants, so **S4 is invariant in `alpha` and
in any positive `beta`**. Verified rather than argued: over alpha in
{0.1, 0.25, 0.3, 0.6, 1.0} and beta in {0.1, 0.25, 0.5, 1.0} the S4 of partition
0 is 15.922290569165 every time, difference exactly 0.

S1 and S2 are rank statistics within one cell type, so they are invariant in a
shared positive multiplier (`alpha = beta`) but **not** in the split: changing
alpha against beta re-weights the level against the cell-specific part and moves
the within-cell ranking.

The current code is this family at `alpha = beta = LAMBDA = 0.25`, `b_c` set so
the actives' predicted mean lands on `kappa_c`. Three consequences worth stating
plainly, because the docstrings suggested otherwise:

* `LAMBDA` is **not** a compromise across blocks. With alpha tied to beta, S1, S2
  and S4 are bit-identical for every positive value, so `fit_calibration`'s
  search on `score().total` is a search on S3 alone.
* `kappa_c` is not an arbitrary anchor. The leaflet defines K as the mean log2
  activity of the *training* actives, and that reproduces exactly:
  0.8518 / 1.0658 / 0.6422 against the training file, to four decimals. So the
  offset is already the RMSE-optimal constant and there is nothing to fit.
* The leaflet's R_hi is therefore computed on the **benchmark** actives, not the
  training ones (training gives 0.6614 / 0.7677 / 0.4345 against the leaflet's
  0.4911 / 0.6976 / 0.3858). The benchmark actives are tighter around the
  training mean than the training actives are.

## Every knob, measured

| Change | S3 | S4 | total | verdict |
|---|---|---|---|---|
| fine shared lambda, 0.15-0.40 in steps of 0.01 | -- | 0 | +0.00 | 0.25 is the optimum |
| split alpha from beta, fitted per fold | +0.25 leaflet / +0.01 fold | 0 | -0.02 / -0.12 / -0.19 | S1 pays back exactly what S3 gains |
| per-cell alpha (level only) | +0.33 | **-1.65** | -2.58 / -2.87 / -2.18 | the known per-cell-scale trap |
| free b_c = fold's actives mean | -0.03 | 0 | -0.11 / -0.21 / -0.29 | kappa already is that mean |

Detail on each:

**Shared lambda is exhausted.** The honest per-fold grid picks 0.23-0.27 and the
mean over the three partitions peaks at 0.24 in fold mode and 0.26 in leaflet
mode, each worth +0.002 over 0.25. Analytically, with
`rmse_c(lam)^2 = sd_y^2 - 2 lam r sd_y sd_P + lam^2 sd_P^2`, the per-cell optima
are 0.13 / 0.28 / 0.26 (fold) and 0.09 / 0.25 / 0.23 (leaflet), and the shared
optimum is 0.23-0.24 in both. The tighter benchmark spread does lower every
per-cell optimum, but it does not move the shared one: mtubes, the cell type
that wants a small lambda, is also the one with almost no S3 to win.

**Splitting lambda buys S3 and sells S1 at par.** The per-fold grid picks
(alpha, beta) = (0.3, 0.25) on 13 of 15 folds -- the level does want more weight
than the cross-cell part, consistently, and the per-cell least-squares optima
agree (alpha/beta about 1.2-1.3 in all three cell types). In leaflet mode S3
rises +0.25 / +0.25 / +0.12, positive on all three partitions. S4 does not move
at all. But S1 falls by about the same amount (13.57 -> 13.36 on partition 0),
because the level is worth less for detection than the cell-specific part is,
and the total is -0.02 / -0.12 / -0.19. The oracle (alpha, beta), fitted on each
partition's whole OOF with the labels in hand, is +0.18 / -0.05 / +0.04. A
two-parameter family whose *oracle* ceiling is zero is not worth shipping.

**Per-cell alpha is the per-cell-scale trap wearing a different hat.** Letting
each cell type have its own level coefficient leaks the level into the pairwise
deltas. It is a milder perturbation than a per-cell scale on everything, and it
costs less -- -1.72 / -1.82 / -1.41 on S4 rather than -2.59 -- but it also costs
1.1 to 1.25 on S1, for +0.33 on S3. Same trade, same answer.

## Why the double cap gives nothing extra

R_lo = 0.1247 caps the *RMSE*, not the per-sequence error:
`S3_c = 5 * clip((R_hi - RMSE)/(R_hi - R_lo), 0, 1)`. Our RMSE is 0.37-0.70, so
the function is strictly linear in RMSE across the entire operating range and
both caps are slack. There is no flat zone to aim predictions into and no
fraction-in-band to maximise; minimising mean squared error *is* maximising S3,
which is what the lambda search already does. Full marks would need RMSE inside
the assay's own noise floor, i.e. correlation among actives of 0.95-0.98.

The cap at 0 does bind, and it is why the leaflet number is so much lower than
the fold number: at lambda 0.25 the per-cell RMSEs are 0.66 / 0.70 / 0.37, so
against the leaflet's R_hi both mtubes and tcell sit at a flat zero and only
hepa scores. Tuning anything on the leaflet-mode total therefore tunes hepa
alone -- which is the reason to tune in fold mode. One correction to
`scoring.py`'s docstring: leaflet mode is no longer a flat zero overall. It
returns 0.24-0.32, all of it hepa.

## Where the other 13.5 points actually are

S3 tracks the correlation among actives closely enough, in our data, to be
treated as driven by it. That is an empirical observation here, **not a
mathematical identity**: any increasing transformation of the predictions
preserves ranks, and so preserves S2 exactly, while changing RMSE and therefore
S3. The relation below holds under the leaflet's own premise about the spread of
benchmark actives and under our calibration; it is not a law. With the
offset at kappa and the best shared lambda,
`S3_c = 5 * R_hi * (1 - sqrt(1 - r^2)) / (R_hi - R_lo)`, taking the leaflet's own
premise that the benchmark actives have spread R_hi about kappa. Averaged over
the three partitions:

| cell | r among actives | S3 now | S3 at r+0.1 | r needed for 5/5 |
|---|---:|---:|---:|---:|
| mtubes | 0.198 | 0.13 | 0.30 | 0.967 |
| tcell | 0.404 | 0.52 | 0.83 | 0.984 |
| hepa | 0.522 | 1.09 | 1.60 | 0.946 |
| total | | 1.74/15 | 2.74/15 | |

So S3 is not a calibration block. It is the actives-ranking problem measured in
log2 units instead of in ranks, and it shares its one input with S2: ten points
of correlation among actives in all three cell types is worth +1.00 on S3 and
+1.80 on S2, +2.80 together. That is the lever, and it is the same lever S2
needs. Calibration extracts all the S3 that the current correlation allows, and
no rearrangement of it reaches further.

## What changed in the code

Nothing in the model or the constants. `LAMBDA = 0.25` stays, `kappa_c` stays,
the single shared multiplier stays. The docstrings in `calibrate.py` and
`scoring.py` are corrected where they described lambda as a cross-block
compromise and leaflet mode as a flat zero.

Scripts: `experiments/s3_calibration.py`.
