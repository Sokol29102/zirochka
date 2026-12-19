# Blend weights: fitted against the scorer, not by hand

`scripts/train.py` carries three hand-picked constants -- `DELTA_WEIGHT = 0.6`,
`ACTIVES_WEIGHT = 0.4` and the shared shrinkage `lambda = 0.25` -- each chosen by
a small sweep against one pooled number. This replaces that with weights fitted
on component-level out-of-fold predictions, and asks whether fitting wins.

## Machinery

`experiments/components.py` recovers the three families that enter the final
prediction:

    pred_c = (1 - w_d) * direct_c + w_d * reconciled_c + w_a * actives_z_c

It does so by calling the model's own `predict` with the weights toggled to
(0,0), (1,0) and (0,1), never by reimplementing the reconciliation offsets.
`check_linear` asserts the decomposition reproduces the model's own blended
prediction; it holds to 1.8e-15, so a future non-linear blend will fail loudly
instead of being silently mis-fitted.

`experiments/blend_weights.py` is nested. Inside every outer fold the components
of that fold's *training* rows are themselves produced out of fold (4 inner
grouped folds), and the weights, lambda and per-cell centers are chosen on those
inner arrays alone. The outer prediction therefore carries the selection noise of
the choice, which a sweep on the pooled OOF hides. Re-running against a changed
component set costs one run: `--params`, `--actives-params`, `--features`,
`--delta-objective` and `--parts` are all on the command line.

Only S3 depends on lambda and the centers -- per cell the calibration is
`kappa_c + lam * (x - center_c)`, monotone within a cell and affine on every
pairwise difference, so S1, S2 and S4 are invariant. The lambda search exploits
that and recomputes S3 alone.

## Result: fitting does not beat the hand-picked weights

Three shuffled grouped-CV partitions (seeds None/101/202), 5 outer folds,
fold-recomputed R_hi, paired per partition against the hand-picked row:

| configuration | per partition | mean | vs hand |
|---|---|---|---|
| hand 0.6/0.4, lambda 0.25 | 38.01 37.39 36.64 | 37.35 | -- |
| hand weights, lambda fitted in fold | 37.71 37.39 36.64 | 37.25 | -0.10 |
| learned global (w_d, w_a, lambda) | 37.67 37.60 36.79 | 37.35 | +0.01 |
| learned per-cell (w_d, w_a) | 37.76 37.69 36.98 | 37.48 | +0.13 |
| weights fitted *and* scored on the pooled OOF (leaky) | 37.98 37.69 36.95 | 37.54 | +0.19 |

Headline with the leaflet R_hi constants: hand 36.15 +- 0.58, learned global
36.23, learned per-cell 36.31.

The last row is the point. It is the oracle: weights chosen on the very rows they
are scored on, which no honest procedure can match. It is worth +0.19 over the
hand-picked constants. So at most two tenths of a point are available here to
*any* weight-fitting scheme on this component set -- this avenue is closed, and
not merely because the fitter was too crude. The nested runs collect +0.01
(global) and +0.13 (per-cell) of it, both far inside the +-1.2 between-fold
spread and not positive on every partition. Per-cell weights are positive on
their own against global on all three partitions (+0.12 mean) but add nine
parameters for a tenth of a point.

Fitting lambda in fold is *worse* than fixing 0.25 (-0.10): the grid moves it to
0.3 on half the folds and 0.3 is slightly wrong. Keep the constant.

## Why: the surface is flat

`experiments/blend_space.py` screens w_d in [-0.4, 1.8] and w_a in [-0.6, 1.2] on
the stored components (pooled, so leaky -- screening only). On all three
partitions the optimum sits at w_d 0.4-0.5, w_a 0.2-0.3, and widening the box
beyond [0,1]x[0,1] buys exactly +0.00. Near the optimum the surface is flat:
w_d from 0.2 to 0.6 moves the total by 0.13, w_a from 0.2 to 0.4 by 0.12. The
hand-picked 0.6/0.4 sits on that plateau, about 0.3 from its top.

Two ablations fall out of the same grid, both at the other weight held at its
optimum, averaged over the three partitions:

* dropping the actives head (`w_a = 0`) costs 0.34;
* dropping delta reconciliation (`w_d = 0`) costs 0.30.

Each auxiliary family is therefore worth about a third of a point over the direct
per-cell heads alone, inside fold noise on its own. Most of S4 is already carried
by the differences between the direct heads.

## Side note on the previous calibration leak

`fit_calibration` fits the centers and lambda on the whole OOF, labels included,
and the reported score is then read off those same rows. Moving both strictly
inside the fold changes the total by nothing measurable (37.35 here against the
37.3 on record), so that leak was harmless -- the centers are three means over
several hundred actives and barely move between folds.

## Re-run on the current head: min_child_samples 2 plus the hepa classifier

`4a4696d` and `bb94b27` changed the component set -- `min_child_samples` 5 -> 2,
and hepa gained a detection classifier whose standardised logit enters hepa's
number alone. The harness takes the new head as a fourth component (toggled the
same way, through the model's own `predict`) and the decomposition is still exact
at 1.8e-15. Same protocol, same three partitions:

| configuration | per partition | mean | vs hand |
|---|---|---|---|
| hand 0.6/0.4, lambda 0.25 | 37.78 37.53 36.75 | 37.35 | -- |
| hand weights, lambda fitted in fold | 37.46 37.53 36.56 | 37.18 | -0.17 |
| learned global (w_d, w_a, lambda) | 37.92 37.67 37.08 | 37.55 | **+0.20** |
| learned global plus w_h | 38.05 37.72 36.87 | 37.55 | +0.20 |
| learned per-cell | 37.82 37.96 37.00 | 37.59 | +0.24 |
| fitted *and* scored on the pooled OOF (leaky) | 37.82 37.85 37.30 | 37.66 | +0.30 |

Leaflet R_hi: hand 36.17 +- 0.47, learned global 36.43, per-cell 36.41.

The conclusion moves. On the old component set the honest gain was +0.01 and had
no consistent sign; here it is +0.20 and positive on all three partitions, out of
an oracle ceiling of +0.30. It is still well inside the +-1.2 between-fold
spread, so it is not a point to claim -- but it is no longer noise about zero.

What the fitter actually wants is the useful part. Across all fifteen folds of
the three partitions the picks barely move:

    w_d  0.3 - 0.4   (hand: 0.6)
    w_a  0.1 - 0.3   (hand: 0.4)
    w_h  0.2 - 0.5   (hand: 0, the head is not wired into train.py yet)
    lam  0.25 - 0.3  (hand: 0.25)

Both hand weights are too high, consistently, on every fold. Fixing the modal
values as constants -- `delta 0.35, actives 0.2, lambda 0.25` -- and scoring them
on the pooled OOF gives 37.71 / 37.75 / 37.22, mean 37.56 against the hand row's
37.22, i.e. +0.34 and positive on all three. (Those constants were read off these
same runs, so that last number is a cross-check on the direction, not an
independent measurement; the honest number is the nested +0.20.) The
recommendation is therefore to move the constants, not to ship a fitter.

One warning for the hepa branch. The classifier logit is worth +0.30 / +0.28 /
+0.21 over the three partitions **at the old hand weights**, with a flat optimum
from w_h 0.3 to 0.5. On top of the corrected w_d and w_a it is worth nothing:
`0.35/0.2/0.4 at lambda 0.30` and `0.35/0.2/0.0 at lambda 0.30` both score 37.56.
The two are substitutes -- both are doing the same job of pulling hepa's number
away from what the shared heads want -- so their gains must not be added up.

Widening the box still buys exactly +0.00 on all three partitions.
