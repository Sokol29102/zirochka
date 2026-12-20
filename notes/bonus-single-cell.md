# The bonus: a specialist trained on one cell type's data only

**Giving up the delta heads and the shared calibration costs nothing
measurable on the blocks the bonus scores.** The specialist and the general
LightGBM model are within 0.06 of each other on all three cell types, against a
between-partition spread of 0.02 to 0.10. That is not a surprise once stated:
the delta heads exist for block S4, and S4 is the one block the bonus excludes.

## What the organizers ask for

The task document's bonus asks for a model predicting activity in an
organizer-specified single cell type, whose "training set should include only
the MPRA data for specified cell type", submitted as the same deliverables, and
scored on the main task's metrics except cell-type discrimination, "up to 3
extra points each" -- 9 points over S1, S2 and S3.

They had not named the cell type when this was built, so all three exist.

## Why the shipped model does not already qualify

The production model has a head per cell type but not a training set per cell
type. Its prediction for cell type c is

    (1 - w) * direct_c  +  w * (level + offset_c)

with `level` the mean of all three direct heads and `offset_c` built from the
pairwise delta heads, each fitted on a difference of two cell types' labels. So
production's hepatocyte number is a function of the myotube and T-cell labels.

The same disqualifies the TabICL-on-hepa arm in `tabpfn.md`, which it would be
easy to mistake for a ready-made hepatocyte specialist. It is a *head* inside
that architecture, not a model; its training set is all three cell types.

The second coupling is the calibration: one shrinkage lambda chosen against the
three-cell-type total.

## What does qualify, and why it is the same architecture minus one part

The feature matrix comes from `featurize(sequences)`, which takes sequences and
never sees a label, so no other cell type's measurements can reach a feature.
With the delta reconciliation off, production's own `predict` reduces to the
direct head plus the standardised actives head plus, for hepatocytes, the
detection classifier -- each fitted on that cell type's finite rows alone. That
is exactly `bonus/single_cell.py`, which is why it inherits the shipped
hyperparameters without re-tuning any of them.

The shared lambda is handled by masking the other two cell types to NaN:
`score` skips a cell type with no finite rows and returns S4 = 0, so
`fit_calibration` searches the grid on this cell type's S3 alone. The shipped
scorer, CV splitter and calibration all run unmodified.

`ACTIVES_WEIGHT = 0.2` was fitted jointly with `DELTA_WEIGHT = 0.35` for the
main task and its optimum is probably elsewhere now. It is deliberately **not**
refitted. Choosing it against the labels the specialist is then scored on is
the selection-on-the-outcome error this project has already made once and
corrected; an inherited constant is honest, and the measurement below says the
loss from leaving it alone is at most a few hundredths.

## Measured

Grouped CV on homology clusters, `r_hi=fold`, mean over the three partitions
(None / 101 / 202), bonus scale of 3 points per block:

| cell type | S1 /3 | S2 /3 | S3 /3 | total /9 | sd over partitions |
|---|---:|---:|---:|---:|---:|
| `mtubes` | 1.31 | 0.64 | 0.07 | **2.01** | 0.02 |
| `tcell`  | 2.11 | 1.18 | 0.23 | **3.53** | 0.10 |
| `hepa`   | 2.26 | 1.62 | 0.62 | **4.50** | 0.05 |

Against the general LightGBM model scored the same way on the same cached
out-of-fold predictions -- not a bonus-eligible number, since that model is
trained on all three cell types, but the reference the specialist gives those
components up against:

| cell type | specialist /9 | general model /9 | difference |
|---|---:|---:|---:|
| `mtubes` | 2.01 | 1.97 | +0.04 |
| `tcell`  | 3.53 | 3.59 | -0.06 |
| `hepa`   | 4.50 | 4.53 | -0.03 |

Every difference is inside the between-partition spread. The honest reading is
that the two are indistinguishable on S1, S2 and S3, not that either wins.

**This corrects an expectation stated before the measurement**, that the
specialist would score materially below the general model on myotubes and
T cells because the delta heads and the shared level are worth real points
there. They are -- on S4. On the three blocks the bonus actually scores they
contribute nothing that survives the partition noise.

Hepatocytes score highest of the three, which follows from prevalence rather
than from the model being better there: 56 % of hepatocyte rows are active
against 12 % and 18 %, so S1's adjusted AUPRC starts from a far easier baseline
and S2 and S3 are computed on 895 actives instead of 207.

## The two caveats

**The format of a single-cell entry is not fully specified.** The scoring
leaflet fixes one submission shape -- one row per benchmark sequence with
`guid`, `sequence`, `rel_mtubes`, `rel_tcell`, `rel_hepa`, as ratios, finite
and strictly positive -- and the bonus says to submit the same deliverables.
Neither document says what the two columns the specialist was not trained for
should contain. The row shape is therefore produced exactly as specified; for
the other two columns `predict_bonus.py` writes kappa_c, the leaflet's own
constant floor, which satisfies "finite and strictly positive" and cannot be
mistaken for a prediction. `--fill blank` leaves them empty instead. Whichever
is used, the specialist's number appears only in its own column.

**These are grouped-CV numbers on training data, not benchmark estimates**, and
every limitation in `README.md` applies unchanged -- in particular that the
myotube and T-cell actives are almost entirely one Picornaviridae band around
740 nt, so a specialist for either inherits exactly the same question about
whether the benchmark resembles it.

## A side benefit worth stating

The specialist is LightGBM only. It needs no torch, no TabPFN and no downloaded
checkpoint, so it carries none of the pretrained-model eligibility risk that
`REPORT.md` lists as an open question for the main entry. If the judges rule
pretrained tabular foundation models out of scope, the bonus entry stands.

## Running it

    python scripts/train_bonus.py <train.tsv> --cell all --out-dir models
    python scripts/predict_bonus.py --model models/bonus_<cell>.pkl \
        --template <benchmark.csv> --out submission_bonus_<cell>.csv

About a minute per cell type on a 16-core workstation, three partitions
included. The main submission path is untouched: `scripts/train.py` and
`scripts/predict.py` are unchanged and `src/ires/` gains no name.

---

## The specialists add nothing to the main entry

Asked and answered, so that nobody tries it later: blending the single-cell
specialists into the main submission does not help.

* **Honest out-of-fold blend: -0.29**, negative on all three partitions. The
  weight is fitted on four folds and applied to the fifth, and the inner fit
  chooses **0.00 to 0.05** for itself -- the procedure declines the specialist
  without being told to.
* **The peeking ceiling is +0.02.** Even choosing the weight with the labels in
  hand, which is exactly the selection-on-the-outcome error this project has
  corrected twice, there is nothing to take.
* **The two are not independent.** Error correlation runs 0.77 to 0.99, and on
  hepatocytes the residuals agree to **0.986-0.994**.
* **The specialist is not new information.** Its prediction is reconstructible
  from the existing 107 features out of fold at **R-squared 0.89 to 0.95**.

This is the same mechanism as every other derived quantity tried this week, and
it is recorded in `README.md` under limitations: a second view built from the
same features on the same rows is a rotation of the first, and a blend weight
fitted honestly finds that out. The specialist earns its 9 bonus points as a
separate entry; it has nothing to contribute to the 75.
