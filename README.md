# IRES activity prediction — KSE Winter Omics Hackathon 2026 (YP Biotech)

Predicts IRES activity relative to a PV IRES reference in three cell types
(`mtubes`, `tcell`, `hepa`) from sequence alone.

## Reproduce

```bash
conda env create -f environment.yml && conda activate ires     # or: pip install -r requirements.txt
python scripts/train.py   <path>/WinOmicsHack_YP_IRES_train.tsv --out models/final.pkl
python scripts/predict.py --model models/final.pkl --template <benchmark>.csv --out submission_Team.csv
python scripts/validate_submission.py submission_Team.csv --template <benchmark>.csv
python scripts/score_submission.py submission_Team.csv <truth>.tsv        # when labels exist
```

`--template` is required, because completeness against the benchmark file is the
only check that catches a dropped row; `--skip-template-check` exists for partial
files and must never be used on the file we submit. Note the template the
organizers ship is a blank placeholder -- 271 rows of commas, no guids and no
sequences -- so it cannot serve as the cross-check; pass the real benchmark CSV.
A template carrying no guids is refused rather than silently skipped.

`validate_submission.py` refuses a file the scorer would mishandle: wrong or
reordered columns, missing, extra, duplicated or reordered guids, altered
sequences, and any prediction that is empty, non-numeric, non-positive or
infinite. The reordering check matters: joined **by position**, a correctly
shaped and correctly columned but differently sorted file scores **2.65/75**
where the same file joined **by guid** scores the same as the original. Nothing
raises an error in that case, so it is checked rather than assumed. Every join
in `score_submission.py` is on `guid`; a guid on one side only is a hard error in
both directions; a missing or non-positive *prediction* is a hard error too,
because `score()` masks non-finite rows -- right for a missing measurement (88
training rows have no hepa) and wrong for a missing prediction, where it would
quietly shrink the denominator and hide the bug. A non-positive ratio becomes NaN and
is dropped from that cell type rather than `-inf`, which would poison every mean
it enters.

Seed is fixed in `src/ires/seed.py` (20261220) and set at the top of every script.
Training took 38 s and inference on 430 sequences 0.6 s on this container
(python 3.12, 4 cores, no GPU; nothing here needs one). Re-time both on the
machine that will actually run the frozen submission.

## Current grouped-CV score

```
S1 13.28/21   S2 6.90/18   S3 1.41/15   S4 15.77/21   = 37.37/75
per-fold total 37.80 +- 1.19   [38.37 38.60 37.72 35.77 38.53]
```

5-fold `GroupKFold` on `cluster`, out-of-fold predictions, our reimplementation
of the leaflet with `R_hi` recomputed locally (see below). Measured on this
container (python 3.12, 4 cores, no GPU), seed 20261220, on
`WinOmicsHack_YP_IRES_train.tsv` as published. The constant-kappa predictor
scores 0.00/75, which is the floor the leaflet defines.

**Read the error bar before the total.** The spread between folds is about
+-1.2 points, so a standard error near 0.5 on the mean. Any change under about
one point is not distinguishable from fold noise, and several of the steps
below are in that range individually. Each is kept only because it is also
principled, not because the number moved. The honest reading of the progression
33.78 -> 35.38 -> 35.85 -> 36.03 -> 37.37 is one real gain of a few points
accumulated over five changes, not five separate confirmed wins. The same data
informed every one of those choices, so this is an exploratory estimate; the
benchmark score is unknown.

## What the pipeline does

1. **Features** (`src/ires/features.py`) — 107 deterministic sequence features:
   length, global and positional GC (first/last 100 nt), base composition and
   homopolymer runs, polypyrimidine tracts (the PTBP1 handle in type I/II IRES),
   AUG placement and stop-codon density, a cheap sliding-window hairpin proxy,
   and 1-, 2-, 3-mer frequencies. No external binaries, so the frozen run cannot
   fail on a missing tool.
2. **Model** (`src/ires/model.py`) — one LightGBM regressor per cell type on
   log2 activity, plus three heads predicting the pairwise log2 *differences*.
   The two are reconciled so the direct heads set the level and the delta heads
   set the spread between cell types. Block S4 is worth 21 points and three
   independent regressions model it only by accident; the delta heads are worth
   +0.72 and lift the weak `mtubes`-`tcell` pair from rho 0.50 to 0.53.
   On top of that, an **actives-only head** per cell type, standardised with
   training-time statistics and added at weight 0.4. S2 is scored on true
   actives alone, and a regressor fitted on a 12 %-active population barely
   ranks inside that minority; a head fitted on actives alone ranks them far
   better (S2 7.6 on its own, but S1 3.2 and S4 0.2, so it is a correction and
   not a replacement). Measured: **+1.6 total** (S2 +1.54, S3 +0.58, against
   S1 -0.17 and S4 -0.35). The weight sits on a flat plateau from 0.3 to 0.55,
   so 0.4 is the middle rather than a tuned optimum. Standardisation uses stored
   training statistics, so a prediction never depends on which other rows are in
   the same benchmark file.
3. **Calibration** (`src/ires/calibrate.py`) — shift each cell type onto
   kappa_c and shrink all three by one shared lambda (0.25). See below.
4. **Scoring** (`src/ires/scoring.py`) — all four blocks, so every change is
   measured against the thing that is actually graded.

## Three traps in the data, and what we do about them

**`cluster` is a label leak.** Cluster ids were assigned in descending hepatocyte
activity: Spearman(cluster_id, per-cluster mean log2_hepa) = **-0.997** (and
0.43 / 0.48 for mtubes / tcell). Used as a feature in this exact pipeline it moves grouped CV from
33.1581 to 44.6457, i.e. **+11.49 points** that would vanish on the benchmark
(S1 +3.17, S2 +3.63, S3 +3.08, S4 +1.61; measured, not quoted). It is the CV grouping key and
nothing else; `data.FORBIDDEN_FEATURES` lists everything the model must not see.

**The leaflet's `R_hi` cannot be reproduced from the training split.** `kappa`
reproduces exactly (0.8518 / 1.0658 / 0.6422), but training actives give
`R_hi` = 0.6614 / 0.7677 / 0.4345 against the leaflet's 0.4911 / 0.6976 / 0.3858 —
the benchmark's actives are tighter around kappa than the training actives.
Scoring a local fold with the leaflet constants therefore reports a flat 0 on S3
and measures nothing, so `scoring.score(..., r_hi="fold")` recomputes it on the
fold. This also means our S3 estimate is pessimistic rather than hopeless.

*Which mode to quote.* `fold` is for tuning only, because it is the only mode in
which S3 responds to a change at all. Any number reported outside this repo --
in the write-up, in the presentation, to the organizers -- is the `leaflet` mode,
computed with their constants. The two are not interchangeable: on identical
predictions with a myotube RMSE of 0.52, leaflet gives 0.00/5 and fold gives
1.32/5. On our current model the gap is about 1.2 points of total, essentially
all of it S3. `score_submission.py` prints the leaflet line first for this
reason, with the fold line underneath and labelled.

**Calibration must not pay for S3 out of S4.** A raw regressor is fitted on a
mostly-inactive population, so on actives it predicts far too low and too spread
(mtubes OOF mean -0.79 vs true 0.85; sd 0.96 vs 0.66). Per-cell-type variance
matching fixes that and buys +0.72 on S3 — but it rescales the cell types
against each other, and measured on OOF it loses **2.59** on S4, for a net -1.88.
A mean shift is invariant for S1, S2 and S4; a scale shared by all three cell
types is invariant too, since every predicted delta is multiplied by the same
positive number. So we shift per cell type and shrink by one common lambda:
**+0.62 on S3 with S1, S2 and S4 bit-identical.**

## Limitations and failure modes

- **Most of the score is length.** Measured: a model given only `length` and
  `log_length` scores **30.22 of our 35.85**; removing those two columns drops us
  to **24.87**. And it is not a monotone effect -- ranking by length alone gives
  S1 of just 0.92/7 on hepa. What the model learns is a lookup table from length
  band to activity: hepa active rate by sextile runs 0.47 / 0.91 / 0.39 / 0.38 /
  0.35 / 0.84.

  Worse: a **lookup table with no model and no sequence information at all** --
  bin length into 40 quantile bands on the training fold, predict each band's
  mean log2 -- scores **28.68**, and 80 bands score 29.77. So roughly 80% of our
  35.85 is reachable without reading a single nucleotide.

  Part of that is real biology routed through library design. The 729-769 nt band
  is 242/284 Picornaviridae, which cluster tightly at 742-748 nt (the picornaviral
  5'UTR IRES) and are only 36% hepa-active, against 67% for the untyped sequences.
  Length is largely a proxy for viral family. Part of it is pure artefact: 64
  sequences sit at exactly 1000 nt, i.e. they were truncated at the cap.

  For the benchmark this should hold, since it is a held-out subset of the same
  MPRA library with the same length distribution. For the stated purpose --
  screening metagenomic sequences of arbitrary length -- it does not, and this is
  the single biggest limitation of the model. We say so rather than hide it.
  The honest statement of what this model learned about IRES *sequence* is
  **24.95**, not 35.85. We keep length because dropping it costs about 11 points
  and the benchmark is a uniform sample of clusters from the same assay, so the
  effect is present there too -- but the two numbers are reported side by side.

- **Length threshold.** 579 training sequences are shorter than 500 nt and *none*
  are active in mtubes or tcell (shortest active: 512 and 529 nt); hepa has no
  such threshold (390/579 active). The model will learn "short = dead" for two
  of three cell types. If the benchmark contains compact CrPV-like IRES, we miss
  them. Any new feature is checked under length control.
- **The 88 rows without a hepa measurement carry far more positives than the
  rest.** 52/88 (59%) are active in both other cell types against 132/1598 (8%)
  of complete rows; this is an association with the observed values, and the
  reason for the missingness is unknown. We mask the missing label and keep the
  row. Measured: dropping these 5.2% of rows costs **1.96 points** (35.38 ->
  33.42), almost all of it on S2, because they hold 54/207 mtubes and 70/300
  tcell positives.

- **The assay noise band is label noise.** 40 mtubes, 32 tcell and 167 hepa rows
  have |log2| <= R_lo = 0.1247, inside the assay's own floor, yet scoring labels
  them by sign alone. Fitting them at full weight teaches the model that noise.
  Down-weighting to 0.2 is worth **+0.47** (flat from 0.1 to 0.2); dropping them
  outright is worse (+0.22). Winsorising the extreme tails (log2 reaches -8.5)
  is worth +0.20 on its own but does not combine with the band weighting, so it
  is not used.
- **S2 is where the headroom is** (4.49 of 18). Spearman among actives is only
  0.08 / 0.21 / 0.43: within the active set the model barely ranks.
- **Taxonomy is inferred, not sourced**, per the organizers, so it is not used.
- The extension RNA-seq is one study per cell type, so cell type and study are
  confounded; as constant per-cell columns it cannot contribute to S4 at all.
  It does explain the hepa anomaly biologically — hnRNP A1, a repressor, is near
  absent in hepatocytes (17 CPM vs 452 myotubes, 1100 T cells) while PCBP2,
  PCBP1 and PTBP1 are all up — but that is a presentation argument, not a feature.
- A reporter benchmark does not establish efficacy in a therapeutic circular RNA.
