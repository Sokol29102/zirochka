# IRES activity prediction — KSE Winter Omics Hackathon 2026 (YP Biotech)

*This file documents the submitted pipeline: the default estimator, the
fallback, the bonus entry and the commands that were verified end to end from a
clean clone. The project's original bilingual documentation is preserved
alongside it — [`README.uk.md`](README.uk.md) (українською) and
[`README.en.md`](README.en.md) — and covers the package layout under `ires/`,
the model-plugin system, the CLI and the test suite.*

Predicts IRES activity relative to a PV IRES reference in three cell types
(`mtubes`, `tcell`, `hepa`) from sequence alone.

Model name: **TabPFN-IRES-Ensemble**.

> **Built with PriorLabs-TabPFN.**
> The default arm uses the pretrained TabPFN v2 tabular model, distributed by
> Prior Labs under the Prior Labs License 1.1 (Apache 2.0 plus an attribution
> clause). A verbatim copy is in [LICENSE-PriorLabs-TabPFN.txt](LICENSE-PriorLabs-TabPFN.txt).
> The LightGBM-only arm uses none of it and is selectable with
> `--estimator lgbm`.

## Reproduce

```bash
conda env create -f environment.yml && conda activate ires     # or: pip install -r requirements.txt
pip install -r requirements-tabpfn.txt                         # only for the default arm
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
Nothing here needs a GPU: both arms run on CPU, and the TabPFN path pins
`device="cpu"` explicitly in `src/ires/tabpfn_model.py`.

**Timings belong to an arm, and the two arms differ by two orders of magnitude.**
Measured on a 16-core workstation, 2026-12-20, 430 rows:

| | `--estimator lgbm` | `--estimator tabpfn-hybrid` *(default)* |
|---|---:|---:|
| `train.py` | 155 s | 1043 s |
| `predict.py`, 430 rows | **0.6 s** | **162 s** |

The earlier "0.7 s for 430 sequences" was the LightGBM figure and was left
unlabelled when the TabPFN arm became the default; it understated the default
path by about 230x. On the laptop the same TabPFN prediction took 759 s, so
treat 162 s as this workstation's number and not a property of the code.

Training cost is dominated by the nested grouped CV that `train.py` reports,
not by the final fit; on the LightGBM arm it was 38 s on a 4-core container.
Inference cost scales with the row count, so a benchmark materially larger than
430 rows would need re-timing before the deadline rather than after it.
Re-time both on the machine that will actually run the frozen submission.

**End-to-end check, 2026-12-20.** A clean checkout of this branch was taken to
an empty directory and run through all four commands above with no other setup:
`train.py` -> `predict.py` -> `validate_submission.py` -> `score_submission.py`.
Training reproduced the committed score exactly (S1 13.38, S2 6.84, S3 1.49,
S4 16.09, = 37.80/75), the validator passed the 430-row output, and the scorer
joined on guid without complaint. That run used python 3.10 with
scikit-learn 1.7.2 and lightgbm 4.7.0 -- not the pinned stack below -- and still
reproduced the score to the printed digits, so the pins are a precaution and not
a load-bearing requirement.

**The default arm was checked the same way, 2026-12-20.** A second clean clone,
`tabpfn-hybrid` with `requirements-tabpfn.txt` installed as the two-step install
above prescribes: `train.py` 1043 s, grouped CV calibrated **39.79/75** on the
unseeded partition of the machine that ran it; the pickle 99,127,135 bytes
(99.1 MB -- the TabPFN checkpoints are excluded, as intended); `predict.py`
430 rows in 162 s; the validator passed; the scorer joined 430 rows on guid.
So both arms are producible from a fresh clone with the documented commands.

Two notes on that check, so nobody reads more into it than it shows. 39.79 is a
single unseeded partition, not the 39.92 three-partition mean quoted below, and
that partition is the one whose split depends on the scikit-learn version (see
the partition-None note below) -- so the two numbers are not the same quantity
and their difference is not a discrepancy. And the stand-in benchmark used to
exercise the chain is drawn from the training table: all 430 of its rows, and
all 401 of its clusters, are training rows and training clusters, so the score
it returns is in-sample and says nothing about benchmark performance.

## Which arm to run

`--estimator` picks the model family. The default is the configuration we
selected and verified end to end from a clean clone -- not the highest number
measured on this project, which belongs to the TabICL arm in the table at the
end of `notes/tabpfn.md` and is deliberately not shipped. The LightGBM arm is
the fallback and needs neither torch nor TabPFN
nor any downloaded checkpoint, so a machine with only `requirements.txt` can
still build a submission.

| `--estimator` | what it is | grouped-CV total |
|---|---|---:|
| `tabpfn-hybrid` *(default)* | TabPFN on mtubes + tcell, LightGBM on hepa | **39.92** |
| `tabpfn` | TabPFN on all three cell types | 39.82 |
| `lgbm` | LightGBM only — the fallback, unchanged | 37.77 |

Means over three shuffled grouped-CV partitions, `R_hi` mode `fold`. The default
beats the fallback by **+2.152**, positive on every partition
(+2.395 / +2.285 / +1.776) against a between-partition spread of about +-0.46.
Hepatocytes stay on LightGBM because they are the one cell type where TabPFN
loses; that margin is itself inside the noise band, so it is kept as
corroboration of a known finding and not claimed as a gain. Full numbers,
per-block deltas and the caveats are in [notes/tabpfn.md](notes/tabpfn.md), the
shipping constraints in [notes/tabpfn-shipping.md](notes/tabpfn-shipping.md),
and the audit of the comparison in `experiments/tabpfn/verify.py`.

Two things the TabPFN arm needs, neither of which is a network call at
inference time: the checkpoints must be in the TabPFN cache (71 MB, fetched
once from HuggingFace; relocate with `TABPFN_MODEL_CACHE_DIR`), and
`TABPFN_DISABLE_TELEMETRY=1` should be set, because the package otherwise posts
usage events. A full fit and predict under `HF_HUB_OFFLINE=1` is confirmed to
work from cache.

## The bonus task: a single-cell-type specialist

The organizers offer up to 9 extra points for a model that predicts one
cell type they nominate, trained on that cell type's MPRA data only, scored on
S1, S2 and S3 at 3 points each. They had not nominated one when this was built,
so all three exist.

```
python scripts/train_bonus.py <train.tsv> --cell all --out-dir models
python scripts/predict_bonus.py --model models/bonus_<cell>.pkl \
    --template <benchmark.csv> --out submission_bonus_<cell>.csv
```

Grouped CV on clusters, `r_hi=fold`, mean of the three partitions:

| cell type | S1 /3 | S2 /3 | S3 /3 | total /9 | sd |
|---|---:|---:|---:|---:|---:|
| `mtubes` | 1.31 | 0.64 | 0.07 | **2.01** | 0.02 |
| `tcell`  | 2.11 | 1.18 | 0.23 | **3.53** | 0.10 |
| `hepa`   | 2.26 | 1.62 | 0.62 | **4.50** | 0.05 |

The shipped model does **not** qualify, and neither does the TabICL-on-hepa arm
that looks like a ready-made hepatocyte specialist: both compute a cell type's
number partly from the other two cell types' labels, through the pairwise delta
heads and a shrinkage shared across cell types. The specialist is the same
architecture with those two removed, which is all that was needed, because the
feature matrix is built from sequence alone and never sees a label.

Scored against the general LightGBM model on the same blocks, the specialist is
within 0.06 on every cell type -- inside the between-partition spread. Dropping
the delta heads costs nothing here because they exist for block S4, which is
the block the bonus excludes. We expected a loss on myotubes and T cells before
measuring and there is none.

Two things to know. The leaflet does not say what a single-cell-type entry puts
in the two columns it was not trained for; `predict_bonus.py` writes kappa_c,
the leaflet's own constant floor, which is finite and strictly positive as
required and cannot be read as a prediction, and `--fill blank` leaves them
empty. And the specialist is LightGBM only -- no torch, no TabPFN, no
checkpoint -- so it carries none of the pretrained-model eligibility risk the
main entry does.

Full reasoning and the comparison table: `notes/bonus-single-cell.md`.
The main submission path is untouched; `scripts/train.py`, `scripts/predict.py`
and `src/ires/` are unchanged.

## Current grouped-CV score

The LightGBM fallback arm, which is what the rest of this README documents:

```
S1 13.38/21   S2 6.84/18   S3 1.49/15   S4 16.09/21   = 37.80/75
per-fold total 38.54 +- 1.85   [38.17 35.54 39.55 40.30 39.15]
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
33.78 -> 35.38 -> 35.85 -> 36.03 -> 37.37 -> 37.80 is one real gain of a few
points accumulated over seven changes, not seven separate confirmed wins. The same data
informed every one of those choices, so this is an exploratory estimate; the
benchmark score is unknown.

**The frozen run must use `n_jobs=4`,** which is what `PARAMS` ships. With raw
targets, LightGBM here agrees across `n_jobs` 1, 4 and 8 to about 4e-16, so the
setting was free; with the rank-Gaussian targets we now ship, a teammate
reproducibly measured `n_jobs=8` diverging from 1 and 4 by 7.86e-3, most likely
different tie-breaking in split gain at `min_child_samples=2`. Our own timing
run saw 1, 4 and 8 agree to 3.94e-14 on one cell head, so the divergence is not
something we can reproduce at will -- which is exactly why the setting is pinned
rather than left to the machine. Pinned at 4, the result is bit-reproducible.

`n_jobs=1` is also simply slower here, not faster: one cell head on 1598 rows
takes 18.4 s at `n_jobs=1` against 7.4 s at 4 and 7.3 s at 8, stable across
repeats and orderings, measured with three other jobs competing for the same
eight cores.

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

## Hepatocytes get their own head

The organizers allow a different model per cell type, and hepatocytes are the
cell type that asks for one. They are a different estimation problem:

| | mtubes | tcell | hepa |
|---|---|---|---|
| prevalence of actives | 0.123 | 0.178 | **0.560** |
| target sd | 2.71 | 2.81 | **1.10** |
| best single feature \|rho\| | — | — | **< 0.2** |
| correlation with the other two | — | — | **negative** (-0.357 / -0.378) |

The length threshold does not hold there (390 of the 579 sub-500 nt sequences
are active in hepa, against none in the other two), and the Yn-Xm-AUG motif does
not apply. So hepa is near-balanced where the others are rare-event, tight where
they are wide, and anti-correlated with the level they share.

**What ships: a detection classifier for hepa alone** (`hepa_classifier_weight`,
0.30). At prevalence 0.560 hepa's S1 is a balanced classification problem, and a
regressor minimising squared error on a target of sd 1.10 is the wrong estimator
for it. An `LGBMClassifier` is fitted on the *sign* of hepa's label and its
standardised logit is added to hepa's number. Every block reads that same one
number, so this cannot buy S1 without moving S2 and S3; on the hand-picked
weights it bought hepa S1 +0.33 for -0.00 on S4.

**What does not ship, and why that matters.** Three of the four things tried
were wrong, and one was right for the wrong reason.

* **Less capacity for hepa: wrong, and not marginally.** With no feature past
  \|rho\| 0.2, the natural guess is that capacity has no real structure to find
  there and fits noise instead. `num_leaves` 15, `num_leaves` 7, and
  `num_leaves` 31 with `reg_lambda` 20 lose **0.27 / 0.35 / 0.15** points,
  monotone in the amount of regularisation and negative on every partition.
  Hepa's signal is in interactions, which is also why no single feature shows
  it.
* **A length-only head for hepa: wrong.** An earlier version of this README
  noted that for hepa, `length` alone scored as well as all 107 features, which
  reads like an invitation to drop the rest. Done properly it is **-0.10**.
* **`hepa_delta_weight`, hepa's own reconciliation share: right, then
  subsumed.** The shared `delta_weight` folds two thirds of hepa's own head into
  a level averaged with the two cell types it correlates negatively with, so
  giving hepa a lower share was worth **+0.15** at the old hand-picked 0.6/0.4.
  It is **off**. Fitting the blend weights moved `delta_weight` to 0.35 for
  every cell type, which does the same thing by the same mechanism, and on top
  of that the hepa-only knob is worth **-0.02** against the classifier alone.
  The two were substitutes and their gains were never additive.

That last line is the honest summary of this whole section. Measured against the
old hand weights the hepa work looked like **+0.35**; measured against the
corrected ones it is **+0.07** -- positive on all three partitions
(`[0.08 0.07 0.07]`), which is why the classifier stays, and a twentieth of the
between-fold spread, which is why it is not a point to claim. Most of what it
appeared to buy, the blend-weight correction was buying anyway.

| configuration | three partitions, mean | hepa blocks |
|---|---|---|
| hand 0.6/0.4 | 37.95 | 9.21/18 |
| hand + both hepa knobs | 38.30 | 9.56/18 |
| fitted 0.35/0.2 | 38.43 | 9.51/18 |
| fitted + hepa classifier | **38.51** | 9.61/18 |
| fitted + both hepa knobs | 38.49 | 9.61/18 |

Three shuffled grouped-CV partitions, paired within partition. Their mean runs
about half a point above the single unshuffled `GroupKFold` partition quoted as
the headline above, so these totals are not comparable with it; the paired
differences are, since the offset cancels. `experiments/sweep_hepa.py` and
`experiments/sweep_hepa_blend.py` reproduce every number here.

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

- **The reconciliation is a score blend, not a physical sum.** `rank_gauss` is
  fitted separately to the per-cell targets and to the pairwise difference
  targets, and in general `g_ab(y_a - y_b)` is not `g_a(y_a) - g_b(y_b)`. So
  `level + offs[c]` adds terms that are not strictly on a compatible additive
  scale. Rank targets measure positive anyway (+0.21, and +0.28 with huber
  deltas, positive on every partition), so this is stated rather than undone --
  but it does mean the reconciliation step is an empirical blend that happens to
  score well, and not a quantity with units.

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
  The non-constant form was measured and rejected: crossing it with RBP binding
  motifs from ATtRACT, as expression-weighted aggregates and between-cell
  contrasts, loses on every lane and every partition (-0.30 to -0.64, 12 of 12
  paired comparisons negative). The cause is the recurring one — a PTBP1 motif
  count is reproducible from the existing 107 features at oof rho 0.96, because
  its motifs are pyrimidine tracts and we already measure those better. See
  `notes/rbp-motifs.md`.
- A reporter benchmark does not establish efficacy in a therapeutic circular RNA.

### Measured and rejected

- `notes/positional-kmers.md` -- k-mers counted in the start-codon windows
  (-50 and -200..-50) that Gritsenko 2017 points at. Four blocks, three
  partitions each: all zero or negative, and a window further upstream scores
  the same, so the windowing itself does nothing.
- `notes/hepa-capacity.md` -- raising hepa's capacity, after the known monotone
  losses from lowering it. Four lanes, three partitions each: the hepa actives
  head from 15 to 255 leaves leaves correlation among its actives identical in
  the third decimal, and a 511-leaf trunk scores +0.000.
- `notes/reliability-ceiling.md` -- how much of the 75 points the assay's own
  noise allows. S2 ceiling 17.56/18 on the organizers' R_lo, 15.22/18 on a
  pessimistic estimate from homology clusters, against 6.88/18 achieved:
  measurement noise is not the binding constraint.

## Reproducibility: partition None depends on how the unseeded folds come out

Scores here are the **mean over three grouped-CV partitions**. Quote the mean,
never partition None's column on its own.

`cv.group_folds` takes two paths. With a seed it uses this repo's own greedy
assigner. With no seed -- partition None alone -- it calls scikit-learn's
`GroupKFold`, whose group-to-fold assignment is not guaranteed stable across
versions. A different assignment moves most rows to a different fold and gives a
genuinely different model, not float noise.

The environment that produced the cached results in `results/tabpfn/` matches
`requirements.txt` exactly:

    python 3.10.11, scikit-learn 1.5.2, numpy 2.1.3, scipy 1.14.1,
    pandas 2.2.3, lightgbm 4.5.0

Under it, partition None's fold assignment hashes to `a951ca7cd965cf19` (sizes
338/337/337/337/337) and the LightGBM baseline reproduces **bit for bit**: all
1686 rows, all three cell types, zero difference, 38.2745 internal / 36.9893
official. So the pinned environment does reproduce the published figures **on
that machine**.

**Pinning is necessary and not sufficient.** Checked independently on a second
machine, 2026-12-20, with a venv pinned to `requirements.txt` exactly
(scikit-learn 1.5.2, numpy 2.1.3, scipy 1.14.1, pandas 2.2.3, lightgbm 4.5.0)
and `cluster` arriving as `int64`:

| partition | hash on the cache machine | hash on the second machine |
|---|---|---|
| **None** | `a951ca7cd965cf19` | **`471bb18014c688e4`** |
| 101 | `24e6bcce3cc370cc` | `24e6bcce3cc370cc` |
| 202 | `1a1c13021bbae6bf` | `1a1c13021bbae6bf` |

The two seeded partitions agree exactly, so the repo's own greedy assigner is
portable across machines and the protocol is sound where it uses it.

**The cause of the partition-None disagreement is the CPU, through numpy's sort
dispatch.** `GroupKFold` orders groups with

    indices = np.argsort(n_samples_per_group)[::-1]

(scikit-learn 1.5.2, `model_selection/_split.py`) using numpy's default
quicksort, which is **not stable**. In this dataset 1446 of the 1522 clusters
are singletons -- 49 of size 2, and only 27 larger -- so nearly every sort key
is tied, and the order numpy happens to return for tied keys decides almost the
whole fold assignment. numpy 2.x dispatches integer `argsort` to a vectorised
implementation whose code path is chosen from the CPU's instruction set, and
the AVX-512 path returns a different permutation of equal keys than the
AVX2/SSE path.

Demonstrated on the second machine, which has the AVX-512 (Ice Lake) feature
set, with nothing changed but that dispatch:

| run | fold hash | partition-None total |
|---|---|---:|
| as shipped, AVX-512 active | `471bb18014c688e4` | 37.799 |
| `NPY_DISABLE_CPU_FEATURES="AVX512F ... AVX512_ICL"` | **`a951ca7cd965cf19`** | **38.2745** |

With AVX-512 disabled the second machine reproduces the cache machine's split
*and* its predictions **bit for bit** -- all 1686 rows, all three cell types,
max absolute difference 0.0, 38.27452 internal and 36.98925 official, the
published figures exactly. Forcing `kind="stable"` instead gives a third hash
(`1b88166666849f40`) and `kind="heapsort"` a fourth (`814e86caa9027c9c`),
confirming that the tie order alone is what moves.

So the pinned version list was never the variable, and two machines pinned
identically will still disagree here if their CPUs differ. To reproduce the
published partition-None figures on an AVX-512 machine, set that environment
variable; the seeded partitions need nothing, because the repo's own assigner
shuffles groups with a seed instead of sorting tied counts and so never reaches
the unstable path. The hash check below remains the guard: it is what tells you
which split you have, whatever the cause.

Three cautions for anyone re-running this elsewhere:

* The same partition has been seen to score 37.799 and 37.985 on a second
  machine. **Print the fold hash first.** If it is not `a951ca7cd965cf19` you
  have a different split and the numbers are not comparable.
* The split depends on more than the library version. Passing the same clusters
  as strings rather than integers also changes it, and moves 1318 of 1686 rows.
  `load_train` yields `int64`; keep it that way. Any such change moves roughly
  four rows in five, so the count of moved rows does not by itself identify the
  cause -- only the hash does.
* Pairing does **not** absorb this on partition None. Measured on the second
  machine, the baseline moves 0.186 between splits while the paired delta moves
  0.454, so the difference is *more* split-sensitive there, not less. The
  three-partition mean moves only 0.151, and that is what makes these figures
  defensible.

A seeded partition does not depend on the scikit-learn version, but it is not
immune to everything: the greedy assigner's output still depends on the order
and labelling of the groups, so seeds 101 and 202 change too if the cluster
column arrives as strings.
