# zirochka — IRES activity prediction

KSE Winter Omics Hackathon 2026, YP Biotech / Yuria-Pharm track.

Predicts the activity of an RNA sequence as an IRES in three cell types
(`mtubes`, `tcell`, `hepa`), relative to a PV IRES reference, from sequence alone.

*[Українська версія: `README.md`](README.md)*

## Deliverables, and where each one is

| the task asks for | here |
|---|---|
| `submission_[Team].csv`, ratios, finite and strictly positive | `make submit` writes `submission_zirochka.csv`; `scripts/validate_submission.py` refuses anything the scorer would reject |
| `README.md` | this file |
| `environment.yml` | `environment.yml` (conda), `requirements.txt` (pip) and `pyproject.toml` (editable install) — kept in step by `tests/test_environment.py` |
| fixed seed | `ires/seed.py`, `SEED = 20261220`, set at the top of every entry point |
| inference script: submission-formatted CSV without predictions in, submission format out | `scripts/predict.py --model … --template … --out …` |
| warm-up: composition by source, set strategy, distributions | `notebooks/01_eda.ipynb` sections 7–8 |

## Quick start

```bash
conda env create -f environment.yml && conda activate ires     # or: pip install -e .
cp <organizers>/Data/WinOmicsHack_YP_IRES_train.tsv  data/
cp <organizers>/Submission/submission_template.csv   data/

make score      # grouped-CV score, writes nothing
make all        # train -> models/final.pkl, predict, validate
make test
```

Install with pip instead if you prefer: `pip install -e .` installs the core only, which is
all the submission path needs.

`make` calls whatever `python` is first on PATH. If that is not the interpreter you
installed into, override it: `make test PY=/path/to/python` (or `PY=python3`).

Every script also takes explicit paths and runs from any directory:

```bash
python scripts/train.py   /any/path/train.tsv --out models/final.pkl
python scripts/predict.py --model models/final.pkl --template <benchmark>.csv --out submission_zirochka.csv
python scripts/validate_submission.py submission_zirochka.csv --template <benchmark>.csv
python scripts/score.py   submission_zirochka.csv --truth <labelled>.csv
```

The seed is fixed in `ires/seed.py` (20261220) and set at the top of every entry point.

## Layout

```
├── pyproject.toml           # installable package, pinned deps, console scripts
├── Makefile                 # make setup / score / train / submit / test
├── ires/                    # the library — import ires.*, no sys.path games
│   ├── data.py              # loading, CELLS, FORBIDDEN_FEATURES
│   ├── features.py          # featurize(sequences) -> DataFrame, frame_for_model
│   ├── scoring.py           # the four leaflet blocks, any cell types, files or arrays
│   ├── cv.py                # GroupKFold on `cluster`, pooled score + diagnostics
│   ├── calibrate.py         # post-hoc calibration for S3
│   ├── cli.py               # console-script shims
│   └── models/
│       ├── base.py          # the interface every model satisfies
│       ├── gbm.py           # LightGBM on tabular features  <- submission model
│       ├── cnn.py           # CNN on one-hot sequence       <- negative result
│       └── ridge.py         # ridge on NT embeddings        <- negative result
├── scripts/                 # thin CLIs over the library
│   ├── train.py             # train.py <train.tsv> --model {gbm,cnn,ridge} [--out]
│   ├── blend.py             # compare and blend OOF predictions from oof/
│   ├── score.py             # score any submission CSV against any labelled file
│   ├── predict.py           # the deliverable inference script
│   ├── evaluate.py          # same CV, every model, with the raw metrics — work here
│   └── validate_submission.py
├── oof/                     # one .npz per model — the team protocol
├── notebooks/01_eda.ipynb   # recomputes in one run (Run All)
├── tests/
└── data/README.md           # where to put the organizers' files
```

Library and scripts are separated so that importing `ires` never runs argument
parsing, and `pip install -e .` makes `import ires` work from the notebook, the
tests and any working directory. There are no `sys.path.insert` calls anywhere.

**The organizers' data is not in this repository.** Their README states the task
description, MPRA training data, benchmark template and scoring leaflet belong to
Yuria-Pharm (YP Biotech). `data/` is git-ignored apart from its README.

## Results

Grouped 5-fold `GroupKFold` on `cluster`, scored with our reimplementation of
`Submission/scoring_leaflet.pdf`, `R_hi` recomputed on each fold (see trap 2).

| model | S1/21 | S2/18 | S3/15 | S4/21 | total/75 |
|---|---|---|---|---|---|
| **`gbm`, calibrated — submission model** | 12.97 | 6.21 | 1.19 | 15.64 | **36.02** |
| `gbm`, before calibration | 12.97 | 6.21 | 0.00 | 15.64 | 34.82 |
| `cnn`, calibrated | 9.94 | 2.75 | 0.25 | 11.66 | 24.60 |
| `ridge` (NT-500M frozen embeddings) | 8.81 | 2.79 | 0.00 | 10.06 | 21.66 |
| NT-500M fine-tuned end to end, sequence only | 9.12 | 2.29 | 0.00 | 11.31 | 22.72 |
| constant `kappa` — the leaflet's floor | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Out-of-fold validation on training data, not a benchmark result.

### Adding a model

One new file, nothing to register. Drop `ires/models/<name>.py` with a class that has
`fit` and `predict`, and end the file with:

```python
MODEL = YourModel          # the class, not an instance
NEEDS_SEQUENCES = True     # optional; without it the model gets tabular features
```

It works on the next run:

```bash
python scripts/evaluate.py data/WinOmicsHack_YP_IRES_train.tsv --model <name>
```

The interface is `ires/models/base.py`: `fit(X, y)`, where `y` maps each cell type to
a log2 array with NaN where it was not measured, and `predict(X)` returning three
finite log2 arrays. Calibration and the conversion to ratios happen later, in
`ires/calibrate.py` and `scripts/predict.py`.

`gbm`, `cnn` and `ridge` keep explicit branches in `build()`: they carry measured
defaults and a lazily imported backend, so the submission path never depends on a
directory scan. Discovery is an extra branch, not a replacement.

Why not a hand-maintained registry: it would be one shared file that everyone adding a
model has to edit, so every experiment would be a merge conflict against every other.
Discovery by filename makes a new model exactly one new file, touching nothing anyone
else is editing.

### Which script to work in

`scripts/evaluate.py` is the experiment loop: it runs the grouped CV, prints the
points *and* the raw metrics behind them, and writes nothing. It takes `--model`, so
every model is measured the same way:

```bash
python scripts/evaluate.py data/WinOmicsHack_YP_IRES_train.tsv
python scripts/evaluate.py data/WinOmicsHack_YP_IRES_train.tsv --model cnn
```

`scripts/train.py` runs the same cross-validation but prints only the points. Its
reason to exist is `--out`: it refits on all 1686 rows and freezes that model for
submission day. The frozen model is therefore never the one that was measured — the
CV number estimates models fitted on 4/5 of the data, and the artefact saw all of it.

Both take the model's input frame from `ires.features.frame_for_model`, so a model is
never scored on an input its author did not expect.

### Comparing and blending three people's work

`GroupKFold` on `cluster` has no random state, so the folds are identical for everyone
on every machine. One person's OOF array is therefore directly comparable with — and
blendable against — another's. That is the whole team protocol: share neither code nor
ported ideas, just a 40 KB file each.

```bash
python scripts/evaluate.py data/WinOmicsHack_YP_IRES_train.tsv --model mine --out oof/mine.npz
python scripts/blend.py   data/WinOmicsHack_YP_IRES_train.tsv
```

`blend.py` prints three things: each model alone by block, the **error correlation**,
and the best weighting of each pair.

Read the error correlation first. It answers not "is my model better?" but the question
that decides whether a direction deserves another hour: **does my model add anything to
the best one?** Two models that fail on the same rows cannot help each other however
good either is; a weaker model with uncorrelated errors usually can.

Blending happens in log2 space after centring each model per cell type. Centring is a
shift, so S1, S2 and S4 are untouched by it while the scales are made comparable. A rank
blend would do the same but throw away the magnitude S3 is scored on; `--mode rank`
exists to check that rather than trust it (on `gbm` it costs 1.03 on S4 and 0.15 on S3).

The weight grid is deliberately coarse — `1.0, 0.9, 0.8, 0.7, 0.5`. Weights are chosen
on the same OOF the blend is then scored on, so a fine grid would mostly fit noise: the
fold-to-fold spread is 0.71 points, and a published rank blend of these models was
worth +0.26.

### How to read a CV number

The headline is the **pooled** score: every row is predicted once, by the fold that
held it out, and the scorer runs once over all 1686. That is how the benchmark is
scored — one file, one metric — and it is steadier than averaging five folds, because
`mtubes` has 207 actives in total and a Spearman over ~41 of them per fold is mostly
noise. `scripts/evaluate.py` prints two diagnostics beside it (`ires.cv.cv_report`):

```
pooled                 S1 12.97/21  S2  6.21/18  S3  0.00/15  S4 15.64/21  = 34.82/75
per-fold               35.30 +/- 0.71  (noise floor: a change under ~0.71 is not measurable here)
   fold 0 … fold 4     35.17  34.20  35.10  35.69  36.35
pooled, fold-z-scored  33.79/75   scale gap 1.04  (folds share a scale)
   mtubes  fold means [-4.048, -4.273, -4.293, -4.223, -4.293]  spread 0.245 = 11% of sd
   tcell   fold means [-3.401, -3.737, -3.751, -3.810, -3.681]  spread 0.409 = 17% of sd
   hepa    fold means [-0.133, -0.052, -0.035, -0.031, -0.095]  spread 0.102 = 11% of sd
```

**Per-fold spread is the noise floor.** The pooled score has no error bar of its own;
the fold-to-fold standard deviation, **0.71 points**, is the scale on which to read a
claimed gain. Several improvements recorded below (`+0.47` for the noise-band weights,
`+0.26` for the rank blend) are at or under it. They were measured as paired
comparisons on identical folds, which is far more sensitive than this spread suggests,
but anything in that range wants a multi-seed check before it is believed.

**The scale gap is a flag, not a fix.** Pooling five models' outputs into one ranking
assumes they are on a comparable scale; a systematically shifted fold would distort S1
and S4. Re-scoring with each fold z-scored separately measures how much of the pooled
number rests on that assumption. Here the gap is 1.04 points and fold means sit within
11–17 % of a standard deviation, so the folds agree. Z-scoring *as the headline* is
worse (33.79 vs 34.82): the between-fold differences in level are partly real signal,
not drift. Watch the gap when a model trains less stably than `gbm` — the CNN is the
obvious candidate.

Timings: `gbm` trains in 14 s and predicts 430 rows in 0.5 s; `cnn` takes 261 s for
all five folds on an RTX 5060 Ti. Nothing on the submission path imports torch, so a
frozen run cannot fail for want of a GPU. Re-time on whichever machine runs the
frozen submission.

### What the model does

1. **Features** (`ires/features.py`) — 107 deterministic sequence features: length,
   global and positional GC, base composition and homopolymer runs, polypyrimidine
   tracts (the PTBP1 handle in type I/II IRES), AUG placement and stop-codon density,
   a cheap sliding-window hairpin proxy, and 1-, 2-, 3-mer frequencies. No external
   binaries, so the frozen run cannot fail on a missing tool.
2. **Model** (`ires/models/gbm.py`) — one LightGBM regressor per cell type on log2
   activity, three heads on the pairwise log2 *differences*, and an actives-only head
   per cell type added at weight 0.4. Block S4 is worth 21 points and three
   independent regressions model it only by accident; the delta heads are worth +0.72
   and lift the weak `mtubes`–`tcell` pair from rho 0.50 to 0.53. The actives-only
   heads are worth +1.6 total, because S2 is scored on true actives alone and a
   regressor fitted on a 12 %-active population barely ranks inside that minority.
3. **Calibration** (`ires/calibrate.py`) — see trap 2.

## Scoring

`ires/scoring.py` is the leaflet reimplemented, and it is deliberately the one
piece that imports no model code — it can be lifted out of this repository and
pointed at anyone's predictions. Four jobs use it, so it takes all four shapes:

```python
from ires.scoring import score, score_frame, score_submission

score(y_true, y_pred)                        # dicts of log2, grouped CV
score(y_true, y_pred, cells=("hepa",))       # bonus specialist: S4 dropped, max 18
score_frame(truth_df, pred_df)               # DataFrames of ratios, joined on guid
score_submission("submission.csv", "truth.tsv")   # the files themselves
```

```bash
python scripts/score.py submission_zirochka.csv --truth data/train.tsv
python scripts/score.py sub.csv --truth truth.csv --cells hepa --json breakdown.json
```

Three things it refuses to get wrong:

- **Rows join on `guid`, never on position.** A submission sorted differently
  from the truth has the right shape and the right columns and would score like
  noise. On our own data, positional matching scores **0.60** where the join
  scores **61.51**.
- **A subset shrinks the maximum.** The bonus model is scored on the same metrics
  minus block 4, so `cells=("hepa",)` reports `x/18`, not `x/75`.
- **A non-positive ratio becomes NaN, not `-inf`.** The scorer rejects such a row;
  as `-inf` it would poison every mean it entered and the block would return a
  number instead of excluding the row.

## Four traps in the data

**1. `cluster` is a label leak.** Cluster ids were assigned in descending hepatocyte
activity: Spearman(cluster_id, per-cluster mean `log2_hepa`) = **−0.997**. Used as a
feature it moves grouped CV from 33.16 to 44.65, i.e. **+11.49 points** that would
vanish on the benchmark. It is the CV grouping key and nothing else;
`ires.data.FORBIDDEN_FEATURES` lists everything the model must not see.

**2. The leaflet's `R_hi` is not reproducible from the training split.** `kappa`
reproduces exactly (0.8518 / 1.0658 / 0.6422), but training actives give `R_hi` =
0.6614 / 0.7677 / 0.4345 against the leaflet's 0.4911 / 0.6976 / 0.3858 — the
benchmark's actives are tighter around `kappa`. Scoring a local fold with the leaflet
constants reports a flat 0 on S3 and measures nothing, so
`scoring.score(..., r_hi="fold")` recomputes it on the fold.

`R_hi` is *by definition* the RMSE of the constant predictor `kappa` on the scored
actives, i.e. their standard deviation, so **S3 is scale-free** — a tighter benchmark
does not make it easier. What earns S3 is variance-matched shrinkage, where the
shrinkage factor is the **Pearson** correlation among actives (S2's Spearman and S3's
Pearson diverge, because outliers among the actives drag Pearson down). The first
point needs Pearson ≈ 0.5 against the 0.11 / 0.19 / 0.39 we have, so S3 is expensive
rather than unreachable.

Calibration must not pay for S3 out of S4. Per-cell-type variance matching buys S3 but
rescales the cell types against each other and loses **2.59** on S4, for a net −1.88.
A mean shift is invariant for S1, S2 and S4; a scale shared by all three cell types is
invariant too, since every predicted delta is multiplied by the same positive number.
So we shift per cell type and shrink by one common lambda: **+1.19 on S3 with S1, S2
and S4 bit-identical.** `tests/test_scoring.py` guards that invariance.

**3. A hard length threshold.** 579 training sequences are shorter than 500 nt and
*none* are active in `mtubes` or `tcell` (shortest active: 512 and 529 nt).
Hepatocytes have no such threshold (390/579 active).

**4. Most of the score is length, not biology.** This is the uncomfortable one.

| features | total/75 | hepa S1 |
|---|---|---|
| `length` only | 29.06 | 5.05/7 |
| all features **without** `length` | 24.95 | 2.47/7 |
| all features | 33.45 | 4.99/7 |
| 40-bin length lookup table, no sequence at all | 27.87 | 4.82/7 |

Length alone delivers 87 % of the feature model, and for hepatocytes the other 106
features add nothing. The dependence is not monotone — Spearman(`length`,
`log2_hepa`) = −0.035 — while prevalence across length bins swings
0.57 → 0.83 → 0.37 → 0.33 → 0.46 → 0.84, and the sign flips inside narrow windows. The
same oscillation recurs independently in identified viruses (range 0.698), in
metagenomic sequences (0.554) and within Picornaviridae alone (0.33 → 0.93), while GC
and MFE/nt stay flat across bins. Length also has discrete spikes (245 sequences at
725–750 nt, 64 at exactly 1000). That pattern reads as a library-design or batch effect
indexed by length, not as biology.

We keep length: dropping it costs 8.5 points, and the benchmark is a uniform ~21 %
sample of clusters from the same assay, so the pattern will almost certainly carry
over. But the honest answer to "what has the model learned about IRES" is nearer
**24.95 than 36.02**, and a model that is largely a length lookup will not generalise
to the metagenomic screening the task actually asks for.

## Limitations and failure modes

- **Compact IRES.** The model will learn "short = dead" for two of three cell types. If
  the benchmark contains compact CrPV-like IRES (~190 nt) we miss them. Any new
  feature is checked under length control.
- **The 88 rows without a hepatocyte measurement are not missing at random.** 52/88
  (59 %) are active in both other cell types against 132/1598 (8 %) of complete rows,
  and 86/88 are Picornaviridae. The reason for the missingness is unknown. We mask the
  missing label and keep the row: dropping these 5.2 % of rows costs **1.96 points**,
  because they hold 54/207 mtubes and 70/300 tcell positives.
- **The assay noise band is label noise.** 40 mtubes, 32 tcell and 167 hepa rows have
  |log2| ≤ `R_lo` = 0.1247, inside the assay's own floor, yet scoring labels them by
  sign alone. Down-weighting them to 0.2 is worth **+0.47** (flat from 0.1 to 0.2);
  dropping them outright is worse (+0.22).
- **S2 is where the headroom is** (6.21 of 18). Spearman among actives is 0.08 / 0.21 /
  0.43: within the active set the model barely ranks.
- **Sequence models do not help, and we tested that properly.** The CNN and frozen
  NT-500M embeddings both lose by ~12 points, and concatenating the embeddings to the
  tabular features makes things *worse* (33.08 → 32.02); a rank-level blend buys at most
  +0.26, inside seed noise. The strongest version of the objection — that a frozen
  encoder is the wrong test — was then checked directly: a full end-to-end fine-tune of
  NT-500M (3 epochs, grouped 5-fold, backbone lr 1e-5) **with no length input at all**
  scores **22.72**, against **24.95** for the 106 handcrafted features with length
  likewise removed. A 500M-parameter genomic foundation model, fully fine-tuned, extracts
  slightly *less* from the sequence than the handcrafted features do. 1686 rows over 1522
  independent clusters is simply too little, and the dominant predictor is not in the
  sequence. The two baselines are kept in `ires/models/` so this stays reproducible
  instead of becoming folklore.

  One detail worth keeping, though: that fine-tune earns **11.31 of 21 on block 4** from
  sequence alone. The sequence carries real information about how cell types *differ*,
  even while it says little about absolute activity (hepa S1 only 1.97/7). If there is
  headroom anywhere in a sequence model, it is in S4, not S1-S3.
- **Taxonomy is inferred, not sourced**, per the organizers, so it is not used — and it
  will not be present on the benchmark.
- **The extension RNA-seq is one study per cell type**, so cell type and study are
  confounded, and as constant per-cell columns it cannot contribute to S4 at all. It
  does explain the hepa anomaly biologically — hnRNP A1, a repressor, is near absent in
  hepatocytes (17 CPM vs 452 myotubes, 1100 T cells) while PCBP2, PCBP1 and PTBP1 are
  all up 2–3× — but that is a presentation argument, not a feature.
- **A reporter benchmark does not establish efficacy in a therapeutic circular RNA.**

## Tests

`make test` — 49 tests, no organizers' data and no network, a few seconds.

`tests/test_scoring.py` guards the scoring invariants: the constant baseline must
score exactly 0, a perfect prediction exactly 75, a shared positive rescaling must
leave S1/S2/S4 untouched, and `cluster` must stay in `FORBIDDEN_FEATURES`. It also
pins the universal scorer: rows join on `guid` and never on position, a single-cell
subset drops block 4 instead of scoring it, and a rejected ratio becomes NaN rather
than `-inf`.

`tests/test_cv_report.py` guards the diagnostics: the pooled score must stay bit-equal
to what `cv_score` returned before they existed, every row must carry exactly one fold
id, and the scale flag must widen when one fold's predictions are deliberately shifted —
a flag that cannot fire is not a flag.

`tests/test_inference_roundtrip.py` drives train → freeze → predict → validate on
synthetic data, because that chain is what runs once, under time pressure, on an
unseen benchmark. It also checks that the validator actually rejects a zero ratio.

`tests/test_blend.py` guards the assumption blending rests on: centring per cell type is
free -- it is a shift, so S1, S2 and S4 cannot move. If that stopped holding, every blend
number would quietly become a comparison between differently scaled things.

`tests/test_model_discovery.py` guards discovery by filename: the builtins resolve
without a directory scan, a file dropped into the package is built fresh per fold,
`NEEDS_SEQUENCES` defaults to off, and each of the three ways to wire a model up
wrongly -- no file, no `MODEL`, `MODEL` set to an instance -- raises an error naming
what to fix. The temporary model is written to a tmp directory appended to the
package's `__path__`, never into the source tree.

`tests/test_environment.py` checks the deliverables themselves: that the core pins in
`pyproject.toml`, `environment.yml` and `requirements.txt` are identical, that
`environment.yml` installs the package, that the seed is fixed and set in every entry point,
and that the submission columns still match the organizers' format. Three dependency files
that must agree is three chances to edit one and forget the others.

## Environments

`environment.yml` and `pyproject.toml` pin the laptop environment the headline numbers were measured in
(python 3.12, CPU-only torch 2.9.1 in the `nn` extra). Install extras only if you
want the sequence baselines (`.[nn]`) or the notebook (`.[notebook]`).

Second verified environment (main PC, RTX 5060 Ti, sm_120): python 3.10.16,
numpy 2.1.3, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.15.2, lightgbm 4.7.0,
torch 2.11.0+cu128, transformers 5.20.2. The `gbm` total there is 36.02 against the
laptop's 35.85 — library-version noise, not a change in method.

## Changelog

Changes on the `experiments` branch, branched from `main` at `fcd9f76` and merged with
`main` at `99f6dad` (the universal scorer, the fine-tune result, the README
translation). Neither touches the model, the features or the submission path: `gbm`
scores the same 34.82/75 raw and 36.02/75 calibrated before and after, and the tests
pin that. The two lines of work are disjoint — `scoring.py` is his, `cv.py` is this
branch's — so the only merge conflict was in this file.

**Measurement diagnostics beside the pooled score** (`ires/cv.py`,
`scripts/evaluate.py`, `tests/test_cv_report.py`). The pooled out-of-fold score stays
the headline, but it carried no error bar and silently assumed the five folds share a
scale. `cv_report` now also reports the per-fold spread — **0.71 points for `gbm`**,
which is the floor under which a claimed gain is not measurable here — and a scale
flag, the gap between the pooled score and the same score with each fold z-scored
separately. The gap is 1.04 and fold means sit within 11–17 % of a standard deviation,
so the folds agree. Z-scoring as the headline is worse (33.79 vs 34.82), so this is a
flag, not a fix. `oof_predictions` keeps its signature; `with_folds` is opt-in. See
*How to read a CV number*.

**`evaluate.py` measures any model** (`scripts/evaluate.py`, `ires/features.py`,
`scripts/train.py`). It was hard-coded to `IresModel`, so anything but `gbm` had to go
through `train.py`, which prints points alone — and points are clipped, so S3 reads
0.00 whether the RMSE is 2.07 or 0.70. The raw metrics were missing exactly where they
are most needed: on a model that is new or broken. `evaluate.py` now takes `--model`,
and rejects `--delta-weight`/`--actives-weight` for models that have no such knobs
instead of ignoring them. The choice of input frame moved out of `train.py` into
`ires.features.frame_for_model`, so both scripts read it from one place rather than
from two copies that can drift.

**Models are discovered by filename** (`ires/models/__init__.py`,
`tests/test_model_discovery.py`). Adding a model meant a new file plus two edits to a
registry: the name in `MODELS` and a branch in `build()`. A registry is one shared
file, so with three people and a pile of experiments every model conflicts with every
other. Now `ires/models/<name>.py` ending in `MODEL = YourModel` is enough, and
`NEEDS_SEQUENCES` replaces the hand-kept list in `needs_sequences()`. The three
builtins keep explicit branches, so the submission path never depends on a directory
scan, and `MODELS` is computed by reading the directory and never imports the model
modules -- importing them all would drag torch and transformers into a path meant to
need neither. The three ways to wire a model up wrongly each raise an error naming the
fix. Verified end to end: a file holding ridge on the existing features scored
21.00/75 with no registry edit at all.

**One protocol for three directions at once** (`scripts/blend.py`, `oof/`,
`tests/test_blend.py`). Three people on different directions had no way to compare
results but to quote numbers at each other. The folds being deterministic, one person's
OOF array is already comparable with another's -- all that was missing was somewhere to
put them and something to read them. `blend.py` prints each model by block, the error
correlation, and the best weighting of each pair. The error correlation is the one that
matters: it answers not "is my model better?" but "does my direction add anything?",
which is what decides whether it deserves another hour. Blending is in log2 after
centring per cell type, because centring cannot move S1, S2 or S4; `--mode rank` exists
to check that choice -- on `gbm` ranks cost 1.03 on S4. The weight grid is coarse on
purpose: weights are chosen on the same OOF the blend is then scored on.

Test suite: 35 → 49.
