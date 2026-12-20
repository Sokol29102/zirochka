# `tabpfn.npz` — a pretrained in-context tabular model on our 107 features

**What the direction is.** Not a new feature set and not new tuning: the same
107 sequence features the `gbm` direction uses, with the gradient-boosted
estimator swapped for **TabPFN v2**, a transformer pretrained on synthetic
tabular tasks that reads the training table as context instead of fitting to
it. 1686 rows x 107 features is squarely the size it was trained for.

Our architecture around it is unchanged from our branch: three direct heads on
log2 activity, three pairwise delta heads for block S4, three actives-only heads
for block S2, and a detection classifier for hepatocytes — all of them TabPFN
instead of LightGBM.

**What it scores**, read by `scripts/blend.py` in this repo, i.e. your folds,
your scorer, nothing of ours in the loop:

```
   model              S1     S2     S3     S4   total
   gbm             12.97   6.21   1.19  15.64   36.02
   tabpfn          14.24   8.12   1.96  16.34   40.65
```

Error correlation against `gbm` is **0.77**. Well short of 1, so this is a
genuinely different direction and not a re-skin of the same failures.

## Two things to read carefully before quoting a number

**1. 40.65 against 36.02 is not our headline gain.** These are two different
baselines. On our branch the production LightGBM arm scores **37.770** as a mean
over three shuffled grouped-CV partitions (38.275 / 37.777 / 37.259), and the
best TabPFN configuration scores **39.923**, i.e. **+2.152**, positive on every
partition (+2.395 / +2.285 / +1.776). Against a between-partition spread of
about ±0.46 and a between-fold spread of about ±1.2, that is outside the noise.
It improves **15 of 15** held-out folds, worst fold +0.992.

The file here is a single partition — the one `GroupKFold` with no random state
gives, which is this repo's protocol and is also the first of our three — so
40.65 is one draw, and 38.275 is our LightGBM arm on that same draw.

**2. The mode matters.** All of the above is `R_hi` mode `fold`, which is what
both repos score with by default. Our `leaflet` mode, using the scoring
leaflet's published `R_hi` constants, runs about 1.2 points lower. Do not mix
numbers across the two.

**3. The pair row below the table is uninformative, and that is the grid's
fault — but widening it confirms pure TabPFN rather than revealing a blend.**
`PAIR_GRID` is the weight of the *first* model and stops at 0.5, and files load
in alphabetical order, so `gbm, tabpfn` can only express "all gbm" down to "half
each"; it never reaches the region where the stronger model dominates. So the
printed `-1.35` means "the grid could not get there", not "blending does not
help", and widening `PAIR_GRID` below 0.5 is still worth doing for anyone
reading that row.

What the wider sweep actually says, though, is that there is nothing there.
Sweeping the weight freely from 0.05 upward, every weight is **below** pure
TabPFN: 40.64 at w=0.05, 40.60 at 0.10, 40.51 at 0.15, 40.41 at 0.20, 40.11 at
0.30, against 40.65 alone. The optimum is at weight zero. Measured
independently on all three of our partitions the picture is the same: a tiny
interior optimum at 0.05–0.15 worth +0.04 / +0.08 / +0.04, inside the ±0.2 band,
and with the weight chosen on folds it is not then scored on it comes out at
**−0.24**.

An earlier revision of this file claimed the optimum was interior at roughly
0.3 gbm / 0.7 tabpfn and beat pure TabPFN on every partition. That was wrong and
is withdrawn: the 0.3/0.7 figure came from a different comparison — a
z-score-normalised blend of our own two arms on our branch — and was carried
over here, where the partner is this repo's `gbm`, without being re-measured. At
0.3 the blend is in fact below pure TabPFN. Apologies to anyone who acted on it.

The same holds for every other shared direction, swept the same way: `ernie`,
`pooled`, `ridge` and `struct` all have their optimum at weight zero, and taking
one cell type at a time the largest effect anywhere is +0.13 against a 0.71
noise floor. `ernie` and `ridge` are the interesting ones — their errors
correlate with ours at only 0.47, against 0.77 for the LightGBM-family three —
but they are too weak for that to pay. `experiments/tabpfn/team_directions.py`
on branch `fazbear` reproduces all of it.

One thing worth keeping out of that null: the largest +0.13 is `gbm`, `pooled`
and `struct`, all three, on **hepa**. Three independent LightGBM-family
directions nudge hepatocytes the same way, which is the same signal as our own
"leave hepa on LightGBM". Different code, different people, same conclusion.

## Caveats, because this one has strings attached

* **Licence.** TabPFN and its checkpoints are under the **Prior Labs License
  1.1** — Apache 2.0 plus an attribution clause: distributing work that contains
  the weights or their outputs requires shipping the licence, displaying "Built
  with PriorLabs-TabPFN", and prefixing the model name with "TabPFN". Internal
  benchmarking is explicitly carved out, so *this file and this comparison are
  clear of it*; a submission built on it is not. Our branch carries the licence
  copy and the attribution.
* **Pin 2.2.1.** The 10.x line will not download weights without a Prior Labs
  account and a one-time licence token. 2.2.1 is the last of the v2 line.
* **No sample weights.** v2.2.1 has no `sample_weight` on `fit`, so the
  noise-band down-weighting cannot be given to it. Our published like-for-like
  removes that weighting from *both* arms for this reason.
* **Cost.** torch pulls the environment to about 1 GB, checkpoints are 71 MB
  fetched once (offline afterwards, confirmed), and inference is roughly a
  minute per head per fold on CPU against under a second for LightGBM. Fine for
  a 430-row submission, painful for sweeping.
* **Telemetry.** The package posts usage events unless
  `TABPFN_DISABLE_TELEMETRY=1` is set.

## Reproduce

Everything is on branch `fazbear`:

* `notes/tabpfn.md` — the full numbers, per-block deltas and what the gain is
  and is not;
* `notes/tabpfn-shipping.md` — licence, offline behaviour, timings;
* `experiments/tabpfn/verify.py` — the audit, printed as PASS/FAIL: that the
  reference reproduces the recorded production figure on each partition
  separately, that the partitions are identical by construction, and that none
  of the gain comes from calibration or normalisation;
* `experiments/tabpfn/run_oof.py` — writes the cached per-arm OOF this file came
  from.

A separate finding from the same branch, relevant to everyone's direction and
not only this one: **measurement noise is not what caps block S2.** Under the
organizers' own 15 % RSD a perfect predictor of true activity would score
74.07/75 with Spearman 0.969 / 0.981 / 0.949 among actives. For label noise
alone to explain what we actually get, the assay would need 4x to 16x the
assumed RSD. See `notes/measurement-ceiling.md`, which agrees with
`notes/reliability-ceiling.md` arrived at independently.
