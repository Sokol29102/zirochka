# TabPFN on our 107 features: the ceiling was the estimator, not the data

**TabPFN beats LightGBM on the same input by +2.59 points, positive on all
three partitions.** Direct heads only -- no delta heads, no actives heads, no
hepa classifier, no sample weights -- it also beats our full production pipeline
by +1.72. Taken with `notes/measurement-ceiling.md`, which says the labels allow
rho ~0.97 among actives, the reading is that we had been estimator-limited, not
data-limited.

Reproduce (CPU only; ~70 s per head per fold, about 70 min for the TabPFN arm):

```powershell
python -B experiments\tabpfn\run_oof.py <train.tsv> results\tabpfn lgbm_full lgbm_direct lgbm_direct_nw tabpfn_direct_nw
python -B experiments\tabpfn\report.py results\tabpfn
```

`run_oof.py` caches out-of-fold predictions per arm per partition, so scoring,
calibration and the blend sweep are free to re-run.

## Setup

TabPFN v2.2.1, CPU, `n_estimators=1`, `device='cpu'`, our seed. The same 107
features, the same three shuffled grouped-CV partitions `(None, 101, 202)`, the
same targets, the same `rank_gauss` transform, the same calibration step.

Two notes on what had to be pinned:

* **Version.** The current 10.x line requires a one-time licence acceptance and
  a Prior Labs account token before it will download weights. No account was
  created; 2.2.1 is the last of the v2 line and is what the comparison was meant
  to be about anyway.
* **Sample weights.** v2.2.1 has no `sample_weight` on `fit` (it arrives in
  10.x), so the noise-band down-weighting cannot be given to TabPFN. Rather than
  compare a weighted LightGBM against an unweighted TabPFN, the like-for-like
  pair `*_direct_nw` has the weighting **off on both sides** and runs through one
  code path (`DirectHeads` in `experiments/tabpfn/heads.py`) with only the
  estimator swapped. The weighted arms are reported too, so the cost of removing
  it is visible rather than hidden.

The baseline arm reproduces the recorded production figure exactly --
38.275 / 37.777 / 37.259, mean 37.770 -- so the comparison sits on a verified
baseline rather than a re-derived one.

## Results, `r_hi=fold`, calibrated, per partition

| arm | None | 101 | 202 | mean | rho_active mtubes / tcell / hepa (part None) |
|---|---:|---:|---:|---:|---|
| `lgbm_full` (production) | 38.275 | 37.777 | 37.259 | **37.770** | 0.185 / 0.458 / 0.542 |
| `lgbm_direct` (direct heads, weighted) | 37.772 | 37.120 | 36.763 | 37.218 | 0.180 / 0.439 / 0.515 |
| `lgbm_direct_nw` (direct heads, no weights) | 37.480 | 37.147 | 36.071 | 36.899 | 0.168 / 0.426 / 0.511 |
| `tabpfn_direct_nw` | 40.297 | 39.514 | 38.662 | **39.491** | 0.222 / 0.563 / 0.533 |

Paired differences, the only form in which any of this is claimed:

| comparison | None | 101 | 202 | mean |
|---|---:|---:|---:|---:|
| TabPFN - LightGBM, matched (`*_direct_nw`) | +2.817 | +2.367 | +2.591 | **+2.592** |
| TabPFN direct - full production pipeline | +2.022 | +1.737 | +1.403 | **+1.721** |

Against a between-partition spread of about +-0.46 and a between-fold spread of
about +-1.2, a mean of +2.59 with the same sign on every partition is well
outside the noise band. This is the first direction measured on this project
that is.

## Where the gain is: tcell, and only tcell

Paired change in Spearman among true actives, matched arms:

| cell | None | 101 | 202 | mean |
|---|---:|---:|---:|---:|
| mtubes | +0.054 | -0.020 | -0.018 | +0.005 |
| tcell | +0.137 | +0.152 | +0.220 | **+0.169** |
| hepa | +0.022 | -0.003 | +0.001 | +0.007 |

mtubes and hepa are flat -- a mean of +0.005 and +0.007 with mixed signs is
zero. The entire S2 gain is tcell, consistently and on every partition. That is
worth saying plainly rather than averaging away: our weakest block improves in
one cell type out of three, and mtubes, the worst of the three at rho ~0.2, does
not move at all. Whatever TabPFN is doing better, it is not a general fix for
ranking actives.

## As an ensemble component rather than a replacement

Blending the two z-scored predictions (raw averaging would merely return the
wider-scaled one), then calibrating as in production. Totals are means over the
three partitions; `w = 0` differs from the table above because z-scoring
discards the production scale.

| w (TabPFN share) | beside `lgbm_full` | beside `lgbm_direct_nw` |
|---|---:|---:|
| 0.0 | 37.240 | 36.433 |
| 0.3 | 38.235 | 37.682 |
| 0.5 | 38.645 | 38.265 |
| **0.7** | **38.843** | **38.633** |
| 1.0 | 38.546 | 38.546 |

The optimum is interior at `w ~ 0.7` in both, and `w = 0.7` beats pure TabPFN on
every partition individually (+0.143 / +0.368 / +0.379). So LightGBM still
carries something TabPFN does not, but it is the minority partner now, not the
baseline. The blend weight is read off the same data it is evaluated on, so
treat 0.7 as a direction and not as a fitted constant.

## What this does not settle

* The full architecture was **not** run with TabPFN inside it *in the figures in
  this section*. The delta heads, the actives heads and the hepa classifier are
  what take production LightGBM from 37.22 to 37.77, and TabPFN was given none
  of them here, so the +1.72 against production understates rather than
  overstates what a TabPFN pipeline could do. **Superseded below:** `TabPFNFull`
  was written and untested when this bullet was first published, and it has
  since been measured -- see "The full architecture, measured", where
  `tabpfn_full` reaches +2.053 against the same baseline. The sentence is kept
  so the earlier figures stay readable in their own terms, not because the class
  is still untested.
* `n_estimators=1`. The default is 4 and was not affordable here (3x the time);
  whether it helps is unmeasured.
* Everything is grouped CV on the training table in `r_hi=fold` mode, the
  team's tuning mode. No benchmark number is implied.
* Inference cost rises from under a second to roughly a minute per head per
  fold. That is irrelevant for a 430-row submission and relevant for any
  further sweeping.
* The blend weight and the calibration lambda are both chosen with the labels
  in hand, the same way every other number on this project is, so the absolute
  totals carry the same optimism as the existing ones.
* **Pairing does not remove selection bias, and an earlier version of this note
  claimed that it does.** Pairing removes partition-to-partition variance -- the
  reason a paired difference has a tighter band than two absolute totals -- and
  nothing else. It does not address choosing a configuration on the same
  out-of-fold predictions the configuration is then scored on. Where an arm was
  picked as the best of several on these very numbers, its margin is optimistic
  even though it is paired: the three-way cell-type assignment was the best of
  27 combinations scored on this cache, so its +0.34 edge over the next
  assignment carries that optimism and should not be read as a measured gain.
  The arms compared one-for-one against a baseline fixed in advance -- the
  estimator swaps -- do not have this problem, which is why they are the ones
  quoted. A paired difference is protected against partition luck, not against
  having been chosen.

## The full architecture, measured

Run after the above, same three partitions, same scoring path. Every estimator
inside our production architecture replaced by TabPFN: three direct heads, three
delta heads, three actives-only heads and the hepa detection classifier. About
39 minutes per partition on CPU.

Paired against the production baseline, per block:

| arm | dS1 | dS2 | dS3 | dS4 | dtotal | per partition |
|---|---:|---:|---:|---:|---:|---|
| `tabpfn_direct_nw` | +0.644 | +0.565 | +0.180 | +0.332 | **+1.721** | +2.022 / +1.737 / +1.403 |
| `tabpfn_full` | +0.657 | +0.810 | +0.287 | +0.299 | **+2.053** | +2.380 / +2.176 / +1.603 |

So the architecture does add on top of the bare heads, by +0.332 on average and
positive on all three partitions. It earns it mostly on S2, which is the block
we care about. The earlier reading that +1.72 "understates" what a TabPFN
pipeline could do is now measured rather than asserted, and should be quoted as
+2.05 instead.

Combining it with the per-cell finding -- hepa stays on LightGBM:

| mtubes / tcell / hepa | None | 101 | 202 | mean | vs baseline |
|---|---:|---:|---:|---:|---:|
| L L L (production) | 38.275 | 37.777 | 37.259 | 37.770 | +0.000 |
| T T T (`tabpfn_full`) | 40.655 | 39.953 | 38.862 | 39.823 | +2.053 |
| **T T L** | **40.670** | **40.062** | **39.035** | **39.923** | **+2.152** |

`T T L` is the best configuration measured on this project: **39.92/75**,
+2.152, positive on every partition (+2.395 / +2.285 / +1.776). As before, its
margin over `T T T` is +0.100 with one partition at +0.015, i.e. inside the
band -- "leave hepa on LightGBM" remains corroboration of a known finding rather
than a gain of its own.

## Audit

`experiments/tabpfn/verify.py` answers, with PASS/FAIL rather than prose, a
specific and correct objection: the blend table in `report.py` does not start at
the production baseline. It does not, it never could, and the reason is that
that table z-scores each column before mixing, which costs the baseline 0.530 on
its own. The headline figures do not come from that table.

What the audit confirms:

1. the reference reproduces the independently recorded production figure on all
   three partitions separately -- 38.275 / 37.777 / 37.259, each to within
   5e-4 -- not merely on their mean;
2. `group_folds` is a pure function of (clusters, n_splits, seed) and is called
   with the same seed list for every arm, so the partitions are identical by
   construction; fold-assignment hashes are recorded for later runs
   (a951ca7cd965cf19 / 24e6bcce3cc370cc / 1a1c13021bbae6bf);
3. the all-LightGBM corner of the per-cell table equals the baseline **exactly**,
   to the last float, so no part of the gain is calibration or normalisation;
   every arm goes through one `fit_calibration` / `apply_calibration` path, and
   the chosen lambda is printed per arm per partition (0.25 for the baseline and
   for `tabpfn_full`, 0.30 for `tabpfn_direct_nw`);
4. per-block S1-S4 deltas are reported above, and every arm's total has the same
   sign on all three partitions.

## Does the gain transfer, or is it the length artefact again?

The known biggest artefact here is that the model partly reads sequence length,
so the question is whether the +2.15 lives in the same place.
`experiments/tabpfn/where_the_gain_is.py` cuts it three ways.

**By held-out fold, the gain is as consistent as anything measured on this
project: 15 of 15 folds improve**, across all three partitions. Mean +1.816,
sd 1.074, worst fold +0.535, best +3.918. Not one held-out group goes the wrong
way.

*Corrected 2026-12-20.* This line previously read mean +1.973, sd 1.431, worst
+0.992, best +6.478. Those figures no longer reproduce: re-running
`where_the_gain_is.py` against the caches the repository now ships gives the
numbers above, and an independent re-measurement arrived at the same ones. The
old figures were written against an earlier state of the out-of-fold caches. The
conclusion is unchanged -- 15 of 15, no fold the wrong way -- but the spread was
overstated at both ends.

**Per-row, it is not a length effect.** Spearman between sequence length and the
per-row improvement in absolute error is **-0.145** over 1686 rows -- slightly
negative, i.e. if anything the longer sequences improve a little less.

**By length quartile the totals look alarming, and the alarm is an artefact of
the cut, not of the model:**

| band | rows | mean delta | mtubes actives | tcell actives | hepa actives |
|---|---:|---:|---:|---:|---:|
| 300-423 nt | 417 | +0.19 | **0 (0%)** | **0 (0%)** | 266 (64%) |
| 423-619 nt | 425 | **-1.99** | 11 (3%) | 18 (4%) | 233 (55%) |
| 619-745 nt | 412 | +0.50 | 110 (27%) | 173 (42%) | 158 (38%) |
| 745-1000 nt | 432 | **+4.21** | 86 (20%) | 109 (25%) | 238 (69%) |

Blocks S2 and S3 are scored on true actives only, and the actives are not spread
evenly across length: **the shortest quartile has zero mtubes and zero tcell
actives**, and the second has 11 and 18. There is nothing to rank in those
bands, so there is nothing to win or lose in them either; the -1.99 is computed
on 11 and 18 active rows and is noise. "The gain is concentrated in the long
bands" is in large part a statement about where the actives are.

That same table is the cleanest statement of the length artefact itself: length
separates active from inactive almost perfectly for mtubes and tcell (0 % active
below 423 nt against 27 % and 42 % at 619-745 nt). The model reads length
because in this dataset length really does predict activity.

**What this does and does not license us to say.** It says the gain is robust
across held-out homology groups -- 15/15 -- and is not correlated with length at
the row level. It does not say the benchmark will show +2.15: if the benchmark's
length distribution is shifted short, it will hold fewer actives and S2 will be
small for every model, ours included. That shifts the whole score, not the gap
between the two arms, but it is a real reason not to quote +2.15 as a benchmark
expectation.

## Does any teammate's direction add to ours?

**No.** Measured 2026-12-20 with `experiments/tabpfn/team_directions.py` over all
six shared directions. Four of them (`ernie`, `pooled`, `ridge`, `struct`) live
on branch `models` and are not on `main`.

| direction | total | error correlation with ours |
|---|---:|---:|
| ernie | 22.03 | **0.47** |
| ridge | 21.80 | **0.47** |
| struct | 35.90 | 0.77 |
| gbm | 36.02 | 0.77 |
| pooled | 36.36 | 0.77 |
| **tabpfn (ours)** | **40.65** | — |

The interesting column is the correlation, not the total: `ernie` and `ridge`
fail on noticeably different rows from us (0.47 against 0.77 for the
LightGBM-family three), which is the case their own `oof/README.md` calls
promising. So it was swept rather than eyeballed. With the blend weight free,
every partner's optimum is at weight zero -- pure TabPFN -- and the best of them
is -0.02. Taking one cell type at a time, in case a gain hid in just one, the
largest effect anywhere in the sweep is **+0.13** against a noise floor of 0.71.
`ernie` is simply too weak for its uncorrelated errors to pay for what it costs.

Two things worth keeping out of this null:

* That largest +0.13 is `gbm`, `pooled` and `struct` -- all three -- on **hepa**.
  Three independent LightGBM-family directions nudge hepatocytes the same way,
  which is the same signal as our own "leave hepa on LightGBM" (+0.10). Same
  conclusion from different code and different people, which is worth more than
  either number alone.
* Their `pooled` beats their `gbm` by +0.34, while a pooled mtubes/tcell head
  **lost** on our branch. Both differences sit inside their 0.71 floor so there
  is no contradiction, but anyone leaning on pooling should know it went
  opposite ways on the two codebases.

Caveat that applies to the whole table: this is one partition, and the blend
weights are chosen on the same out-of-fold predictions they are scored on. That
bias inflates gains, so it makes a null safer, not weaker.

## The number we may quote outside the repo

Everything above is internal `fold` mode. The only figure ever quoted outside is
official `leaflet` mode. Measured, not bridged -- `experiments/tabpfn/official_mode.py`:

| arm | internal | **official** | gap |
|---|---:|---:|---:|
| LightGBM production (frozen) | 37.770 | **36.606** | 1.165 |
| TabPFN, all cells | 39.823 | **38.443** | 1.380 |
| TabPFN + TabICL on hepa | 40.263 | **38.926** | 1.337 |

36.606 is the 36.6 we had already quoted, so the two accounts reconcile.
Official-mode gain over the frozen production: TabPFN **+1.837**, the three-way
arm **+2.321**, positive on all three partitions.

The gap is not a constant, which is why subtracting the old ~1.2 would have been
wrong: it would have overstated TabPFN by about 0.18.

**The ranking does not change.** All 27 per-cell assignments scored in both
modes come out in the same order, top six identical, same winner. No surprise
waiting in the presentation.

**What is surprising is where official S3 comes from.** In `leaflet` mode S3
collapses -- 1.50 to 0.34 for LightGBM -- and on hepa RMSE alone **LightGBM is
still the best of the three** (0.335 against TabPFN's 0.187 and the three-way's
0.230). So TabPFN's official-mode S3 gain is not hepa at all: it is mtubes and
tcell no longer clipping, which contribute about nothing for LightGBM and about
0.32 of the three-way's 0.55. The TabICL hepa swap is therefore worth *more* in
official mode than internally, +0.483 against +0.440 -- the arm we picked looks
slightly better under the constants we are allowed to quote, not worse.

Caveat that belongs beside every number here: official *constants*, on our own
grouped CV over the training split. The organizers score on their own held-out
benchmark. This is the best estimate we can make ourselves, not a standing.

## Does the full architecture change the cell-type assignment? No.

Answered from the cache on 2026-12-20, with `tabicl_full` measured on the same
machine as every other arm here, so the comparison is paired within one cache.

| mt / tc / hepa | internal | official | vs frozen baseline |
|---|---:|---:|---:|
| TabPFN / TabPFN / **TabICL full** | 40.286 | 38.948 | +2.516 |
| TabPFN / TabPFN / **TabICL direct heads** | 40.263 | 38.926 | +2.493 |
| TabPFN / TabPFN / LightGBM | 39.923 | 38.577 | +2.152 |
| TabPFN / TabPFN / TabPFN | 39.823 | 38.443 | +2.053 |
| all TabICL | 39.624 | 38.326 | +1.854 |

Putting the full architecture behind TabICL's hepatocyte head is worth
**+0.023**, which is zero: an order of magnitude inside the +-0.2 band. The
assignment does not change, the winner is the same in both scoring modes, and
the simpler of the two -- bare direct heads on hepatocytes -- would cost nothing
measurable against the more elaborate one.

**It is not, however, what we ship, and this paragraph previously implied it
was.** `scripts/train.py` exposes three arms -- `lgbm`, `tabpfn` and the default
`tabpfn-hybrid` -- and TabICL appears in no production module and in neither
requirements file. A TabICL arm is therefore *measured here and not buildable
from a clean clone*, and the shipped configuration is `tabpfn-hybrid`: TabPFN on
mtubes and tcell, LightGBM on hepatocytes, 39.923 internal / 38.577 official,
+2.152 over the frozen LightGBM baseline, verified end to end from a fresh clone
on 2026-12-20.

The decision not to wire TabICL in was taken on the merits rather than on the
clock, and follows directly from the selection-bias correction above: the
TabICL-hepa arm's +0.34 edge over the shipped arm comes from the best of 27
cell-type assignments scored on this same cache, so it is exactly the kind of
margin that correction says may not be read as measured. Trading a verified arm
for a selection-biased one is a bad trade at any hour. The honest statement for
the write-up is that a TabICL hepatocyte head measured slightly better and was
not shipped.

Worth recording separately: **all-TabICL reaches +1.854**, about 74 % of the
best arm's gain, under BSD 3-Clause alone. If the Prior Labs attribution and
naming requirements ever became unacceptable, that is what the licence-free
submission would cost -- 0.66 points internal, 0.62 official.

---

## Two closing results on TabICL (2026-12-20)

Both were measured after the arm table above was written. Neither changes what
is shipped: the shipped configuration is `tabpfn-hybrid`, and the TabICL arm
remains **measured and not shipped**, for the selection-bias reason recorded
earlier in this file.

### If the TabICL arm were ever shipped, ship the simpler one

Putting the full architecture behind the TabICL hepatocyte head is worth
**+0.023** over bare direct heads -- nothing, against a between-partition
spread near 0.46 and a between-fold spread near 1.2. So the delta heads, the
actives heads and the hepa classifier buy nothing on top of that head.

The conclusion is the opposite of the usual one: if that arm is ever shipped,
ship the **simpler** version. Less machinery between the input and the number,
at no measurable cost, is worth having for its own sake -- fewer fitted
components, fewer constants chosen on the labels, less to explain and less to
go wrong on a machine we have not tested.

### The price of owing no pretrained-model licence at all

`REPORT.md` lists pretrained-model eligibility as an open question we cannot
close: TabPFN v2.2.1 ships under the Prior Labs License 1.1, and whether the
judges count a pretrained tabular foundation model as in scope is their call,
not ours.

Pure TabICL is the answer if they rule it out. TabICL 2.2.1 is **BSD 3-Clause**
-- an ordinary permissive licence with no model-specific terms -- and it is
worth **+1.854** against the LightGBM production baseline, about **74 %** of
the best arm's gain.

| submission | internal | official | licence obligations |
|---|---:|---:|---|
| `tabpfn-hybrid` (shipped) | 39.923 | 38.577 | Prior Labs License 1.1 |
| pure TabICL | 39.624 | 38.326 | BSD 3-Clause only |
| LightGBM only | 37.770 | 36.606 | none |

So dropping TabPFN entirely costs **0.66 internal and 0.62 official**, not the
whole gain. That is the fallback to reach for if the Prior Labs model is ruled
out of scope, and it is cheap enough to be worth stating plainly rather than
leaving as a worry.
