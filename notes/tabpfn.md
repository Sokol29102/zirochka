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

* The full architecture was **not** run with TabPFN inside it. The delta heads,
  the actives heads and the hepa classifier are what take production LightGBM
  from 37.22 to 37.77, and TabPFN was given none of them. `TabPFNFull` is
  written and untested, so the +1.72 against production understates rather than
  overstates what a TabPFN pipeline could do.
* `n_estimators=1`. The default is 4 and was not affordable here (3x the time);
  whether it helps is unmeasured.
* Everything is grouped CV on the training table in `r_hi=fold` mode, the
  team's tuning mode. No benchmark number is implied.
* Inference cost rises from under a second to roughly a minute per head per
  fold. That is irrelevant for a 430-row submission and relevant for any
  further sweeping.
* The blend weight and the calibration lambda are both chosen with the labels
  in hand, the same way every other number on this project is, so the absolute
  totals carry the same optimism as the existing ones. The paired differences do
  not.
