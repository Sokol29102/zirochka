# IRES activity prediction: what we did, what we measured, what we are not claiming

KSE Winter Omics Hackathon 2026, YP Biotech track. Written 2026-12-20 as the
single read-cold account behind the submission. Every figure below carries its
arm and its scoring mode; every number is a mean over three grouped-CV
partitions unless it says otherwise.

---

## 1. The task, and the shape of the score

Predict IRES activity relative to a PV IRES reference in three cell types
(`mtubes`, `tcell`, `hepa`) from sequence alone. 1686 training sequences,
300-1000 nt. The organizers score a 430-row held-out benchmark out of 75:
the scoring leaflet fixes N = 430 in its notation section, and the task
document adds only that the benchmark is an unlabelled subset of the MPRA
assay. Our own 430-row stand-in file is a different thing with the same row
count -- it is drawn from training rows, and any score computed on it is
in-sample. Where this repository reports a number on 430 rows, `README.md`
says which of the two it was measured on:

| block | what it measures | points |
|---|---|---:|
| S1 | adjusted AUPRC over all benchmark sequences | 21 |
| S2 | Spearman among **true actives** | 18 |
| S3 | double-capped log2 RMSE among true actives | 15 |
| S4 | cell-type discrimination, Spearman of predicted vs measured deltas | 21 |

**Two scoring modes, and they must never be mixed.** `leaflet` uses the
organizers' published `R_hi` constants; `fold` recomputes `R_hi` on the fold
being scored. The leaflet constants were computed on the benchmark actives and
are tighter than anything reproducible from the training split, so `fold` is the
tuning mode and `leaflet` is the mode to quote outwardly. The gap is about
1.2-1.4 points and **is not a constant**, so it cannot be subtracted.

**Validation is grouped by homology cluster** (`GroupKFold` on `cluster`) and by
nothing else, because sequence-identity clusters share homology and a random
split leaks. Every number here is therefore out-of-cluster.

---

## 2. Headline result

| arm | `fold` | `leaflet` | vs frozen baseline (`fold`) |
|---|---:|---:|---:|
| LightGBM production (frozen baseline) | 37.770 | 36.606 | — |
| **`tabpfn-hybrid` — TabPFN on mtubes+tcell, LightGBM on hepa — *shipped*** | **39.923** | **38.577** | **+2.152** |
| `tabpfn` — TabPFN on all three | 39.823 | 38.443 | +2.053 |
| TabPFN + TabICL on hepa — *measured, not shipped* | 40.263 | 38.926 | +2.493 |

The shipped gain of **+2.152** is positive on every partition
(+2.395 / +2.285 / +1.776) against a between-partition spread of about ±0.46,
and improves **15 of 15** held-out folds when each fold is rescored on its own
~337 rows (mean +1.82, sd 1.07, worst +0.535, best +3.918). That fold-level mean
is a different quantity from the +2.152 above, which is the delta of the single
pooled out-of-fold score over all 1686 rows, and the two are not
interchangeable: a five-way split costs the fold-level statistic most of its
sample and all of its between-fold structure.

**Per block**, mean over three partitions: S1 13.30 → 13.87, S2 6.96 → 7.78,
S3 1.50 → 1.94, S4 16.01 → 16.34. The gain is spread across all four blocks
rather than concentrated in one.

### What produced it

Not features and not tuning: **the estimator class**. The same 107 sequence
features, the same masks, the same rank transform, with the gradient-boosted
estimator replaced by a transformer pretrained on synthetic tabular tasks that
reads the training table as context instead of fitting to it.

**Two independent models from different labs agree**, which is the reason to
believe it is the model class and not one lab's prior:

| model | licence | gain over its matched LightGBM arm |
|---|---|---:|
| TabPFN v2.2.1 (Prior Labs) | Prior Labs License 1.1 | +2.59 (direct heads) |
| TabICL (Soda/Inria) | BSD 3-Clause | +1.99 (direct heads) |

Both press on the same place: the Spearman-among-actives gain sits almost
entirely in `tcell` and does not move `mtubes`.

---

## 3. What we tried that did not work

Seven feature directions were measured and rejected, each with the same
diagnosis — the predictable part was already inside the existing 107 features,
and the remainder was noise that displaced better features.

| direction | verdict |
|---|---|
| RNA secondary structure (real ViennaRNA features) | **−0.61**; k-mers already span `open_cost_60` |
| RBP binding motifs weighted by cell-type expression | loses on every lane on every partition |
| Positional k-mers in start-codon windows | null: the −400..−200 control window scores the same as −200..−50 |
| Translation-start context | no gain |
| Hepatocyte-specific interactions / capacity upward | flat null; raising capacity changes nothing |
| External data (another lab's assay) | closed, no transfer |
| Hexamer dictionaries | already captured |

And on the modelling side:

| direction | verdict |
|---|---|
| Eight custom ranking objectives | 0 to **−0.81**; the rank transform already took it |
| S3 calibration family, fully enumerated | at its optimum; S3 is bounded by correlation among actives, not by calibration |
| Blending with teammates' gradient-boosting direction | optimum at **zero weight**; sweep is monotone decreasing |
| Hepa classifier capacity | flat |

**Blending deserves a specific note** because it looked promising. An error
correlation of 0.77 against the teammates' direction suggested a decorrelated
partner worth blending. On a common metric our own LightGBM/TabPFN pair is 0.889
and theirs 0.770 — so theirs is the least correlated of the three pairs, but the
contrast was a difference of *metric*, not of data. Sweeping the weight freely,
pure TabPFN wins: 40.65 at zero weight falling monotonically to 36.02. The
models are too weak for their contribution to outweigh what it displaces.

---

## 4. Robustness of the headline

### Does the gain hold on unseen groups? Yes, uniformly.

* Positive on **15 of 15** held-out fold-partitions, min +0.53, mean +1.82.
* A random half of the 1522 homology clusters is positive in **100 %** of 300
  draws, 2.5–97.5 % [+1.05, +3.26].
* Dropping 25 randomly chosen clusters moves the gain by 0.00.

A leave-one-cluster-out ranking appears to say that 25 clusters carry the whole
gain. That is selection on the outcome and must not be reported: dropping the 25
*least* favourable clusters raises the gain to +3.56, and the same procedure on
a near-null arm pair moves a −0.32 delta to −0.74. With 1446 of 1522 clusters
singletons, LOCO influence is a per-row noise term.

### Where does the gain live? In one subpopulation.

Attributing the gain by swapping the estimator in for one length band at a time:

| band | n | contribution |
|---|---:|---:|
| **< 500 nt** (0/579 active in mtubes, tcell) | 579 | **+0.09** |
| 500–999 nt | 1043 | **+1.96** |
| **= 1000 nt** (truncation cap) | 64 | **+0.09** |

**The gain does not ride the length artefact**, which was this project's single
biggest known confound — a model on length alone scores much of the total, and
TabPFN actually ranks the sub-500 nt inactives marginally *worse* than LightGBM.

But it is narrow in sequence space: the 729–768 nt band (282 rows, lengths
packed at 742–747, 61 % tcell-active) carries +1.30 of the +2.15, and **204 of
207 mtubes actives and 297 of 300 tcell actives are Picornaviridae**. Family,
length band and active-ness are the same partition of the data — one fact, not
three. *Within* that window the gain is broad (253 distinct clusters; 100 % of
random half-splits positive).

### Are the two estimators redundant? Largely yes.

Out-of-fold |error| correlates 0.88–0.92 among actives and 0.98–0.99 overall;
predictions correlate 0.94–0.96; row by row TabPFN is worse on roughly half the
mtubes actives. The gain is a small systematic sharpening applied broadly, not a
different model finding different sequences.

---

## 5. Methodology: three corrections we made to ourselves

**Pairing does not remove selection bias.** It removes partition-to-partition
variance and nothing else. Where a configuration was chosen as the best of
several on the same out-of-fold cache it is then scored on, its margin is
optimistic even though paired — the three-way cell-type assignment was the best
of 27, so its +0.34 edge may not be read as measured. The estimator swaps,
measured one-for-one against a baseline fixed in advance, are unaffected, which
is why they are the figures quoted.

**Features are exhausted only in the families we tested**, not across all
possible representations.

**Measurement noise is unlikely to explain the gap under the assumed noise
model**; unobserved systematic variation is not closed. Under the organizers'
own 15 % RSD a perfect predictor would score 74.07/75 with Spearman
0.969 / 0.981 / 0.949 among actives, and for label noise alone to explain what
we get the assay would need 4× to 16× the assumed RSD. Two notes reached that
independently and agree to two decimals.

Independent corroboration of the pattern, not of our result: *Genome Biology*
2024, [10.1186/s13059-024-03369-6](https://doi.org/10.1186/s13059-024-03369-6)
— deep models generalised poorly across datasets, extra architectural
complexity did not fix it, simple linear models matched them across systems, and
high measurement reproducibility did not imply cross-system predictability. It
concerns conventional cap-dependent translation, not IRES-mediated initiation.

---

## 6. Reproducibility

Both arms were built end to end from a clean clone on 2026-12-20 with the
documented commands: `train.py` → `predict.py` → `validate_submission.py` →
`score_submission.py`.

| | `--estimator lgbm` | `--estimator tabpfn-hybrid` *(shipped)* |
|---|---:|---:|
| train | 155 s | 1043 s |
| predict, 430 rows | 0.6 s | 162 s |
| grouped CV, that machine's unseeded partition | 37.80 | 39.79 |

Inference cost scales with row count: a benchmark materially larger than 430
rows needs re-timing. Nothing requires a GPU; the TabPFN path pins
`device="cpu"`. The pickle is 99.1 MB and excludes the checkpoints.

**One reproducibility limit, now explained.** Partition None is unseeded and
calls scikit-learn's `GroupKFold` directly; the seeded partitions use this
repo's own assigner. Two machines pinned to `requirements.txt` identically
reproduced both *seeded* partitions by hash and disagreed on partition None.
The cause is not the library version: `GroupKFold` orders groups with
`np.argsort(n_samples_per_group)[::-1]` under numpy's default **unstable**
quicksort, 1446 of our 1522 clusters are singletons so nearly every key is
tied, and numpy 2.x picks its integer-sort code path from the CPU's
instruction set. Disabling AVX-512 on the machine that has it reproduces the
other machine's split and its predictions bit for bit — 38.27452 internal,
36.98925 official, max absolute difference 0.0 — while a stable sort and a
heapsort each give a third and fourth answer. Quote the three-partition mean, never
partition None's column alone; the fold-hash check is the guard.

---

## 7. What we do not know, and could not close

1. **Benchmark composition.** Our gain sits in a Picornaviridae band around
   740 nt. Whether the held-out benchmark resembles it is unknown. If it does,
   the gain should transfer; if it is broader, all we can say is that no
   deterioration was observed on the validation data we have outside that
   window (+0.14 on non-Picornaviridae rows). Performance on a population that
   resembles neither is unmeasured, and a measurement on held-out rows of this
   assay is not evidence about one.
2. **Origin of the measurements.** What fraction of activity the sequence
   determines, versus everything else affecting reporter output, cannot be
   separated from the data as issued. It would need raw pre-normalisation
   readings, controls, replicates and batch metadata.
3. **Eligibility of pretrained models.** Neither explicitly permitted nor
   explicitly forbidden in the materials.
4. **Scaling.** 430 rows is 162 s on the shipped arm. Several thousand rows
   would be hours.

---

## 8. What we ship, and what we deliberately do not

**Shipped:** `tabpfn-hybrid` — TabPFN on mtubes and tcell, LightGBM on
hepatocytes. 39.923 `fold` / 38.577 `leaflet`, +2.152 over the frozen LightGBM
baseline, verified end to end from a fresh clone.

**Fallback:** `--estimator lgbm`, 37.770 / 36.606, needs neither torch nor
TabPFN nor any downloaded checkpoint.

**Measured and not shipped:** a TabICL hepatocyte head, 40.263 / 38.926. It is
absent from the production entry point and from both requirements files, and we
chose not to wire it in: its +0.34 edge is the best of 27 assignments scored on
the same cache, which is exactly the margin our own selection-bias correction
says may not be treated as measured. Trading a verified arm for a
selection-biased one is a bad trade. Recorded honestly rather than quietly
dropped. Two later measurements refine it. The full architecture behind that
TabICL head is worth **+0.023** over bare direct heads, i.e. nothing, so if the
arm were ever shipped the **simpler** version is the one to ship — less
machinery between input and number at no measurable cost. And an all-TabICL arm
reaches **+1.854** under BSD 3-Clause alone, about 74 % of the shipped gain:
dropping TabPFN entirely, and with it every pretrained-model licence
obligation, costs **0.66 internal and 0.62 official**. That is the fallback if
the judges rule pretrained tabular foundation models out of scope, which
section 7 lists as a question we cannot close ourselves.

**The bonus entry stands apart from the 75.** The single-cell-type specialists
score 2.01 / 3.53 / 4.50 out of 9 on myotubes, T cells and hepatocytes, and
they add nothing to the main submission: an honest out-of-fold blend is
**-0.29**, negative on all three partitions, with the inner fit choosing a
weight of 0.00-0.05 itself, and the peeking ceiling is +0.02. The two models
are not independent — error correlation 0.77 to 0.99, hepatocyte residuals
agreeing to 0.986-0.994 — and the specialist's prediction is reconstructible
from the existing 107 features out of fold at R-squared 0.89-0.95. The same
mechanism as every other derived quantity we tried: a second view built from
the same features on the same rows is a rotation of the first.

**Licensing.** TabPFN and its checkpoints are under the Prior Labs License 1.1
(Apache 2.0 plus an attribution clause): a verbatim copy ships with the
repository, the attribution "Built with PriorLabs-TabPFN" is displayed, and the
model is named **TabPFN-IRES-Ensemble** to satisfy the naming requirement.
