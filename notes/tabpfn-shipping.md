# Can TabPFN go in the submission?

**Yes, and it is not fragile -- but it costs two things that are not technical.**
Checked on the laptop, TabPFN v2.2.1, CPU.

## What is fine

| | finding |
|---|---|
| account | **none needed** for 2.2.1. The licence-token gate exists only in the 10.x line |
| weights | 43 MB regressor + 28 MB classifier, fetched from HuggingFace once into `%APPDATA%\tabpfn` |
| offline | **confirmed**: a full fit+predict under `HF_HUB_OFFLINE=1` loads from cache, no network |
| relocating the cache | `TABPFN_MODEL_CACHE_DIR`, so the 71 MB can ship beside the repo instead of in it |
| fit time | 2.2 s on all 1686 rows (the "fit" mostly just stores the context) |
| predict time | ~100 s per head for 430 rows, measured while another run held the CPU, so an upper bound |

Three heads on a 430-row benchmark is a few minutes. Inference cost is not a
reason to refuse this.

## What it costs

**1. The licence is not Apache.** It is the Prior Labs License 1.1: Apache 2.0
with an added paragraph 10. Distributing the work or a derivative -- which a
public repository and a submission are -- requires (A) shipping a copy of the
licence and (B) prominently displaying **"Built with PriorLabs-TabPFN"**.
Internal benchmarking and testing without external communication is explicitly
carved out, so everything measured so far is clear of it. One clause is a
judgement call for the team rather than something to decide here: if model
outputs are used to create a model that is then distributed, its name must begin
with "TabPFN".

**2. Dependency weight.** The environment is 961 MB, 483 MB of it torch, against
a current stack of numpy/scipy/pandas/sklearn/lightgbm.

**3. Telemetry.** `tabpfn-common-utils[telemetry-interactive]` is a hard
dependency. It posts events to PostHog (`eu.i.posthog.com`) and fetches a config
from Google Storage. There is a kill switch, `TABPFN_DISABLE_TELEMETRY`, and a
reproducible submission should set it explicitly rather than rely on the
default.

**4. Reproducibility is weaker than this project's standard.** This is a neural
network on CPU. It does not offer the bitwise reproducibility the LightGBM path
was pinned for (`n_jobs=4` in `PARAMS` must not be touched, precisely so an
unchanged arm stays comparable). Under this project's measurement protocol that
is a real cost and should be weighed on its own.

Useful environment variables, all confirmed present in the package:
`TABPFN_DISABLE_TELEMETRY`, `TABPFN_MODEL_CACHE_DIR`, `TABPFN_STATE_DIR`,
`TABPFN_ALLOW_CPU_LARGE_DATASET`, `TABPFN_EXCLUDE_DEVICES`.

## Which cell types should use it

All eight assignments of {LightGBM, TabPFN} to the three cell types, scored from
the cached OOF (`experiments/tabpfn/per_cell.py`), mean over the three
partitions, `L` = `lgbm_full`, `T` = `tabpfn_direct_nw`:

| mtubes / tcell / hepa | raw | vs all-L | z-scored | vs all-L |
|---|---:|---:|---:|---:|
| L L L | 37.770 | +0.000 | 37.240 | +0.000 |
| L T L | 39.031 | +1.261 | 38.292 | +1.052 |
| T L L | 37.901 | +0.131 | 37.219 | -0.021 |
| **T T L** | **39.608** | **+1.838** | **38.728** | **+1.488** |
| T T T | 39.491 | +1.721 | 38.546 | +1.305 |
| L L T | 37.613 | -0.157 | 37.057 | -0.183 |

Both readings agree on the ordering. Two things to read out of it, and one not
to:

* **mtubes gains too, by +0.58** (T T L against L T L). Its Spearman among
  actives does not move at all -- that part of the earlier reading stands -- so
  the gain arrives through the other blocks, detection and the between-cell
  differences. Worth stating, because it changes where the gain is attributed.
* **hepa is the one place TabPFN loses**: -0.157 against all-LightGBM, -0.117
  against all-TabPFN, negative in both readings. It fits what is already known
  about hepa being a different estimation problem.
* What **not** to read: T T L beating T T T by +0.117 is inside the +-0.46
  between-partition band, and one of the three partitions is flat. Treat "leave
  hepa on LightGBM" as corroboration of an existing finding, not as a gain of
  its own.

Mixing sources across cell types is not scale-free -- block S4 scores differences
*between* cell types, so two columns from two estimators are being differenced
on scales that never matched. That is why both the naive swap and the
per-column-standardised version are reported. The `z` column costs the
production arm 0.53 by discarding the scale its calibration was tuned on, which
is why it is not the headline, and why the two are shown side by side.
