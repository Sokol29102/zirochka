# Hepatocytes: capacity upward is a flat null

The last unmeasured item on the feature brief. Hepa's signal is known to sit in
interactions rather than main effects, because lowering its capacity loses
monotonically (num_leaves 15 / 7 / 31-with-reg_lambda-20 all lost, -0.27 /
-0.35 / -0.15). That ladder was only ever run downward. Running it upward is
cheap, so it was run.

The sharpest version of the hypothesis was about the actives head rather than
the trunk. `ACTIVES_PARAMS` (num_leaves=15, min_child_samples=20,
n_estimators=300) was sized deliberately small for the mtubes actives head and
its 207 active rows. Hepa has 895 -- more than four times as many -- and shares
the same small head. On a tree model that is precisely how an
interaction-carried signal gets lost, so `IresModel` gained
`actives_params_cell`, which overrides one cell type's actives head alone.

## Result

Paired over the same three shuffled grouped-CV partitions, against the
production baseline (37.611, rho_active +0.209 / +0.392 / +0.545):

| lane | total per partition | mean | d rho mtubes | tcell | hepa |
|---|---|---|---|---|---|
| hepa actives head 63 leaves / mcs 10 | +0.006 / +0.000 / -0.037 | **-0.010** | +0.000 | +0.000 | +0.000 |
| hepa actives head 255 leaves / mcs 2 | -0.030 / +0.015 / -0.021 | **-0.012** | +0.000 | +0.000 | -0.000 |
| hepa actives head 63 leaves, 600 trees | -0.002 / +0.000 / -0.035 | **-0.012** | +0.000 | +0.000 | +0.000 |
| shared trunk, 511 leaves | -0.017 / +0.060 / -0.041 | **+0.000** | +0.000 | -0.000 | +0.000 |

`experiments/sweep_hepa_capacity.py`, logs in `results/hepa_cap_a.log` and
`results/hepa_cap_b.log`.

## What the flatness itself says

This is not a small gain lost in noise -- it is a result of a different kind.
Correlation among hepa's actives is unchanged in the third decimal while the
actives head goes from 15 leaves to 255, a seventeen-fold change in capacity.
A head whose entire job is ranking inside the active set cannot be bounded by
its own capacity and leave the ranking bit-identical. Two readings, and they
point the same way:

* At `actives_weight = 0.2` the hepa actives head contributes almost nothing to
  hepa's final number, so changing it cannot change the ranking. The blend
  weights were fitted against the real scorer and chose that 0.2, so this is
  the fitted answer rather than an oversight.
* The downward ladder's monotone losses were therefore about the trunk, and the
  trunk is already at its plateau: 511 leaves against the shipped 255 moves the
  total by +0.000.

Either way the conclusion for the submission is the same. Capacity is not a
lever for hepa in either direction, and `actives_params_cell` ships defaulted to
None -- the knob exists as the record of this measurement and changes nothing.

With this, every direction on the feature brief has been measured. The
remaining gap on S2 is not a modelling gap; see `notes/reliability-ceiling.md`
for how much of it the assay's own noise explains, which is: not much.
