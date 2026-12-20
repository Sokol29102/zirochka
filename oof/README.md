# Out-of-fold predictions

One `.npz` per model, each holding `oof_mtubes`, `oof_tcell`, `oof_hepa` — log2
activity for all 1686 training rows, each row predicted by the fold that held it
out. About 40 KB a file.

Write one:

```bash
python scripts/evaluate.py data/WinOmicsHack_YP_IRES_train.tsv --model mine --out oof/mine.npz
```

Read them all:

```bash
PYTHONPATH=. python scripts/report.py data/WinOmicsHack_YP_IRES_train.tsv
```

That is the report to read after any run: blocks, per-cell detail, both `r_hi`
conventions, the fold-to-fold spread, rank inside the actives against `length`
alone, and the error correlation between models. `scripts/blend.py` is the other
reader, and it combines rather than measures.

These files are the team protocol. `GroupKFold` on `cluster` has no random state,
so the folds are identical for everyone, on every machine: an OOF array from one
person is directly comparable with, and blendable against, an OOF array from
another. Three people working on different directions therefore need to share
nothing but these files — no code, no ported ideas.

`tabpfn.npz` is the pretrained in-context tabular direction (TabPFN v2 on the
same 107 features, from branch `fazbear`); see [tabpfn.md](tabpfn.md) for what
it scores, how it differs from `gbm`, and the licence strings attached to it.

`gbm.npz` is the current submission model, kept here as the reference every new
model is measured against. Anything else is somebody's experiment; name it after
the model it came from.

They hold no sequences and no labels, only our own predictions, so none of the
organizers' data is redistributed by committing them.
