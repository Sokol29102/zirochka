# Put the organizers' files here

This directory is git-ignored apart from this README. The task description, MPRA
training data, benchmark template and scoring leaflet belong to Yuria-Pharm
(YP Biotech); their repository's README asks that they are not redistributed, so
they are not committed here.

From `github.com/YP-Biotech/KSEWinOmicsHackathon2026`, copy in:

```
data/WinOmicsHack_YP_IRES_train.tsv     # Data/
data/submission_template.csv            # Submission/
```

Then everything takes its defaults:

```bash
make score     # grouped-CV score
make all       # train, predict, validate
```

Or pass paths explicitly, from anywhere:

```bash
python scripts/train.py /some/path/WinOmicsHack_YP_IRES_train.tsv
```

The notebook reads `IRES_TRAIN`, defaulting to the path above.
