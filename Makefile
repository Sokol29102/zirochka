# One-command paths for the frozen submission run.
# TRAIN and TEMPLATE are paths to the organizers' files, which are not in this
# repository. Override them on the command line or export them.

TRAIN    ?= data/WinOmicsHack_YP_IRES_train.tsv
TEMPLATE ?= data/submission_template.csv
MODEL    ?= models/final.pkl
# Which model `make score` and `make train` fit. `bag` is `gbm` averaged over
# five LightGBM seeds: same mean within noise (+0.17 +/- 0.09 paired), but the
# seed-to-seed spread of the total drops from 0.39 to 0.08, and we get one
# submission with no feedback. Set MODELNAME=gbm to reproduce the old number.
MODELNAME ?= bag
SUB      ?= submission_zirochka.csv
TRUTH    ?= $(TRAIN)
OUT      ?= submission_zirochka.csv
PY       ?= python

.PHONY: help setup setup-all score score-file report train submit test notebook all

help:
	@echo "make setup                 install the core package (editable)"
	@echo "make setup-all             core + nn + notebook + dev extras"
	@echo "make score  TRAIN=...      grouped-CV score, no artefact written"
	@echo "make report TRAIN=...      full metrics for every saved OOF file"
	@echo "make train  TRAIN=...      fit $(MODELNAME) on all data, write $(MODEL)"
	@echo "make submit TEMPLATE=...   predict and validate into $(OUT)"
	@echo "make score-file SUB=... TRUTH=...   score a submission CSV against labels"
	@echo "make test                  run the test suite"
	@echo "make all    TRAIN=... TEMPLATE=...   train, submit, validate"

setup:
	$(PY) -m pip install -e .

setup-all:
	$(PY) -m pip install -e ".[nn,notebook,dev]"

score:
	$(PY) scripts/train.py $(TRAIN) --model $(MODELNAME)

report:
	PYTHONPATH=. $(PY) scripts/report.py $(TRAIN)

score-file:
	$(PY) scripts/score.py $(SUB) --truth $(TRUTH)

train:
	$(PY) scripts/train.py $(TRAIN) --model $(MODELNAME) --out $(MODEL)

submit:
	$(PY) scripts/predict.py --model $(MODEL) --template $(TEMPLATE) --out $(OUT)
	$(PY) scripts/validate_submission.py $(OUT) --template $(TEMPLATE)

test:
	$(PY) -m pytest tests/ -q

notebook:
	IRES_TRAIN=$(TRAIN) $(PY) -m jupyterlab notebooks/01_eda.ipynb

all: train submit
