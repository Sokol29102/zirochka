"""Model: RidgeCV on ERNIE-RNA embeddings. The same shape of experiment as
`ridge.py`, with the one variable that experiment got wrong.

`ridge.py` measured `nucleotide-transformer-500m-human-ref` and recorded a loss:
21.66/75 against 33.08 for the tabular features, and -- the number that matters
more -- a rank among the actives of 0.138 / 0.257 / 0.080 against 0.160 / 0.349
/ 0.526. We read that as "a pretrained sequence model does not help here".

That conclusion overreached, and this file is the correction. NT is a **DNA**
model, trained on the human reference genome. Our sequences are RNA, and what
matters for an IRES is the shape the strand folds into, which a genome language
model has no reason to have learned. ERNIE-RNA is trained on 20.4 million
non-coding RNA sequences from RNAcentral and its pretraining is explicitly
structure-aware. Whether that changes anything is a question, not a known.

Why ERNIE-RNA rather than RNA-FM or RiNALMo:

* 86M parameters against RiNALMo's 650M. On a T4 the difference is minutes
  against tens of minutes, and nothing in our evidence suggests the larger
  model is where the answer is hiding.
* its context is 1024 tokens and our longest sequence is 1000 nt, so nothing is
  truncated. That is not a small point: `cnn.py` had to right-align and cut,
  and a truncated IRES is a different molecule.
* `multimolecule` publishes it through the ordinary `from_pretrained` API, so
  no vendored research code runs on load.

**Expect little.** On `hepa` the plain substring counts reach 0.526 and NT
reached 0.080; for this to matter ERNIE-RNA has to be better than NT by a
factor, not by a margin, and published benchmarks separate these models by
fractions of an F1 on structure tasks. The honest case for running it is not
that it will win. It is that `blend.py` measured NT's error correlation against
`gbm` at 0.66 -- genuinely different mistakes -- and a stronger model with
mistakes that different is worth more in a blend than its own total suggests.
Judge it on `blend.py`, not on the headline.

Run it where the GPU is::

    pip install multimolecule
    PYTHONPATH=. python scripts/evaluate.py data/...tsv --model ernie --out oof/ernie.npz

Then bring `oof/ernie.npz` back and let `scripts/blend.py` say whether it earns
a place. On CPU this is slow enough not to bother.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from ..data import CELLS
from ..seed import SEED

NEEDS_SEQUENCES = True

DEFAULT_MODEL = "multimolecule/ernierna"
ALPHAS = np.logspace(-1, 4, 20)

#: Embeddings keyed by sequence, shared across folds and across instances.
#: `build()` gives a discovered model no shared state, so without this the
#: language model would run five times over the same rows -- once per fold.
_CACHE: dict[str, np.ndarray] = {}


def embed(sequences, model_name: str = DEFAULT_MODEL, batch_size: int = 8,
          device: str | None = None) -> np.ndarray:
    """Mean- and max-pooled last hidden states: (N, 2 * hidden_size).

    `multimolecule` must be imported before the checkpoint is loaded: it is
    what registers these architectures with `transformers`. Its `RnaTokenizer`
    maps T to U itself, so the ACGT strings go in unchanged.
    """
    import torch
    from multimolecule import AutoModel, AutoTokenizer  # noqa: F401 - registers

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()

    seqs = list(sequences)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            enc = tok(seqs[i:i + batch_size], return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            mx = hidden.masked_fill(mask == 0, -1e4).amax(1)
            chunks.append(torch.cat([mean, mx], dim=-1).float().cpu().numpy())
    return np.concatenate(chunks)


@dataclass
class ErnieRidgeModel:
    """One RidgeCV per cell type, on cached ERNIE-RNA embeddings.

    Deliberately the same head as `ridge.py`. Two variables changed at once
    would leave us unable to say whether any difference came from the encoder
    or from the regressor, and the encoder is the whole question here.
    """

    model_name: str = DEFAULT_MODEL
    device: str | None = None
    seed: int = SEED
    _fitted: dict = field(default_factory=dict, repr=False)

    def _embeddings(self, X: pd.DataFrame) -> np.ndarray:
        seqs = list(X["sequence"])
        missing = [s for s in dict.fromkeys(seqs) if s not in _CACHE]
        if missing:
            print(f"embedding {len(missing)} sequences with {self.model_name}",
                  flush=True)
            _CACHE.update(zip(missing, embed(missing, self.model_name,
                                             device=self.device)))
        return np.stack([_CACHE[s] for s in seqs])

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "ErnieRidgeModel":
        emb = self._embeddings(X)
        for cell in CELLS:
            target = np.asarray(y[cell], dtype=float)
            keep = np.isfinite(target)      # drop unmeasured rows for this cell only
            self._fitted[cell] = RidgeCV(alphas=ALPHAS).fit(emb[keep], target[keep])
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        emb = self._embeddings(X)
        return {cell: self._fitted[cell].predict(emb).astype(float) for cell in CELLS}


MODEL = ErnieRidgeModel
