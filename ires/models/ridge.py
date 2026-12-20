"""Ridge on pretrained nucleotide-language-model embeddings.

Also a **measured negative result**. On grouped 5-fold CV by `cluster`:

    NT-500M embeddings -> RidgeCV            21.66 / 75
    NT-500M embeddings -> LightGBM           20.33 / 75
    tabular features    -> LightGBM          33.08 / 75
    tabular + NT embeddings (PCA 128)        32.02 / 75   <- concatenating HURTS

Embedding 1686 sequences takes 23 s on an RTX 5060 Ti. Adding 2560 mostly
irrelevant dimensions to 107 informative ones dilutes them on a 1686-row
dataset; a rank-level blend of the two models buys at most +0.26, which is
inside the seed-to-seed noise.

The failure is sharpest on hepatocytes: NT embeddings give S1 1.4/7 against
5.05/7 for the tabular features. That is diagnostic rather than mysterious --
essentially all of the hepa detection signal is sequence *length*, and a k-mer
language model encodes composition, not length.

Model choice: `nucleotide-transformer-500m-human-ref` is plain `EsmForMaskedLM`
with no `auto_map`, so it loads without `trust_remote_code=True`. The v2
checkpoints ship custom code that `transformers` would execute on load; avoid
those unless you have read that code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from ..data import CELLS
from ..seed import SEED

DEFAULT_MODEL = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
ALPHAS = np.logspace(-1, 4, 20)


def embed(sequences, model_name: str = DEFAULT_MODEL, batch_size: int = 8,
          device: str | None = None) -> np.ndarray:
    """Mean- and max-pooled last hidden states: (N, 2 * hidden_size).

    Downloads the checkpoint on first call (~2 GB). Requires `transformers` and
    `torch`; both are optional extras, so this import is local.
    """
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()

    seqs = list(sequences)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            enc = tok(seqs[i:i + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=tok.model_max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden = model(**enc, output_hidden_states=True).hidden_states[-1]
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            mx = hidden.masked_fill(mask == 0, -1e4).amax(1)
            chunks.append(torch.cat([mean, mx], dim=-1).float().cpu().numpy())
    return np.concatenate(chunks)


@dataclass
class RidgeEmbeddingModel:
    """One RidgeCV per cell type on cached language-model embeddings.

    Embeddings are keyed by sequence string, so the cache survives across CV
    folds and the language model runs once per dataset rather than once per
    fold.
    """

    model_name: str = DEFAULT_MODEL
    device: str | None = None
    seed: int = SEED
    cache: dict = field(default_factory=dict, repr=False)
    _fitted: dict = field(default_factory=dict, repr=False)

    def _embeddings(self, X: pd.DataFrame) -> np.ndarray:
        seqs = list(X["sequence"])
        missing = [s for s in dict.fromkeys(seqs) if s not in self.cache]
        if missing:
            vectors = embed(missing, self.model_name, device=self.device)
            self.cache.update(zip(missing, vectors))
        return np.stack([self.cache[s] for s in seqs])

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "RidgeEmbeddingModel":
        emb = self._embeddings(X)
        for cell in CELLS:
            target = np.asarray(y[cell], dtype=float)
            keep = np.isfinite(target)          # drop unmeasured rows for this cell only
            self._fitted[cell] = RidgeCV(alphas=ALPHAS).fit(emb[keep], target[keep])
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        emb = self._embeddings(X)
        return {cell: self._fitted[cell].predict(emb).astype(float) for cell in CELLS}
