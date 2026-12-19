"""CNN baseline: a dilated residual convnet on the one-hot sequence.

This is a **measured negative result**, kept because knowing it does not work is
worth as much as the model that does. On grouped 5-fold CV by `cluster`, scored
with `ires/scoring.py` and fold-recomputed `R_hi`:

    CNN (this file)                  23.61 / 75
    NT-500M frozen embeddings        21.66 / 75   (see ridge.py)
    LightGBM on tabular features     33.08 / 75   (see gbm.py)

Measured on an RTX 5060 Ti (16 GB, sm_120), torch 2.11.0+cu128. Training all
five folds takes 53 s, so the gap is not a compute budget -- 1686 rows over
1522 independent clusters is simply far too little to learn IRES structure from
scratch. The same run on CPU takes minutes rather than seconds; nothing here
needs a GPU to reproduce.

Why it loses, specifically: the single strongest predictor in this dataset is
sequence *length* (length alone scores 29.06/75, and a 40-bin length lookup
table with no sequence information at all reaches 27.87/75). Gradient-boosted
trees exploit a sharp non-monotonic length signal directly; a convnet sees it
only through the padding mask. The length scalar is fed in explicitly below to
give the model a fair chance, and it still loses.

Sequences are **right-aligned**: the 3' end of an IRES abuts the reporter start
codon, so that end is the biologically fixed reference point, and padding goes
on the left.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data import CELLS
from ..scoring import R_LO
from ..seed import SEED

PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))

MAX_LEN = 1024          # longest training sequence is 1000 nt
BASE_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}
NOISE_BAND_WEIGHT = 0.2  # same rationale as gbm.py: |log2| <= R_LO is coin-flip label


def one_hot(sequences, max_len: int = MAX_LEN) -> np.ndarray:
    """(N, 5, max_len) float32: four bases plus a channel marking real sequence.

    Right-aligned, so position `max_len - 1` is always the 3' terminal base.
    """
    out = np.zeros((len(sequences), 5, max_len), dtype=np.float32)
    for row, seq in enumerate(sequences):
        seq = seq[-max_len:]
        offset = max_len - len(seq)
        for i, char in enumerate(seq):
            idx = BASE_INDEX.get(char)
            if idx is not None:
                out[row, idx, offset + i] = 1.0
        out[row, 4, offset:] = 1.0
    return out


def _build_net(torch, channels: int, n_out: int):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(5, channels, 15, padding=7),
                nn.BatchNorm1d(channels), nn.GELU(), nn.MaxPool1d(4),
            )
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Conv1d(channels, channels, 5, padding=2 * d, dilation=d),
                    nn.BatchNorm1d(channels), nn.GELU(), nn.Dropout(0.15),
                )
                for d in (1, 2, 4, 8, 16)
            ])
            # mean + max pooling, plus the standardised length scalar
            self.head = nn.Sequential(
                nn.Linear(2 * channels + 1, 256), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(256, n_out),
            )

        def forward(self, x, length):
            h = self.stem(x)
            for block in self.blocks:
                h = h + block(h)
            pooled = torch.cat([h.mean(-1), h.amax(-1), length], dim=-1)
            return self.head(pooled)

    return Net()


@dataclass
class CnnModel:
    """Multi-task convnet: three level heads plus three pairwise-delta heads.

    `delta_weight` weights the auxiliary delta loss. The delta heads exist for
    the same reason as in `gbm.py`: block S4 scores pairwise log2 differences,
    and three independent regressions only model those by accident.
    """

    epochs: int = 60
    batch_size: int = 64
    channels: int = 128
    lr: float = 2e-3
    delta_weight: float = 0.5
    device: str | None = None       # None -> cuda when available
    seed: int = SEED
    _state: dict = field(default_factory=dict, repr=False)

    def _torch(self):
        import torch  # imported lazily so the GBM path never needs torch
        return torch

    def _resolve_device(self, torch) -> str:
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "CnnModel":
        torch = self._torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = self._resolve_device(torch)

        seqs = X["sequence"].to_numpy()
        lengths = np.array([len(s) for s in seqs], dtype=np.float32)
        # length is standardised with *training* statistics and stored, so a
        # prediction never depends on which other rows share the benchmark file
        self._state["len_mu"] = float(lengths.mean())
        self._state["len_sd"] = float(lengths.std()) or 1.0

        xb = torch.tensor(one_hot(seqs))
        lb = torch.tensor(self._scale_length(lengths))
        targets = np.stack([np.nan_to_num(np.asarray(y[c], float)) for c in CELLS], 1)
        weights = np.stack([self._weights(np.asarray(y[c], float)) for c in CELLS], 1)
        yb = torch.tensor(targets.astype(np.float32))
        wb = torch.tensor(weights.astype(np.float32))

        net = _build_net(torch, self.channels, 6).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-2)
        steps = self.epochs * max(1, len(X) // self.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        use_amp = device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        n = len(X)
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(n)
            for i in range(0, n - self.batch_size + 1, self.batch_size):
                idx = perm[i:i + self.batch_size]
                bx, bl = xb[idx].to(device), lb[idx].to(device)
                by, bw = yb[idx].to(device), wb[idx].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = net(bx, bl)
                    level, delta = out[:, :3], out[:, 3:]
                    loss = (bw * (level - by) ** 2).sum() / bw.sum().clamp(min=1)
                    if self.delta_weight > 0:
                        true_d = torch.stack([by[:, 0] - by[:, 1],
                                              by[:, 0] - by[:, 2],
                                              by[:, 1] - by[:, 2]], dim=1)
                        # a delta is supervised only where both cells were measured
                        dw = torch.stack([bw[:, 0] * bw[:, 1],
                                          bw[:, 0] * bw[:, 2],
                                          bw[:, 1] * bw[:, 2]], dim=1)
                        loss = loss + self.delta_weight * (
                            (dw * (delta - true_d) ** 2).sum() / dw.sum().clamp(min=1)
                        )
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if sched.last_epoch < steps - 1:
                    sched.step()

        self._state["net"] = net
        self._state["device"] = device
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        torch = self._torch()
        net, device = self._state["net"], self._state["device"]
        seqs = X["sequence"].to_numpy()
        lengths = np.array([len(s) for s in seqs], dtype=np.float32)
        xb = torch.tensor(one_hot(seqs))
        lb = torch.tensor(self._scale_length(lengths))
        net.eval()
        chunks = []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=device == "cuda"):
            for i in range(0, len(X), 256):
                chunks.append(
                    net(xb[i:i + 256].to(device), lb[i:i + 256].to(device)).float().cpu().numpy()
                )
        out = np.concatenate(chunks) if chunks else np.zeros((0, 6), dtype=np.float32)
        return {cell: out[:, i].astype(float) for i, cell in enumerate(CELLS)}

    def _scale_length(self, lengths: np.ndarray) -> np.ndarray:
        scaled = (lengths - self._state["len_mu"]) / self._state["len_sd"]
        return scaled.astype(np.float32)[:, None]

    @staticmethod
    def _weights(target: np.ndarray) -> np.ndarray:
        w = np.ones(len(target), dtype=np.float32)
        w[np.isfinite(target) & (np.abs(target) <= R_LO)] = NOISE_BAND_WEIGHT
        w[~np.isfinite(target)] = 0.0      # unmeasured cell type contributes no loss
        return w
