"""One place where randomness is fixed."""
from __future__ import annotations
import os, random
import numpy as np

SEED = 20261220


def set_global_seed(seed: int = SEED) -> int:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed
