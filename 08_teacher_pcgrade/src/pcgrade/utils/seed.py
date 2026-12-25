"""Deterministic runs: one call at the top of every script."""
from __future__ import annotations

import os
import random

import numpy as np


def set_determinism(seed: int = 0, num_threads: int | None = None) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        if num_threads:
            torch.set_num_threads(num_threads)
    except ImportError:
        pass
