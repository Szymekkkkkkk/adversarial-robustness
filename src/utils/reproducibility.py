"""Utilities for reproducible experiments.

Note:
    Exact bit-for-bit reproducibility is not guaranteed on every backend
    (especially Apple MPS). These helpers make the random-number setup
    explicit and repeatable where the backend supports it.
"""

import random

import numpy as np
import torch


DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds for Python, NumPy and PyTorch."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed musi być liczbą całkowitą.")

    if seed < 0:
        raise ValueError("seed nie może być ujemny.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Ustawienia deterministyczności dla backendu cuDNN, jeśli jest dostępny.
    # Nie wymuszamy torch.use_deterministic_algorithms(True), ponieważ część
    # operacji może nie mieć deterministycznej implementacji na każdym backendzie.
    if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int = DEFAULT_SEED) -> torch.Generator:
    """Create a seeded CPU generator, e.g. for DataLoader or random sampling."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed musi być liczbą całkowitą.")

    if seed < 0:
        raise ValueError("seed nie może być ujemny.")

    return torch.Generator(device="cpu").manual_seed(seed)
