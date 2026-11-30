"""
SmartCompta AI — Random Seed Management
Provides reproducible randomness throughout the generation pipeline.
"""

import random
import numpy as np
from faker import Faker
from typing import Generator


_SEED: int = 42
_rng: random.Random = random.Random(_SEED)
_np_rng: np.random.Generator = np.random.default_rng(_SEED)
_faker: Faker = None


def set_seed(seed: int) -> None:
    """Configure the global random seed for all generators."""
    global _SEED, _rng, _np_rng, _faker
    _SEED = seed
    _rng = random.Random(seed)
    _np_rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)
    _faker = Faker(["fr_FR"])
    _faker.seed_instance(seed)


def get_seed() -> int:
    return _SEED


def get_rng() -> random.Random:
    return _rng


def get_np_rng() -> np.random.Generator:
    return _np_rng


def get_faker() -> Faker:
    global _faker
    if _faker is None:
        _faker = Faker(["fr_FR"])
        _faker.seed_instance(_SEED)
    return _faker


# Initialise with default seed on import
set_seed(_SEED)
