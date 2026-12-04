"""Random-number helpers shared by all perturbators.

Every perturbator accepts an optional ``rng``. When it is omitted the legacy
global generators (``np.random`` / ``random``) are used, so old call sites keep
working; call :func:`seed_everything` first to make those reproducible.

The experiment engine never relies on global state: it derives one independent,
stable seed per (dataset, perturbation type, level, row) with
:func:`stable_seed`, so a row's perturbation does not depend on the order in
which rows are processed, on threading, or on which other variants are built.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed both global generators used by the legacy column-level API."""
    random.seed(seed)
    np.random.seed(seed)


def stable_seed(*parts) -> int:
    """Deterministic 64-bit seed from arbitrary parts (stable across processes)."""
    key = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def make_rng(*parts) -> np.random.Generator:
    return np.random.default_rng(stable_seed(*parts))


def make_pyrng(*parts) -> random.Random:
    return random.Random(stable_seed(*parts))


class _GlobalNumpy:
    """Generator-like facade over the legacy global ``np.random`` state."""

    @staticmethod
    def random() -> float:
        return float(np.random.random())

    @staticmethod
    def uniform(low: float, high: float) -> float:
        return float(np.random.uniform(low, high))

    @staticmethod
    def normal(loc: float, scale: float) -> float:
        return float(np.random.normal(loc, scale))

    @staticmethod
    def integers(low: int, high: int) -> int:
        return int(np.random.randint(low, high))

    @staticmethod
    def permutation(n: int):
        return np.random.permutation(n)


GLOBAL_NUMPY = _GlobalNumpy()


def resolve_rng(rng):
    """Return ``rng`` or the global-state facade when ``rng`` is None."""
    return rng if rng is not None else GLOBAL_NUMPY


def resolve_pyrng(rng):
    """Return a ``random.Random``-compatible object (the module itself by default)."""
    return rng if rng is not None else random


def pick(rng, seq):
    """Pick one element of ``seq`` as a plain Python object."""
    return seq[int(resolve_rng(rng).integers(0, len(seq)))]
