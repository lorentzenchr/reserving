"""Reserving methods for non-life insurance."""

from reserving import datasets
from reserving.__about__ import __version__
from reserving._bornhuetter_ferguson import BornhuetterFerguson
from reserving._chainladder import ChainLadder
from reserving._model_selection import DiagonalSplit, make_scorer
from reserving._prior import CapeCod, LossRatio
from reserving._smoothing import ExponentialDecay, WhittakerHenderson
from reserving._tail import Tail
from reserving._triangle import (
    link_ratios,
    to_cumulative,
    to_incremental,
    to_long,
    to_wide,
)
from reserving._validation import triangle_summary, validate_triangle

__all__ = [
    "BornhuetterFerguson",
    "CapeCod",
    "ChainLadder",
    "DiagonalSplit",
    "ExponentialDecay",
    "LossRatio",
    "Tail",
    "WhittakerHenderson",
    "__version__",
    "datasets",
    "link_ratios",
    "make_scorer",
    "to_cumulative",
    "to_incremental",
    "to_long",
    "to_wide",
    "triangle_summary",
    "validate_triangle",
]
