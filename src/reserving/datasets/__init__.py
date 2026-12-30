"""Reference triangles from the literature."""

from reserving.datasets._loaders import (
    load_mortgage,
    load_raa,
    load_taylor_ashe,
    load_wuthrich_merz,
)

__all__ = ["load_mortgage", "load_raa", "load_taylor_ashe", "load_wuthrich_merz"]
