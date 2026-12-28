"""Tail factors."""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from sklearn.base import BaseEstimator

from reserving._utils import is_real


class Curve(Protocol):
    """A curve that extrapolates development factors to a tail factor."""

    def tail_factor(self, dev: np.ndarray, f: np.ndarray) -> float:
        """Tail factor from the lags `dev` and their factors `f`."""
        ...


class Tail(BaseEstimator):
    """Tail factor for the development beyond the last observed lag.

    A triangle often ends before the claims are fully developed. The tail factor
    develops the last development lag to ultimate. It is treated as one
    additional development step and appears in `factors_` as the lag after the
    last one, with ``source = "tail"``.

    Parameters
    ----------
    factor : float or curve
        The tail factor, or a curve that estimates it from the development
        factors, e.g. [`ExponentialDecay`][reserving.ExponentialDecay].
    se : float or None, default=None
        Standard error of the tail factor, i.e. its estimation error. Zero
        declares the factor as known.
    sigma : float or None, default=None
        Parameter sigma of the tail step, which determines its process variance
        in the same way as for all other development steps.

    Notes
    -----
    There is no data to estimate the uncertainty of a tail factor. Following
    Mack (1999), `se` and `sigma` have to be set by judgement, for example by
    comparison with a development lag whose factor is of similar size. Without
    them, point predictions work, but standard errors are refused.

    References
    ----------
    Mack, T. (1999). The standard error of chain ladder reserve estimates:
    recursive calculation and inclusion of a tail factor. ASTIN Bulletin 29(2),
    361-366.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_mortgage
    >>> df = load_mortgage()
    >>> cl = rs.ChainLadder(tail=rs.Tail(1.05, se=0.02, sigma=71.0))
    >>> cl = cl.fit(df.select("origin", "dev"), df["claims"])
    >>> cl.factors_.select("dev", "f", "sigma", "se", "source").tail(2)
    shape: (2, 5)
    ┌─────┬──────────┬──────────┬──────────┬───────────┐
    │ dev ┆ f        ┆ sigma    ┆ se       ┆ source    │
    │ --- ┆ ---      ┆ ---      ┆ ---      ┆ ---       │
    │ i64 ┆ f64      ┆ f64      ┆ f64      ┆ str       │
    ╞═════╪══════════╪══════════╪══════════╪═══════════╡
    │ 9   ┆ 1.022683 ┆ 16.88652 ┆ 0.012229 ┆ estimated │
    │ 10  ┆ 1.05     ┆ 71.0     ┆ 0.02     ┆ tail      │
    └─────┴──────────┴──────────┴──────────┴───────────┘
    """

    def __init__(
        self,
        factor: float | Curve,
        *,
        se: float | None = None,
        sigma: float | None = None,
    ) -> None:
        self.factor = factor
        self.se = se
        self.sigma = sigma

    def _check_params(self) -> None:
        if is_real(self.factor):
            factor = float(self.factor)  # type: ignore[arg-type]
            if not (factor > 0 and math.isfinite(factor)):
                msg = (
                    f"The tail factor must be positive and finite, got {self.factor!r}."
                )
                raise ValueError(msg)
        elif isinstance(self.factor, type) or not callable(
            getattr(self.factor, "tail_factor", None)
        ):
            msg = (
                "The tail factor must be a positive number or a curve with a "
                "tail_factor method, e.g. ExponentialDecay(), got "
                f"{self.factor!r}."
            )
            raise TypeError(msg)
        for name in ("se", "sigma"):
            value = getattr(self, name)
            if value is not None and not (
                is_real(value) and float(value) >= 0 and math.isfinite(value)
            ):
                msg = (
                    f"{name} must be a non-negative finite number or None, got "
                    f"{value!r}."
                )
                raise ValueError(msg)
