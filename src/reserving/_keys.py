"""Key columns of a triangle in long format."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

# Column names that the package uses in its output frames or internally. Key
# columns must not use them, otherwise frames would have ambiguous or duplicate
# columns. Internal helper columns start with an underscore, and all such names
# are reserved as well, see `make_keys`.
RESERVED_NAMES = frozenset(
    {
        "calendar",
        "cumulative",
        "developed",
        "expected_dev",
        "exposure",
        "f",
        "f_raw",
        "f_smooth",
        "first_dev",
        "increment",
        "incremental",
        "intercept",
        "lamb",
        "last_dev",
        "latest",
        "latest_dev",
        "link_ratio",
        "loss_ratio",
        "n_cells",
        "n_duplicates",
        "n_factors",
        "n_from_zero",
        "n_gaps",
        "n_links",
        "n_missing_factors",
        "n_negative",
        "n_null",
        "n_origins",
        "n_short_origins",
        "observed",
        "previous",
        "prior",
        "rate",
        "reserve",
        "residual",
        "se",
        "sigma",
        "sigma2",
        "slope",
        "source",
        "std",
        "std_parameter",
        "std_process",
        "ultimate",
        "value",
        "volume",
        "weight",
    }
)


@dataclass(frozen=True)
class Keys:
    """Names of the columns that identify a cell.

    A cell is identified by its group (optional), its origin period and its
    development lag. All internal functions take a `Keys` instance instead of
    separate column names.

    Parameters
    ----------
    origin : str
        Column with the origin period.
    dev : str
        Column with the development lag.
    group_by : tuple of str
        Columns that identify independent triangles. May be empty.
    """

    origin: str
    dev: str
    group_by: tuple[str, ...] = ()

    @property
    def groups(self) -> list[str]:
        """Columns identifying a triangle."""
        return list(self.group_by)

    @property
    def series(self) -> list[str]:
        """Columns identifying one origin period of one triangle."""
        return [*self.group_by, self.origin]

    @property
    def lag(self) -> list[str]:
        """Columns identifying one development lag of one triangle."""
        return [*self.group_by, self.dev]

    @property
    def cell(self) -> list[str]:
        """Columns identifying a cell."""
        return [*self.group_by, self.origin, self.dev]


def make_keys(origin: str, dev: str, group_by: str | Sequence[str] | None) -> Keys:
    """Validate column names and build a `Keys` instance."""
    if not isinstance(origin, str):
        msg = f"origin must be a column name (str), got {origin!r}."
        raise TypeError(msg)
    if not isinstance(dev, str):
        msg = f"dev must be a column name (str), got {dev!r}."
        raise TypeError(msg)
    if group_by is None:
        groups: tuple[str, ...] = ()
    elif isinstance(group_by, str):
        groups = (group_by,)
    elif isinstance(group_by, (list, tuple)) and all(
        isinstance(g, str) for g in group_by
    ):
        groups = tuple(group_by)
    else:
        # In particular no iterator: it would be empty at its second use.
        msg = (
            "group_by must be a column name (str), a list of column names or "
            f"None, got {group_by!r}."
        )
        raise TypeError(msg)

    names = [*groups, origin, dev]
    if len(set(names)) != len(names):
        msg = f"origin, dev and group_by must be different columns, got {names}."
        raise ValueError(msg)
    reserved = sorted(name for name in names if is_reserved(name))
    if reserved:
        msg = (
            f"The column names {reserved} are reserved for this package and "
            "cannot be used as origin, dev or group_by columns: it uses them in "
            "its output, and names that start with an underscore internally. "
            "Please rename them."
        )
        raise ValueError(msg)
    return Keys(origin=origin, dev=dev, group_by=groups)


def calendar_position(keys: Keys, origin_length: int) -> pl.Expr:
    """Calendar position of a cell in units of development periods.

    Cells on the same diagonal have the same position. The position is only
    defined up to a constant, which depends on the first development lag.
    """
    origin = pl.col(keys.origin).cast(pl.Int64)
    return origin * origin_length + pl.col(keys.dev).cast(pl.Int64)


def is_reserved(name: str) -> bool:
    """Whether a column name is reserved for this package."""
    return name in RESERVED_NAMES or name.startswith("_")
