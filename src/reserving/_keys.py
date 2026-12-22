"""Key columns of a triangle in long format."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

# Column names that the package uses in its own output frames. Key columns must
# not use them, otherwise outputs would have ambiguous or duplicate columns.
RESERVED_NAMES = frozenset(
    {
        "calendar",
        "cumulative",
        "exposure",
        "f",
        "f_raw",
        "f_smooth",
        "increment",
        "incremental",
        "latest",
        "latest_dev",
        "link_ratio",
        "n_links",
        "observed",
        "previous",
        "reserve",
        "residual",
        "se",
        "sigma",
        "source",
        "std",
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
    else:
        groups = tuple(group_by)
        if not all(isinstance(g, str) for g in groups):
            msg = f"group_by must be column names (str), got {group_by!r}."
            raise TypeError(msg)

    names = [*groups, origin, dev]
    if len(set(names)) != len(names):
        msg = f"origin, dev and group_by must be different columns, got {names}."
        raise ValueError(msg)
    reserved = sorted(RESERVED_NAMES.intersection(names))
    if reserved:
        msg = (
            f"The column names {reserved} are reserved for the output of this "
            "package and cannot be used as origin, dev or group_by columns. "
            "Please rename them."
        )
        raise ValueError(msg)
    return Keys(origin=origin, dev=dev, group_by=groups)
