import pytest

from reserving.datasets import load_mortgage, load_raa, load_taylor_ashe


@pytest.fixture
def taylor_ashe():
    """X and y of the triangle of Taylor and Ashe, Table 1 of Mack (1993)."""
    df = load_taylor_ashe()
    return df.select("origin", "dev"), df["claims"]


@pytest.fixture
def mortgage():
    """X and y of the mortgage guarantee triangle, Table 4 of Mack (1993)."""
    df = load_mortgage()
    return df.select("origin", "dev"), df["claims"]


@pytest.fixture
def raa():
    """X and y of the RAA triangle, Table 1 of England and Verrall (2002).

    The origin periods are the accident years 1981 to 1990.
    """
    df = load_raa()
    return df.select("origin", "dev"), df["claims"]
