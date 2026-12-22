from packaging.version import Version

import reserving
from reserving.__about__ import __version__


def test_version():
    """The package exposes a valid PEP 440 version."""
    assert reserving.__version__ == __version__
    assert str(Version(__version__)) == __version__
