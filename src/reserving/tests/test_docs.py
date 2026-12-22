"""Run the code of the documentation.

The documentation build runs the same code and shows its output. This test
makes sure that it also runs in all test environments.
"""

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
# Opening fence of an executed block: ```python exec="1" ...
BLOCK = re.compile(r'^```python exec="1"[^\n]*\n(.*?)^```$', re.DOTALL | re.MULTILINE)


def test_readme_example_runs():
    path = ROOT / "README.md"
    if not path.exists():
        pytest.skip("The README is not part of an installed package.")
    blocks = re.findall(
        r"^```python\n(.*?)^```$",
        path.read_text(encoding="utf-8"),
        re.DOTALL | re.MULTILINE,
    )
    assert len(blocks) == 2
    namespace = {}
    for block in blocks:
        exec(compile(block, str(path), "exec"), namespace)  # noqa: S102
    assert namespace["cl"].get_params()["last_n"] == 5


@pytest.mark.parametrize("page", ["index.md", "user_guide.md"])
def test_code_blocks_run(page):
    path = ROOT / "docs" / page
    if not path.exists():
        pytest.skip("The documentation is not part of an installed package.")
    blocks = BLOCK.findall(path.read_text(encoding="utf-8"))
    assert len(blocks) > 1
    namespace = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for block in blocks:
            exec(compile(block, str(path), "exec"), namespace)  # noqa: S102
    assert output.getvalue()
