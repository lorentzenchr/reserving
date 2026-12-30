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
DOCS = ROOT / "docs"
# Opening fence of an executed block: ```python exec="1" ...
BLOCK = re.compile(r'^```python exec="1"[^\n]*\n(.*?)^```$', re.DOTALL | re.MULTILINE)
SESSION = re.compile(r'^```python exec="1"[^\n]*session="([^"]*)"', re.MULTILINE)


def _pages_with_code() -> list[str]:
    """Pages of the documentation with executed code blocks."""
    return sorted(
        path.relative_to(DOCS).as_posix()
        for path in DOCS.rglob("*.md")
        if BLOCK.search(path.read_text(encoding="utf-8"))
    )


def test_readme_example_runs():
    path = ROOT / "README.md"
    if not path.exists():
        pytest.skip("The README is not part of an installed package.")
    blocks = re.findall(
        r"^```python\n(.*?)^```$",
        path.read_text(encoding="utf-8"),
        re.DOTALL | re.MULTILINE,
    )
    assert len(blocks) == 3
    namespace = {}
    for block in blocks:
        exec(compile(block, str(path), "exec"), namespace)  # noqa: S102
    assert namespace["cl"].get_params()["last_n"] == 5
    assert namespace["bf"].predict_ultimate().height == 10


def test_pages_with_code_are_found():
    if not DOCS.exists():
        pytest.skip("The documentation is not part of an installed package.")
    pages = _pages_with_code()
    assert {"index.md", "tutorial.md", "how_to/model_selection.md"} <= set(pages)


@pytest.mark.parametrize("page", _pages_with_code())
def test_code_blocks_run(page):
    """Every page runs on its own, as its blocks share one session."""
    path = DOCS / page
    text = path.read_text(encoding="utf-8")
    blocks = BLOCK.findall(text)
    assert len(blocks) > 1
    # The build runs the blocks of one session together. A second session, or
    # a block without one, would not see the variables of the other blocks.
    assert len(SESSION.findall(text)) == len(blocks)
    assert len(set(SESSION.findall(text))) == 1
    namespace = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for block in blocks:
            exec(compile(block, str(path), "exec"), namespace)  # noqa: S102
    assert output.getvalue()
