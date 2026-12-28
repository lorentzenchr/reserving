# Developer guide

Development environments and tasks are managed with [pixi](https://pixi.sh).
Everything is configured in [pyproject.toml](pyproject.toml) under `[tool.pixi.*]`;
exact package versions are pinned in `pixi.lock`.

## Setup

1. [Install pixi](https://pixi.sh/latest/installation/), version 0.87 or newer.
2. Clone the repository.
3. Run `pixi install` in the repository root.

This creates the default environment in `.pixi/envs/default` with `reserving`
installed in editable mode. There is nothing to activate: `pixi run <task>` always
uses the right environment and installs or updates it first if needed.

## Daily commands

| Command | What it does |
|---|---|
| `pixi run test` | Run the tests |
| `pixi run test-cov` | Run the tests with a coverage report |
| `pixi run fix` | Apply all automatic fixes (ruff lint fixes, then ruff format) |
| `pixi run check` | Check formatting, lint and types without changing files, as CI does |
| `pixi run docs` | Serve the documentation at <http://127.0.0.1:8000> with live reload |
| `pixi run docs-build` | Build the documentation into `site/`, fail on warnings, as CI does |
| `pixi run docs-site` | Build the site as deployed, with the versions `dev/` and `stable/` |
| `pixi run build` | Build sdist and wheel into `dist/` and validate them |
| `pixi run version` | Print the package version |
| `pixi run lab` | Start JupyterLab |
| `pixi task list` | List all tasks |
| `pixi shell` | Open a shell with the default environment activated |

Extra arguments are passed on to the underlying tool, for example
`pixi run test -k mack -x` or `pixi run lint src/reserving/tests`.

Before pushing, run:

```
pixi run fix
pixi run check
pixi run test
```

## Environments

| Environment | Python | Contains | Purpose |
|---|---|---|---|
| `default` | newest | tests, ruff, mypy, build tools, docs tools | Day-to-day development |
| `jupyter` | newest | `default` plus JupyterLab, matplotlib, plotly | Notebooks |
| `py312-min` | 3.12 | tests, oldest supported versions of all dependencies | Test matrix |
| `py313` | 3.13 | tests | Test matrix |
| `py314` | 3.14 | tests | Test matrix |
| `py315` | 3.15 | tests | Test matrix |

Select an environment with `-e`:

```
pixi run -e py312-min test
pixi list -e py312-min
```

In VS Code, select `.pixi/envs/default/bin/python` as the Python interpreter, or
`.pixi/envs/jupyter/bin/python` for notebooks.

## Code layout

| Module | Content |
|---|---|
| `_keys.py`, `_utils.py`, `_validation.py` | Names of the key columns, small polars helpers, input validation |
| `_triangle.py` | Public helper functions for long frames |
| `_factors.py` | Estimation of rates per exposure; knows nothing about chain ladder |
| `_projection.py` | Recursion for future cells and their standard errors |
| `_pattern.py`, `_smoothing.py`, `_tail.py` | The steps smooth, override and tail |
| `_base.py` | Base class of the estimators: input, stored cells, all `predict_*` methods |
| `_chainladder.py` | `ChainLadder`: parameters and `fit` |
| `_model_selection.py` | `DiagonalSplit` and `make_scorer` |

All modules are private. The public API is what `reserving/__init__.py` exports.
The reasons behind the design are in
[docs/explanation/api_design.md](docs/explanation/api_design.md). The simulation
studies behind the defaults of the smoother are in
[studies/smoothing](studies/smoothing/README.md). They are scripts to run by
hand, not part of the package or of the tests.

## Tests

Tests live in `src/reserving/tests`. `pixi run test` also runs the examples of all
docstrings and the code blocks of the documentation.

- **Published results** are compared at the precision printed in the paper, with
  `assert_rounds_to`. Misprints are documented next to the corrected value.
- **Reference values from R** are compared at full precision. The R code that
  produced them is a comment above the values, so that they can be reproduced:

  ```python
  # library(ChainLadder)
  # options(digits = 16)
  # m <- MackChainLadder(GenIns, est.sigma = "Mack")
  # m$Total.Mack.S.E
  total_mack_se = 2447094.860834667
  ```

- **Invariances** are preferred over hard-coded numbers where possible: row
  order, units of the claims, groups fitted together or separately. Some are
  property-based tests with hypothesis.
- **Every error message** that a user can trigger has a test.

## Documentation

The documentation is built with [Zensical](https://zensical.org) from the files
in `docs/` and from the docstrings. The site is configured in `zensical.toml`.
The API reference is rendered by mkdocstrings.

- Docstrings follow the numpydoc sections and are written in Markdown, with
  formulas as `$...$` and `$$...$$`. Their examples are doctests.
- The pages are grouped by what a reader wants, after
  [Diátaxis](https://diataxis.fr): `tutorial.md` to learn the package along one
  example, `how_to/` with one page per task, `explanation/` for the model, the
  evidence behind defaults and the design, and the reference, i.e. `api.md`
  and `release_notes/`. A new page has to be added to `nav` in `zensical.toml`.
- The code blocks of the pages are run when the documentation is built, and
  their output is inserted. A block starts with

  ````
  ```python exec="1" source="above" result="text" session="tutorial"
  ````

  and has to `print` what it wants to show. All blocks of a page share one
  session, named after the page, and no page relies on another one. A block
  that raises does not fail the build, its traceback ends up in the page.
  `test_docs.py` therefore runs the blocks of every page as part of the test
  suite.
- New public classes and functions have to be added to `docs/api.md`.
- Changes that users notice are listed in the release notes,
  `docs/release_notes/`, on the page of the minor version, under "Added",
  "Changed", "Deprecated", "Removed" or "Fixed".

## Dependencies

After every change described here, commit `pyproject.toml` together with
`pixi.lock`. CI fails if the lock file does not match `pyproject.toml`.

**Add or change a runtime dependency.** Edit three places in `pyproject.toml`:

1. `[project.dependencies]`: the requirement with its lower bound, e.g.
   `"scipy>=1.18.0"`. This is what users of the package get.
2. `[tool.pixi.dependencies]`: `scipy = "*"`, so that it is installed from
   conda-forge. Pixi checks it against the lower bound from step 1.
3. `[tool.pixi.feature.min.dependencies]`: `scipy = "1.18.0.*"`, so that
   `py312-min` tests the lower bound.

Then run `pixi install --all`.

**Add a development tool.** Add it to a feature, e.g.

```
pixi add --feature test hypothesis
```

**Update all packages to their newest versions.** Dependabot does not support
pixi, so this is done by hand from time to time.

```
pixi update
pixi run check
pixi run test
```

Afterwards, check that no runtime dependency is locked twice:

```
grep "pypi: https" pixi.lock
```

should only list `markdown_exec`. If it lists a wheel of e.g. scipy for one
platform, the conda package of that platform lacks its PyPI name in the mapping
that pixi uses, and pixi installs the package a second time from PyPI. This
happened for Windows builds for Python 3.15.

**Support a new Python version.** Add a feature `py3XX` and an environment `py3XX`
in `pyproject.toml`, and add the environment to the test matrix in
[.github/workflows/ci.yml](.github/workflows/ci.yml).

## Continuous integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every pull request and
on every push to `main`:

- `pixi run check` on Linux.
- `pixi run docs-build` on Linux, for pull requests only.
- `pixi run test-cov` in all four test environments on Linux, and in `py315` on
  macOS and Windows.

Four more workflows:

- [docs.yml](.github/workflows/docs.yml) builds the documentation on every push
  to `main` and deploys it to GitHub Pages, in two versions: `dev/` shows the
  state of `main`, `stable/` the latest release, built from its tag. Addresses
  without version are forwarded to `stable/`, and to `dev/` before the first
  release. See [tools/build_docs_site.py](tools/build_docs_site.py);
  `pixi run docs-site` builds the same site locally.
- [release.yml](.github/workflows/release.yml), see [Release](#release).
- [scorecard.yml](.github/workflows/scorecard.yml) runs the
  [OpenSSF Scorecard](https://scorecard.dev) weekly and on every push to `main`.
  The results are public.
- [codeql.yml](.github/workflows/codeql.yml) scans the Python code and the
  workflows with CodeQL, weekly, on every pull request and on every push to
  `main`. Findings appear under *Security → Code scanning*.

All actions are pinned by commit, with the version as comment, e.g.
`actions/checkout@3d3c42e... # v7.0.1`. Dependabot proposes updates once a
month in one pull request, see [.github/dependabot.yml](.github/dependabot.yml).

Two rulesets protect the repository, see *Settings → Rules → Rulesets*:

- `main`: the default branch cannot be deleted or force-pushed, and its history
  is linear. Use `git pull --rebase` if `main` has moved on GitHub.
- `release tags`: tags `v*` cannot be changed or deleted.

Vulnerabilities are reported in private, see [SECURITY.md](SECURITY.md).

## Release

A release is made by publishing a GitHub release. This triggers
[.github/workflows/release.yml](.github/workflows/release.yml) on the tagged
commit, with three jobs:

1. *Build distributions* checks that the tag matches the version and builds the
   sdist and the wheel.
2. *Test the wheel* installs the built wheel into a clean environment, on the
   oldest and the newest supported Python, and runs the tests of the installed
   package. Only the tests of the README and of the documentation are skipped,
   because these files are not part of the wheel.
3. *Publish to PyPI* uploads exactly these files, if the first two jobs
   succeeded.

The version lives in [src/reserving/\_\_about\_\_.py](src/reserving/__about__.py) and
nowhere else. Between releases, `main` carries a development version such as
`0.2.dev0`. Tags are named `v` plus the version, e.g. `v0.1.0`.

### One-time setup

Needed once, before the first release. Steps 1, 2 and 4 are done; they are kept
here as a record of the settings.

1. The project [reserving](https://pypi.org/project/reserving/) exists on PyPI.
   The name was reserved in 2024 with the placeholder version `0.0.dev0`.
2. On PyPI, in the settings of the project under *Publishing*, a trusted
   publisher is added:

   | Field | Value |
   |---|---|
   | PyPI project name | `reserving` |
   | Owner | `lorentzenchr` |
   | Repository name | `reserving` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

3. On GitHub, go to *Settings → Environments* and create an environment named
   `pypi`. Optionally add yourself as required reviewer; every upload to PyPI then
   waits for your approval. Without this step, GitHub creates the environment
   at the first release, without a reviewer.
4. For the documentation, go to *Settings → Pages* and set *Source* to
   "GitHub Actions". Until then, the workflow `docs.yml` fails at its deploy job.

No API token or secret is needed.

### Release steps

The example releases version 0.1.0.

1. Start from an up-to-date `main` with green CI.

   ```
   git switch main
   git pull
   ```

2. Set the release version in `src/reserving/__about__.py`:

   ```python
   __version__ = "0.1.0"
   ```

   In the release notes, [docs/release_notes/0.1.md](docs/release_notes/0.1.md),
   replace "Not released yet" under `## 0.1.0` by the date, e.g. "Released on
   2027-01-15", and check that the section is complete. Do the same in the list
   of [docs/release_notes/index.md](docs/release_notes/index.md).

3. Check, test and build locally.

   ```
   pixi run check
   pixi run test
   pixi run build
   ```

   `pixi run version` must print `0.1.0`, and `dist/` must contain
   `reserving-0.1.0.tar.gz` and `reserving-0.1.0-py3-none-any.whl`.

4. Commit and push.

   ```
   git commit -am "REL v0.1.0"
   git push
   ```

5. Wait until CI is green for this commit.

   ```
   gh run watch
   ```

6. Publish the GitHub release. This creates the tag `v0.1.0` on `main` and starts
   the release workflow.

   ```
   gh release create v0.1.0 --target main --title v0.1.0 --generate-notes
   ```

   Edit the generated notes on GitHub if needed.

7. Watch the release workflow. If the `pypi` environment has a required reviewer,
   approve the *Publish to PyPI* job on GitHub.

   ```
   gh run watch
   ```

8. Verify the upload on <https://pypi.org/project/reserving/> and install it into
   a fresh environment:

   ```
   pip install reserving==0.1.0
   python -c "import reserving; print(reserving.__version__)"
   ```

9. Start the next development cycle. Set the next development version in
   `src/reserving/__about__.py` and prepare the release notes, then commit and
   push. A new minor version gets its own page, e.g.
   `docs/release_notes/0.2.md` with the section `## 0.2.0` and "Not released
   yet", an entry in `docs/release_notes/index.md` and in `nav` of
   `zensical.toml`. A patch version gets a new section at the top of the page
   of its minor version, e.g. `## 0.1.1` in `0.1.md`.

   ```python
   __version__ = "0.2.dev0"
   ```

   ```
   git commit -am "MNT start development of 0.2"
   git push
   ```

   This push also rebuilds the documentation, which now finds the new tag:
   `stable/` becomes the documentation of version 0.1.0, and `dev/` that of
   `main`. Check <https://lorentzenchr.github.io/reserving/stable/>. To update
   the site without a commit, run `gh workflow run docs.yml`.

### If something goes wrong

- **Dry run.** To build and test the wheel in CI without publishing, start the
  release workflow manually: `gh workflow run release.yml`. It stops before the
  upload.
- **The workflow fails before the upload**, for example because the tag does not
  match the version. Nothing was published. Delete the GitHub release and its tag,
  fix the problem on `main`, and repeat from step 6:

  ```
  gh release delete v0.1.0 --cleanup-tag
  ```

- **A broken version was uploaded.** A version number can never be uploaded to
  PyPI twice. Yank the release on PyPI and publish a fixed version, e.g. 0.1.1.
