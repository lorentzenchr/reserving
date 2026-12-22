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
| `pixi run build` | Build sdist and wheel into `dist/` and validate them |
| `pixi run version` | Print the package version |
| `pixi run lab` | Start JupyterLab |
| `pixi task list` | List all tasks |
| `pixi shell` | Open a shell with the default environment activated |

Extra arguments are passed on to the underlying tool, for example
`pixi run test -k mack -x` or `pixi run lint src/reserving/data`.

Before pushing, run:

```
pixi run fix
pixi run check
pixi run test
```

## Environments

| Environment | Python | Contains | Purpose |
|---|---|---|---|
| `default` | newest | tests, ruff, mypy, build tools | Day-to-day development |
| `jupyter` | newest | `default` plus JupyterLab, matplotlib, plotly | Notebooks |
| `py312-min` | 3.12 | tests, oldest supported numpy and polars | Test matrix |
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

**Update all packages to their newest versions.**

```
pixi update
pixi run check
pixi run test
```

**Support a new Python version.** Add a feature `py3XX` and an environment `py3XX`
in `pyproject.toml`, and add the environment to the test matrix in
[.github/workflows/ci.yml](.github/workflows/ci.yml).

## Continuous integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every pull request and
on every push to `main`:

- `pixi run check` on Linux.
- `pixi run test-cov` in all four test environments on Linux, and in `py315` on
  macOS and Windows.

## Release

A release is made by publishing a GitHub release. This triggers
[.github/workflows/release.yml](.github/workflows/release.yml), which tests and
builds the package and uploads it to PyPI.

The version lives in [src/reserving/\_\_about\_\_.py](src/reserving/__about__.py) and
nowhere else. Between releases, `main` carries a development version such as
`0.2.dev0`. Tags are named `v` plus the version, e.g. `v0.1.0`.

### One-time setup

Needed once, before the first release.

1. Check that the name `reserving` is free on [PyPI](https://pypi.org/project/reserving/).
2. On PyPI, go to *Your account → Publishing* and add a pending trusted publisher:

   | Field | Value |
   |---|---|
   | PyPI project name | `reserving` |
   | Owner | `lorentzenchr` |
   | Repository name | `reserving` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

3. On GitHub, go to *Settings → Environments* and create an environment named
   `pypi`. Optionally add yourself as required reviewer; every upload to PyPI then
   waits for your approval.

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
   `src/reserving/__about__.py`, then commit and push.

   ```python
   __version__ = "0.2.dev0"
   ```

   ```
   git commit -am "MNT start development of 0.2"
   git push
   ```

### If something goes wrong

- **Dry run.** To test the build in CI without publishing, start the release
  workflow manually: `gh workflow run release.yml`. It stops after the build.
- **The workflow fails before the upload**, for example because the tag does not
  match the version. Nothing was published. Delete the GitHub release and its tag,
  fix the problem on `main`, and repeat from step 6:

  ```
  gh release delete v0.1.0 --cleanup-tag
  ```

- **A broken version was uploaded.** A version number can never be uploaded to
  PyPI twice. Yank the release on PyPI and publish a fixed version, e.g. 0.1.1.
