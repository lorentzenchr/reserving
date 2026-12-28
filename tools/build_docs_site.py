"""Build the documentation site with a development and a stable version.

The site that is deployed to GitHub Pages has this layout:

    dev/        documentation of the working tree, i.e. of the branch main
    stable/     documentation of the latest release, built from its tag
    index.html  forwards to stable/, or to dev/ before the first release
    404.html    forwards addresses without version, e.g. /tutorial/, likewise

The stable version is built from a checkout of the latest release tag
(`v<major>.<minor>.<patch>`) with the environment locked in that tag, so it
does not change with later commits. Zensical has no versioning of its own yet.

Run it with `pixi run docs-site`. Try a stable version before the first
release with `pixi run docs-site --stable-ref HEAD`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "zensical.toml"
RELEASE_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")

FORWARD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>reserving</title>
{refresh}<script>
// Addresses without a version are forwarded to the default version.
var base = {base!r}, version = {version!r};
var rest = location.pathname.slice(base.length);
if (location.pathname.indexOf(base) !== 0 || /^(dev|stable)(\\/|$)/.test(rest)) {{
  rest = null;  // an unknown page of a version: stay on this page
}}
if (rest !== null) {{
  location.replace(base + version + "/" + rest + location.search + location.hash);
}}
</script>
</head>
<body>
<p>The documentation of reserving is at <a href="{base}{version}/">{base}{version}/</a>.</p>
</body>
</html>
"""


def run(*command: str, cwd: Path) -> str:
    """Run a command, fail loudly, and return its standard output."""
    result = subprocess.run(
        command, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE
    )
    return result.stdout


def latest_release_tag() -> str | None:
    """The tag of the highest released version, or None before the first release."""
    tags = run("git", "tag", "--list", "v*", cwd=ROOT).split()
    versions = {
        tuple(int(part) for part in match.groups()): tag
        for tag in tags
        if (match := RELEASE_TAG.match(tag))
    }
    return versions[max(versions)] if versions else None


def site_url(source: Path) -> str:
    """The address of the site as configured, with a trailing slash."""
    match = re.search(
        r'^site_url = "([^"]+)"$', (source / CONFIG).read_text(), re.MULTILINE
    )
    if match is None:
        msg = f"{source / CONFIG} has no line with site_url."
        raise SystemExit(msg)
    return match.group(1).rstrip("/") + "/"


def build_version(source: Path, name: str, label: str, target: Path) -> None:
    """Build the documentation of the checkout `source` into `target`.

    The configuration of the checkout is used with two changes: the address of
    the site gets the folder of the version, and the title says which version
    it is.
    """
    text = (source / CONFIG).read_text()
    replacements = {
        r'^site_url = "[^"]+"$': f'site_url = "{site_url(source)}{name}/"',
        r'^site_name = "[^"]+"$': f'site_name = "reserving {label}"',
    }
    for pattern, line in replacements.items():
        text, count = re.subn(pattern, line, text, count=1, flags=re.MULTILINE)
        if count != 1:
            msg = f"{source / CONFIG} has no line that matches {pattern}."
            raise SystemExit(msg)
    # The configuration has to be next to the original: its paths are relative.
    config = source / f"zensical.{name}.toml"
    config.write_text(text)
    try:
        # The environment of the checkout, as locked there.
        run(
            *("pixi", "run", "--manifest-path", str(source / "pyproject.toml")),
            *("zensical", "build", "--config-file", config.name),
            *("--clean", "--strict"),
            cwd=source,
        )
    finally:
        config.unlink()
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(source / "site", target)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "site",
        help="folder of the site, replaced if it exists (default: site)",
    )
    parser.add_argument(
        "--stable-ref",
        help="git reference of the stable version (default: the latest release tag)",
    )
    args = parser.parse_args()
    stable_ref = args.stable_ref or latest_release_tag()
    output = args.output.resolve()

    with tempfile.TemporaryDirectory() as scratch:
        staging = Path(scratch) / "site"
        staging.mkdir()
        build_version(ROOT, "dev", "(development version)", staging / "dev")
        default = "dev"
        if stable_ref is not None:
            checkout = Path(scratch) / "stable"
            run(
                "git",
                "worktree",
                "add",
                "--detach",
                str(checkout),
                stable_ref,
                cwd=ROOT,
            )
            try:
                label = (
                    stable_ref.removeprefix("v")
                    if args.stable_ref is None
                    else (f"({stable_ref})")
                )
                build_version(checkout, "stable", label, staging / "stable")
            finally:
                run("git", "worktree", "remove", "--force", str(checkout), cwd=ROOT)
            default = "stable"

        base = "/" + site_url(ROOT).split("/", 3)[3]  # e.g. /reserving/
        refresh = f'<meta http-equiv="refresh" content="0; url={base}{default}/">\n'
        (staging / "index.html").write_text(
            FORWARD.format(base=base, version=default, refresh=refresh)
        )
        (staging / "404.html").write_text(
            FORWARD.format(base=base, version=default, refresh="")
        )
        # GitHub Pages must not treat the site as a Jekyll project.
        (staging / ".nojekyll").touch()
        shutil.rmtree(output, ignore_errors=True)
        shutil.move(staging, output)
    print(
        f"Built {output} with the versions dev"
        + (" and stable." if default == "stable" else ".")
    )


if __name__ == "__main__":
    main()
