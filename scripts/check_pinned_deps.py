#!/usr/bin/env python3
"""Report exact (``==``) pins in pyproject.toml that PyPI has moved past.

Dependabot's ``lockfile-only`` strategy cannot move an exact pin, so
``moshi_mlx`` and ``moonshine-voice`` (a model pin) would otherwise never
surface a new release. Run weekly by ``.github/workflows/pinned-deps.yml``.

Usage: ``check_pinned_deps.py [--pyproject PATH] [--report PATH]``. Writes a
Markdown report to ``--report`` and exits 10 when a pin is behind, 0 when all
are current, 1 when PyPI could not be queried (never report a guess).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

_PIN = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*==\s*([^\s;,]+)")

EXIT_OUTDATED = 10


def find_pins(pyproject: dict) -> dict[str, str]:
    """``{name: pinned version}`` for every ``==`` requirement in the project."""
    requirements: list[str] = list(pyproject.get("project", {}).get("dependencies", []))
    for extra in pyproject.get("project", {}).get("optional-dependencies", {}).values():
        requirements.extend(extra)
    for group in pyproject.get("dependency-groups", {}).values():
        requirements.extend(item for item in group if isinstance(item, str))
    pins: dict[str, str] = {}
    for requirement in requirements:
        match = _PIN.match(requirement)
        if match:
            pins[match.group(1)] = match.group(2)
    return pins


def latest_version(name: str) -> str:
    """The latest non-yanked, non-prerelease version PyPI serves for ``name``."""
    url = f"https://pypi.org/pypi/{name}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)["info"]["version"]


def render(rows: list[tuple[str, str, str]]) -> str:
    lines = ["| Package | Pinned | Latest on PyPI |", "| --- | --- | --- |"]
    lines += [f"| `{name}` | `{pinned}` | `{latest}` |" for name, pinned, latest in rows]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--report", type=Path, default=Path("pinned-deps-report.md"))
    args = parser.parse_args(argv)

    pins = find_pins(tomllib.loads(args.pyproject.read_text()))
    behind: list[tuple[str, str, str]] = []
    for name, pinned in sorted(pins.items()):
        try:
            latest = latest_version(name)
        except Exception as exc:  # noqa: BLE001 - network, JSON shape, 404: say so, don't guess
            print(f"cannot read the latest version of {name}: {exc!r}", file=sys.stderr)
            return 1
        print(f"{name}: pinned {pinned}, latest {latest}")
        if latest != pinned:
            behind.append((name, pinned, latest))
    args.report.write_text(render(behind))
    return EXIT_OUTDATED if behind else 0


if __name__ == "__main__":
    raise SystemExit(main())
