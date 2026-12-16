#!/usr/bin/env python3
"""Check what ``uv.lock`` could move to, and whether Dependabot can move it.

Two subcommands, both read-only (they work in a scratch copy of the project):

``drift``       Run ``uv lock --upgrade`` in a scratch copy and list every package whose
                locked version(s) would change. This is the weekly report: Dependabot
                cannot touch a package the kyutai lock fork holds at an older version.
                Exit 10 when something would move, 0 when not, 1 on a uv error.
``dependabot``  For each ``allow`` entry of the uv update in ``.github/dependabot.yml``, try
                the update Dependabot makes (``uv lock --upgrade-package NAME==LATEST``).
                A package locked at several versions that would fail should not be on the list:
                Dependabot reports ``dependency_file_not_resolvable`` for it. Exit 1 on any
                such failure.

``uv.lock`` has two forks (the kyutai extra conflicts with the others), so a package
locked at two versions cannot be moved to one version in a single step.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from pathlib import Path

EXIT_DRIFT = 10
_COPY = ("pyproject.toml", "uv.lock", "README.md", "LICENSE")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_versions(lock_text: str) -> dict[str, set[str]]:
    """``{package: every version the lock holds}`` (more than one per extra fork)."""
    versions: dict[str, set[str]] = {}
    for package in tomllib.loads(lock_text).get("package", []):
        if "version" in package:
            versions.setdefault(normalize(package["name"]), set()).add(package["version"])
    return versions


def allowed_dependencies(config_text: str) -> list[str]:
    """``allow`` names of the ``uv`` update entry in a dependabot.yml (no YAML library needed)."""
    entries = re.split(r"(?m)^\s*-\s+package-ecosystem:\s*", config_text)[1:]
    for entry in entries:
        if entry.split()[0].strip("\"'") == "uv":
            return [
                normalize(n) for n in re.findall(r"(?m)^\s*-\s+dependency-name:\s*(\S+)", entry)
            ]
    return []


def uv_env(environ: dict[str, str]) -> dict[str, str]:
    """The environment uv runs in: no credentials, and no sdist builds.

    Resolving a new release can otherwise run an sdist's build backend, i.e. code from PyPI,
    so any token in the environment is dropped and a build is refused (the resolve fails
    and the check reports it, rather than executing the package).
    """
    kept = {
        k: v
        for k, v in environ.items()
        if not re.search(r"TOKEN|SECRET|PASSWORD", k, re.IGNORECASE)
    }
    return {**kept, "NO_COLOR": "1", "UV_NO_PROGRESS": "1", "UV_NO_BUILD": "1"}


def run_uv(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = uv_env(dict(os.environ))
    return subprocess.run(
        ["uv", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def scratch_copy(root: Path, into: Path) -> Path:
    for name in _COPY:
        if (root / name).exists():
            shutil.copy(root / name, into / name)
    return into


def drift(root: Path) -> list[tuple[str, list[str], list[str]]]:
    """Packages whose locked versions change under ``uv lock --upgrade``."""
    with tempfile.TemporaryDirectory() as tmp:
        work = scratch_copy(root, Path(tmp))
        before = locked_versions((work / "uv.lock").read_text())
        result = run_uv(["lock", "--upgrade"], work)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        after = locked_versions((work / "uv.lock").read_text())
    changed = []
    for name in sorted(before.keys() | after.keys()):
        if before.get(name, set()) != after.get(name, set()):
            changed.append((name, sorted(before.get(name, ())), sorted(after.get(name, ()))))
    return changed


def latest_version(name: str) -> str:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as response:
        return json.load(response)["info"]["version"]


def check_updatable(root: Path, names: list[str], latest=latest_version) -> list[dict]:
    """One row per name: current, ok (the update resolves), held or FAIL.

    ``held``: locked at one version and the newest release is out of range (our own
    specifier or a parent's), so Dependabot picks an older release or none; harmless.
    ``FAIL``: locked at several versions (the kyutai fork) and the update does not resolve,
    which Dependabot reports as ``dependency_file_not_resolvable``.
    """
    locked = locked_versions((root / "uv.lock").read_text())
    rows = []
    for name in names:
        have = locked.get(name)
        if not have:
            rows.append({"name": name, "status": "FAIL", "detail": "not in uv.lock"})
            continue
        newest = latest(name)
        row = {"name": name, "locked": sorted(have), "latest": newest}
        if have == {newest}:
            rows.append({**row, "status": "current", "detail": ""})
            continue
        with tempfile.TemporaryDirectory() as tmp:
            result = run_uv(
                ["lock", "--upgrade-package", f"{name}=={newest}"], scratch_copy(root, Path(tmp))
            )
        if result.returncode == 0:
            rows.append({**row, "status": "ok", "detail": ""})
        else:
            status = "FAIL" if len(have) > 1 else "held"
            detail = (
                "locked at several versions (kyutai fork); the update does not resolve"
                if status == "FAIL"
                else "newest release is out of range"
            )
            rows.append({**row, "status": status, "detail": detail})
    return rows


def render_drift(rows: list[tuple[str, list[str], list[str]]]) -> str:
    lines = ["| Package | Locked | After `uv lock --upgrade` |", "| --- | --- | --- |"]
    lines += [
        f"| `{n}` | {', '.join(old) or '-'} | {', '.join(new) or 'removed'} |"
        for n, old, new in rows
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_drift = sub.add_parser("drift")
    p_drift.add_argument("--report", type=Path, default=Path("lock-drift-report.md"))
    p_dep = sub.add_parser("dependabot")
    p_dep.add_argument("--config", type=Path, default=Path(".github/dependabot.yml"))
    for p in (p_drift, p_dep):
        p.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    if args.command == "drift":
        try:
            rows = drift(args.root)
        except RuntimeError as exc:
            print(f"uv lock --upgrade failed: {exc}", file=sys.stderr)
            return 1
        for name, old, new in rows:
            print(f"{name}: {', '.join(old)} -> {', '.join(new)}")
        args.report.write_text(render_drift(rows))
        return EXIT_DRIFT if rows else 0

    names = allowed_dependencies(args.config.read_text())
    if not names:
        print(f"no uv allow list found in {args.config}", file=sys.stderr)
        return 1
    try:
        rows = check_updatable(args.root, names)
    except Exception as exc:  # noqa: BLE001 - network or uv missing: say so, do not guess
        print(f"cannot check the allow list: {exc!r}", file=sys.stderr)
        return 1
    for row in rows:
        have = ",".join(row.get("locked", []))
        print(
            f"{row['status']:7} {row['name']} ({have} -> {row.get('latest', '?')}) {row['detail']}"
        )
    failed = [r["name"] for r in rows if r["status"] == "FAIL"]
    if failed:
        print(
            f"\nDependabot cannot update: {', '.join(failed)}. Remove them from `allow`.",
            file=sys.stderr,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
