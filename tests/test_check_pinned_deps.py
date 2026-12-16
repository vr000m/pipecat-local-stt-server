"""``scripts/check_pinned_deps.py``: pin discovery and the exit-code contract."""

from __future__ import annotations

import tomllib

from scripts import check_pinned_deps as cpd

PYPROJECT = """
[project]
dependencies = ["websockets>=16,<17", "left-pad == 1.0"]
[project.optional-dependencies]
kyutai = ["moshi_mlx==0.3.0", "numpy>=1.26"]
moonshine = ["moonshine-voice==0.1.6"]
extra = ["pkg[ext]==2.0 ; python_version >= '3.12'"]
[dependency-groups]
dev = ["pytest>=8", {include-group = "other"}]
other = ["tool==1.2.3"]
"""


def test_find_pins_reads_exact_pins_only() -> None:
    assert cpd.find_pins(tomllib.loads(PYPROJECT)) == {
        "left-pad": "1.0",
        "moshi_mlx": "0.3.0",
        "moonshine-voice": "0.1.6",
        "pkg": "2.0",
        "tool": "1.2.3",
    }


def _run(tmp_path, monkeypatch, latest: dict[str, str]) -> tuple[int, str]:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project.optional-dependencies]\nx = ["a==1", "b==2"]\n')
    report = tmp_path / "report.md"
    monkeypatch.setattr(cpd, "latest_version", lambda name: latest[name])
    code = cpd.main(["--pyproject", str(pyproject), "--report", str(report)])
    return code, report.read_text() if report.exists() else ""


def test_exit_zero_when_current(tmp_path, monkeypatch) -> None:
    code, report = _run(tmp_path, monkeypatch, {"a": "1", "b": "2"})
    assert code == 0 and "`a`" not in report


def test_exit_10_lists_only_packages_behind(tmp_path, monkeypatch) -> None:
    code, report = _run(tmp_path, monkeypatch, {"a": "1", "b": "3"})
    assert code == cpd.EXIT_OUTDATED
    assert "| `b` | `2` | `3` |" in report and "`a`" not in report


def test_exit_1_and_no_report_when_pypi_unreachable(tmp_path, monkeypatch) -> None:
    def boom(name: str) -> str:
        raise OSError("offline")

    monkeypatch.setattr(cpd, "latest_version", boom)
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project.optional-dependencies]\nx = ["a==1"]\n')
    report = tmp_path / "report.md"
    assert cpd.main(["--pyproject", str(pyproject), "--report", str(report)]) == 1
    assert not report.exists()
