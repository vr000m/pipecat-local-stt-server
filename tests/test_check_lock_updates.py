"""``scripts/check_lock_updates.py``: lock parsing, allow-list parsing and the two checks.

``uv`` is faked (``run_uv``), so these run without network or a real resolver.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from scripts import check_lock_updates as clu

LOCK = """
version = 1
[[package]]
name = "mlx"
version = "0.26.5"
[[package]]
name = "mlx"
version = "0.32.5"
[[package]]
name = "Mlx_Audio"
version = "0.6.12"
[[package]]
name = "websockets"
version = "16.1.1"
[[package]]
name = "ruff"
version = "0.17.7"
"""

CONFIG = """
version: 2
updates:
  - package-ecosystem: uv
    allow:
      - dependency-name: mlx
      - dependency-name: Mlx_Audio
    groups:
      g:
        patterns: [mlx]
  - package-ecosystem: github-actions
    allow:
      - dependency-name: not-a-python-package
"""


def _project(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "uv.lock").write_text(LOCK)
    return tmp_path


def _uv_result(code: int, err: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["uv"], code, "", err)


def test_uv_env_drops_credentials_and_refuses_builds() -> None:
    env = clu.uv_env(
        {
            "PATH": "/bin",
            "GH_TOKEN": "a",
            "GITHUB_TOKEN": "b",
            "ACTIONS_RUNTIME_TOKEN": "c",
            "My_Secret": "d",
        }
    )
    assert env["PATH"] == "/bin" and env["UV_NO_BUILD"] == "1"
    assert not {"GH_TOKEN", "GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "My_Secret"} & env.keys()


def test_normalize_and_locked_versions_keep_every_fork() -> None:
    assert clu.normalize("Mlx_Audio.x") == "mlx-audio-x"
    assert clu.locked_versions(LOCK) == {
        "mlx": {"0.26.5", "0.32.5"},
        "mlx-audio": {"0.6.12"},
        "websockets": {"16.1.1"},
        "ruff": {"0.17.7"},
    }


def test_allowed_dependencies_reads_only_the_uv_entry() -> None:
    assert clu.allowed_dependencies(CONFIG) == ["mlx", "mlx-audio"]
    assert clu.allowed_dependencies("updates:\n  - package-ecosystem: npm\n") == []


def test_check_updatable_statuses(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)
    latest = {"mlx": "0.32.5", "mlx-audio": "0.6.12", "websockets": "17.4", "ruff": "0.17.8"}
    failing = {"mlx", "websockets"}

    def fake_uv(args, cwd):
        name = args[-1].split("==")[0]
        assert args[:2] == ["lock", "--upgrade-package"] and cwd != root
        return _uv_result(1, "boom\nunsatisfiable") if name in failing else _uv_result(0)

    monkeypatch.setattr(clu, "run_uv", fake_uv)
    rows = {r["name"]: r["status"] for r in clu.check_updatable(root, list(latest), latest.get)}
    assert rows == {
        "mlx": "FAIL",  # two locked versions, update does not resolve
        "mlx-audio": "current",
        "websockets": "held",  # one locked version, newest is out of range
        "ruff": "ok",
    }
    assert clu.check_updatable(root, ["missing"], latest.get)[0]["status"] == "FAIL"


def test_dependabot_exit_code(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)
    config = tmp_path / "dependabot.yml"
    config.write_text(CONFIG)
    monkeypatch.setattr(clu, "latest_version", lambda name: "9.9")
    monkeypatch.setattr(clu, "run_uv", lambda args, cwd: _uv_result(1, "unsatisfiable"))
    assert clu.main(["dependabot", "--root", str(root), "--config", str(config)]) == 1
    monkeypatch.setattr(clu, "run_uv", lambda args, cwd: _uv_result(0))
    assert clu.main(["dependabot", "--root", str(root), "--config", str(config)]) == 0


def test_drift_lists_changed_packages_and_never_touches_the_repo(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)

    def fake_uv(args, cwd):
        assert args == ["lock", "--upgrade"]
        (cwd / "uv.lock").write_text(LOCK.replace('"16.1.1"', '"16.2.0"'))
        return _uv_result(0)

    monkeypatch.setattr(clu, "run_uv", fake_uv)
    report = tmp_path / "report.md"
    assert clu.main(["drift", "--root", str(root), "--report", str(report)]) == clu.EXIT_DRIFT
    assert "| `websockets` | 16.1.1 | 16.2.0 |" in report.read_text()
    assert (root / "uv.lock").read_text() == LOCK


def test_drift_exit_codes_for_no_change_and_uv_error(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path)
    report = tmp_path / "report.md"
    monkeypatch.setattr(clu, "run_uv", lambda args, cwd: _uv_result(0))
    assert clu.main(["drift", "--root", str(root), "--report", str(report)]) == 0
    monkeypatch.setattr(clu, "run_uv", lambda args, cwd: _uv_result(2, "no network"))
    assert clu.main(["drift", "--root", str(root), "--report", str(report)]) == 1
