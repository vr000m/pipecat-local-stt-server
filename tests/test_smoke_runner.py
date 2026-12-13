"""Stubbed tests for ``scripts/smoke.py`` (plan Phase 3, Decisions 7-9).

Every step goes through the ``smoke.run_command`` seam, which these tests
monkeypatch; no real smoke script, installer or ``launchctl`` is ever run.
Where a real process is needed (the ``--agents`` step) it is a stub executable
on a PATH led by a stub dir, with a temp ``HOME``; the fixture asserts the stub
``launchctl`` resolves first and pops ``CI`` unless a test sets it.

Assumptions (contract is silent): the table prints one line per step holding
the step name and its outcome word; ``--agents`` discovers plists under
``_smoke_lib.agents_home()``, which the fixtures patch to the temp home
(``HOME`` alone does not move it, and production code has no override, so no
test reads the developer's real ``~/Library/LaunchAgents``);
commands whose argv[0] is not a stubbed tool (launchctl/id/uv/say/afconvert/
lsof) are faked as success in the ``--agents`` test, so only the stubbed tools
ever run for real.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE = REPO_ROOT / "scripts" / "smoke.py"
RENDERER = REPO_ROOT / "scripts" / "render_stt_plist.py"
SPARE = "pipecat.stt-server.smoke"


def _load():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("smoke_runner_under_test", SMOKE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["smoke_runner_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(REPO_ROOT / "scripts"))


@pytest.fixture(scope="module")
def smoke():
    return _load()


def _exe(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _cp(rc=0, out="", err=""):
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr=err)


def _row(out: str, name: str) -> str:
    for line in out.splitlines():
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", line):
            return line
    raise AssertionError(f"no table row for {name!r} in:\n{out}")


def _outcome(line: str) -> str:
    for word in ("PASS", "FAIL", "SKIPPED"):
        if word in line:
            return word
    raise AssertionError(f"no outcome in {line!r}")


@pytest.fixture
def seam(smoke, monkeypatch, tmp_path):
    """Hermetic main(): temp HOME, CI unset, run_command recorded + faked."""
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(smoke._smoke_lib, "agents_home", lambda: home)
    monkeypatch.delenv("CI", raising=False)
    # The launchd step's budget reads `launchctl list` (the snapshot's label
    # set): a stub that lists no job, so no real launchctl ever runs.
    stub = tmp_path / "seam-bin"
    stub.mkdir()
    _exe(stub / "launchctl", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", f"{stub}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    calls: list[tuple[list[str], dict | None]] = []
    behaviour = {"default": _cp(0), "by_script": {}}

    def fake(cmd, timeout, env=None, **kw):
        calls.append((list(cmd), dict(env) if env is not None else None))
        joined = " ".join(str(c) for c in cmd)
        for needle, what in behaviour["by_script"].items():
            if needle in joined:
                if isinstance(what, BaseException):
                    raise what
                return what
        return behaviour["default"]

    monkeypatch.setattr(smoke, "run_command", fake)
    fake.calls = calls
    fake.behaviour = behaviour
    fake.home = home
    return fake


def _launchd_calls(seam):
    return [(c, e) for c, e in seam.calls if any("smoke_launchd" in str(a) for a in c)]


# --------------------------------------------------------------------------- #
# Renderer + exit code
# --------------------------------------------------------------------------- #


def test_import_has_no_side_effects(smoke):
    assert (smoke.PASS, smoke.FAIL, smoke.SKIPPED) == ("PASS", "FAIL", "SKIPPED")


def test_table_renders_every_step_with_reason(smoke):
    results = [
        smoke.StepResult("supervised", smoke.PASS),
        smoke.StepResult("peercred", smoke.FAIL, "exit 3"),
        smoke.StepResult("launchd", smoke.SKIPPED, "not requested"),
        smoke.StepResult("agents", smoke.SKIPPED, "no installed agents"),
    ]
    out = smoke.render_table(results)
    for r in results:
        line = _row(out, r.name)
        assert r.outcome in line
        if r.detail:
            assert r.detail in out
    assert "exit 3" in out and "not requested" in out and "no installed agents" in out


@pytest.mark.parametrize(
    "outcomes,want",
    [
        (["PASS", "PASS"], 0),
        (["PASS", "SKIPPED"], 0),
        (["SKIPPED", "SKIPPED"], 0),
        (["PASS", "FAIL"], 1),
        (["FAIL", "SKIPPED"], 1),
        ([], 0),
    ],
)
def test_exit_code_rule(smoke, outcomes, want):
    results = [smoke.StepResult(f"s{i}", o) for i, o in enumerate(outcomes)]
    assert smoke.exit_code(results) == want


# --------------------------------------------------------------------------- #
# run_step outcomes (Decision 8)
# --------------------------------------------------------------------------- #


def test_run_step_not_requested_is_skipped_and_never_runs(smoke, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("run_command must not be called")

    monkeypatch.setattr(smoke, "run_command", boom)
    r = smoke.run_step("launchd", ["x"], 5, requested=False)
    assert r.outcome == smoke.SKIPPED and "not requested" in r.detail
    assert smoke.exit_code([r]) == 0


def test_run_step_precondition_absent_is_skipped(smoke, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("run_command must not be called")

    monkeypatch.setattr(smoke, "run_command", boom)
    r = smoke.run_step("launchd", ["x"], 5, skip_reason="CI is set")
    assert r.outcome == smoke.SKIPPED and "CI is set" in r.detail
    assert smoke.exit_code([r]) == 0


def test_run_step_zero_exit_passes(smoke, monkeypatch):
    monkeypatch.setattr(smoke, "run_command", lambda *a, **k: _cp(0))
    r = smoke.run_step("peercred", ["x"], 5)
    assert r.outcome == smoke.PASS
    assert smoke.exit_code([r]) == 0


def test_run_step_nonzero_exit_fails(smoke, monkeypatch):
    # Also the "guard refused" case: the harness exits non-zero.
    monkeypatch.setattr(smoke, "run_command", lambda *a, **k: _cp(2, err="refused"))
    r = smoke.run_step("launchd", ["x"], 5)
    assert r.outcome == smoke.FAIL
    assert smoke.exit_code([r]) == 1


def test_run_step_crash_fails(smoke, monkeypatch):
    def crash(*a, **k):
        raise OSError("no such interpreter")

    monkeypatch.setattr(smoke, "run_command", crash)
    r = smoke.run_step("peercred", ["x"], 5)
    assert r.outcome == smoke.FAIL and r.detail
    assert smoke.exit_code([r]) == 1


def test_run_step_timeout_fails_and_says_so(smoke, monkeypatch):
    def slow(cmd, timeout, env=None, **k):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(smoke, "run_command", slow)
    r = smoke.run_step("supervised", ["x"], 5)
    assert r.outcome == smoke.FAIL
    assert "timeout" in r.detail.lower() or "timed out" in r.detail.lower()
    assert smoke.exit_code([r]) == 1


# --------------------------------------------------------------------------- #
# main(): step set, order, launchd gating
# --------------------------------------------------------------------------- #


def test_main_default_steps_pass_exit_zero_and_launchd_not_built(smoke, seam, capsys):
    rc = smoke.main([])
    out = capsys.readouterr().out
    assert rc == 0
    for name in ("supervised", "peercred", "token-file"):
        assert _outcome(_row(out, name)) == "PASS"
    assert _outcome(_row(out, "launchd")) == "SKIPPED"
    assert _outcome(_row(out, "agents")) == "SKIPPED"
    # Not requested: not even built (no command, no label env).
    assert _launchd_calls(seam) == []
    assert not any(e and "PIPECAT_STT_LABEL" in e for _, e in seam.calls)
    # Order.
    lines = [ln for ln in out.splitlines()]
    idx = [
        next(i for i, ln in enumerate(lines) if n in ln)
        for n in ("supervised", "peercred", "token-file")
    ]
    assert idx == sorted(idx)


def test_main_python_steps_use_sys_executable_never_uv_run(smoke, seam):
    smoke.main([])
    for cmd, _ in seam.calls:
        assert cmd[0] != "uv", cmd
        if "uv" in cmd:
            assert "--no-sync" in cmd, cmd


def test_main_launchd_targets_harness_with_spare_labels(smoke, seam, monkeypatch, capsys):
    monkeypatch.setattr(smoke.sys, "platform", "darwin")
    rc = smoke.main(["--launchd"])
    out = capsys.readouterr().out
    assert rc == 0
    calls = _launchd_calls(seam)
    assert len(calls) == 1
    cmd, env = calls[0]
    assert cmd[0] == sys.executable
    assert any(str(a).endswith("scripts/smoke_launchd.py") for a in cmd)
    assert env is not None
    assert env["PIPECAT_STT_LABEL"] == SPARE
    assert env["KODA_STT_LABEL"] == SPARE
    assert _outcome(_row(out, "launchd")) == "PASS"


def test_main_launchd_guard_refused_is_fail_exit_one(smoke, seam, monkeypatch, capsys):
    monkeypatch.setattr(smoke.sys, "platform", "darwin")
    seam.behaviour["by_script"]["smoke_launchd"] = _cp(2, err="guard: refused")
    rc = smoke.main(["--launchd"])
    out = capsys.readouterr().out
    assert rc == 1
    assert _outcome(_row(out, "launchd")) == "FAIL"


def test_main_launchd_crash_and_timeout_are_fail(smoke, seam, monkeypatch, capsys):
    monkeypatch.setattr(smoke.sys, "platform", "darwin")
    for exc in (OSError("boom"), subprocess.TimeoutExpired(["x"], 1)):
        seam.behaviour["by_script"]["smoke_launchd"] = exc
        rc = smoke.main(["--launchd"])
        out = capsys.readouterr().out
        assert rc == 1
        assert _outcome(_row(out, "launchd")) == "FAIL"


def test_main_launchd_skipped_off_darwin(smoke, seam, monkeypatch, capsys):
    monkeypatch.setattr(smoke.sys, "platform", "linux")
    rc = smoke.main(["--launchd"])
    out = capsys.readouterr().out
    assert rc == 0
    assert _outcome(_row(out, "launchd")) == "SKIPPED"
    assert _launchd_calls(seam) == []


def test_main_launchd_skipped_when_ci_set(smoke, seam, monkeypatch, capsys):
    monkeypatch.setattr(smoke.sys, "platform", "darwin")
    monkeypatch.setenv("CI", "true")
    rc = smoke.main(["--launchd"])
    out = capsys.readouterr().out
    assert rc == 0
    assert _outcome(_row(out, "launchd")) == "SKIPPED"
    assert _launchd_calls(seam) == []


@pytest.mark.parametrize("step", ["supervised", "peercred"])
def test_main_failing_step_fails_whole_run(smoke, seam, capsys, step):
    seam.behaviour["by_script"][f"smoke_{step}"] = _cp(1)
    rc = smoke.main([])
    out = capsys.readouterr().out
    assert rc == 1
    assert _outcome(_row(out, step)) == "FAIL"


# --------------------------------------------------------------------------- #
# --agents: read-only under stubbed launchctl / id / uv
# --------------------------------------------------------------------------- #

STUBBED_TOOLS = {"launchctl", "id", "uv", "say", "afconvert", "lsof"}
FORBIDDEN = ("bootout", "bootstrap", "kickstart", "install_stt_agent", "installer")


def _render_plist(home: Path, label: str, *, port=None, socket_path=None, backend="mlx"):
    dst = home / "Library" / "LaunchAgents" / f"{label}.plist"
    dst.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(REPO_ROOT),
        "PIPECAT_STT_LABEL": label,
        "PYTHON": sys.executable,
        "REPO_ROOT": str(REPO_ROOT),
        "BACKEND": backend,
        "MODEL": "test/model",
        "HOME": str(home),
        "LOG_DIR": str(home / "Library" / "Logs"),
        "PLIST_DST": str(dst),
        "SOCKET_PATH": str(socket_path) if socket_path else "",
        "HOST": "" if socket_path else "127.0.0.1",
        "PORT": "" if socket_path else str(port),
        "AUTH_TOKEN_FILE": "",
    }
    res = subprocess.run(
        [sys.executable, str(RENDERER)], capture_output=True, text=True, timeout=60, env=env
    )
    assert res.returncode == 0, res.stderr
    return dst


def _stub_env(tmp_path: Path, monkeypatch, *, with_say: bool = True):
    stub = tmp_path / "stubbin"
    stub.mkdir()
    log = tmp_path / "argv.log"
    for name in ("launchctl", "id", "uv", "lsof") + (("say", "afconvert") if with_say else ()):
        _exe(
            stub / name,
            f"#!/usr/bin/env bash\nprintf '{name} %s\\n' \"$*\" >> {log}\n"
            + ('if [[ "$1" == "-u" ]]; then echo 501; fi\n' if name == "id" else "")
            + (
                'if [[ "$1" == "print" ]]; then printf "state = running\\n\\truns = 7\\n\\tpid = 4242\\n"; fi\n'
                if name == "launchctl"
                else ""
            )
            + (
                'out=""; prev=""; for a in "$@"; do [[ "$prev" == "-o" ]] && out="$a"; prev="$a"; last="$a"; done; '
                + ('[[ -n "$out" ]] && : > "$out"\n' if name == "say" else ': > "$last"\n')
                if name in ("say", "afconvert")
                else ""
            )
            + "exit 0\n",
        )
    # PATH is the stub dir only when say must be absent, else stub first.
    path = str(stub) if not with_say else f"{stub}:{os.environ.get('PATH', '/usr/bin:/bin')}"
    monkeypatch.setenv("PATH", path)
    assert shutil.which("launchctl") == str(stub / "launchctl")
    assert shutil.which("uv") == str(stub / "uv")
    if not with_say:
        assert shutil.which("say") is None
    return log


@pytest.fixture
def agents_env(smoke, monkeypatch, tmp_path):
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(smoke._smoke_lib, "agents_home", lambda: home)
    monkeypatch.delenv("CI", raising=False)
    log = _stub_env(tmp_path, monkeypatch)
    ran: list[list[str]] = []
    real = subprocess.run

    def seam_run(cmd, timeout, env=None, **kw):
        ran.append([str(c) for c in cmd])
        if Path(str(cmd[0])).name in STUBBED_TOOLS:
            return real(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return _cp(0)  # smoke scripts / interpreter decodes: faked

    monkeypatch.setattr(smoke, "run_command", seam_run)
    return home, log, ran, tmp_path


def _argv(log: Path) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


def test_agents_skipped_when_none_installed(smoke, agents_env, capsys):
    _, log, ran, _ = agents_env
    rc = smoke.main(["--agents"])
    out = capsys.readouterr().out
    assert rc == 0
    assert _outcome(_row(out, "agents")) == "SKIPPED"
    assert not any(ln.startswith("say ") for ln in _argv(log))


def test_agents_read_only_with_tcp_and_socket_plists(smoke, agents_env, monkeypatch, capsys):
    # The plists are read for real (read_stt_plist.load, in-process, once each);
    # only the decode child is faked (it verifies the connection itself). The
    # stubbed launchd reports pid 4242 and runs 7, so each plist gets exactly
    # one decode at the endpoint it records, carrying that identity, and the
    # row is PASS. The only launchctl calls are read-only prints: one before
    # and one after each decode; nothing mutating.
    home, log, _ran, tmp_path = agents_env
    _render_plist(home, "pipecat.stt-server", port=9565)
    _render_plist(home, "pipecat.stt-server.parakeet", port=9765, backend="parakeet")
    sock = tmp_path / "s.sock"
    _render_plist(home, "pipecat.stt-server.sock", socket_path=sock)
    ran: list[list[str]] = []
    decodes: list[list[str]] = []
    loads: list[str] = []
    real = subprocess.run
    real_load = smoke.read_stt_plist.load
    monkeypatch.setattr(smoke.read_stt_plist, "load", lambda p: loads.append(p) or real_load(p))

    def seam_run(cmd, timeout, env=None, **kw):
        cmd = [str(c) for c in cmd]
        ran.append(cmd)
        if Path(cmd[0]).name in STUBBED_TOOLS:
            return real(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        assert "--_decode" in cmd, cmd  # the only other child this step may start
        decodes.append(cmd)
        return _cp(0)

    monkeypatch.setattr(smoke, "run_command", seam_run)
    row = smoke.agents_step(True)
    capsys.readouterr()
    assert row.outcome == "PASS", row
    assert sorted(loads) == sorted(str(p) for p in smoke.agent_plists())  # one read each

    def flag(cmd, name):
        return cmd[cmd.index(name) + 1] if name in cmd else ""

    got = sorted((flag(d, "--socket-path"), flag(d, "--host"), flag(d, "--port")) for d in decodes)
    assert got == sorted(
        [("", "127.0.0.1", "9565"), ("", "127.0.0.1", "9765"), (str(sock), "", "")]
    )
    assert all((flag(d, "--pid"), flag(d, "--runs")) == ("4242", "7") for d in decodes)
    lines = _argv(log)
    assert any(ln.startswith("say ") for ln in lines), "the clip was never generated"
    assert any(ln.startswith("afconvert ") for ln in lines)
    launchctl = [ln for ln in lines if ln.split()[0] == "launchctl"]
    assert sorted(ln.split()[-1].rsplit("/", 1)[-1] for ln in launchctl) == sorted(
        ["pipecat.stt-server", "pipecat.stt-server.parakeet", "pipecat.stt-server.sock"] * 2
    )
    assert all(ln.split()[1] == "print" for ln in launchctl), launchctl
    assert not [ln for ln in lines if ln.split()[0] == "uv"], lines
    for cmd in ran:
        assert not any(w in " ".join(cmd) for w in FORBIDDEN), cmd
        assert Path(cmd[0]).name not in ("launchctl", "uv"), cmd


# --agents: the launchd identity before the decode x the decode child's answer
# (it verifies the server end of its own connection; DECODE_REFUSED = nothing
# sent) x a FRESH identity read after it -> decoded? and the row. Only a
# running job with a readable pid and runs is decoded; only an unchanged
# (loaded, pid, runs) after a passing decode is a PASS.
def _smoke_lib_unknown():
    return _load()._smoke_lib.UNKNOWN  # the one sentinel, not a copy


_IDENT = {
    "unreadable": None,
    "unloaded": (False, None, None),
    "no-pid": (True, None, "3"),
    "no-runs": (True, "4242", None),
    # launchd_identity's own answer for a running job with no `runs =` line
    # (squat_check's one reader): refused like None.
    "unknown-runs": (True, "4242", _smoke_lib_unknown()),
    "running": (True, "4242", "7"),
}
_AFTER = {
    "same": (True, "4242", "7"),
    "restarted-same-pid": (True, "4242", "8"),
    "new-pid": (True, "5151", "8"),
    "unloaded": (False, None, None),
    "unreadable": None,
}
_CHILD = {"pass": 0, "refused": 3, "fail": 1}


@pytest.mark.parametrize("transport", ["tcp", "unix"])
@pytest.mark.parametrize("after", list(_AFTER))
@pytest.mark.parametrize("child", list(_CHILD))
@pytest.mark.parametrize("ident", list(_IDENT))
def test_agents_identity_gate_state_space(
    smoke, agents_env, monkeypatch, capsys, ident, child, after, transport
):
    home, _log, _ran, tmp_path = agents_env
    if transport == "tcp":
        _render_plist(home, "pipecat.stt-server", port=9565)
    else:
        _render_plist(home, "pipecat.stt-server", socket_path=tmp_path / "s.sock")
    reads = {"n": 0}

    def identity(label, *a, **k):
        reads["n"] += 1
        return _IDENT[ident] if reads["n"] == 1 else _AFTER[after]

    monkeypatch.setattr(smoke._smoke_lib, "launchd_identity", identity)
    decodes: list[list[str]] = []

    def seam_run(cmd, timeout, env=None, **kw):
        cmd = [str(c) for c in cmd]
        if "--_decode" in cmd:
            decodes.append(cmd)
            return _cp(_CHILD[child], err="refused: x" if child == "refused" else "")
        return _cp(0)

    monkeypatch.setattr(smoke, "run_command", seam_run)
    row = smoke.agents_step(True)
    capsys.readouterr()
    ours = ident == "running"
    assert (len(decodes) == 1) == ours, (row, decodes)
    if ident == "unloaded":  # an installed leftover: SKIPPED, nothing read or sent
        assert row.outcome == "SKIPPED" and "not loaded in launchd" in row.detail, row
        assert reads["n"] == 1
        return
    if not ours:
        assert "no token sent" in row.detail and row.outcome == "FAIL", row
        assert reads["n"] == 1
        return
    d = decodes[0]
    assert (d[d.index("--pid") + 1], d[d.index("--runs") + 1]) == ("4242", "7")
    want = "PASS" if child == "pass" and after == "same" else "FAIL"
    assert row.outcome == want, row
    assert ("no token sent" in row.detail) == (child == "refused"), row
    assert reads["n"] == (2 if child == "pass" else 1)  # the PASS needs a fresh read


# job_identity's input space: a not-loaded answer is agents_step's SKIPPED
# rule alone, so job_identity refuses it (a caller's bug, the step's crash
# FAIL) instead of a second, contradictory verdict; every other answer maps
# to the identity or that agent's FAIL reason.
@pytest.mark.parametrize("state", list(_IDENT))
def test_job_identity_has_no_not_loaded_verdict(smoke, state):
    answer = _IDENT[state]
    if state == "unloaded":
        with pytest.raises(ValueError, match="SKIPPED by agents_step"):
            smoke.job_identity(answer)
        return
    ident, why = smoke.job_identity(answer)
    assert (ident is not None) == (state == "running")
    assert bool(why) == (state != "running")


# --agents per-agent launchd state x {that agent alone, alongside a running
# agent that decodes} -> that agent's outcome, the step's outcome and the
# runner's exit code. Only a NOT LOADED job (a readable answer, loaded False)
# is SKIPPED; an unreadable answer is "cannot tell" and FAILs. Nothing is sent
# (no decode, and the plist is not even read) for a not-loaded job, and no
# decode starts for an unreadable one. The step: FAIL on any FAIL, else PASS on
# any PASS, else SKIPPED; only FAIL gives exit 1.
_AGENT_STATE = {
    # state: (launchd_identity's first answer, that agent's outcome)
    "decodes": ((True, "4242", "7"), "PASS"),
    "no-pid": ((True, None, "3"), "FAIL"),
    "no-runs": ((True, "4242", _smoke_lib_unknown()), "FAIL"),
    "not-loaded": ((False, None, None), "SKIPPED"),
    "unreadable": (None, "FAIL"),
}
_RUNNING = (True, "4242", "7")


def _step_outcome(outcomes: list[str]) -> str:
    if "FAIL" in outcomes:
        return "FAIL"
    return "PASS" if "PASS" in outcomes else "SKIPPED"


@pytest.mark.parametrize("mix", ["one", "mixed"])
@pytest.mark.parametrize("state", list(_AGENT_STATE))
def test_agents_not_loaded_is_skipped_state_space(
    smoke, agents_env, monkeypatch, capsys, state, mix
):
    home, _log, _ran, _tmp = agents_env
    case, other = "pipecat.stt-server.case", "pipecat.stt-server.other"
    _render_plist(home, case, port=9565)
    if mix == "mixed":
        _render_plist(home, other, port=9765)
    first_answer, want = _AGENT_STATE[state]
    reads: dict[str, int] = {}

    def identity(label, *a, **k):
        reads[label] = reads.get(label, 0) + 1
        if label == case and reads[label] == 1:
            return first_answer
        return _RUNNING  # the fresh read after a decode: unchanged

    monkeypatch.setattr(smoke._smoke_lib, "launchd_identity", identity)
    loads: list[str] = []
    real_load = smoke.read_stt_plist.load
    monkeypatch.setattr(smoke.read_stt_plist, "load", lambda p: loads.append(p) or real_load(p))
    decoded: list[str] = []

    def seam_run(cmd, timeout, env=None, **kw):
        cmd = [str(c) for c in cmd]
        if "--_decode" in cmd:
            decoded.append(cmd[cmd.index("--label") + 1])
        return _cp(0)  # every other step and child: PASS

    monkeypatch.setattr(smoke, "run_command", seam_run)
    rc = smoke.main(["--agents"])
    out = capsys.readouterr().out
    row = _row(out, "agents")
    per_agent = dict(re.findall(r"(pipecat\.stt-server\.\w+): (PASS|FAIL|SKIPPED)\b", row))
    assert per_agent[case] == want, row
    outcomes = [want] + (["PASS"] if mix == "mixed" else [])
    if mix == "mixed":
        assert per_agent[other] == "PASS", row
    step = _step_outcome(outcomes)
    assert _outcome(row.split()[1]) == step, row
    assert rc == (1 if step == "FAIL" else 0), out
    assert (case in decoded) == (want == "PASS"), decoded
    if state == "not-loaded":
        assert "not loaded in launchd" in row and "servers run by another app" in row
        assert not any(Path(p).name == f"{case}.plist" for p in loads), loads
        assert reads[case] == 1
    if state == "unreadable":
        assert "cannot read its launchd state" in row and "no token sent" in row


# The not-loaded check comes before the plist and token-file read, but it does
# not move a loaded (or unreadable) agent's token-file refusal: that is still
# its FAIL, nothing sent. A not-loaded agent's bad token file is never read.
@pytest.mark.parametrize(
    ("answer", "want"),
    [((True, "4242", "7"), "FAIL"), (None, "FAIL"), ((False, None, None), "SKIPPED")],
)
def test_agents_token_refusal_order(smoke, agents_env, monkeypatch, capsys, answer, want):
    import plistlib

    home, _log, _ran, tmp_path = agents_env
    args = [sys.executable, "-m", "stt_server", "serve", "--host", "127.0.0.1", "--port", "9565"]
    args += ["--auth-token-file", str(tmp_path / "missing-token")]
    (home / "Library" / "LaunchAgents" / "pipecat.stt-server.plist").write_bytes(
        plistlib.dumps({"Label": "pipecat.stt-server", "ProgramArguments": args})
    )
    monkeypatch.setattr(smoke._smoke_lib, "launchd_identity", lambda *a, **k: answer)
    decodes: list = []

    def seam_run(cmd, timeout, env=None, **kw):
        if "--_decode" in [str(c) for c in cmd]:
            decodes.append(cmd)
        return _cp(0)

    monkeypatch.setattr(smoke, "run_command", seam_run)
    row = smoke.agents_step(True)
    capsys.readouterr()
    assert row.outcome == want, row
    assert not decodes
    assert ("token file is refused" in row.detail) == (want == "FAIL"), row


# The token is resolved from the plist the way the server resolves it
# (--auth-token-file, else PIPECAT_STT_AUTH_TOKEN, else KODA_STT_AUTH_TOKEN, a
# blank value counting as unset) and reaches the decode child only on stdin.
# The tokens are distinctive, so the argv check cannot match a random temp
# directory name (one holding "pc" made this flaky).
@pytest.mark.parametrize(
    ("file_token", "env", "want"),
    [
        (None, {}, None),
        ("from-file-s3cret", {}, "from-file-s3cret"),
        (None, {"PIPECAT_STT_AUTH_TOKEN": "pc-s3cret"}, "pc-s3cret"),
        (None, {"KODA_STT_AUTH_TOKEN": "koda-s3cret"}, "koda-s3cret"),
        (
            None,
            {"PIPECAT_STT_AUTH_TOKEN": "pc-s3cret", "KODA_STT_AUTH_TOKEN": "koda-s3cret"},
            "pc-s3cret",
        ),
        (
            None,
            {"PIPECAT_STT_AUTH_TOKEN": "  ", "KODA_STT_AUTH_TOKEN": " koda-s3cret "},
            "koda-s3cret",
        ),
        ("from-file-s3cret", {"PIPECAT_STT_AUTH_TOKEN": "pc-s3cret"}, "from-file-s3cret"),
    ],
)
def test_agents_token_resolution_and_stdin_only(
    smoke, agents_env, monkeypatch, capsys, file_token, env, want
):
    import plistlib

    home, _log, _ran, tmp_path = agents_env
    args = [sys.executable, "-m", "stt_server", "serve", "--host", "127.0.0.1", "--port", "9565"]
    if file_token is not None:
        tok_dir = tmp_path / "tokdir"
        tok_dir.mkdir(mode=0o700)
        tok = tok_dir / "tok"
        tok.write_text(file_token + "\n")
        tok.chmod(0o600)  # the server's token-file policy
        args += ["--auth-token-file", str(tok)]
    plist = {"Label": "pipecat.stt-server", "ProgramArguments": args}
    if env:
        plist["EnvironmentVariables"] = env
    (home / "Library" / "LaunchAgents" / "pipecat.stt-server.plist").write_bytes(
        plistlib.dumps(plist)
    )
    monkeypatch.setattr(smoke._smoke_lib, "launchd_identity", lambda *a, **k: (True, "1", "1"))
    seen = []

    def seam_run(cmd, timeout, env=None, **kw):
        if "--_decode" in [str(c) for c in cmd]:
            seen.append(([str(c) for c in cmd], kw.get("input"), env))
        return _cp(0)

    monkeypatch.setattr(smoke, "run_command", seam_run)
    row = smoke.agents_step(True)
    capsys.readouterr()
    assert row.outcome == "PASS", row
    (cmd, given, child_env) = seen[0]
    assert given == (want.encode() if want else None)
    for secret in ("from-file-s3cret", "pc-s3cret", "koda-s3cret"):
        assert not any(secret in a for a in cmd), cmd
        assert child_env is None or secret not in " ".join(child_env.values())
    assert "--auth-token-file" not in cmd


def test_agents_skipped_when_say_absent(smoke, monkeypatch, tmp_path, capsys):
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(smoke._smoke_lib, "agents_home", lambda: home)
    monkeypatch.delenv("CI", raising=False)
    _render_plist(home, "pipecat.stt-server", port=9565)
    log = _stub_env(tmp_path, monkeypatch, with_say=False)
    monkeypatch.setattr(smoke, "run_command", lambda cmd, timeout, env=None, **k: _cp(0))
    rc = smoke.main(["--agents"])
    out = capsys.readouterr().out
    assert rc == 0
    assert _outcome(_row(out, "agents")) == "SKIPPED"
    assert "say" in _row(out, "agents").lower()
    assert not any(w in ln for ln in _argv(log) for w in FORBIDDEN)


# --------------------------------------------------------------------------
# run_command: a timed-out or interrupted child gets to run its own teardown
# --------------------------------------------------------------------------

_TRAPS_TERM = """
import signal, sys, time
def bye(*_):
    open(sys.argv[1], "w").write("teardown ran")
    sys.exit(1)
signal.signal(signal.SIGTERM, bye)
print("ready", flush=True)
time.sleep(60)
"""


def test_run_command_timeout_lets_child_tear_down(smoke, tmp_path):
    # subprocess.run(timeout=) SIGKILLs the child, so a harness's finally never ran.
    marker = tmp_path / "marker"
    with pytest.raises(subprocess.TimeoutExpired):
        smoke.run_command([sys.executable, "-c", _TRAPS_TERM, str(marker)], 2)
    assert marker.read_text() == "teardown ran"


def test_run_command_kills_child_that_ignores_sigterm(smoke, monkeypatch):
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", 1.0)
    body = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    start = __import__("time").monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        smoke.run_command([sys.executable, "-c", body], 1)
    assert __import__("time").monotonic() - start < 20


# One step lifecycle (``_smoke_lib.run_owned``) over its whole state space:
# leader behaviour x trigger x a grandchild holding the pipes in the group. In
# every cell the runner signals (``os.kill`` / ``os.killpg``) a step pid only
# while that step is still unreaped, so the signal cannot reach a reused pid or
# process group; the grandchild never outlives the step; and the outcome is the
# step's result, TimeoutExpired, or KeyboardInterrupt for a signal.
_LIFECYCLE_LEADER = """
import signal, subprocess, sys, time
marker, mode, gc = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
if gc:
    child = subprocess.Popen(["sleep", "60"])  # inherits the pipes and the group
    open(marker + ".gc", "w").write(str(child.pid))
def bye(*_):
    open(marker, "w").write("teardown ran")
    sys.exit(1)
for s in (signal.SIGINT, signal.SIGTERM):
    signal.signal(s, bye if mode == "trap" else signal.SIG_IGN)
open(marker + ".ready", "w").write("")
if mode == "exit":
    sys.exit(0)
time.sleep(60)
"""


@pytest.mark.parametrize(
    ("mode", "trigger", "gc", "want"),
    [
        ("exit", "none", False, "result"),
        ("exit", "none", True, "result"),
        ("trap", "timeout", False, "timeout"),
        ("trap", "timeout", True, "timeout"),
        ("ignore", "timeout", True, "timeout"),
        ("trap", "sigint", True, "interrupt"),
        ("trap", "sigterm", False, "interrupt"),
        ("trap", "sigterm-default", False, "interrupt"),
        ("ignore", "sigint", True, "interrupt"),
        ("ignore", "sigint+sigint", False, "interrupt"),
        ("ignore", "timeout+sigint", False, "interrupt"),
    ],
)
def test_step_lifecycle_state_space(smoke, monkeypatch, tmp_path, mode, trigger, gc, want):
    lib = smoke._smoke_lib
    grace = 1.5
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", grace)
    spawned: dict[int, subprocess.Popen] = {}
    real_popen, real_kill, real_killpg = subprocess.Popen, os.kill, os.killpg
    violations: list[str] = []

    class Recorded(real_popen):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            spawned[self.pid] = self

    def owned(what, pid):
        proc = spawned.get(abs(pid))
        if proc is not None and proc.returncode is not None:
            violations.append(f"{what}({pid}) after the step was reaped")

    def kill(pid, sig):
        owned("kill", pid)
        return real_kill(pid, sig)

    def killpg(pgid, sig):
        owned("killpg", pgid)
        return real_killpg(pgid, sig)

    monkeypatch.setattr(lib.subprocess, "Popen", Recorded)
    monkeypatch.setattr(lib.os, "kill", kill)
    monkeypatch.setattr(lib.os, "killpg", killpg)
    marker = tmp_path / "marker"
    sigs = {
        "sigint": [signal.SIGINT],
        "sigterm": [signal.SIGTERM],
        "sigterm-default": [signal.SIGTERM],
        "sigint+sigint": [signal.SIGINT, signal.SIGINT],
        "timeout+sigint": [signal.SIGINT],
    }.get(trigger, [])
    delay = 1.8 if trigger == "timeout+sigint" else 0.3  # after the 1 s timeout fired

    def fire():
        _wait_for(Path(f"{marker}.ready"))
        time.sleep(delay)
        for sig in sigs:
            real_kill(os.getpid(), sig)
            time.sleep(0.3)

    timeout = 1.0 if trigger.startswith("timeout") else 30.0
    cmd = [sys.executable, "-c", _LIFECYCLE_LEADER, str(marker), mode, "1" if gc else "0"]
    t = threading.Thread(target=fire)
    ctx = smoke._term_as_interrupt() if trigger == "sigterm" else contextlib.nullcontext()
    start = time.monotonic()
    got = None
    with ctx:
        t.start()
        try:
            got = ("result", smoke.run_command(cmd, timeout))
        except subprocess.TimeoutExpired:
            got = ("timeout", None)
        except KeyboardInterrupt:
            got = ("interrupt", None)
        finally:
            t.join()
    elapsed = time.monotonic() - start
    assert got[0] == want, got
    assert violations == []
    assert all(p.returncode is not None for p in spawned.values()), "a step was left unreaped"
    if want == "result":
        assert got[1].returncode == 0
    if mode == "trap" and want != "result":
        assert marker.read_text() == "teardown ran"
    if mode == "ignore" and want != "result":
        assert elapsed >= grace, "a second signal or the timeout cut the grace short"
    if gc:
        gpid = int(Path(f"{marker}.gc").read_text())
        deadline = time.monotonic() + 10
        while True:
            try:
                real_kill(gpid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, f"grandchild {gpid} outlived the step"
            time.sleep(0.1)
    assert elapsed < 20


def test_owned_group_refuses_to_signal_after_the_reap(smoke):
    group = smoke._smoke_lib.OwnedGroup([sys.executable, "-c", "pass"])
    while not group.exited():
        time.sleep(0.05)
    group.kill_group()  # leader exited but unreaped: still ours
    group.reap()
    with pytest.raises(RuntimeError):
        group.kill_group()
    with pytest.raises(RuntimeError):
        group.signal_leader(signal.SIGTERM)


_TRAPS_INT = """
import signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
open(sys.argv[1] + ".ready", "w").write("")
try:
    time.sleep(60)
except KeyboardInterrupt:
    open(sys.argv[1], "w").write("teardown ran")
    sys.exit(1)
"""


def _wait_for(path: Path, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.05)


def test_direct_sigterm_to_runner_reaches_the_active_step(smoke, monkeypatch, tmp_path):
    # A SIGTERM sent to the runner itself (not via the terminal's group) must
    # reach the step, which then runs its own teardown, before the runner exits.
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", 15.0)
    marker = tmp_path / "marker"

    def fire():
        _wait_for(Path(f"{marker}.ready"))
        os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=fire)
    with smoke._term_as_interrupt():
        t.start()
        with pytest.raises(KeyboardInterrupt):
            smoke.run_command([sys.executable, "-c", _TRAPS_INT, str(marker)], 60)
    t.join()
    assert marker.read_text() == "teardown ran"


def test_direct_sigint_to_runner_reaches_the_active_step(smoke, monkeypatch, tmp_path):
    # The step runs in its own session, so only a forwarded signal can reach it.
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", 15.0)
    marker = tmp_path / "marker"

    def fire():
        _wait_for(Path(f"{marker}.ready"))
        os.kill(os.getpid(), signal.SIGINT)

    t = threading.Thread(target=fire)
    t.start()
    with pytest.raises(KeyboardInterrupt):
        smoke.run_command([sys.executable, "-c", _TRAPS_INT, str(marker)], 60)
    t.join()
    assert marker.read_text() == "teardown ran"


_LEAVES_A_GRANDCHILD = """
import signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen(["sleep", "60"])
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(60)
"""


def test_stopped_step_leaves_no_process_behind(smoke, monkeypatch, tmp_path):
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", 1.0)
    pidfile = tmp_path / "grandchild"
    with pytest.raises(subprocess.TimeoutExpired):
        smoke.run_command([sys.executable, "-c", _LEAVES_A_GRANDCHILD, str(pidfile)], 3)
    gpid = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError(f"grandchild {gpid} outlived the stopped step")


def test_token_check_sigterm_removes_server_and_token_dir(smoke, monkeypatch, tmp_path):
    # The runner's timeout SIGTERMs the token-file child; the child must stop its
    # server and remove its token directory, not die with both left behind.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    real_popen = subprocess.Popen
    started = []

    def popen(argv, *a, **k):
        if "stt_server" in [str(x) for x in argv]:
            # A "server" that never listens, so the child sits in its wait loop.
            proc = real_popen(["sleep", "60"], stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
            started.append(proc)
            return proc
        return real_popen(argv, *a, **k)

    monkeypatch.setattr(smoke.subprocess, "Popen", popen)
    hit_default = []
    old = signal.signal(signal.SIGTERM, lambda *_: hit_default.append(1))

    def fire():
        deadline = time.monotonic() + 30
        while not started and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=fire)
    t.start()
    try:
        with pytest.raises(SystemExit):
            smoke._token_check()
    finally:
        t.join()
        signal.signal(signal.SIGTERM, old)
        for proc in started:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert not hit_default, "_token_check installed no SIGTERM handler"
    assert started and started[0].returncode is not None, "server left running"
    assert not list(home.glob("stt-smoke-token.*")), "token directory left behind"


# smoke_peercred.py's answer (exit, stdout) -> the peercred row: every cell.
@pytest.mark.parametrize(
    ("rc", "out", "want"),
    [
        (0, "=== summary ===\n  same-uid multi-connection: PASS\n", "PASS"),
        (0, "  skipped: needs a second local uid reachable via passwordless sudo\n", "SKIPPED"),
        (0, "skipped: peer-cred smoke needs macOS/Linux, not win32\n", "SKIPPED"),
        (1, "skipped: peer-cred smoke needs macOS/Linux, not win32\n", "FAIL"),
        (1, "  skipped: needs a second local uid reachable via passwordless sudo\n", "FAIL"),
        (1, "", "FAIL"),
    ],
)
def test_peercred_outcome_state_space(smoke, monkeypatch, rc, out, want):
    monkeypatch.setattr(smoke, "run_command", lambda *a, **k: _cp(rc, out=out))
    assert smoke.peercred_step().outcome == want


# CI value x platform -> launchd skip: CI present with ANY value (empty too) skips.
@pytest.mark.parametrize("platform", ["darwin", "linux"])
@pytest.mark.parametrize("ci", [None, "", "0", "false", "1", "true"])
def test_launchd_skip_state_space(smoke, platform, ci):
    import _smoke_lib

    env = {} if ci is None else {"CI": ci}
    skips = _smoke_lib.launchd_skip_reason(env, platform) is not None
    assert skips == (platform != "darwin" or ci is not None)


# The agents home is the account home, full stop: no environment variable, HOME
# included, moves it, whatever launchctl is on PATH. Tests move it only by
# patching _smoke_lib.agents_home (in-process) or through
# tests/_with_agents_home.py (a subprocess); production code has no override.
@pytest.mark.parametrize("path", ["stub", "system", "none"])
def test_agents_home_has_no_environment_override(smoke, monkeypatch, tmp_path, path):
    import _smoke_lib

    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    _exe(stub / "launchctl", "#!/bin/sh\nexit 0\n")
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    paths = {"stub": f"{stub}:/usr/bin:/bin", "system": "/usr/bin:/bin", "none": str(empty)}
    monkeypatch.setenv("PATH", paths[path])
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PIPECAT_STT_SMOKE_TEST_AGENTS_HOME", str(tmp_path))
    assert _smoke_lib.agents_home() == _smoke_lib.account_home() != tmp_path
    for script in ("_smoke_lib.py", "smoke.py", "smoke_launchd.py"):
        assert "SMOKE_TEST_AGENTS_HOME" not in (REPO_ROOT / "scripts" / script).read_text()


def test_launchd_env_sets_both_spare_labels(smoke):
    env = smoke.launchd_env({"PATH": "/usr/bin"})
    assert env["PIPECAT_STT_LABEL"] == env["KODA_STT_LABEL"] == SPARE


def test_runner_and_harness_share_spare_label_and_preconditions(smoke):
    import _smoke_lib

    assert smoke.SPARE_LABEL == _smoke_lib.SPARE_LABEL == SPARE
    assert _smoke_lib.launchd_skip_reason({}, "linux")
    assert _smoke_lib.launchd_skip_reason({"CI": "1"}, "darwin")
    assert _smoke_lib.launchd_skip_reason({}, "darwin") is None


def test_main_turns_sigterm_into_an_interrupt_while_steps_run(smoke, seam, monkeypatch, capsys):
    seen = []

    def fake_build(agents, launchd):
        seen.append(signal.getsignal(signal.SIGTERM))
        return [smoke.StepResult("supervised", smoke.PASS)]

    monkeypatch.setattr(smoke, "build_and_run", fake_build)
    before = signal.getsignal(signal.SIGTERM)
    assert smoke.main([]) == 0
    capsys.readouterr()
    assert seen and seen[0] not in (signal.SIG_DFL, signal.SIG_IGN, None, before)
    with pytest.raises(KeyboardInterrupt):
        seen[0](signal.SIGTERM, None)
    assert signal.getsignal(signal.SIGTERM) == before


# --------------------------------------------------------------------------
# Decision 8 for every step: a crash or an interrupt is a FAIL row, the table
# still prints, and an interrupt starts no further step.
# --------------------------------------------------------------------------

_STEP_FNS = {
    "supervised": "supervised_step",
    "peercred": "peercred_step",
    "token-file": "token_file_step",
    "agents": "agents_step",
    "launchd": "launchd_step",
}


def _stub_steps(smoke, monkeypatch, failing: str, exc: BaseException) -> list[str]:
    ran: list[str] = []
    for name, attr in _STEP_FNS.items():

        def step(*_a, _name=name):
            ran.append(_name)
            if _name == failing:
                raise exc
            return smoke.StepResult(_name, smoke.PASS)

        monkeypatch.setattr(smoke, attr, step)
    return ran


@pytest.mark.parametrize("failing", list(_STEP_FNS))
def test_step_crash_is_a_fail_row_and_the_run_continues(smoke, seam, monkeypatch, capsys, failing):
    ran = _stub_steps(smoke, monkeypatch, failing, OSError("boom"))
    rc = smoke.main(["--agents", "--launchd"])
    out = capsys.readouterr().out
    assert rc == 1
    assert ran == list(_STEP_FNS)
    for name in _STEP_FNS:
        want = "FAIL" if name == failing else "PASS"
        assert _outcome(_row(out, name)) == want
    assert "crashed: OSError: boom" in _row(out, failing)


def test_agents_step_crash_is_a_fail_row(smoke, seam, monkeypatch, capsys):
    # The reported path: agents_step itself raising (here: plist discovery).
    def boom():
        raise PermissionError("LaunchAgents unreadable")

    monkeypatch.setattr(smoke, "agent_plists", boom)
    rc = smoke.main(["--agents"])
    out = capsys.readouterr().out
    assert rc == 1
    assert _outcome(_row(out, "agents")) == "FAIL"
    assert "PermissionError" in _row(out, "agents")
    assert _outcome(_row(out, "launchd")) == "SKIPPED"


@pytest.mark.parametrize("failing", list(_STEP_FNS))
def test_interrupt_stops_the_run_and_still_prints_the_table(
    smoke, seam, monkeypatch, capsys, failing
):
    ran = _stub_steps(smoke, monkeypatch, failing, KeyboardInterrupt())
    rc = smoke.main(["--agents", "--launchd"])
    out = capsys.readouterr().out
    assert rc == 1
    names = list(_STEP_FNS)
    k = names.index(failing)
    assert ran == names[: k + 1], "no step may start after an interrupt"
    assert _outcome(_row(out, failing)) == "FAIL" and "interrupted" in _row(out, failing)
    for name in names[:k]:
        assert _outcome(_row(out, name)) == "PASS"
    for name in names[k + 1 :]:
        assert _outcome(_row(out, name)) == "SKIPPED"


def test_smoke_uses_the_one_hold_helper(smoke):
    # One hold helper (_smoke_lib.held_signals) for smoke.py and run_owned.
    assert not hasattr(smoke, "_signals_held")
    assert "_smoke_lib.held_signals()" in Path(smoke.__file__).read_text()


# _smoke_lib.held_signals, the whole state space: hold (main thread) or no hold
# (another thread) x reraise x a signal arrives in the block or not x nested
# (an inner held_signals(reraise) inside the outer one, the signal arriving in
# the inner block) -> KeyboardInterrupt raised?, what the block's `got` holds,
# whether the process's own handler saw it, and the handlers restored after.
# Nested: the inner block holds the signal and restores the outer hold, so the
# outer `got` never sees it; only the INNER reraise can raise it.
@pytest.mark.parametrize("hold", [True, False])
@pytest.mark.parametrize("reraise", [False, True])
@pytest.mark.parametrize("sig", [None, signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("nested", [None, False, True])  # None: flat; else the inner reraise
def test_held_signals_state_space(smoke, hold, reraise, sig, nested):
    lib = smoke._smoke_lib
    seen: list[int] = []

    def record(signum, _frame):
        seen.append(signum)

    before = {s: signal.signal(s, record) for s in (signal.SIGINT, signal.SIGTERM)}
    installed = {s: signal.getsignal(s) for s in before}
    outcome: dict = {}

    def fire():
        if sig is not None:
            os.kill(os.getpid(), sig)
            time.sleep(0.2)  # the main thread runs the handler in the block

    def body():
        try:
            with lib.held_signals(reraise=reraise) as (got, _old):
                outcome["got"] = got
                if nested is None:
                    fire()
                else:
                    with lib.held_signals(reraise=nested) as (inner, _o):
                        outcome["inner"] = inner
                        fire()
                    outcome["outer_after_inner"] = signal.getsignal(signal.SIGINT)
        except KeyboardInterrupt:
            outcome["raised"] = True

    try:
        if hold:
            body()
        else:
            t = threading.Thread(target=body)
            t.start()
            t.join()
            time.sleep(0.2)  # the main thread's handler runs for an unheld signal
        after = {s: signal.getsignal(s) for s in before}
    finally:
        for s, h in before.items():
            signal.signal(s, h)

    raises = hold and sig is not None and (reraise if nested is None else nested)
    assert outcome.get("raised", False) == raises
    assert after == installed  # every handler is back
    if not hold:  # nothing held: the process's own handler acted on it
        assert seen == ([] if sig is None else [sig]) and outcome["got"] == []
        return
    assert seen == []  # held: the process's handler never ran
    if nested is None:
        assert outcome["got"] == ([] if sig is None else [sig])
    else:
        assert outcome["inner"] == ([] if sig is None else [sig])
        assert outcome["got"] == []  # what the inner hold took never reaches the outer
        if not nested:  # no exception: the outer hold was restored after the inner block
            assert outcome["outer_after_inner"] not in (record, signal.SIG_DFL)


# reraise never replaces an exception from the block: it propagates, the held
# signal is dropped, and the handlers are back.
@pytest.mark.parametrize("reraise", [False, True])
def test_held_signals_block_exception_wins_over_reraise(smoke, reraise):
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    raised = None
    try:
        with smoke._smoke_lib.held_signals(reraise=reraise):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.2)
            raise ValueError("block")
    except BaseException as exc:  # noqa: BLE001 - a KeyboardInterrupt here is the failure
        raised = exc
    assert type(raised) is ValueError
    assert {s: signal.getsignal(s) for s in before} == before


_IGNORES_TERM_THEN_EXITS = """
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write("")
time.sleep(6)
"""


def test_signal_during_timeout_teardown_stops_the_run(smoke, monkeypatch, tmp_path):
    # The step times out; while _stop waits for its teardown, Ctrl-C hits the
    # runner. That signal must not be dropped: run_command raises
    # KeyboardInterrupt (not TimeoutExpired) once the step has stopped.
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", 30.0)
    ready = tmp_path / "ready"

    def fire():
        _wait_for(ready)
        time.sleep(3)  # the 1 s step timeout has fired; _stop is waiting
        os.kill(os.getpid(), signal.SIGINT)

    t = threading.Thread(target=fire)
    t.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            smoke.run_command([sys.executable, "-c", _IGNORES_TERM_THEN_EXITS, str(ready)], 1)
    finally:
        t.join()


_EXITS_ON_TERM_LEAVING_A_PIPE_HOLDER = """
import signal, subprocess, sys, time
child = subprocess.Popen(["sleep", "60"])  # inherits stdout/stderr: holds the pipes
open(sys.argv[1], "w").write(str(child.pid))
signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
time.sleep(60)
"""


def test_stop_returns_when_the_child_exits_though_a_grandchild_holds_the_pipe(
    smoke, monkeypatch, tmp_path
):
    # The step dies on SIGTERM at once, but a grandchild keeps its pipes open:
    # _stop must follow the child's exit, not wait the whole grace for EOF.
    monkeypatch.setattr(smoke, "TEARDOWN_GRACE", 30.0)
    pidfile = tmp_path / "grandchild"
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        smoke.run_command(
            [sys.executable, "-c", _EXITS_ON_TERM_LEAVING_A_PIPE_HOLDER, str(pidfile)], 2
        )
    assert time.monotonic() - start < 15
    gpid = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError(f"grandchild {gpid} outlived the stopped step")


def test_agents_step_passes_plist_paths_byte_for_byte(smoke, agents_env, monkeypatch, capsys):
    import plistlib

    home, _log, _ran, tmp_path = agents_env
    sock = f"{tmp_path}/ odd dir /s.sock "
    with open(home / "Library" / "LaunchAgents" / "pipecat.stt-server.sp.plist", "wb") as fh:
        plistlib.dump(
            {
                "Label": "pipecat.stt-server.sp",
                "ProgramArguments": [
                    sys.executable,
                    "-m",
                    "stt_server",
                    "serve",
                    "--socket-path",
                    sock,
                ],
            },
            fh,
        )
    decodes: list[list[str]] = []

    def seam_run(cmd, timeout, env=None, **kw):
        cmd = [str(c) for c in cmd]
        if "--_decode" in cmd:
            decodes.append(cmd)
        return _cp(0)

    monkeypatch.setattr(smoke, "run_command", seam_run)
    result = smoke.agents_step(True)
    capsys.readouterr()
    assert result.outcome == "PASS", result
    assert len(decodes) == 1
    # The child verifies and connects to this exact path.
    assert decodes[0][decodes[0].index("--socket-path") + 1] == sock


def _peercred_module():
    path = REPO_ROOT / "scripts" / "smoke_peercred.py"
    spec = importlib.util.spec_from_file_location("smoke_peercred_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("case", ["platform", "no-second-uid"])
def test_peercred_skip_lines_round_trip_to_skipped(smoke, monkeypatch, capsys, case):
    # Both sides of the SKIP contract: what smoke_peercred.py actually prints on
    # each skip path, fed to the runner's mapping, must come back SKIPPED.
    import asyncio

    pc = _peercred_module()
    if case == "platform":
        monkeypatch.setattr(pc.sys, "platform", "win32")
        assert asyncio.run(pc._run(None)) == 0
    else:
        monkeypatch.setattr(pc, "_find_second_uid", lambda: None)
        assert asyncio.run(pc._run_cross_uid("/nonexistent.sock")) is False
    printed = capsys.readouterr().out
    monkeypatch.setattr(smoke, "run_command", lambda *a, **k: _cp(0, out=printed))
    assert smoke.peercred_step().outcome == "SKIPPED"


def test_peercred_skip_marks_are_shared_constants(smoke):
    import _smoke_lib

    assert smoke.PEERCRED_NO_UID_MARK is _smoke_lib.PEERCRED_NO_UID_MARK
    assert smoke.PEERCRED_PLATFORM_MARK is _smoke_lib.PEERCRED_PLATFORM_MARK
    text = (REPO_ROOT / "scripts" / "smoke_peercred.py").read_text()
    assert "PEERCRED_NO_UID_MARK" in text and "PEERCRED_PLATFORM_MARK" in text


# The harness's answer (exit, first stdout line) -> the launchd row. Its skip
# line is _smoke_lib.LAUNCHD_SKIP_MARK, printed with exit 0: SKIPPED, never PASS,
# even when the runner's own precondition check did not skip first.
@pytest.mark.parametrize(
    ("rc", "out", "want"),
    [
        (0, "SKIPPED: launchd checks not run: CI is set\n", "SKIPPED"),
        (0, "\nPASS     port collision  ok\n", "PASS"),
        (0, "", "PASS"),
        (1, "SKIPPED: launchd checks not run: CI is set\n", "FAIL"),
        (1, "FAIL     guard  refused\n", "FAIL"),
    ],
)
def test_launchd_outcome_state_space(smoke, monkeypatch, rc, out, want):
    monkeypatch.setattr(smoke, "launchd_skip_reason", lambda: None)
    monkeypatch.setattr(smoke, "run_command", lambda *a, **k: _cp(rc, out=out))
    row = smoke.launchd_step(True)
    assert row.outcome == want
    if want == "SKIPPED":
        assert row.detail == "CI is set"


def test_launchd_skip_line_round_trips_from_the_real_harness(smoke, monkeypatch, tmp_path):
    # The harness itself, with CI set: whatever it prints for a skip must map
    # to SKIPPED through the runner's own launchd_step.
    harness = REPO_ROOT / "scripts" / "smoke_launchd.py"
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "CI": "1"}
    res = subprocess.run(
        [sys.executable, str(harness)], capture_output=True, text=True, timeout=60, env=env
    )
    assert res.returncode == 0, res.stderr
    monkeypatch.setattr(smoke, "launchd_skip_reason", lambda: None)
    monkeypatch.setattr(smoke, "run_command", lambda *a, **k: res)
    row = smoke.launchd_step(True)
    assert row.outcome == "SKIPPED" and "CI" in row.detail


def test_runner_and_harness_share_outcome_names(smoke):
    import _smoke_lib

    harness = importlib.util.spec_from_file_location(
        "smoke_launchd_names", REPO_ROOT / "scripts" / "smoke_launchd.py"
    )
    mod = importlib.util.module_from_spec(harness)
    sys.modules["smoke_launchd_names"] = mod  # dataclasses resolve their module here
    harness.loader.exec_module(mod)
    for name in ("PASS", "FAIL", "SKIPPED"):
        assert getattr(smoke, name) == getattr(mod, name) == getattr(_smoke_lib, name)


def test_token_fixture_passes_the_server_policy(smoke, monkeypatch, tmp_path):
    # One fixture for smoke.py's token-file child and the launchd harness: the
    # file it writes must pass stt_server.auth's own policy.
    sys.path.insert(0, str(REPO_ROOT))
    from stt_server.auth import load_token_file

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    directory, token_file = smoke._smoke_lib.write_policy_token_file(home, "t-")
    try:
        resolved, token = load_token_file(str(token_file), uid=os.getuid())
        assert token and Path(resolved).resolve() == token_file.resolve()
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    finally:
        shutil.rmtree(directory, ignore_errors=True)


# run_owned re-delivers a held SIGINT/SIGTERM on every path: raise point
# (none, OwnedGroup construction, the exit wait) x signal -> the handler that
# was in place gets the signal exactly once, and a raised error still surfaces.
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("raise_at", ["none", "construct", "exited"])
def test_run_owned_redelivers_a_held_signal_on_every_path(smoke, monkeypatch, raise_at, sig):
    lib = smoke._smoke_lib
    got: list[int] = []
    real_group = lib.OwnedGroup

    class Group(real_group):
        def __init__(self, *a, **k):
            os.kill(os.getpid(), sig)  # arrives while held
            if raise_at == "construct":
                raise OSError("cannot start")
            super().__init__(*a, **k)

        def exited(self):
            if raise_at == "exited":
                raise RuntimeError("wait failed")
            return super().exited()

    monkeypatch.setattr(lib, "OwnedGroup", Group)
    old = {
        s: signal.signal(s, lambda n, _f: got.append(n)) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        if raise_at == "none":
            res, timed_out = lib.run_owned([sys.executable, "-c", "pass"], 30, grace=1)
            assert res.returncode is not None and not timed_out
        else:
            want = OSError if raise_at == "construct" else RuntimeError
            with pytest.raises(want):
                lib.run_owned([sys.executable, "-c", "pass"], 30, grace=1)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    assert got == [sig]


# INPUT reaches the child's stdin (a secret travels this way, never on argv);
# without it stdin is /dev/null.
@pytest.mark.parametrize(("payload", "want"), [(b"s3cret\n", "s3cret\n"), (None, "")])
def test_run_owned_input_reaches_stdin_only(smoke, payload, want):
    cmd = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"]
    res, _ = smoke._smoke_lib.run_owned(cmd, 30, input=payload)
    assert res.stdout == want
    assert all("s3cret" not in a for a in cmd)


# INPUT is written by a writer thread under run_owned's own timeout: payload
# size (one byte, well past a pipe buffer) x whether the child reads its stdin
# -> a reading child gets every byte; a child that never reads times out
# (timed_out, its group killed) instead of blocking the caller in the write.
@pytest.mark.parametrize("reads", [True, False])
@pytest.mark.parametrize("size", [1, 1 << 20])
def test_run_owned_input_never_blocks_past_the_timeout(smoke, reads, size):
    lib = smoke._smoke_lib
    body = (
        "import sys; sys.stdout.write(str(len(sys.stdin.buffer.read())))"
        if reads
        else "import time; time.sleep(30)"
    )
    got: list = []
    # Off the main thread (nothing is held there), so a blocked write would
    # show as a worker that never finishes rather than a hung test run.
    worker = threading.Thread(
        target=lambda: got.append(
            lib.run_owned(
                [sys.executable, "-c", body],
                30 if reads else 2,
                input=b"x" * size,
                timeout_signal=None,  # the kill alone: no SIGTERM-then-killpg race
            )
        ),
        daemon=True,
    )
    started = time.monotonic()
    worker.start()
    worker.join(30)
    assert got, "run_owned blocked writing stdin past its timeout"
    res, timed_out = got[0]
    if reads:
        assert (res.stdout, timed_out) == (str(size), False)
    else:
        assert timed_out and time.monotonic() - started < 20


# A failure in OwnedGroup's constructor AFTER the child started (a pipe
# thread's start) x the group kill (lands / fails) x the reap (reaped / not) x
# a held signal whose handler raises -> what propagates. The bare failure only
# when the group is shown stopped; otherwise GroupNotStopped chained to it
# (a raising handler's KeyboardInterrupt carries it, group_not_stopped), the
# same verdict run_owned gives a group it ran, so run_installer can map it.
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("reaped", [True, False])
@pytest.mark.parametrize("kill", ["lands", "fails"])
def test_owned_group_failure_after_spawn_keeps_the_verdict(smoke, monkeypatch, kill, reaped, held):
    import types

    lib = smoke._smoke_lib
    real_kill, real_reap = lib.OwnedGroup.kill_group, lib.OwnedGroup.reap
    spawned: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    class Recorded(real_popen):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            spawned.append(self)

    class FailingThread(threading.Thread):
        def start(self):
            assert spawned, "the failure must come after the spawn"
            if held:
                os.kill(os.getpid(), signal.SIGINT)  # arrives while held
            raise RuntimeError("cannot start a pipe thread")

    def kill_group(self):
        err = real_kill(self)  # the real SIGKILL always lands: nothing is left
        return err if kill == "lands" else f"cannot SIGKILL process group {self.pid}: test"

    def reap(self, *a, **k):
        real_reap(self, *a, **k)
        if not reaped:
            self.reaped = False

    def handler(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    monkeypatch.setattr(lib.subprocess, "Popen", Recorded)
    monkeypatch.setattr(
        lib,
        "threading",
        types.SimpleNamespace(
            Thread=FailingThread,
            Event=threading.Event,
            current_thread=threading.current_thread,
            main_thread=threading.main_thread,
        ),
    )
    monkeypatch.setattr(lib.OwnedGroup, "kill_group", kill_group)
    monkeypatch.setattr(lib.OwnedGroup, "reap", reap)
    stopped = kill == "lands" and reaped
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    old = signal.signal(signal.SIGINT, handler)
    try:
        with pytest.raises(BaseException) as caught:
            lib.run_owned(cmd, 30)
    finally:
        signal.signal(signal.SIGINT, old)
        for p in spawned:
            if p.returncode is None:
                with contextlib.suppress(OSError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait(10)
    exc = caught.value
    assert len(spawned) == 1
    gns = lib.group_not_stopped(exc)
    if held:
        assert isinstance(exc, KeyboardInterrupt)
    if stopped:
        assert gns is None
        if not held:
            assert isinstance(exc, RuntimeError) and "pipe thread" in str(exc)
    else:
        assert isinstance(gns, lib.GroupNotStopped)
        assert isinstance(gns.__cause__, RuntimeError)  # chained to the failure
        assert "may still be running" in str(gns)
        assert held or exc is gns


# The group kill's outcome x whether the leader is still running -> run_owned
# returns the result only when the group is provably stopped: the SIGKILL
# landed (or the group is gone: ESRCH; or macOS's EPERM for a zombie-only
# group, accepted only once the leader exited) AND the leader was reaped.
# Anything else is GroupNotStopped, never a result.
@pytest.mark.parametrize(
    ("kill", "leader", "want"),
    [
        ("real", "exits", "result"),
        ("esrch", "exits", "result"),
        ("eperm", "exits", "result"),
        ("einval", "exits", "not-stopped"),
        ("eperm", "runs", "not-stopped"),
        ("noop", "runs", "not-stopped"),  # killpg "succeeds" but the leader survives
        ("real", "runs", "result"),
    ],
)
def test_run_owned_reports_a_failed_group_kill(smoke, monkeypatch, kill, leader, want):
    import errno

    lib = smoke._smoke_lib
    real_killpg = os.killpg
    spawned: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    class Recorded(real_popen):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            spawned.append(self)

    def killpg(pgid, sig):
        if kill == "real":
            return real_killpg(pgid, sig)
        if kill == "noop":
            return None
        code = {"esrch": errno.ESRCH, "eperm": errno.EPERM, "einval": errno.EINVAL}[kill]
        raise OSError(code, os.strerror(code))  # OSError maps the errno to its subclass

    monkeypatch.setattr(lib.subprocess, "Popen", Recorded)
    monkeypatch.setattr(lib.os, "killpg", killpg)
    body = "pass" if leader == "exits" else "import time; time.sleep(30)"
    try:
        if want == "result":
            res, _ = lib.run_owned([sys.executable, "-c", body], 0.5, timeout_signal=None)
            assert res.returncode is not None
        else:
            with pytest.raises(lib.GroupNotStopped):
                lib.run_owned([sys.executable, "-c", body], 0.5, timeout_signal=None)
    finally:
        for p in spawned:
            if p.returncode is None:
                with contextlib.suppress(OSError):
                    real_killpg(p.pid, signal.SIGKILL)
                p.wait(10)


# --agents reads the plist port as the server parses it: recorded value ->
# the canonical port it decodes through, or that agent's error (no decode).
@pytest.mark.parametrize(
    ("value", "want"),
    [("9998", "9998"), ("+9998", "9998"), ("09998", "9998"), ("abc", None), ("", None)],
)
def test_read_endpoint_parses_the_port_the_server_way(smoke, tmp_path, value, want):
    import plistlib

    plist = tmp_path / "pipecat.stt-server.x.plist"
    args = ["/py", "-m", "stt_server", "serve", "--host", "127.0.0.1", "--port", value]
    plist.write_bytes(plistlib.dumps({"ProgramArguments": args}))
    endpoint, token, err = smoke.read_endpoint(plist)
    if want is None:
        assert endpoint is None and token is None and "--port" in err
    else:
        assert err == "" and endpoint["port"] == want


# --agents reads an agent's token file through the server's own policy
# (stt_server.auth.load_token_file), never with a plain open(): what is at
# --auth-token-file -> the token, or that agent's error (nothing sent). A FIFO
# is refused at once (O_NONBLOCK + fstat), never a blocked runner; so is a FIFO
# where the plist itself should be.
@pytest.mark.parametrize(
    ("kind", "want"),
    [
        ("good", "s3cret"),
        ("group-readable", None),
        ("symlink", None),
        ("fifo", None),
        ("empty", None),
        ("inner-space", None),
        ("missing", None),
        ("relative", None),
        ("plist-fifo", None),
    ],
)
def test_read_endpoint_token_file_uses_the_server_policy(smoke, tmp_path, kind, want):
    import plistlib

    d = tmp_path / "tokdir"
    d.mkdir(mode=0o700)
    tok = d / "tok"
    if kind in ("good", "group-readable", "symlink"):
        tok.write_text("s3cret\n")
        tok.chmod(0o640 if kind == "group-readable" else 0o600)
    elif kind == "empty":
        tok.write_text("\n")
        tok.chmod(0o600)
    elif kind == "inner-space":
        tok.write_text("s3 cret\n")
        tok.chmod(0o600)
    elif kind == "fifo":
        os.mkfifo(tok, 0o600)
    path = str(tok)
    if kind == "symlink":
        (d / "link").symlink_to(tok)
        path = str(d / "link")
    elif kind == "relative":
        path = "tokdir/tok"
    plist = tmp_path / "pipecat.stt-server.x.plist"
    args = ["/py", "serve", "--host", "127.0.0.1", "--port", "9565", "--auth-token-file", path]
    if kind == "plist-fifo":
        os.mkfifo(plist, 0o600)
    else:
        plist.write_bytes(plistlib.dumps({"ProgramArguments": args}))
    got: list = []
    t = threading.Thread(target=lambda: got.append(smoke.read_endpoint(plist)), daemon=True)
    t.start()
    t.join(10)
    assert got, "read_endpoint blocked"
    endpoint, token, err = got[0]
    if want is None:
        assert endpoint is None and token is None and err
        assert "s3" not in err
    else:
        assert (token, err) == (want, "")


# The launchd step's timeout and grace ARE the harness's own budget for the
# real agents its snapshot reads (no copied number, the snapshot's own label
# set): installed plists x loaded jobs with NO plist (`launchctl list`) x the
# list being unreadable -> (timeout, grace) handed to run_command, sized from
# every label the snapshot reads (the plists alone when the list cannot be
# read: the harness's baseline then refuses), and the grace covers the
# harness's whole teardown.
@pytest.mark.parametrize("list_ok", [True, False])
@pytest.mark.parametrize("plistless", [0, 2])
@pytest.mark.parametrize("n_plists", [0, 1, 4])
def test_launchd_step_uses_the_harness_budget(
    smoke, seam, monkeypatch, tmp_path, n_plists, plistless, list_ok
):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import smoke_launchd

    for i in range(n_plists):
        _render_plist(seam.home, f"pipecat.stt-server.a{i}", port=9100 + i)
    # A loaded plist-backed job is listed too: it must count once, not twice.
    listed = [f"pipecat.stt-server.a{i}" for i in range(n_plists)]
    listed += [f"pipecat.stt-server.loaded{i}" for i in range(plistless)]
    listed += [SPARE, "com.apple.other"]  # neither is a real agent
    lines = "".join(f"echo '123\t0\t{label}'\n" for label in listed)
    _exe(
        tmp_path / "seam-bin" / "launchctl",
        "#!/bin/sh\n" + (f'[ "$1" = list ] && {{ {lines} exit 0; }}\n' if list_ok else "exit 1\n"),
    )
    n_agents = n_plists + (plistless if list_ok else 0)
    got = {}

    def fake(cmd, timeout, env=None, **kw):
        got.update(timeout=timeout, grace=kw.get("grace"))
        return _cp(0)

    monkeypatch.setattr(smoke, "run_command", fake)
    monkeypatch.setattr(smoke, "launchd_skip_reason", lambda: None)
    smoke.launchd_step(True)
    assert got == {
        "timeout": smoke_launchd.run_budget(n_agents),
        "grace": smoke_launchd.teardown_budget(n_agents),
    }
    assert got["grace"] >= (
        smoke._smoke_lib.GROUP_DRAIN
        + smoke_launchd.INSTALL_TIMEOUT
        + smoke_launchd.SOCKET_LOCK_WAIT
        + smoke_launchd.snapshot_bound(n_agents)
    )
    assert got["timeout"] > got["grace"]


# A daemon that escapes the step's process group (setsid) and keeps holding
# its stdout/stderr outlives reap()'s drain. Before the fix the drain threads
# read raw fd numbers and stayed blocked; once GC closed the Popen's pipes the
# numbers could be reused, and a stale thread would read an unrelated fd. Now:
# which pipe the daemon holds x whether it writes after the reap -> the readers
# are joined and the owner closed both pipes; a fresh pipe that reuses those
# fd numbers keeps every byte written to it (no stale reader steals it).
_DAEMON = r"""
import os, sys, time
trigger, pidfile = sys.argv[1], sys.argv[2]
if os.fork() == 0:
    os.setsid()  # out of the step's group: kill_group cannot reach it
    open(pidfile, "w").write(str(os.getpid()))
    while not os.path.exists(trigger):
        time.sleep(0.02)
    try:
        os.write(1, b"late-out"); os.write(2, b"late-err")
    except OSError:
        pass
    time.sleep(30)
    os._exit(0)
"""


@pytest.mark.parametrize("writes_late", [False, True])
def test_reap_never_leaves_a_reader_on_a_pipe_an_escaped_daemon_holds(smoke, tmp_path, writes_late):
    import gc

    lib = smoke._smoke_lib
    trigger, pidfile = tmp_path / "go", tmp_path / "pid"
    group = lib.OwnedGroup([sys.executable, "-c", _DAEMON, str(trigger), str(pidfile)])
    daemon = None
    try:
        deadline = time.monotonic() + 10
        while not (group.exited() and pidfile.exists() and pidfile.read_text()):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        daemon = int(pidfile.read_text())
        assert group.kill_group() is None
        group.reap(drain=0.3)  # the daemon still holds both pipes: no EOF
        assert group.reaped
        assert not any(t.is_alive() for t in group._readers), "a reader outlived reap()"
        assert group.proc.stdout.closed and group.proc.stderr.closed  # the owner closed them
        readers = list(group._readers)
        del group
        gc.collect()
        # Fresh pipes take the freed numbers; bytes written there must stay.
        fresh = [os.pipe() for _ in range(4)]
        try:
            for r, w in fresh:
                os.write(w, b"canary")
            if writes_late:
                trigger.write_text("")
            time.sleep(0.5)
            assert not any(t.is_alive() for t in readers)
            for r, _w in fresh:
                os.set_blocking(r, False)
                assert os.read(r, 64) == b"canary", "a stale reader stole a reused fd's bytes"
        finally:
            for r, w in fresh:
                os.close(r)
                os.close(w)
    finally:
        if daemon is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(daemon, signal.SIGKILL)


# The token-file step's server stderr is never an undrained pipe: a server
# that logs more than a pipe buffer (64 KB) during the gate must not block on
# write, and an early exit still reports the server's own stderr tail.
# server behaviour -> _token_check's exit and what it reports.
_FAKE_SERVER = r"""
import socket, sys, time
port, done, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]
if mode == "exit-early":
    sys.stderr.write("x" * 1000 + "boom: cannot start\n"); sys.exit(4)
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", port)); srv.listen(8)
sys.stderr.write("log line " * 30000)  # ~270 KB, far past a 64 KB pipe buffer
sys.stderr.flush()
open(done, "w").write("flushed")
time.sleep(60)
"""


@pytest.mark.parametrize("mode", ["floods-stderr", "exit-early"])
def test_token_check_server_stderr_never_blocks_the_server(
    smoke, monkeypatch, tmp_path, capsys, mode
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    done = tmp_path / "done"
    real_popen = subprocess.Popen
    started = []

    def popen(argv, *a, **k):
        argv = [str(x) for x in argv]
        if "stt_server" in argv:
            port = argv[argv.index("--port") + 1]
            proc = real_popen([sys.executable, "-c", _FAKE_SERVER, port, str(done), mode], *a, **k)
            started.append(proc)
            return proc
        return real_popen(argv, *a, **k)

    def gate(host, port, token_file, *, connect):
        # The gate runs while the server logs: it needs the server to get
        # past its whole stderr write, which an undrained pipe would block.
        deadline = time.monotonic() + 15
        while not done.exists():
            if time.monotonic() > deadline:
                raise AssertionError("the server blocked writing its stderr")
            time.sleep(0.05)

    monkeypatch.setattr(smoke.subprocess, "Popen", popen)
    monkeypatch.setattr(smoke._smoke_lib, "assert_token_gate", gate)
    try:
        rc = smoke._token_check()
    finally:
        for proc in started:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    err = capsys.readouterr().err
    if mode == "floods-stderr":
        assert rc == 0, err
        assert done.read_text() == "flushed"
    else:
        assert rc == 1
        assert "server exited early (4)" in err and "boom: cannot start" in err
    assert started and started[0].returncode is not None, "server left running"
    assert not list(home.glob("stt-smoke-token.*")), "token directory left behind"


# smoke_supervised.py's servers never write stderr into an undrained pipe: a
# server that logs far past a pipe buffer (64 KB) still reaches its ready /
# error event on stdout, and its stderr tail is still reported. Which server
# start (spawn: S1-S12; the bad-model scenario S13) x what the server does ->
# the scenario sees the event.
_FLOOD_SERVER = r"""
import json, sys, time
mode = sys.argv[1]
sys.stderr.write("log line " * 30000 + "LAST-STDERR-LINE\n")  # ~270 KB
sys.stderr.flush()
if mode == "ready":
    print(json.dumps({"event": "ready"}), flush=True)
    time.sleep(30)
else:
    print(json.dumps({"event": "error", "code": "BADMODEL"}), flush=True)
    sys.exit(3)
"""


@pytest.mark.parametrize("start", ["spawn", "bad-model"])
def test_smoke_supervised_server_stderr_never_blocks(monkeypatch, tmp_path, start):
    import wave

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    wav = tmp_path / "s.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 160)
    fake = tmp_path / "fakepy"
    script = tmp_path / "server.py"
    script.write_text(_FLOOD_SERVER)
    mode = "ready" if start == "spawn" else "error"
    _exe(fake, f"#!/bin/bash\nexec {sys.executable} {script} {mode}\n")
    argv = ["smoke_supervised.py", "--backend", "echo", "--python", str(fake), "--wav", str(wav)]
    monkeypatch.setattr(sys, "argv", argv)
    spec = importlib.util.spec_from_file_location(
        "smoke_supervised_under_test", REPO_ROOT / "scripts" / "smoke_supervised.py"
    )
    sup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sup)
    if start == "spawn":
        p = sup.spawn()
        try:
            evs, _bad = sup.read_events(p, lambda e: e.get("event") == "ready", 15)
            assert [e.get("event") for e in evs] == ["ready"]
            assert "LAST-STDERR-LINE" in sup.err_tail(p)
        finally:
            p.kill()
            p.wait()
    else:
        sup.s_bad_model_then_sigterm()
        name, ok, detail = sup.RESULTS[-1]
        assert name.startswith("S13") and ok, detail
        assert "LAST-STDERR-LINE" in detail


# S9 sends its stop only once the child has announced warm-up, on both the
# delayed and the undelayed path, and passes only for a child that handled the
# stop (rc 0) without becoming ready. Regression: the undelayed path stopped the
# child 0.4 s after spawning it, so a child SIGTERM killed during interpreter
# start-up (rc -15, no events, no socket) passed. State space: path {delayed,
# undelayed} x what the child does -> PASS only for "handles the stop".
_S9_CHILD = r"""
import json, os, signal, sys, time
mode, marker = sys.argv[1], sys.argv[2]
time.sleep(1.5)  # interpreter start-up and imports: longer than the old fixed pause
if mode == "dies before warm-up":
    os.kill(os.getpid(), signal.SIGTERM)
if mode not in ("no handler", "exits before the stop"):
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
print(marker, file=sys.stderr, flush=True)
if mode == "exits before the stop":
    sys.exit(3)
if mode == "ready before the stop":
    print(json.dumps({"event": "ready"}), flush=True)
time.sleep(30)
"""

# The stop and the child's own exit race in "exits before the stop", so either
# exit status (or the pre-stop check) is evidence there.
_S9_OUTCOMES = {
    "handles the stop": (True, ("rc=0",)),
    "dies before warm-up": (False, ("never reached warm-up",)),
    "exits before the stop": (False, ("rc=3", "rc=-15")),
    "no handler": (False, ("rc=-15",)),
    "ready before the stop": (False, ("warm-up finished before the stop landed",)),
}


def _load_supervised(monkeypatch, tmp_path):
    import wave

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    wav = tmp_path / "s.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 160)
    argv = ["smoke_supervised.py", "--backend", "echo", "--wav", str(wav)]
    monkeypatch.setattr(sys, "argv", argv)
    spec = importlib.util.spec_from_file_location(
        "smoke_supervised_under_test", REPO_ROOT / "scripts" / "smoke_supervised.py"
    )
    sup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sup)
    return sup


@pytest.mark.parametrize("mode", list(_S9_OUTCOMES))
@pytest.mark.parametrize("delayed", [True, False])
def test_smoke_supervised_s9_stops_only_a_child_in_warm_up(monkeypatch, tmp_path, delayed, mode):
    sup = _load_supervised(monkeypatch, tmp_path)
    script = tmp_path / "child.py"
    script.write_text(_S9_CHILD)
    argv = [sys.executable, str(script), mode, sup.WARMUP_MARKER]
    monkeypatch.setattr(sup, "WARMUP_S", 0.1 if delayed else 5.0)
    monkeypatch.setattr(sup, "slow_warmup_cmd", lambda _d: argv)
    monkeypatch.setattr(sup, "spawn", lambda extra=(): sup.server_popen(argv))
    sup.s_stop_during_warmup("sigterm")
    name, ok, detail = sup.RESULTS[-1]
    assert name.startswith("S9-sigterm") and ("(delayed warm-up)" in name) is delayed
    passes, evidence = _S9_OUTCOMES[mode]
    assert ok is passes, detail
    assert any(e in detail for e in evidence), detail


@pytest.mark.parametrize("delay", [0, 3.0])
def test_smoke_supervised_every_s9_run_announces_warm_up(monkeypatch, tmp_path, delay):
    """Both paths run the wrapper, which announces warm-up before the real one."""
    sup = _load_supervised(monkeypatch, tmp_path)
    argv = sup.slow_warmup_cmd(delay)
    assert argv[1] == "-c" and sup.WARMUP_MARKER in argv[2] and argv[3] == str(delay)
    # Both launchers run the same server arguments, built in one place.
    assert argv[4:] == sup.serve_args() == sup.cmd()[3:]
    assert sup.cmd()[:3] == [sup.PY, "-m", "stt_server"]


def test_smoke_supervised_wrapper_patches_what_the_real_server_awaits(monkeypatch, tmp_path):
    """The wrapper replaces ``stt_server.__main__.<WARMUP_ATTR>``: it must exist and
    be what the supervised path's warm-up awaits, so a rename fails here rather
    than at live-smoke time."""
    import asyncio
    import types

    import stt_server.__main__ as m

    sup = _load_supervised(monkeypatch, tmp_path)
    assert callable(getattr(m, sup.WARMUP_ATTR))
    seen = []

    async def recorded(backend):
        seen.append(backend)

    monkeypatch.setattr(m, sup.WARMUP_ATTR, recorded)
    marker = object()
    asyncio.run(m._prepare_ready(types.SimpleNamespace(backend=marker)))
    assert seen == [marker], "_prepare_ready no longer awaits the patched warm-up"
    # The supervised serve path hands _prepare_ready to the server as its ready hook.
    assert "_prepare_ready" in m._cmd_serve.__code__.co_names
    # The wrapper itself runs against the real module and reaches main().
    r = subprocess.run(
        [sys.executable, "-c", sup._SLOW_WARMUP, "0", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert "serve" in r.stdout


# S9's delayed path is chosen by the warm-up alone (marker -> ready), never by
# interpreter start-up and imports (spawn -> marker). State space: imports
# {fast, slow} x warm-up {fast, slow} -> delayed iff the warm-up is fast.
_S9_TIMING_CELLS = {
    "slow imports, fast warm-up": ((2.0, 0.05), True),
    "fast imports, slow warm-up": ((0.1, 2.0), False),
    "both slow": ((2.0, 2.0), False),
    "both fast": ((0.1, 0.05), True),
}


@pytest.mark.parametrize("cell", list(_S9_TIMING_CELLS))
def test_smoke_supervised_s9_delay_follows_the_warm_up_only(monkeypatch, tmp_path, cell):
    sup = _load_supervised(monkeypatch, tmp_path)
    (imports_s, warmup_s), delayed = _S9_TIMING_CELLS[cell]
    spawn_t = 1000.0
    marker_t = spawn_t + imports_s
    ready_t = marker_t + warmup_s
    assert sup.s9_needs_delay(sup.warmup_length(marker_t, ready_t)) is delayed


_TIMED_CHILD = r"""
import json, sys, time
imports_s, warmup_s, marker = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
time.sleep(imports_s)
print(marker, file=sys.stderr, flush=True)
time.sleep(warmup_s)
print(json.dumps({"event": "ready"}), flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("cell", ["slow imports, fast warm-up", "fast imports, slow warm-up"])
def test_smoke_supervised_s1_measures_the_warm_up_alone(monkeypatch, tmp_path, cell):
    """S1 times a real child from its warm-up marker to ready and S9 decides on that."""
    sup = _load_supervised(monkeypatch, tmp_path)
    (imports_s, warmup_s), delayed = _S9_TIMING_CELLS[cell]
    script = tmp_path / "child.py"
    script.write_text(_TIMED_CHILD)
    p = sup.server_popen(
        [sys.executable, str(script), str(imports_s), str(warmup_s), sup.WARMUP_MARKER]
    )
    try:
        evs, _bad, marker_t, ready_t = sup.await_ready_timed(p, 30)
    finally:
        sup.stop_server(p, timeout=5)
    assert [e["event"] for e in evs] == ["ready"]
    measured = sup.warmup_length(marker_t, ready_t)
    assert measured is not None and abs(measured - warmup_s) < 0.5, measured
    assert sup.s9_needs_delay(measured) is delayed


# Every scenario that spawns a server stops it in a ``finally``: a failed check
# never leaves a child running into the next scenario's socket and lock. State:
# the S2b ``language=auto`` request fails x the child {exits on stdin EOF,
# ignores it} -> the child is gone when the scenario returns.
_S1_CHILD = r"""
import json, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(sys.argv[1], file=sys.stderr, flush=True)
print(json.dumps({"event": "ready"}), flush=True)
if sys.argv[2] == "exits on EOF":
    sys.stdin.read()
else:
    time.sleep(60)
"""


@pytest.mark.parametrize("child", ["exits on EOF", "ignores EOF"])
def test_smoke_supervised_failed_s2b_still_stops_the_server(monkeypatch, tmp_path, child):
    sup = _load_supervised(monkeypatch, tmp_path)
    monkeypatch.setattr(sup, "STOP_TIMEOUT_S", 1)
    script = tmp_path / "child.py"
    script.write_text(_S1_CHILD)
    started = []
    real_popen = sup.server_popen

    def popen(_argv):
        p = real_popen([sys.executable, str(script), sup.WARMUP_MARKER, child])
        started.append(p)
        return p

    monkeypatch.setattr(sup, "server_popen", popen)

    async def transcribe(label="c", language=None):
        if language == "auto":
            raise TimeoutError("transcript.failed: language auto")
        return "echo:1", True

    monkeypatch.setattr(sup, "transcribe", transcribe)
    with pytest.raises(TimeoutError):
        sup.s_happy_and_stdin_eof()
    (p,) = started
    assert p.poll() is not None, "S2b failure left the server running"


def test_smoke_supervised_s9_fails_when_the_child_never_reaches_warmup(monkeypatch, tmp_path):
    sup = _load_supervised(monkeypatch, tmp_path)
    monkeypatch.setattr(sup, "WARMUP_S", 0.1)
    monkeypatch.setattr(sup, "WARMUP_MARKER_TIMEOUT_S", 1)
    monkeypatch.setattr(
        sup, "slow_warmup_cmd", lambda _d: [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    sup.s_stop_during_warmup("sigterm")
    _name, ok, detail = sup.RESULTS[-1]
    assert not ok and "never reached warm-up" in detail


# S9 never blocks on a child that outlives its exit wait: it kills and reaps the
# child before reading its stdout (a live child holds the pipe open, so a read to
# EOF would wait for it), records a FAIL and returns. State: stop {sigterm, eof,
# both} x child ignores every stop -> FAIL, returns promptly, child reaped.
_S9_STUCK_CHILD = r"""
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(sys.argv[1], file=sys.stderr, flush=True)
sys.stdin.close()
time.sleep(120)
"""


@pytest.mark.parametrize("kind", ["sigterm", "eof", "both"])
def test_smoke_supervised_s9_fails_and_returns_when_the_child_never_exits(
    monkeypatch, tmp_path, kind
):
    sup = _load_supervised(monkeypatch, tmp_path)
    monkeypatch.setattr(sup, "S9_EXIT_TIMEOUT_S", 1)
    script = tmp_path / "child.py"
    script.write_text(_S9_STUCK_CHILD)
    started = []
    real_popen = sup.server_popen

    def popen(_argv):
        p = real_popen([sys.executable, str(script), sup.WARMUP_MARKER])
        started.append(p)
        return p

    monkeypatch.setattr(sup, "server_popen", popen)
    runner = threading.Thread(target=sup.s_stop_during_warmup, args=(kind,), daemon=True)
    try:
        runner.start()
        runner.join(30)
        assert not runner.is_alive(), "S9 blocked on a child that never exited"
    finally:
        for p in started:
            if p.poll() is None:
                p.kill()
                p.wait()
    name, ok, detail = sup.RESULTS[-1]
    assert name.startswith(f"S9-{kind}") and not ok, detail
    assert "dt=None" in detail, detail
    (p,) = started
    assert p.returncode is not None, "S9 left its child running"


# The undelayed S9 path is chosen only when S1's warm-up is comfortably above the
# minimum: S1 is the run's first (cold page cache) warm-up, and S9's warm ones can
# take half as long. State: measured warm-up, including the cells around the
# minimum and around the margin -> delayed?
_S9_MARGIN_CELLS = {
    "not measured": (None, True),
    "instant": (0.0, True),
    "below the minimum": (0.5, True),
    "at the minimum": (0.9, True),
    "cold, just above the minimum": (1.0, True),
    "just below the margin": (1.79, True),
    "at the margin": (1.8, False),
    "well above the margin": (5.0, False),
}


@pytest.mark.parametrize("cell", list(_S9_MARGIN_CELLS))
def test_smoke_supervised_s9_delays_unless_the_warm_up_clears_the_margin(
    monkeypatch, tmp_path, cell
):
    sup = _load_supervised(monkeypatch, tmp_path)
    measured, delayed = _S9_MARGIN_CELLS[cell]
    assert sup.MIN_WARMUP_FOR_S9_S == 0.9 and sup.S9_WARMUP_MARGIN == 2.0
    assert sup.s9_needs_delay(measured) is delayed


# The wrapper's marker must not open a window in which a stop can land before the
# real warm-up has begun. The server handles a stop only when its event loop runs,
# so the invariant is: with no delay, nothing yields to the loop between the marker
# and the real warm-up's start. A callback scheduled when the marker is written
# (the stop) must run after the real warm-up started. With a delay the stop is
# meant to land in the delay, inside the same task. State: delay {0, >0} -> order.
_WRAPPER_ORDER = {0: ["warm-up started", "stop"], 0.01: ["stop", "warm-up started"]}


@pytest.mark.parametrize("delay", sorted(_WRAPPER_ORDER))
def test_smoke_supervised_wrapper_leaves_no_window_before_the_real_warm_up(
    monkeypatch, tmp_path, delay
):
    import asyncio
    import io
    import runpy
    import types

    sup = _load_supervised(monkeypatch, tmp_path)
    order: list[str] = []
    fake = types.ModuleType("stt_server.__main__")

    async def real_warm(_backend):
        order.append("warm-up started")
        await asyncio.sleep(0.05)

    class Stderr(io.StringIO):
        def write(self, text):
            if sup.WARMUP_MARKER in text:
                asyncio.get_running_loop().call_soon(order.append, "stop")
            return super().write(text)

    def main():
        asyncio.run(getattr(fake, sup.WARMUP_ATTR)(object()))

    setattr(fake, sup.WARMUP_ATTR, real_warm)
    fake.main = main
    import stt_server

    monkeypatch.setitem(sys.modules, "stt_server.__main__", fake)
    monkeypatch.setattr(stt_server, "__main__", fake, raising=False)
    monkeypatch.setattr(sys, "argv", ["-c", str(delay)])
    monkeypatch.setattr(sys, "stderr", Stderr())
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(sup._SLOW_WARMUP)
    runpy.run_path(str(wrapper), run_name="__main__")
    assert order == _WRAPPER_ORDER[delay]


# err_tail is polled while the child is still writing its stderr into the same
# temp file (one open file description, one offset). Invariant: polling never
# moves the child's write position, so every byte the child wrote survives.
def test_smoke_supervised_err_tail_never_overwrites_the_childs_log(monkeypatch, tmp_path):
    sup = _load_supervised(monkeypatch, tmp_path)
    lines = 20_000
    writer = (
        "import sys\n"
        f"for i in range({lines}):\n"
        "    sys.stderr.write(f'line{i:06d}\\n'); sys.stderr.flush()\n"
    )
    p = sup.server_popen([sys.executable, "-c", writer])
    try:
        while p.poll() is None:
            sup.err_tail(p, 100_000)
    finally:
        p.wait()
    expected = "".join(f"line{i:06d}\n" for i in range(lines))
    assert sup.err_tail(p, len(expected) + 1) == expected


# A step interrupted while its group could not be shown stopped: what the
# KeyboardInterrupt carries -> the interrupted row names the GroupNotStopped
# too, and the later steps are SKIPPED either way.
@pytest.mark.parametrize("carries", [False, True])
def test_interrupted_row_names_a_group_not_stopped(smoke, monkeypatch, carries):
    def step(*_a):
        exc = KeyboardInterrupt("signal 2")
        if carries:
            exc.group_not_stopped = smoke._smoke_lib.GroupNotStopped("cannot SIGKILL group 7")
        raise exc

    monkeypatch.setattr(smoke, "supervised_step", step)
    rows = smoke.build_and_run(False, False)
    assert rows[0].outcome == smoke.FAIL and rows[0].detail.startswith("interrupted (signal 2)")
    assert ("cannot SIGKILL group 7" in rows[0].detail) is carries
    assert {r.outcome for r in rows[1:]} == {smoke.SKIPPED}


# smoke_supervised.py never waits on a child's stdout longer than its deadline
# plus a fixed grace, whatever the output looks like. Invariant checked over
# output shape x child state, with real children; each call runs on a thread
# with a hard join bound, so a regression fails fast instead of hanging.
_PIPE_GRACE_S = 3.0
_PIPE_CHILD = r"""
import os, subprocess, sys, time
shape, pidfile = sys.argv[1], sys.argv[2]
out = sys.stdout
if shape == "partial line, alive":
    out.write('{"event": "re'); out.flush(); time.sleep(30)
elif shape == "no output, alive":
    time.sleep(30)
elif shape == "line after the deadline":
    time.sleep(4); print('{"event": "ready"}', flush=True); time.sleep(30)
elif shape == "line in time":
    print('{"event": "ready"}', flush=True); time.sleep(30)
elif shape == "partial line, exits":
    out.write('{"event": "re'); out.flush()
elif shape in ("descendant holds the pipe, exits", "descendant holds the pipe, killed"):
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    open(pidfile, "w").write(str(g.pid))
    print('{"event": "starting"}', flush=True)
    if shape.endswith("killed"):
        time.sleep(30)
"""

# shape -> (read timeout, events read, non-JSON lines read)
_PIPE_CELLS = {
    "no output, alive": (0.5, [], []),
    "partial line, alive": (0.5, [], []),
    "line after the deadline": (0.5, [], []),
    "line in time": (5.0, ["ready"], []),
    "partial line, exits": (10.0, [], ['{"event": "re']),
    "descendant holds the pipe, exits": (10.0, ["starting"], []),
}


def _bounded(fn, bound):
    result: list = []
    t = threading.Thread(target=lambda: result.append(fn()), daemon=True)
    t0 = time.monotonic()
    t.start()
    t.join(bound)
    assert not t.is_alive(), f"blocked past {bound:.1f}s"
    return result[0], time.monotonic() - t0


def _pipe_child(sup, tmp_path, shape):
    script = tmp_path / "child.py"
    script.write_text(_PIPE_CHILD)
    pidfile = tmp_path / "grandchild.pid"
    p = sup.server_popen([sys.executable, str(script), shape, str(pidfile)])
    return p, pidfile


def _reap(p, pidfile):
    if p.poll() is None:
        p.kill()
        p.wait()
    with contextlib.suppress(OSError, ValueError):
        os.kill(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.parametrize("reader", ["read_events", "await_ready_timed"])
@pytest.mark.parametrize("shape", list(_PIPE_CELLS))
def test_smoke_supervised_stdout_reads_are_bounded(monkeypatch, tmp_path, shape, reader):
    sup = _load_supervised(monkeypatch, tmp_path)
    timeout, events, bad = _PIPE_CELLS[shape]
    p, pidfile = _pipe_child(sup, tmp_path, shape)
    try:
        if reader == "read_events":

            def call():
                return sup.read_events(p, lambda e: e.get("event") == "ready", timeout)
        else:

            def call():
                return sup.await_ready_timed(p, timeout)[:2]

        (evs, got_bad), took = _bounded(call, timeout + _PIPE_GRACE_S)
    finally:
        _reap(p, pidfile)
    assert [e.get("event") for e in evs] == events
    assert got_bad == bad
    if shape.startswith("descendant"):
        assert took < 5, f"waited {took:.1f}s on a pipe only a descendant held"


@pytest.mark.parametrize(
    "shape", ["descendant holds the pipe, killed", "partial line, alive", "no output, alive"]
)
def test_smoke_supervised_stdout_of_a_reaped_child_is_read_without_eof(
    monkeypatch, tmp_path, shape
):
    """After the child is killed and reaped, its stdout is drained and closed
    without waiting for EOF, which a descendant holding the pipe never sends."""
    sup = _load_supervised(monkeypatch, tmp_path)
    p, pidfile = _pipe_child(sup, tmp_path, shape)
    try:
        if shape.startswith("descendant"):
            deadline = time.monotonic() + 10
            while not pidfile.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
        else:
            time.sleep(0.3)
        p.kill()
        p.wait()
        out, _took = _bounded(lambda: sup.finish_stdout(p), sup.DRAIN_GRACE_S + _PIPE_GRACE_S)
    finally:
        _reap(p, pidfile)
    assert p.stdout.closed
    expected = {
        "descendant holds the pipe, killed": '{"event": "starting"}\n',
        "partial line, alive": '{"event": "re',
        "no output, alive": "",
    }[shape]
    assert out == expected


_S9_DESCENDANT_CHILD = r"""
import os, signal, subprocess, sys
g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
open(sys.argv[2], "w").write(str(g.pid))
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
print(sys.argv[1], file=sys.stderr, flush=True)
signal.pause()
"""


def test_smoke_supervised_s9_returns_when_a_descendant_keeps_stdout_open(monkeypatch, tmp_path):
    """The server handles the stop and exits, but a descendant it started still
    holds stdout: S9 records its verdict promptly instead of reading to EOF."""
    sup = _load_supervised(monkeypatch, tmp_path)
    script = tmp_path / "child.py"
    script.write_text(_S9_DESCENDANT_CHILD)
    pidfile = tmp_path / "grandchild.pid"
    started = []
    real_popen = sup.server_popen

    def popen(_argv):
        p = real_popen([sys.executable, str(script), sup.WARMUP_MARKER, str(pidfile)])
        started.append(p)
        return p

    monkeypatch.setattr(sup, "server_popen", popen)
    monkeypatch.setattr(sup, "WARMUP_S", 5.0)
    try:
        _, took = _bounded(lambda: sup.s_stop_during_warmup("sigterm"), 20)
    finally:
        for p in started:
            _reap(p, pidfile)
    name, ok, detail = sup.RESULTS[-1]
    assert name.startswith("S9-sigterm") and ok, detail
    assert took < 10, f"S9 took {took:.1f}s"


_ENDLESS_LINE = """
import sys
chunk = b"x" * 65536
while True:
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
"""


@pytest.mark.parametrize("reader", ["readline", "read_events"])
def test_smoke_supervised_line_buffer_is_capped(monkeypatch, tmp_path, reader):
    """A child that writes without a newline fails the read with ``LineTooLong``
    once the partial line passes ``MAX_LINE_BYTES``: the buffer never grows past
    the cap plus one read, and the line is never cut silently."""
    sup = _load_supervised(monkeypatch, tmp_path)
    cap = 256 * 1024
    monkeypatch.setattr(sup, "MAX_LINE_BYTES", cap)
    script = tmp_path / "endless.py"
    script.write_text(_ENDLESS_LINE)
    p = sup.server_popen([sys.executable, str(script)])
    try:
        if reader == "readline":
            lines = sup.stdout_lines(p)

            def call():
                return pytest.raises(sup.LineTooLong, lines.readline, 30)
        else:

            def call():
                return pytest.raises(sup.LineTooLong, sup.read_events, p, lambda e: False, 30)

        _raised, took = _bounded(call, 30)
        assert len(sup.stdout_lines(p)._buf) <= cap + 65536
        assert took < 10, f"took {took:.1f}s to notice an over-long line"
    finally:
        p.kill()
        p.wait()


@pytest.mark.parametrize("read", ["readline", "drain"])
def test_smoke_supervised_line_cap_holds_when_the_newline_arrives_too(monkeypatch, tmp_path, read):
    """The cap is on a line's content: 257 bytes plus its newline, arriving in
    one read under a 256-byte cap, raises ``LineTooLong`` through ``readline``
    and through ``drain``; 256 bytes plus a newline is still a line."""
    sup = _load_supervised(monkeypatch, tmp_path)
    for size, too_long in ((257, True), (256, False)):
        r, w = os.pipe()
        try:
            os.write(w, b"x" * size + b"\n")
            reader = sup.LineReader(r, max_line=256)
            if too_long:
                with pytest.raises(sup.LineTooLong):
                    reader.readline(5) if read == "readline" else reader.drain()
            else:
                got = reader.readline(5) if read == "readline" else reader.drain()
                assert (got if read == "readline" else got[0]) == "x" * size + "\n"
        finally:
            os.close(r)
            os.close(w)


def test_smoke_supervised_drain_is_bounded(monkeypatch, tmp_path):
    """A descendant that keeps writing short lines while a reaped child is
    drained cannot grow the drain past ``max_drain``: it raises, and the buffer
    never holds more than one partial line plus one read."""
    sup = _load_supervised(monkeypatch, tmp_path)
    r, w = os.pipe()
    try:
        os.set_blocking(w, False)
        written = 0
        with contextlib.suppress(BlockingIOError):
            while written < 64 * 1024:
                written += os.write(w, b"y" * 99 + b"\n")
        reader = sup.LineReader(r, max_line=256, max_drain=4096)
        with pytest.raises(sup.LineTooLong):
            reader.drain(grace=5)
        assert len(reader._buf) <= 256 + 65536
    finally:
        os.close(r)
        os.close(w)
