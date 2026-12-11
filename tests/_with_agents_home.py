"""Run a smoke script with ``_smoke_lib.agents_home()`` moved to a temp directory.

    python _with_agents_home.py HOME [--inject fail|crash|hang] [--up-timeout SECS] SCRIPT [ARGS...]

The stubbed suites run ``scripts/smoke_launchd.py`` (and ``scripts/smoke.py``)
as real processes; without this wrapper those processes would read the
developer's real ``~/Library/LaunchAgents`` (``agents_home()`` is the account
home from the password database, which ``$HOME`` does not move). The wrapper
imports ``scripts/_smoke_lib.py`` first, replaces ``agents_home`` with one that
returns HOME, then runs SCRIPT as ``__main__``; the script's own
``import _smoke_lib`` finds the patched module in ``sys.modules``. Production
code carries no override: this is the only way the agents home moves. It
also makes the harness's fixed PATH (``_smoke_lib.safe_path``) the test's own
PATH, so the stubs stay first; production never inherits PATH.

``--inject MODE`` (the launchd harness only) is the tests' failure injection,
kept out of the production script: SCRIPT is imported as a module, its
``install`` is wrapped so that right after the FIRST install returns, ``fail``
raises ``CheckFailed``, ``crash`` raises ``LookupError`` and ``hang`` sleeps
until a signal arrives; then the script's ``main`` runs. Teardown must still
run in every mode.

``--up-timeout SECS`` (the launchd harness only) shortens the harness's
``UP_TIMEOUT`` ("wait for an agent to answer", 60 s in production) for this
run. The stubbed ``launchctl`` never starts a real agent, so a run that reaches
those waits would otherwise sit out the full timeout, twice, before failing.
The patch is test-only: production code has no such override. Like ``--inject``
it makes the wrapper import SCRIPT as a module instead of running it as
``__main__``; the two options may come in either order, before SCRIPT. A bad
option, a missing SCRIPT or an override that cannot be applied exits 97 with a
message on stderr, a code the harness itself never uses.

It chains with ``_audit_library_reads.py`` (``_audit_library_reads.py LOG
_with_agents_home.py HOME SCRIPT ...``).
"""

import importlib.util
import math
import os
import runpy
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
HOME = Path(sys.argv[1])
sys.path.insert(0, str(SCRIPTS))

import _smoke_lib  # noqa: E402

_smoke_lib.agents_home = lambda: HOME
# The tests' PATH (stub launchctl / lsof / id first) is the harness's PATH;
# production code uses the fixed _smoke_lib.SAFE_PATH and has no override.
_TEST_PATH = os.environ.get("PATH", "")
_smoke_lib.safe_path = lambda: _TEST_PATH
# The wrapper's own errors exit with this code, never 1: the harness exits 1 on a
# refusal or a failed check, so a broken override must not read as one.
WRAPPER_ERROR_EXIT = 97


def _wrapper_error(message):
    print(f"_with_agents_home: {message}", file=sys.stderr)
    raise SystemExit(WRAPPER_ERROR_EXIT)


rest = sys.argv[2:]
inject = None
up_timeout = None
# The wrapper's own options, in either order, up to SCRIPT (a flag after SCRIPT
# is the script's own argument and is never read here).
while rest[:1] in (["--inject"], ["--up-timeout"]):
    if len(rest) < 2:
        _wrapper_error(f"{rest[0]} needs a value")
    if rest[0] == "--inject":
        inject = rest[1]
        if inject not in ("fail", "crash", "hang"):
            _wrapper_error(f"--inject needs fail, crash or hang, got {inject!r}")
    else:
        try:
            up_timeout = float(rest[1])
        except ValueError:
            up_timeout = None
        if up_timeout is None or not math.isfinite(up_timeout) or up_timeout <= 0:
            _wrapper_error(f"--up-timeout needs a positive number of seconds, got {rest[1]!r}")
    rest = rest[2:]
if not rest:
    _wrapper_error("SCRIPT is required after the options")
sys.argv = rest

if inject is None and up_timeout is None:
    runpy.run_path(sys.argv[0], run_name="__main__")
else:
    spec = importlib.util.spec_from_file_location("smoke_launchd", sys.argv[0])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["smoke_launchd"] = mod
    spec.loader.exec_module(mod)
    if up_timeout is not None:
        # wait_for's default is bound at def time, so patch it as well as the
        # module global the run-time bounds read. Only the ``timeout`` slot is
        # replaced, found by name: a reordered or extended signature keeps its
        # other defaults, and one without a defaulted ``timeout`` is an error
        # here, not a silently unshortened wait.
        try:
            if not hasattr(mod, "UP_TIMEOUT"):
                raise AttributeError("UP_TIMEOUT")
            wait_for = mod.Harness.wait_for
            code = wait_for.__code__
            names = code.co_varnames[: code.co_argcount]
            defaults = list(wait_for.__defaults__ or ())
            slot = names.index("timeout") - (len(names) - len(defaults))
        except (AttributeError, ValueError) as exc:
            _wrapper_error(f"cannot shorten the agent-answer wait: {exc!r}")
        if slot < 0:
            _wrapper_error("Harness.wait_for has no defaulted `timeout` to shorten")
        mod.UP_TIMEOUT = up_timeout
        defaults[slot] = up_timeout
        wait_for.__defaults__ = tuple(defaults)
    real_install = mod.install
    fired = []

    def install(env, what, **kw):
        out = real_install(env, what, **kw)
        if not fired:
            fired.append(what)
            if inject == "fail":
                raise mod.CheckFailed("injected failure (test hook)")
            if inject == "crash":
                raise LookupError("injected crash (test hook)")
            if inject == "hang":
                print("inject: hanging until interrupted", flush=True)
                while True:
                    time.sleep(1)
            raise SystemExit(f"unknown --inject mode {inject!r}")
        return out

    if inject is not None:
        mod.install = install
    sys.exit(mod.main(sys.argv[1:]))
