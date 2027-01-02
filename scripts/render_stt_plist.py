"""Render the pipecat.stt-server LaunchAgent plist safely.

Uses ``plistlib`` so XML escaping / quoting is handled by the stdlib instead
of ``sed`` string substitution (which would let hostile env values break out
of <string> and inject arbitrary ProgramArguments, a login-time RCE).

Inputs are read from env vars (see ``scripts/install_stt_agent.sh``) and
allowlist-validated before being placed in the plist. Unknown/invalid values
fail loudly rather than silently producing a broken or malicious plist.

May be run directly (not only via ``install_stt_agent.sh``). The transport is
``SOCKET_PATH`` (a Unix socket) or ``HOST`` + ``PORT`` (loopback TCP, the
default; ``HOST`` defaults to 127.0.0.1), never both. These are the generic
names, so a shell that already exports ``HOST`` or ``PORT`` will trip them:
the installer clears the ones that do not apply, a direct run must too. Only the label
accepts the canonical ``PIPECAT_STT_LABEL`` name or the deprecated
``KODA_STT_LABEL`` alias, resolved canonical-first by ``env_first``. The auth
token is never read from the environment: ``PIPECAT_STT_AUTH_TOKEN`` /
``KODA_STT_AUTH_TOKEN`` are REFUSED (a secret in the plist would be readable);
``AUTH_TOKEN_FILE`` (a path to a token file) is the supported way.

For the cohere backend only, ``PIPECAT_STT_COHERE_TRANSCRIPT_MODE`` (``clean`` or
``verbatim``) is written into the plist's ``EnvironmentVariables``; any other value
is refused.
For TinyASR, the selected pack and any shared library override are recorded.
"""

from __future__ import annotations

import os
import plistlib
import re
import sys
from pathlib import Path
from typing import NoReturn

DEFAULT_LABEL = "pipecat.stt-server"

_ABSPATH_RE = re.compile(r"^/[A-Za-z0-9._/+\- @]+$")
# `@` and `,` carry the moonshine spec grammar `[<arch>][@<lang>[,<lang>...]]`.
_MODEL_RE = re.compile(r"^[A-Za-z0-9._/@,\-]+$")
_LABEL_RE = re.compile(r"^[A-Za-z0-9._\-]+$")
_PORT_RE = re.compile(r"^[0-9]{1,5}$")
COHERE_MODE_ENV = "PIPECAT_STT_COHERE_TRANSCRIPT_MODE"
TINYASR_LIBRARY_ENV = "PIPECAT_STT_TINYASR_LIBRARY"


def log_basename(label: str) -> str:
    """Derive a per-agent log-file basename from the launchd label.

    Two explicit literal branches keep the mapping stable and lockstep with
    the shell copy in ``scripts/install_stt_agent.sh``:

    * ``pipecat.stt-server`` -> ``pipecat-stt`` (the current default), and
    * ``koda.stt-server`` -> ``koda-stt`` (a retained legacy shim so an
      explicit legacy-label render still produces the historical basename).

    The branches are matched against string literals, NOT ``DEFAULT_LABEL`` —
    keying on the constant would silently remap the new default to the old
    basename if the constant ever moved. Any other label gets a collision-free
    basename by replacing the ``.`` separators with ``-`` (e.g.
    ``pipecat.stt-server.parakeet`` -> ``pipecat-stt-server-parakeet``).
    """
    if label == "pipecat.stt-server":
        return "pipecat-stt"
    if label == "koda.stt-server":  # legacy shim, retained
        return "koda-stt"  # legacy basename, retained
    return label.replace(".", "-")


def _require(name: str, value: str | None, pattern: re.Pattern[str], hint: str) -> str:
    if not value:
        print(f"error: {name} is required", file=sys.stderr)
        sys.exit(2)
    # fullmatch, not match: with ``$`` anchors, ``match`` accepts a trailing
    # newline ("/a\n"), which would then land in the plist.
    if not pattern.fullmatch(value):
        print(
            f"error: {name}={value!r} rejected by allowlist ({hint})",
            file=sys.stderr,
        )
        sys.exit(2)
    return value


def check_abspath(argv: list[str]) -> None:
    """``--check-abspath NAME VALUE``: exit 0 if VALUE passes the plist's
    absolute-path allowlist, else 2 naming NAME. The installer's preflight calls
    this before it creates any directory, so ``_ABSPATH_RE`` stays the one rule."""
    if len(argv) != 4:
        print("usage: render_stt_plist.py --check-abspath NAME VALUE", file=sys.stderr)
        sys.exit(2)
    _require(
        argv[2], argv[3], _ABSPATH_RE, "absolute path; letters, digits, space and . _ / + - @ only"
    )
    sys.exit(0)


def _tinyasr_library() -> str:
    """The library override from the environment. Empty selects the bundled library."""
    library = os.environ.get(TINYASR_LIBRARY_ENV, "")
    if library:
        _require(TINYASR_LIBRARY_ENV, library, _ABSPATH_RE, "absolute path")
        if not Path(library).is_file():
            sys.exit(f"error: {TINYASR_LIBRARY_ENV} must name an existing shared library file")
    return library


if __name__ == "__main__" and sys.argv[1:2] == ["--check-tinyasr-settings"]:
    _, _, model = sys.argv
    _tinyasr_library()
    if model:
        _require("MODEL", model, _MODEL_RE, "alphanumerics / . _ / @ , -")
    sys.exit(0)


def _version_mismatch(exc: ImportError) -> NoReturn:
    """Refuse an installed ``stt_server`` without a name this checkout uses. A TinyASR
    agent runs a release wheel, which can be another version."""
    sys.exit(
        f"error: the stt_server installed for {sys.executable} does not match this checkout "
        f"({exc}). Install the matching release there, or check out its tag."
    )


# This script is always invoked by the project venv's interpreter (see
# ``scripts/install_stt_agent.sh``), which has ``stt_server`` installed, so the
# canonical resolver imports cleanly regardless of CWD — no need to duplicate
# ``env_first`` here. Guard the import so a hand-run with the wrong interpreter
# fails with the same actionable hint the shell guard gives, not an opaque
# traceback.
try:
    import stt_server  # noqa: F401 - first, so its absence is not a missing submodule
    from stt_server.auth import LOOPBACK_HOSTS
    from stt_server.backends import (
        BACKENDS,
        COHERE_TRANSCRIPT_MODES,
        normalize_cohere_transcript_mode,
    )
    from stt_server.env import env_first
    from stt_server.errors import ConfigError
except ImportError as exc:
    if exc.name != "stt_server":
        _version_mismatch(exc)
    print(
        "error: cannot import stt_server — run this with the project venv "
        "interpreter (.venv/bin/python after 'uv sync')",
        file=sys.stderr,
    )
    sys.exit(1)

_BACKEND_NAMES = "|".join(BACKENDS)
_BACKEND_RE = re.compile(rf"^({'|'.join(map(re.escape, BACKENDS))})$")


def main() -> None:
    if sys.argv[1:2] == ["--check-abspath"]:
        check_abspath(sys.argv)
    # The label is optional; an unset value uses the default single-agent
    # label (pipecat.stt-server). Canonical PIPECAT_STT_LABEL wins;
    # KODA_STT_LABEL is a deprecated alias.
    label = env_first("PIPECAT_STT_LABEL", "KODA_STT_LABEL") or DEFAULT_LABEL
    if not _LABEL_RE.fullmatch(label):
        print(
            f"error: PIPECAT_STT_LABEL={label!r} rejected by allowlist (alphanumerics / . _ -)",
            file=sys.stderr,
        )
        sys.exit(2)
    basename = log_basename(label)

    python = _require("PYTHON", os.environ.get("PYTHON"), _ABSPATH_RE, "absolute path")
    cwd = _require("REPO_ROOT", os.environ.get("REPO_ROOT"), _ABSPATH_RE, "absolute path")
    # Empty strings count as unset. SOCKET_PATH and HOST/PORT are mutually
    # exclusive; TCP is the default transport when SOCKET_PATH is unset.
    socket_path_raw = os.environ.get("SOCKET_PATH") or None
    host_raw = os.environ.get("HOST") or None
    port_raw = os.environ.get("PORT") or None
    if socket_path_raw is not None and (host_raw is not None or port_raw is not None):
        print(
            "error: SOCKET_PATH and HOST/PORT are mutually exclusive; set one transport",
            file=sys.stderr,
        )
        sys.exit(2)
    transport_args: list[str]
    if socket_path_raw is not None:
        socket_path = _require("SOCKET_PATH", socket_path_raw, _ABSPATH_RE, "absolute path")
        transport_args = ["--socket-path", socket_path]
    else:
        host = host_raw or "127.0.0.1"
        # The server's own bind allowlist (stt_server.auth.LOOPBACK_HOSTS).
        if host not in LOOPBACK_HOSTS:
            print(
                f"error: HOST={host!r} rejected (loopback only: {', '.join(sorted(LOOPBACK_HOSTS))})",
                file=sys.stderr,
            )
            sys.exit(2)
        port_s = _require("PORT", port_raw, _PORT_RE, "integer 1-65535")
        port = int(port_s)
        if not (1 <= port <= 65535):
            print(f"error: PORT={port_s!r} out of range (1-65535)", file=sys.stderr)
            sys.exit(2)
        transport_args = ["--host", host, "--port", str(port)]
    auth_token_file = os.environ.get("AUTH_TOKEN_FILE") or None
    if auth_token_file is not None:
        auth_token_file = _require("AUTH_TOKEN_FILE", auth_token_file, _ABSPATH_RE, "absolute path")
    for tok_name in ("PIPECAT_STT_AUTH_TOKEN", "KODA_STT_AUTH_TOKEN"):
        if os.environ.get(tok_name):
            print(
                f"error: {tok_name} is set, but the renderer never writes a secret into "
                "the plist; write the token to a file and pass AUTH_TOKEN_FILE (path) instead",
                file=sys.stderr,
            )
            sys.exit(2)
    backend = _require(
        "BACKEND",
        os.environ.get("BACKEND"),
        _BACKEND_RE,
        _BACKEND_NAMES,
    )
    model = _require(
        "MODEL",
        os.environ.get("MODEL"),
        _MODEL_RE,
        "alphanumerics / . _ / @ , -",
    )
    # launchd gives the agent only the plist's environment, so a cohere transcript
    # mode set for the installer reaches the server only if it is written here.
    # Normalised and validated by the backend's own rule
    # (``normalize_cohere_transcript_mode``); blank is unset (``env_first``).
    cohere_mode: str | None = None
    if backend == "cohere":
        raw_mode = env_first(COHERE_MODE_ENV)
        if raw_mode is not None:
            try:
                cohere_mode = normalize_cohere_transcript_mode(raw_mode)
            except ConfigError:
                print(
                    f"error: {COHERE_MODE_ENV}={raw_mode!r} rejected by allowlist "
                    f"({'|'.join(COHERE_TRANSCRIPT_MODES)})",
                    file=sys.stderr,
                )
                sys.exit(2)
    python_flags: list[str] = []
    tinyasr_env: dict[str, str] = {}
    if backend == "tinyasr":
        try:
            from stt_server.backends import TINYASR_PACK_ENV, selected_tinyasr_pack
        except ImportError as exc:
            _version_mismatch(exc)

        # Use the same import mode as the runtime preflight.
        python_flags = ["-E", "-P"]
        # Record every setting, even an empty one, or the agent would take launchd's.
        tinyasr_env[TINYASR_LIBRARY_ENV] = _tinyasr_library()
        try:
            tinyasr_env[TINYASR_PACK_ENV] = selected_tinyasr_pack()
        except ConfigError as exc:
            sys.exit(f"error: {exc}")
    home = _require("HOME", os.environ.get("HOME"), _ABSPATH_RE, "absolute path")
    log_dir = _require("LOG_DIR", os.environ.get("LOG_DIR"), _ABSPATH_RE, "absolute path")
    plist_dst = _require("PLIST_DST", os.environ.get("PLIST_DST"), _ABSPATH_RE, "absolute path")

    plist: dict = {
        "Label": label,
        "ProgramArguments": [
            python,
            *python_flags,
            "-m",
            "stt_server",
            *transport_args,
            "--backend",
            backend,
            "--model",
            model,
            "--log-level",
            "INFO",
        ],
        "WorkingDirectory": cwd,
        # Run at login and keep alive. ThrottleInterval guards against
        # restart storms from a fast-failing server (e.g. missing model).
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": home,
            **tinyasr_env,
        },
        "StandardOutPath": str(Path(log_dir) / f"{basename}.log"),
        "StandardErrorPath": str(Path(log_dir) / f"{basename}.err"),
    }

    if cohere_mode is not None:
        plist["EnvironmentVariables"][COHERE_MODE_ENV] = cohere_mode

    if auth_token_file:
        plist["ProgramArguments"] += ["--auth-token-file", auth_token_file]

    out = Path(plist_dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Write under a restrictive umask so the plist is 0o600 from the start
    # (no race between create and chmod).
    prev_umask = os.umask(0o077)
    try:
        with out.open("wb") as f:
            plistlib.dump(plist, f)
    finally:
        os.umask(prev_umask)
    # Belt-and-braces: enforce 0o600 even if the file already existed.
    os.chmod(out, 0o600)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
