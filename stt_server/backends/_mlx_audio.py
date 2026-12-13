"""``mlx-audio`` facts shared by the backends that load models through it
(``nemotron``, ``cohere``) and by the installer's import probe.

Stdlib-only and import-free of the rest of the package: ``just _ensure-extra``
loads this file by path under whichever interpreter the agent runs, which may be
a venv that cannot import ``stt_server`` itself.
"""

from __future__ import annotations

import importlib.metadata as md
import math
import re

# What ``mlx_audio``'s ``load()`` downloads (``mlx_audio.utils.DEFAULT_ALLOW_PATTERNS``),
# so prefetch fetches exactly what a decode would.
ALLOW_PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.py",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jinja",
    "*.jsonl",
    "*.yaml",
    "*.npz",
    "*.pth",
)

# First release carrying ``cohere_asr_v2``.
COHERE_MIN_MLX_AUDIO = (0, 6, 10)
# First release whose ``stt.load`` maps a ``nemotron_asr_streaming`` checkpoint
# onto ``nemotron_asr`` (0.4.4, the Nemotron extra's floor, has no such mapping).
NEMOTRON_STREAMING_MIN_MLX_AUDIO = (0, 5, 9)


# PEP 440 public version (normalised to lower case, optional epoch), plus an
# optional local label.
_VERSION_RE = re.compile(
    r"v?(?:(?P<epoch>[0-9]+)!)?(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>[0-9]*))?"
    r"(?:-(?P<post_implicit>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n>[0-9]*))?"
    r"(?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]*))?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?"
)
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}


def version_key(version: str) -> tuple | None:
    """A key that orders versions as PEP 440 does, or ``None`` when ``version``
    is not a PEP 440 version.

    Stdlib-only (no ``packaging``), because the installer probe loads this file
    by path under any interpreter. The point is the pre-release ordering:
    ``0.6.10.dev1 < 0.6.10a1 < 0.6.10rc1 < 0.6.10 < 0.6.10.post1 < 0.6.11.dev1``,
    so a build cut before a release never passes that release's floor. The
    epoch (``1!0.6.10``) is the most significant component; none means 0.
    """
    m = _VERSION_RE.fullmatch(version.strip().lower())
    if m is None:
        return None
    release = tuple(int(p) for p in m["release"].split("."))
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]  # 1.0 == 1
    pre = (_PRE_RANK[m["pre_l"]], int(m["pre_n"] or 0)) if m["pre_l"] else None
    has_post = m["post_l"] is not None or m["post_implicit"] is not None
    post = int(m["post_implicit"] or m["post_n"] or 0) if has_post else None
    dev = int(m["dev_n"] or 0) if m["dev_l"] else None
    if pre is None:
        # A bare ``.devN`` sorts before every pre-release of its release.
        pre = (-1, 0) if post is None and dev is not None else (3, 0)
    return (
        int(m["epoch"] or 0),
        release,
        pre,
        -1 if post is None else post,
        math.inf if dev is None else dev,
    )


def meets_floor(version: str, floor: tuple[int, ...]) -> bool:
    """``version >= floor`` under PEP 440; an unparseable version never does."""
    key = version_key(version)
    return key is not None and key >= version_key(".".join(map(str, floor)))


def installed_version() -> str | None:
    """The installed ``mlx-audio`` version, or ``None`` when it has no metadata."""
    try:
        return md.version("mlx-audio")
    except md.PackageNotFoundError:
        return None


def cohere_floor_met() -> bool:
    """False only when an installed ``mlx-audio`` is older than the Cohere floor.

    One decision for ``CohereBackend.start()`` and the installer's probe, so a
    shared venv holding an older wheel is never reported ready.
    """
    version = installed_version()
    return version is None or meets_floor(version, COHERE_MIN_MLX_AUDIO)


def nemotron_streaming_loadable() -> bool:
    """False only when an installed ``mlx-audio`` cannot load a
    ``nemotron_asr_streaming`` checkpoint (older than the first release that maps
    it). With no ``mlx-audio`` installed it is True: ``prefetch`` may run without
    the extra, and the load then enforces the answer."""
    version = installed_version()
    return version is None or meets_floor(version, NEMOTRON_STREAMING_MIN_MLX_AUDIO)
