"""``mlx-audio`` facts shared by the backends that load models through it
(``nemotron``, ``cohere``) and by the installer's import probe.

Stdlib-only and import-free of the rest of the package: ``just _ensure-extra``
loads this file by path under whichever interpreter the agent runs, which may be
a venv that cannot import ``stt_server`` itself.
"""

from __future__ import annotations

import importlib.metadata as md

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


def version_tuple(version: str) -> tuple[int, ...]:
    """Leading numeric release components of ``version`` ("0.6.10.dev1" -> (0, 6, 10))."""
    parts: list[int] = []
    for piece in version.split("."):
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
        if digits != piece:
            break
    return tuple(parts)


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
    return version is None or version_tuple(version) >= COHERE_MIN_MLX_AUDIO
