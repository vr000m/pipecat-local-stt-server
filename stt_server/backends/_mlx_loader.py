"""Resolve a model snapshot once, for every backend that loads from a Hub snapshot.

``resolve_checked`` is the one serve-time resolution for ``mlx`` (mlx-whisper),
``parakeet``, ``nemotron`` and ``cohere``: the local-or-Hub rule ``prefetch``
uses (``backends.model_is_local``), then the completeness predicate
``prefetch --check`` uses (``snapshot.missing_required``) against the
backend's own ``prefetch_specs`` ``required``. The loaders are then given the
resolved directory, never a bare id: each prefers any existing directory of that
name over the Hub and fetches a bare id from ``main``, ignoring the pin.

``load_checked`` adds the ``mlx_audio.stt.load`` step for ``nemotron`` and
``cohere``. That loader loads non-strictly (a missing shard becomes randomly
initialised weights), which is why their ``required`` names the weights with a
:class:`~stt_server.snapshot.SafetensorsWeights` entry.

Not part of ``_mlx_audio`` on purpose: that file is loaded by path, outside the
package, by the installer probe and must stay import-free of ``stt_server``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..snapshot import (
    RequiredEntry,
    SafetensorsWeights,
    download_phase,
    mark_model_invalid,
    missing_required,
)
from . import model_is_local
from ._mlx_audio import ALLOW_PATTERNS
from ._thread_util import materialize_parameters

#: The weights ``mlx_audio``'s generic loader (``utils.load_weights``, used by
#: Nemotron) reads: every top-level ``*.safetensors``, else every top-level
#: ``*.npz``. No exclusion: that loader reads any ``*.safetensors`` as weights.
MLX_AUDIO_WEIGHTS = SafetensorsWeights(npz_fallback=True)
#: Cohere's own loader (``cohere_asr_v2.load_source_weights``) reads only
#: ``model*.safetensors``, which leaves out the calibration-only
#: ``fp8_scales.safetensors`` both pinned checkpoints ship, and never ``*.npz``.
COHERE_WEIGHTS = SafetensorsWeights(pattern="model*.safetensors")


def _snapshot_download(
    model_id: str, revision: str | None, allow_patterns: tuple[str, ...] | None
) -> str:
    """Fetch (or find in the cache) ``model_id`` at ``revision``; ``None``
    patterns fetch the whole repo."""
    from huggingface_hub import snapshot_download  # type: ignore

    return str(
        snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=list(allow_patterns) if allow_patterns is not None else None,
        )
    )


def resolve_snapshot(
    model_id: str,
    *,
    backend: str,
    revision: str | None,
    allow_patterns: tuple[str, ...] | None,
) -> Path:
    """The directory ``model_id`` loads from: the path itself for a local model,
    else the Hub snapshot at ``revision`` (fetched if not cached, limited to
    ``allow_patterns``, the files the backend's own loader would fetch)."""
    if model_is_local(model_id, backend):
        try:
            return Path(model_id).expanduser()
        except RuntimeError:  # ``~user`` with no such user: no such directory
            return Path(model_id)
    with download_phase():
        return Path(_snapshot_download(model_id, revision, allow_patterns))


def resolve_checked(
    model_id: str,
    *,
    backend: str,
    revision: str | None,
    allow_patterns: tuple[str, ...] | None,
    required: tuple[RequiredEntry, ...],
) -> Path:
    """``resolve_snapshot``, then the completeness check: an incomplete snapshot
    raises ``FileNotFoundError`` tagged ``mark_model_invalid``
    (``ModelInvalidError``) naming what is missing, before anything loads."""
    path = resolve_snapshot(
        model_id, backend=backend, revision=revision, allow_patterns=allow_patterns
    )
    missing = missing_required(path, required)
    if missing:
        what = "does not exist" if not path.is_dir() else f"is missing {', '.join(missing)}"
        exc = FileNotFoundError(f"{backend}: model snapshot {path} ({model_id}) {what}")
        mark_model_invalid(exc)
        raise exc
    return path


def load_checked(
    model_id: str,
    *,
    backend: str,
    revision: str | None,
    required: tuple[RequiredEntry, ...],
) -> Any:
    """Resolve, check and load ``model_id`` through ``mlx_audio.stt.load``; the
    loaded model has its parameters materialised (``materialize_parameters``)."""
    path = resolve_checked(
        model_id,
        backend=backend,
        revision=revision,
        allow_patterns=ALLOW_PATTERNS,
        required=required,
    )
    from mlx_audio.stt import load  # type: ignore

    # Given a directory, ``load`` fetches no weights; kept in the download phase
    # so a network error from any fetch the model code still makes is reported
    # as a download failure rather than a backend failure.
    with download_phase():
        model = load(path)
    materialize_parameters(model)
    return model
