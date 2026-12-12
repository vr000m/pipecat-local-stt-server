"""Load an ``mlx-audio`` model only from a snapshot that passes the completeness check.

Shared by the backends that load through ``mlx_audio.stt.load`` (``nemotron``,
``cohere``). ``load`` loads non-strictly (a missing shard becomes randomly
initialised weights), and given a string it prefers any existing directory of
that name over the Hub. So the snapshot is resolved here, with the same
local-or-Hub rule ``prefetch`` uses (``snapshot.is_local_model``), checked with
the same predicate ``prefetch --check`` uses (``snapshot.missing_required``),
and only then handed to ``load`` as a ``Path``, which it opens as-is.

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
    is_local_model,
    mark_model_invalid,
    missing_required,
)
from ._mlx_audio import ALLOW_PATTERNS
from ._thread_util import materialize_parameters

#: The weights ``mlx_audio``'s loader reads: every top-level ``*.safetensors``
#: (all shards an index names, when there is one); Cohere's calibration-only
#: ``fp8_scales.safetensors`` never counts.
MLX_AUDIO_WEIGHTS = SafetensorsWeights()


def _snapshot_download(model_id: str, revision: str | None) -> str:
    """Fetch (or find in the cache) the files ``load`` would download."""
    from huggingface_hub import snapshot_download  # type: ignore

    return str(snapshot_download(model_id, revision=revision, allow_patterns=list(ALLOW_PATTERNS)))


def resolve_snapshot(model_id: str, *, backend: str, revision: str | None) -> Path:
    """The directory ``model_id`` loads from: the path itself for a local model,
    else the Hub snapshot at ``revision`` (fetched if not cached)."""
    if is_local_model(model_id, backend=backend):
        try:
            return Path(model_id).expanduser()
        except RuntimeError:  # ``~user`` with no such user: no such directory
            return Path(model_id)
    with download_phase():
        return Path(_snapshot_download(model_id, revision))


def load_checked(
    model_id: str,
    *,
    backend: str,
    revision: str | None,
    required: tuple[RequiredEntry, ...],
) -> Any:
    """Resolve, check and load ``model_id``; the loaded model has its parameters
    materialised (``materialize_parameters``).

    An incomplete snapshot raises ``FileNotFoundError`` tagged
    ``mark_model_invalid`` (``ModelInvalidError``) naming what is missing, before
    any weights load.
    """
    path = resolve_snapshot(model_id, backend=backend, revision=revision)
    missing = missing_required(path, required)
    if missing:
        what = "does not exist" if not path.is_dir() else f"is missing {', '.join(missing)}"
        exc = FileNotFoundError(f"{backend}: model snapshot {path} ({model_id}) {what}")
        mark_model_invalid(exc)
        raise exc
    from mlx_audio.stt import load  # type: ignore

    # Given a directory, ``load`` fetches no weights; kept in the download phase
    # so a network error from any fetch the model code still makes is reported
    # as a download failure rather than a backend failure.
    with download_phase():
        model = load(path)
    materialize_parameters(model)
    return model
