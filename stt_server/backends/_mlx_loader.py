"""Resolve a model snapshot once, for every backend that loads from a Hub snapshot.

``resolve_checked`` is the one serve-time resolution for ``mlx`` (mlx-whisper),
``parakeet``, ``nemotron`` and ``cohere``. It takes the backend's own
``prefetch_specs(model)`` entry, the same ``SnapshotSpec`` ``prefetch`` checks
and fetches, and applies the local-or-Hub rule ``prefetch`` uses
(``backends.model_is_local``), then the completeness predicate
``prefetch --check`` uses (``snapshot.missing_required``) against that spec's
``required``. The loaders are then given the resolved directory, never a bare
id: each prefers any existing directory of that name over the Hub and fetches a
bare id from ``main``, ignoring the pin.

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
    SnapshotSpec,
    download_phase,
    local_model_path,
    mark_model_invalid,
    missing_required,
)
from . import model_is_local
from ._thread_util import materialize_parameters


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


def resolve_snapshot(spec: SnapshotSpec, *, backend: str) -> Path:
    """The directory ``spec.repo_id`` loads from: the path itself for a local
    model, else the Hub snapshot at ``spec.revision`` (fetched if not cached,
    limited to ``spec.allow_patterns``, the files the backend's own loader would
    fetch).

    Local or Hub is ``backends.model_is_local``'s decision alone. A spec whose
    ``local_path`` is set (``prefetch.local_specs_for``, which sets it from that
    same decision) carries the decision already, and is honoured as is rather
    than decided a second time."""
    if spec.local_path is not None:
        return Path(spec.local_path)
    if model_is_local(spec.repo_id, backend):
        return local_model_path(spec.repo_id)
    with download_phase():
        return Path(_snapshot_download(spec.repo_id, spec.revision, spec.allow_patterns))


def resolve_checked(spec: SnapshotSpec, *, backend: str) -> Path:
    """``resolve_snapshot``, then the completeness check against
    ``spec.required``: an incomplete snapshot raises ``FileNotFoundError`` tagged
    ``mark_model_invalid`` (``ModelInvalidError``) naming what is missing, before
    anything loads. ``spec`` is the backend's ``prefetch_specs(model)`` entry.

    A spec with ``resolve``, ``check`` or ``fetch`` set is refused with
    ``ValueError``: ``prefetch`` honours those fields and this resolution does
    not, so accepting one would make serving and the cache check diverge."""
    unsupported = [f for f in ("resolve", "check", "fetch") if getattr(spec, f) is not None]
    if unsupported:
        raise ValueError(
            f"{backend}: resolve_checked does not support a SnapshotSpec with "
            f"{', '.join(unsupported)} set"
        )
    path = resolve_snapshot(spec, backend=backend)
    missing = missing_required(path, spec.required)
    if missing:
        what = "does not exist" if not path.is_dir() else f"is missing {', '.join(missing)}"
        exc = FileNotFoundError(f"{backend}: model snapshot {path} ({spec.repo_id}) {what}")
        mark_model_invalid(exc)
        raise exc
    return path


def load_checked(spec: SnapshotSpec, *, backend: str) -> Any:
    """Resolve, check and load ``spec`` through ``mlx_audio.stt.load``; the
    loaded model has its parameters materialised (``materialize_parameters``)."""
    path = resolve_checked(spec, backend=backend)
    from mlx_audio.stt import load  # type: ignore

    # An absolute string, not a ``Path``: given a ``Path``, mlx-audio derives the
    # model name from the component after ``hub`` and raises ``IndexError`` when
    # ``hub`` is the last one. Absolute, so it can never be taken for a Hub id.
    # Kept in the download phase so a network error from any fetch the model
    # code still makes is reported as a download failure.
    with download_phase():
        model = load(str(path.absolute()))
    materialize_parameters(model)
    return model
