"""Resolve a model snapshot once, for every backend that loads from a Hub snapshot.

``resolve_checked`` is the one serve-time resolution for ``mlx`` (mlx-whisper),
``parakeet``, ``nemotron`` and ``cohere``. It takes the backend's own
``prefetch_specs(model)`` entry, the same ``SnapshotSpec`` ``prefetch`` checks
and fetches, and applies the local-or-Hub rule ``prefetch`` uses
(``backends.model_is_local``), then the completeness predicate
``prefetch --check`` uses (``snapshot.missing_required``) against that spec's
``required``. The loaders are then given the resolved directory as an absolute
path, never a bare id or a relative path: each prefers any existing directory
of that name over the Hub and fetches a bare id from ``main``, ignoring the pin.

``load_checked`` adds the ``mlx_audio.stt.load`` step for ``nemotron`` and
``cohere``: it names the architecture itself instead of letting mlx-audio
guess it, loads strictly (a parameter the checkpoint does not hold is an
error, not random weights), and checks the class it got.

Not part of ``_mlx_audio`` on purpose: that file is loaded by path, outside the
package, by the installer probe and must stay import-free of ``stt_server``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import _hub
from ..snapshot import (
    CONFIG,
    ConfigIn,
    SnapshotSpec,
    download_phase,
    local_model_path,
    mark_model_invalid,
    missing_required,
    read_json_object,
)
from . import model_is_local
from ._thread_util import materialize_parameters

#: Where ``mlx_audio.stt.load`` finds an architecture's classes.
_MLX_AUDIO_MODELS = "mlx_audio.stt.models"


def resolve_snapshot(spec: SnapshotSpec, *, backend: str, local_files_only: bool = False) -> Path:
    """The absolute directory ``spec.repo_id`` loads from: the path itself for a
    local model (``snapshot.local_model_path``), else the Hub snapshot at
    ``spec.revision`` (``_hub.snapshot_download``, limited to
    ``spec.allow_patterns``, the files the backend's own loader would fetch).
    Local or Hub is ``backends.model_is_local``'s decision alone.

    The one resolution behind ``prefetch --check`` (``local_files_only=True``: a
    Hub snapshot that is not cached raises, nothing is fetched), ``prefetch``'s
    fetch and serving (the default: fetched if not cached, inside
    ``download_phase``), so the three cannot disagree on where a model lives."""
    if model_is_local(spec.repo_id, backend):
        return local_model_path(spec.repo_id)
    if local_files_only:
        path = Path(_hub.snapshot_download(spec, local_files_only=True))
    else:
        with download_phase():
            path = Path(_hub.snapshot_download(spec, local_files_only=False))
    return path / spec.hub_subdirectory if spec.hub_subdirectory is not None else path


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


def _invalid(message: str) -> ValueError:
    exc = ValueError(message)
    mark_model_invalid(exc)
    return exc


def load_checked(spec: SnapshotSpec, *, backend: str, architectures: Mapping[str, str]) -> Any:
    """Resolve, check and load ``spec`` through ``mlx_audio.stt.load``; the
    loaded model has its parameters materialised (``materialize_parameters``).

    ``architectures`` maps each ``config.json`` ``model_type`` the backend
    serves to the mlx-audio model package that implements it. That
    ``model_type`` is passed to ``load`` with no name hints, so neither the
    path's name nor mlx-audio's guessing picks another class, and a model whose
    class is not from that package is refused before any decode
    (``ModelInvalidError``). ``spec.required`` must hold the matching
    ``ConfigIn("model_type", ...)``, so the cache check and this load serve the
    same architectures (``ValueError`` otherwise)."""
    if ConfigIn("model_type", tuple(architectures)) not in spec.required:
        raise ValueError(
            f"{backend}: spec.required has no ConfigIn('model_type', {tuple(architectures)!r}) "
            "matching the architectures load_checked serves"
        )
    path = resolve_checked(spec, backend=backend)
    config = read_json_object(path / CONFIG) or {}
    model_type = config.get("model_type")
    package = architectures.get(model_type) if isinstance(model_type, str) else None
    if package is None:
        raise _invalid(f"{backend}: {path} config.json model_type is not one this backend serves")
    from mlx_audio.stt import load  # type: ignore

    # A string, not a ``Path``: given a ``Path``, mlx-audio derives the model
    # name from the component after ``hub`` and raises ``IndexError`` when
    # ``hub`` is the last one. Kept in the download phase so a network error
    # from any fetch the model code still makes is reported as a download
    # failure. ``strict``: mlx-audio otherwise leaves a parameter the checkpoint
    # lacks at its random initial value.
    try:
        with download_phase():
            model = load(str(path), strict=True, model_type=model_type, model_name_parts=[])
    except ValueError as exc:
        # ``strict`` raises ``ValueError`` for a parameter the checkpoint lacks:
        # a fault of the snapshot, not of the backend.
        mark_model_invalid(exc)
        raise
    module = type(model).__module__
    if not module.startswith(f"{_MLX_AUDIO_MODELS}.{package}."):
        raise _invalid(f"{backend}: {path} loaded as {module}, not {_MLX_AUDIO_MODELS}.{package}")
    materialize_parameters(model)
    return model
