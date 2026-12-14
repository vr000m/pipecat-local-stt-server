"""The Hub downloads: every ``huggingface_hub`` fetch goes through this module.

``prefetch`` (cache check and fetch) and serve-time resolution
(``backends._mlx_loader``) both fetch or find a snapshot through
:func:`snapshot_download`, so an option such as the empty-pattern rule is
defined once. Kyutai fetches single files through :func:`file_download`. Tests
replace this module's functions; callers look them up on the module at call
time so that one patch covers every caller.

Imports ``huggingface_hub`` only when called: ``prefetch`` and the backends
import this module at load time.
"""

from __future__ import annotations

from pathlib import Path

from .snapshot import SnapshotSpec


def snapshot_download(spec: SnapshotSpec, *, local_files_only: bool = False) -> str:
    """The absolute path of ``spec.repo_id``'s snapshot at ``spec.revision``,
    fetched unless ``local_files_only``.

    ``allow_patterns`` of ``None`` is the whole repo. An empty tuple is refused
    with ``ValueError``: ``huggingface_hub`` reads it as "no file", and
    a truthiness test reads it as "every file", so neither can be meant."""
    if spec.allow_patterns is not None and not spec.allow_patterns:
        raise ValueError(f"{spec.repo_id}: allow_patterns is empty (use None for the whole repo)")
    from huggingface_hub import snapshot_download as hub_download  # type: ignore

    path = hub_download(
        spec.repo_id,
        revision=spec.revision,
        allow_patterns=None if spec.allow_patterns is None else list(spec.allow_patterns),
        local_files_only=local_files_only,
    )
    return str(Path(path).absolute())


def file_download(repo_id: str, filename: str, *, revision: str) -> str:
    """The path of one file of ``repo_id`` at ``revision``, fetched if absent.

    Uses only ``hf_hub_download(repo, filename, revision=...)``, which every
    ``huggingface_hub`` version the extras allow (Kyutai's ``<0.29`` included)
    accepts."""
    from huggingface_hub import hf_hub_download  # type: ignore

    return str(hf_hub_download(repo_id, filename, revision=revision))
