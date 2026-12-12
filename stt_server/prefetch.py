"""``python -m stt_server prefetch`` — fetch a backend's weights without serving.

The ``mlx``, ``parakeet``, ``nemotron``, ``cohere`` and ``moonshine`` backends download their checkpoint
on the first decode, so a fresh server answers its first request only after a
silent multi-GB download. ``prefetch`` does that download up front, with
optional JSON-lines progress for a supervising app, and ``--check`` answers
"are the weights already cached?" without touching the network.

Each backend module declares what it needs with a module-level
``prefetch_specs(model) -> list[SnapshotSpec]`` next to its default model, so a
model change stays a one-file change.

JSON events (one object per stdout line; the same schema as
``tts_server prefetch`` in pipecat-local-tts-server):

- fetch: ``start{repo,revision,kind}`` -> ``progress{repo,downloaded_bytes,
  total_bytes,files_done,files_total}``* -> ``done{repo,path,size_bytes}`` per
  snapshot, then ``complete{backend,model,cached,size_bytes}``. Progress counts
  only what this run has to download (files already in the cache are excluded,
  like ``tts_server prefetch``): ``total_bytes``/``files_total`` are the
  not-yet-cached files, ``downloaded_bytes`` includes partial ``.incomplete``
  blobs of an interrupted earlier run, and a last progress event with
  ``downloaded_bytes == total_bytes`` and ``files_done == files_total`` is
  emitted before ``done``;
- ``--check``: ``check{repo,revision,kind,required,cached,path,size_bytes}`` per
  snapshot, then ``summary{backend,model,cached,size_bytes}``;
- failure: ``error{code,message,repo}`` and exit status 1.

Progress is measured from the Hugging Face cache on disk (bytes landing in the
repo's ``blobs/``), so it works with every ``huggingface_hub`` version the
backends pin; Kyutai's ``moshi_mlx`` requires ``huggingface-hub<0.29``.
``moonshine`` (not on the Hub) reports the same events from its own cache
directory, through the ``SnapshotSpec`` ``check``/``fetch`` callables.

Lean at import: ``huggingface_hub`` is imported only inside the seams.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .errors import ConfigError, is_config_error

# ``SnapshotSpec`` lives in the stdlib-only ``stt_server.snapshot`` (the backends
# import it from there); re-exported here for existing callers.
from .snapshot import (
    PREFETCH_REPO_ATTR,
    SafetensorsWeights,
    SnapshotSpec,
    check_plain_filenames,
    download_phase,
    mark_model_invalid,
    tag_prefetch_repo,
)

__all__ = ["SnapshotSpec", "check_spec", "fetch_spec", "run_prefetch", "specs_for"]

logger = logging.getLogger("stt_server.prefetch")

_PROGRESS_INTERVAL_S = 0.3


def _resolved(spec: SnapshotSpec, path: str | Path) -> SnapshotSpec:
    """``spec`` with its filenames taken from the snapshot's ``config.json``.

    Raises ``FileNotFoundError``/``ValueError``/``KeyError`` when the config is
    missing, not a JSON object, or does not name what the loader needs.
    """
    if spec.resolve is None:
        return spec
    config = json.loads((Path(path) / "config.json").read_text())
    if not isinstance(config, dict):
        # Valid JSON that is not an object (``null``, a list): as unusable as a
        # corrupt file, and ``resolve`` is only defined for a mapping.
        raise ValueError(f"{spec.repo_id} config.json is not a JSON object")
    # The names become ``allow_patterns`` and ``fnmatch`` patterns: refuse
    # anything that is not a literal plain filename.
    names = check_plain_filenames(tuple(spec.resolve(config)), source=f"{spec.repo_id} config.json")
    return replace(spec, allow_patterns=names, required=names, resolve=None)


def _validated(spec: SnapshotSpec, path: str | Path, *, what: str) -> SnapshotSpec:
    """``_resolved`` + the completeness check, for a fetched or local snapshot.

    Any failure means the snapshot on disk is unusable, so it is tagged
    ``ModelInvalidError`` (not a download error: nothing was being fetched).
    """
    try:
        spec = _resolved(spec, path)
        if not _complete(path, spec.required):
            missing = ", ".join(_describe(entry) for entry in spec.required)
            raise FileNotFoundError(f"{what} is missing {missing}")
    except Exception as exc:
        mark_model_invalid(exc)
        raise
    return spec


def is_local_model(model: str, *, backend: str | None = None) -> bool:
    """True when ``model`` names a local path rather than a hub repo id.

    A backend whose registry entry has ``local_model_paths=False`` (moonshine,
    kyutai) takes a model name, never a path, so a bare name that happens to exist
    in the cwd stays a name; only an explicit path form (``/``, ``./``, ``../``,
    ``~``) is still read as a path, and ``local_specs_for`` then refuses it."""
    if model.startswith(("/", "./", "../", "~")):
        return True
    from .backends import BACKENDS

    entry = BACKENDS.get(backend) if backend is not None else None
    if entry is not None and not entry.local_model_paths:
        return False
    return Path(model).expanduser().exists()


def _module_specs(loaded, model: str | None) -> list[SnapshotSpec]:
    """The imported backend module's ``prefetch_specs(model)`` (none for echo,
    which takes no model: an explicit one is refused, never ignored)."""
    if loaded.module is None:
        if model is not None:
            raise ConfigError(f"the echo backend takes no model (got {model!r}); drop --model")
        return []
    return list(loaded.module.prefetch_specs(model))


def specs_for(backend: str, model: str | None) -> list[SnapshotSpec]:
    """Every snapshot ``backend`` needs to start ``model`` without the network.

    An unknown ``backend`` raises ``ConfigError`` (from ``import_backend``)."""
    from .backends import import_backend

    return _module_specs(import_backend(backend), model)


def local_specs_for(backend: str, model: str) -> list[SnapshotSpec]:
    """Attach an explicit local directory to the backend's structural specs."""
    from .backends import import_backend

    loaded = import_backend(backend)
    if not loaded.entry.local_model_paths:
        raise ConfigError(f"the {backend} backend does not support local model paths")
    try:
        path = Path(model).expanduser()
    except RuntimeError:
        # ``~user/...`` for a user with no home directory: an explicit local
        # reference that does not exist (``cached: false`` / ModelInvalidError),
        # not a crash reported as BackendStartError.
        path = Path(model)
    return [replace(spec, local_path=str(path)) for spec in _module_specs(loaded, model)]


# --- patchable seams -------------------------------------------------------------


def _snapshot_download(spec: SnapshotSpec, *, local_files_only: bool) -> str:
    from huggingface_hub import snapshot_download  # type: ignore

    return str(
        snapshot_download(
            spec.repo_id,
            revision=spec.revision,
            allow_patterns=list(spec.allow_patterns) if spec.allow_patterns else None,
            local_files_only=local_files_only,
        )
    )


def _remote_files(spec: SnapshotSpec) -> list[tuple[str, int, str | None]]:
    """``(path, size, blob_id)`` of the files the snapshot will hold (for progress).

    ``blob_id`` is the file's name under the cache's ``blobs/`` dir (the LFS
    sha256, else the git blob id), or ``None`` when the hub did not report one.
    """
    from huggingface_hub import HfApi  # type: ignore

    files = []
    for entry in HfApi().list_repo_tree(spec.repo_id, revision=spec.revision, recursive=True):
        size = getattr(entry, "size", None)
        if size is None:
            continue  # a folder
        lfs = getattr(entry, "lfs", None)
        size = _lfs_field(lfs, "size") or size
        blob_id = _lfs_field(lfs, "sha256") or getattr(entry, "blob_id", None)
        if spec.allow_patterns and not any(
            fnmatch.fnmatch(entry.path, p) for p in spec.allow_patterns
        ):
            continue
        files.append((entry.path, int(size), blob_id))
    return files


def _lfs_field(lfs: Any, name: str) -> Any:
    """``lfs.<name>`` for both the object and the TypedDict forms of ``BlobLfsInfo``."""
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get(name)
    return getattr(lfs, name, None)


def _repo_cache_dir(repo_id: str) -> Path:
    from huggingface_hub import constants  # type: ignore

    return Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))


def _snapshot_size(path: str | Path) -> int:
    """Bytes in a snapshot folder (follows its symlinks into ``blobs/``)."""
    total = 0
    for p in Path(path).rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


_RequiredEntry = str | tuple[str, ...] | SafetensorsWeights


def _alternatives(entry: str | tuple[str, ...]) -> tuple[str, ...]:
    """A ``required`` entry as its globs: a string is one glob, taken literally."""
    return (entry,) if isinstance(entry, str) else tuple(entry)


def _describe(entry: _RequiredEntry) -> str:
    if isinstance(entry, SafetensorsWeights):
        return f"{entry.name} (or every shard {entry.index} names)"
    return " or ".join(_alternatives(entry))


def _shards_complete(root: Path, names: set[str], entry: SafetensorsWeights) -> bool:
    if entry.index not in names:
        return entry.name in names
    try:
        weight_map = json.loads((root / entry.index).read_text())["weight_map"]
        shards = set(weight_map.values())
        # The names come from a downloaded file and are compared as paths: a
        # traversal or glob could match a file the loader never opens.
        check_plain_filenames(tuple(shards), source=f"{entry.index}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False  # an unreadable index is an incomplete snapshot
    return bool(shards) and shards <= names


def _complete(path: str | Path, required: tuple[_RequiredEntry, ...]) -> bool:
    """Every ``required`` entry is met: a glob matches a file, a tuple entry needs
    any one of its globs, and a ``SafetensorsWeights`` entry needs all its shards."""
    root = Path(path)
    names = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    return all(
        _shards_complete(root, set(names), entry)
        if isinstance(entry, SafetensorsWeights)
        else any(fnmatch.fnmatch(n, alt) for n in names for alt in _alternatives(entry))
        for entry in required
    )


# --- check / fetch ---------------------------------------------------------------


def check_spec(spec: SnapshotSpec) -> dict[str, Any]:
    """Offline cache probe for one snapshot.

    ``ImportError`` and a config error (a malformed Hub repo id or revision,
    ``errors.is_config_error``) propagate, so ``--check`` and a fetch classify
    bad input the same way; any other probe failure is a cache miss. The one
    exception is a spec with a ``check`` callable (``moonshine``): the backend
    decides what a miss is (``None``), and every exception it raises propagates
    (a corrupt snapshot is tagged ``mark_model_invalid``)."""
    row: dict[str, Any] = {
        "event": "check",
        "repo": spec.repo_id,
        "revision": spec.revision,
        "kind": spec.kind,
        "required": True,
        "cached": False,
        "path": None,
        "size_bytes": 0,
    }
    if spec.local_path is None and spec.check is not None:
        # Non-Hub snapshot (``moonshine``): the backend's own completeness probe.
        try:
            found = spec.check(spec)
        except ImportError:
            raise
        except Exception as exc:
            # Keep a repo the backend already tagged (a whole-spec refusal names
            # the language that failed, not the spec being checked).
            tag_prefetch_repo(exc, spec.repo_id, overwrite=False)
            raise
        if found is not None:
            row.update(cached=True, path=found[0], size_bytes=found[1])
        return row
    if spec.local_path is not None:
        path = spec.local_path
        if not Path(path).is_dir():
            return row
    else:
        try:
            path = _snapshot_download(spec, local_files_only=True)
        except ImportError:
            raise
        except Exception as exc:  # noqa: BLE001 - any miss (incl. incomplete snapshot) = not cached
            if is_config_error(exc):
                # A malformed repo id / revision is bad input, not a cache miss:
                # report ``ConfigError`` exactly as a fetch does.
                tag_prefetch_repo(exc, spec.repo_id)
                raise
            logger.debug("prefetch: %s not cached (%s)", spec.repo_id, exc)
            return row
    try:
        spec = _resolved(spec, path)
    except (OSError, ValueError, KeyError) as exc:  # no/odd config.json = incomplete snapshot
        logger.debug("prefetch: %s config unreadable (%s)", spec.repo_id, exc)
        return row
    if not _complete(path, spec.required):
        return row
    row.update(cached=True, path=path, size_bytes=_snapshot_size(path))
    return row


def fetch_spec(spec: SnapshotSpec, emit: Callable[[dict], None] | None) -> dict[str, Any]:
    """Download one snapshot (resumable). ``emit`` set = JSON progress events."""
    if emit is not None:
        emit({"event": "start", "repo": spec.repo_id, "revision": spec.revision, "kind": spec.kind})
    if spec.local_path is not None:
        path = spec.local_path
        if not Path(path).is_dir():
            exc = FileNotFoundError(f"local model directory does not exist: {path}")
            mark_model_invalid(exc)
            raise exc
        spec = _validated(spec, path, what=f"{path}: local model")
        result = {
            "event": "done",
            "repo": spec.repo_id,
            "path": path,
            "size_bytes": _snapshot_size(path),
        }
        if emit is not None:
            emit(result)
        return result
    if spec.fetch is not None:
        # Non-Hub snapshot (``moonshine``): the backend downloads and verifies
        # it; the events keep the Hub path's fields.
        def relay(got: int, total: int, n_done: int, n_total: int) -> None:
            assert emit is not None
            emit(
                {
                    "event": "progress",
                    "repo": spec.repo_id,
                    "downloaded_bytes": got,
                    "total_bytes": total,
                    "files_done": n_done,
                    "files_total": n_total,
                }
            )

        with download_phase():
            path = spec.fetch(spec, relay if emit is not None else None)
        result = {
            "event": "done",
            "repo": spec.repo_id,
            "path": path,
            "size_bytes": _snapshot_size(path),
        }
        if emit is not None:
            emit(result)
        return result
    if spec.resolve is not None:
        # Fetch the (tiny) config first to learn which weight files this repo
        # names, then fetch exactly those.
        config_only = replace(spec, allow_patterns=("config.json",), required=(), resolve=None)
        with download_phase():
            config_path = _snapshot_download(config_only, local_files_only=False)
        try:
            spec = _resolved(spec, config_path)
        except Exception as exc:
            mark_model_invalid(exc)
            raise
    reporter: threading.Thread | None = None
    done = threading.Event()
    if emit is not None:
        blobs = _repo_cache_dir(spec.repo_id) / "blobs"
        # Only files not yet in the cache count: a finished blob is named by its
        # id, a partial one ``<id>.incomplete``.
        with download_phase():
            remote = _remote_files(spec)
        pending = [
            (int(f[1]), f[2] if len(f) > 2 else None)
            for f in remote
            if not ((f[2] if len(f) > 2 else None) and (blobs / f[2]).is_file())
        ]
        total = sum(size for size, _ in pending)
        files_total = len(pending)

        def measure() -> tuple[int, int]:
            got = n_done = 0
            for size, blob_id in pending:
                if blob_id is None:
                    continue  # unknown blob: counted only by the final event
                if (blobs / blob_id).is_file():
                    got += size
                    n_done += 1
                    continue
                with contextlib.suppress(OSError):
                    got += min(size, (blobs / f"{blob_id}.incomplete").stat().st_size)
            return got, n_done

        def progress(got: int, n_done: int) -> dict:
            return {
                "event": "progress",
                "repo": spec.repo_id,
                "downloaded_bytes": got,
                "total_bytes": total,
                "files_done": n_done,
                "files_total": files_total,
            }

        def report() -> None:
            while not done.wait(_PROGRESS_INTERVAL_S):
                emit(progress(*measure()))

        reporter = threading.Thread(target=report, name="prefetch-progress", daemon=True)
        reporter.start()
    try:
        with download_phase():
            path = _snapshot_download(spec, local_files_only=False)
    finally:
        done.set()
        if reporter is not None:
            reporter.join(timeout=1)
    _validated(spec, path, what=f"{spec.repo_id}: snapshot")
    if emit is not None:
        emit(progress(total, files_total))  # the download finished: report 100%
    result = {
        "event": "done",
        "repo": spec.repo_id,
        "path": path,
        "size_bytes": _snapshot_size(path),
    }
    if emit is not None:
        emit(result)
    return result


def run_prefetch(backend: str, model: str | None, *, check: bool, json_mode: bool) -> int:
    """CLI body; returns the process exit status."""
    from . import supervise

    if json_mode:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    ctx = supervise.json_channel() if json_mode else contextlib.nullcontext()
    with ctx:
        emit = supervise.emit if json_mode else None
        specs: list[SnapshotSpec] = []
        try:
            specs = (
                local_specs_for(backend, model)
                if model and is_local_model(model, backend=backend)
                else specs_for(backend, model)
            )
            return (
                _run_check(backend, model, specs, emit)
                if check
                else _run_fetch(backend, model, specs, emit)
            )
        except Exception as exc:  # noqa: BLE001 - CLI boundary: report, exit 1
            code, message = supervise.classify_startup_error(exc)
            # The hint is for Hub snapshots only; a spec with ``check``/``fetch``
            # callables (``moonshine``) never touches ``huggingface_hub``.
            non_hub = any(sp.check is not None or sp.fetch is not None for sp in specs)
            if code == supervise.CODE_MODULE_NOT_FOUND and not non_hub:
                message = (
                    f"{message} (prefetch needs huggingface_hub, which every model extra installs)"
                )
            repo = getattr(exc, PREFETCH_REPO_ATTR, None)
            if emit is not None:
                emit({"event": "error", "code": code, "message": message, "repo": repo})
            else:
                print(f"stt_server: prefetch failed: {message}", file=sys.stderr)
            return 1


def _run_check(backend: str, model: str | None, specs: list[SnapshotSpec], emit) -> int:
    rows = [check_spec(s) for s in specs]
    summary = {
        "event": "summary",
        "backend": backend,
        "model": model,
        "cached": all(r["cached"] for r in rows),
        "size_bytes": sum(r["size_bytes"] for r in rows),
    }
    if emit is not None:
        for r in rows:
            emit(r)
        emit(summary)
        return 0
    for r in rows:
        print(
            f"{r['kind']:<6} {r['repo']}@{r['revision'] or 'main'}: {'cached' if r['cached'] else 'missing'}"
        )
    print(
        f"{backend}: {'cached' if summary['cached'] else 'not cached'}"
        f" ({summary['size_bytes'] / 1e6:.1f} MB on disk)"
    )
    return 0


def _run_fetch(backend: str, model: str | None, specs: list[SnapshotSpec], emit) -> int:
    total = 0
    for spec in specs:
        if emit is None:
            print(f"prefetch: {spec.kind} {spec.repo_id}@{spec.revision or 'main'}")
        try:
            total += fetch_spec(spec, emit)["size_bytes"]
        except ImportError:
            raise
        except Exception as exc:
            # Origin tags (download vs unusable snapshot) are set where the
            # failure happened inside ``fetch_spec``; only attach the repo here,
            # unless the raiser already named one (see ``check_spec``).
            tag_prefetch_repo(exc, spec.repo_id, overwrite=False)
            raise
    if emit is not None:
        emit(
            {
                "event": "complete",
                "backend": backend,
                "model": model,
                "cached": True,
                "size_bytes": total,
            }
        )
    else:
        print(f"prefetch: {backend} ready ({total / 1e6:.1f} MB)")
    return 0
