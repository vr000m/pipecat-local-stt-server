"""Model-snapshot contract shared by the backends, ``prefetch`` and ``supervise``.

Stdlib-only, so a backend module can import it at load time without pulling the
CLI-level ``prefetch`` module (which itself imports the backends) and without
importing ``huggingface_hub``.

- :class:`SnapshotSpec` is what a backend's module-level
  ``prefetch_specs(model) -> list[SnapshotSpec]`` returns.
- :func:`download_phase` / :func:`mark_download_phase` tag an exception as
  raised by a model fetch, so ``supervise.classify_startup_error`` can report a
  bare builtin ``ConnectionError``/``TimeoutError`` as ``ModelDownloadError``.
  Wrap only the call that fetches (or fetches-and-loads) weights, never a
  decode.
- :func:`mark_model_invalid` tags a failure where the fetched snapshot itself is
  unusable (incomplete, a corrupt or incomplete ``config.json``): reported as
  ``ModelInvalidError``, neither a download nor a backend-start failure.
- :func:`snapshot_complete` / :func:`missing_required` are the one completeness
  predicate: ``prefetch`` (cached or not) and the ``mlx-audio`` loader (refuse to
  load) both call it, so what counts as a usable snapshot cannot differ between
  the cache check and serving.
- :func:`is_local_model` is the one local-path-or-Hub-id decision, shared by
  ``prefetch`` and the backends that resolve snapshots themselves.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SafetensorsWeights:
    """A ``required`` entry for safetensors weights, sharded or not.

    Met when, with ``index`` present, it parses to an object whose ``weight_map``
    is a non-empty mapping, every value of which is a plain top-level
    ``*.safetensors`` filename (not ``index`` itself, not in ``exclude``) that is
    on disk; or, with no ``index``, when at least one top-level ``*.safetensors``
    file outside ``exclude`` exists. Anything unreadable or malformed is unmet.

    The no-index rule follows the ``mlx-audio`` loader, which loads every
    top-level ``*.safetensors`` it finds (so ``weights.safetensors`` is as good as
    ``model.safetensors``) and non-strictly: a glob such as ``*.safetensors``
    cannot express the sharded case, since one shard matches it and the loader
    would then start with random weights in place of the missing ones.
    ``exclude`` names files that ship beside the weights but are never weights
    (Cohere's calibration-only ``fp8_scales.safetensors``).
    """

    index: str = "model.safetensors.index.json"
    exclude: tuple[str, ...] = ("fp8_scales.safetensors",)


@dataclass(frozen=True)
class SnapshotSpec:
    """One model snapshot a backend needs before it can decode offline (a Hugging
    Face snapshot unless ``check``/``fetch`` are set)."""

    repo_id: str
    revision: str | None = None  # None = the repo's main branch, as the loaders use
    #: ``None`` downloads the whole repo (what ``mlx_whisper`` does).
    allow_patterns: tuple[str, ...] | None = None
    #: What must be on disk for the snapshot to count as cached. Each entry is a
    #: glob that must match a file (path relative to the snapshot root), or a
    #: tuple of globs of which at least one must match: ``mlx_whisper`` reads
    #: ``weights.safetensors``, else ``weights.npz``, so it requires
    #: ``("weights.safetensors", "weights.npz")``. Alternatives are structural
    #: (a tuple), never an in-band delimiter in a string. A
    #: :class:`SafetensorsWeights` entry checks a possibly sharded checkpoint
    #: against its index. Checked explicitly because older ``huggingface_hub``
    #: releases return a partial snapshot folder from ``local_files_only=True``.
    required: tuple[str | tuple[str, ...] | SafetensorsWeights, ...] = ()
    kind: str = "model"
    #: Set only for an explicit local model reference. It bypasses Hub calls but
    #: still uses this backend-owned spec's ``required`` completeness patterns.
    local_path: str | None = None
    #: For repos whose weight filenames live in their own ``config.json`` (Kyutai:
    #: ``moshi_name`` may be a ``.q4``/``.q8`` variant). Called with the parsed
    #: config, it returns the exact filenames to fetch and require, replacing
    #: ``allow_patterns``/``required``. ``config.json`` is fetched first. The
    #: names must be literal plain filenames (no path separators, glob
    #: characters or ``|``): they are used as ``allow_patterns`` and matched
    #: with ``fnmatch``.
    resolve: Callable[[dict], tuple[str, ...]] | None = None
    #: For backends whose weights do not come from the Hugging Face Hub
    #: (``moonshine``: the package's own CDN for weights, its wheel's manifest for sizes and CRC32C). When set, ``prefetch``
    #: calls it instead of the Hub probe: it is given this spec and returns
    #: ``(path, size_bytes)`` of a complete snapshot, or ``None`` when files are
    #: missing or incomplete. A snapshot that is present but corrupt raises an
    #: exception tagged with :func:`mark_model_invalid`. ``allow_patterns``,
    #: ``required``, ``resolve`` are ignored when it is set.
    check: Callable[[SnapshotSpec], tuple[str, int] | None] | None = None
    #: Counterpart of ``check`` for a fetch. Given this spec and an optional
    #: ``progress(downloaded_bytes, total_bytes, files_done, files_total)``
    #: callback (``None`` when no JSON progress was requested), it downloads
    #: what is missing and returns the snapshot's path. It reports progress with
    #: the same meaning as the Hub path (only not-yet-cached files count) and a
    #: final 100% event; a corrupt result raises an exception tagged with
    #: :func:`mark_model_invalid`. ``prefetch`` emits ``start`` and ``done`` and
    #: runs the call inside :func:`download_phase`.
    fetch: (
        Callable[
            [SnapshotSpec, Callable[[int, int, int, int], None] | None],
            str,
        ]
        | None
    ) = None

    def __post_init__(self) -> None:
        # ``prefetch`` picks the check and the fetch path independently, so a spec
        # with only one would send the other down the Hugging Face path.
        if (self.check is None) != (self.fetch is None):
            raise ValueError(f"SnapshotSpec {self.repo_id!r}: set both check and fetch, or neither")


DOWNLOAD_PHASE_ATTR = "_stt_download_phase"
MODEL_INVALID_ATTR = "_stt_model_invalid"
PREFETCH_REPO_ATTR = "_stt_prefetch_repo"


def _tag(exc: BaseException, attr: str, value: object = True) -> None:
    try:
        setattr(exc, attr, value)
    except AttributeError:  # exotic exception without a __dict__: stay unmarked
        pass


def mark_download_phase(exc: BaseException) -> None:
    """Tag ``exc`` as raised while a model download was running, so a bare
    ``ConnectionError``/``TimeoutError`` is classified as ``ModelDownloadError``."""
    _tag(exc, DOWNLOAD_PHASE_ATTR)


def mark_model_invalid(exc: BaseException) -> None:
    """Tag ``exc`` as "the model snapshot is unusable" (``ModelInvalidError``)."""
    _tag(exc, MODEL_INVALID_ATTR)


def tag_prefetch_repo(exc: BaseException, repo: str, *, overwrite: bool = True) -> None:
    """Tag ``exc`` with the repo ``prefetch``'s ``error`` event reports (read back
    with ``getattr(exc, PREFETCH_REPO_ATTR, None)``).

    By default it overwrites any earlier tag (the raiser knows the repo). The
    prefetch drivers pass ``overwrite=False``: a tag a backend already set (the
    language that failed) wins over the spec being checked or fetched.
    """
    if not overwrite and getattr(exc, PREFETCH_REPO_ATTR, None) is not None:
        return
    _tag(exc, PREFETCH_REPO_ATTR, repo)


@contextlib.contextmanager
def download_phase() -> Iterator[None]:
    """Tag any ``Exception`` escaping the block with :func:`mark_download_phase`."""
    try:
        yield
    except Exception as exc:
        mark_download_phase(exc)
        raise


def check_plain_filenames(names: tuple[str, ...], *, source: str) -> tuple[str, ...]:
    """Return ``names`` if each is a literal, plain filename; else ``ValueError``.

    A name taken from a remote ``config.json`` is used both as a Hub filename and
    as an ``fnmatch`` pattern, so a path separator, ``..`` or a glob character
    could make a completeness check pass for a file the loader never finds.
    ``|`` is refused too: no legitimate weight file carries it, and it reads as
    an alternatives separator to anyone used to the old ``a|b`` syntax.
    """
    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or name in (".", "..")
            or any(c in name for c in "/\\*?[]|")
        ):
            raise ValueError(f"{source} names an invalid file: {name!r}")
    return names


# --- completeness ----------------------------------------------------------------

RequiredEntry = str | tuple[str, ...] | SafetensorsWeights


def _alternatives(entry: str | tuple[str, ...]) -> tuple[str, ...]:
    """A ``required`` entry as its globs: a string is one glob, taken literally."""
    return (entry,) if isinstance(entry, str) else tuple(entry)


def describe_required(entry: RequiredEntry) -> str:
    """``entry`` as the words an error message uses for it."""
    if isinstance(entry, SafetensorsWeights):
        return f"*.safetensors weights (or every shard {entry.index} names)"
    return " or ".join(_alternatives(entry))


def _is_weight_file(name: object, entry: SafetensorsWeights) -> bool:
    """A plain top-level ``*.safetensors`` filename that may hold weights."""
    if not isinstance(name, str) or not name.endswith(".safetensors"):
        return False
    try:
        check_plain_filenames((name,), source=entry.index)
    except ValueError:
        return False
    return name != entry.index and name not in entry.exclude


def _weights_present(root: Path, entry: SafetensorsWeights) -> bool:
    index = root / entry.index
    if not index.is_file():
        return any(p.is_file() and _is_weight_file(p.name, entry) for p in root.glob("*"))
    try:
        weight_map = json.loads(index.read_text()).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return False  # unreadable, not JSON, or not an object
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    shards = set(weight_map.values())
    # Names from a downloaded file are compared as paths: a traversal, glob or
    # non-weight file (``config.json``) could pass for a file the loader never
    # reads as weights.
    return all(_is_weight_file(s, entry) and (root / s).is_file() for s in shards)


def missing_required(path: str | Path, required: tuple[RequiredEntry, ...]) -> list[str]:
    """``describe_required`` of every ``required`` entry ``path`` does not meet
    (all of them when ``path`` is not a directory)."""
    root = Path(path)
    if not root.is_dir():
        return [describe_required(e) for e in required]
    names = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    missing = []
    for entry in required:
        if isinstance(entry, SafetensorsWeights):
            met = _weights_present(root, entry)
        else:
            met = any(fnmatch.fnmatch(n, alt) for n in names for alt in _alternatives(entry))
        if not met:
            missing.append(describe_required(entry))
    return missing


def snapshot_complete(path: str | Path, required: tuple[RequiredEntry, ...]) -> bool:
    """Every ``required`` entry is met: a glob matches a file, a tuple entry needs
    any one of its globs, and a :class:`SafetensorsWeights` entry needs its
    weights as that class defines them."""
    return not missing_required(path, required)


# --- local path or Hub id --------------------------------------------------------

_EXPLICIT_PATH_PREFIXES = ("/", "./", "../", "~")


def is_local_model(model: str, *, backend: str | None = None) -> bool:
    """True when ``model`` names a local directory rather than a Hub repo id.

    - An explicit path form (``/``, ``./``, ``../``, ``~``) is always local.
    - A pinned default (a ``PINNED_REVISIONS`` key) is always a Hub id, even when
      a directory of that name exists in the working directory: the pin is what
      the release was tested against, and a stray directory must not replace it.
    - A backend whose registry entry has ``local_model_paths=False`` (moonshine,
      kyutai) takes a name, never a bare path.
    - Otherwise a bare name is local when it exists.
    """
    if model.startswith(_EXPLICIT_PATH_PREFIXES):
        return True
    from .backends import BACKENDS, PINNED_REVISIONS

    if model in PINNED_REVISIONS:
        return False
    entry = BACKENDS.get(backend) if backend is not None else None
    if entry is not None and not entry.local_model_paths:
        return False
    return Path(model).exists()
