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
  predicate: ``prefetch`` (cached or not) and the backends' snapshot resolution
  (``backends._mlx_loader``: refuse to load) both call it, so what counts as a usable snapshot cannot differ between
  the cache check and serving.
- :func:`file_state` is the one classification of every file the predicate
  reads (and of ``config.json`` wherever it is parsed): a path that exists in
  any form but is not a readable regular file, or a symlink resolving to one,
  is present but unusable, never absent, and is never opened.
- :func:`local_model_path` is the one conversion of a local ``--model``
  reference to a directory. Whether a reference is local is decided by
  ``stt_server.backends.model_is_local`` (it needs the registry), so this module
  imports nothing from the backends.
"""

from __future__ import annotations

import contextlib
import enum
import fnmatch
import json
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SafetensorsWeights:
    """A ``required`` entry for a loader's weight files, sharded or not.

    The entry checks exactly the files the loader reads. ``W`` is the set of
    top-level entries matching ``pattern`` the way the loaders' globs match them
    (a leading-dot name only when ``pattern`` starts with a dot; never ``index``
    itself). The entry is met when every member of ``W`` is usable
    (:func:`file_state`: the loader would crash on a directory, a dangling link
    or an unreadable file) and:

    - with ``index`` present in any form, it is usable and parses to an object
      whose ``weight_map`` is a
      non-empty mapping of string values, the set of those values equals ``W``
      exactly (a listed file missing from disk fails, and so does an unlisted
      weight file on disk, which the loader would merge too), and the shard sets
      of ``W`` are complete (below). Anything unreadable is unmet;
    - with no ``index``, ``W`` is non-empty and its shard sets are complete;
    - with ``W`` empty and no ``index``, when ``npz_fallback`` is set and a
      top-level ``*.npz`` exists, every one usable and their shard sets complete.

    Shard sets: a name of the Hugging Face shard form ``<stem>-NNNNN-of-MMMMM<ext>``
    belongs to the set ``(<stem>, MMMMM)``. Every such set must hold all of
    ``1..MMMMM``, and one ``<stem>`` must not appear with two different totals.
    So a lone shard never passes, with or without its index, while a single
    plain file (``model.safetensors``, ``weights.safetensors``) does.

    Why: the ``mlx-audio`` loaders ignore the index. They read every matching
    file (Cohere: sorted ``model*.safetensors``; the generic loader: every
    ``*.safetensors``, else every ``*.npz``) and merge them with ``dict.update``,
    non-strictly. A missing shard leaves randomly initialised weights, and an
    extra file overwrites tensors of the same name. ``npz_fallback`` mirrors the
    generic loader's ``*.npz`` fallback.

    Limit: with no index, what a plain (non-shard-form) file holds cannot be
    read off its name. A stale extra file is accepted, and so is a lone
    ``fp8_scales.safetensors`` that the generic loader would take as the
    weights. A Hub snapshot holds one revision's files, so this concerns
    hand-made local directories.
    """

    index: str = "model.safetensors.index.json"
    pattern: str = "*.safetensors"
    npz_fallback: bool = False


@dataclass(frozen=True)
class RequiredIfConfig:
    """A ``required`` entry that applies only to one checkpoint format: when the
    snapshot's ``config.json`` is a JSON object whose ``key`` equals ``equals``,
    every glob in ``files`` must match a file (the same rule as a plain string
    entry). Example: mlx-audio's Nemotron loader reads ``tokenizer.json`` and
    ``processor_config.json`` only for ``model_type: nemotron_asr_streaming``.

    Not triggered (met) when ``config.json`` is absent, unusable, not JSON or
    not an object, or when the value differs. That is deliberate: ``config.json``
    has its own ``required`` entry (:class:`ConfigObject` or
    :class:`ConfigEquals`) and its own load error, so reporting these files as
    well would name a second, guessed cause for one fault.
    """

    key: str
    equals: object
    files: tuple[str, ...]


@dataclass(frozen=True)
class ConfigObject:
    """A ``required`` entry for a ``config.json`` the loader parses as a mapping:
    met only when it is usable (:func:`file_state`) and parses to a JSON object.
    Absent, unusable, not UTF-8, not JSON, or valid JSON that is not an object
    are all unmet, so ``prefetch --check`` never calls ready a snapshot whose
    loader would fail on its config."""


@dataclass(frozen=True)
class ConfigEquals:
    """A ``required`` entry naming the checkpoint's architecture: met only when
    ``config.json`` meets :class:`ConfigObject` and its ``key`` equals
    ``equals``. A missing key or any other value is unmet.

    Why: ``mlx_audio.stt.load`` picks the model class from ``config.json``
    (``model_type``), not from the backend that asked, so a checkpoint of
    another architecture with the right file names would load and serve under
    the wrong backend, silently ignoring that backend's options."""

    key: str
    equals: object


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
    #: against its index; a :class:`RequiredIfConfig` entry applies to one
    #: ``config.json`` format only; :class:`ConfigObject` / :class:`ConfigEquals`
    #: require a parseable ``config.json`` (of one architecture). A glob matches
    #: only a usable file (:func:`file_state`). Checked explicitly because older
    #: ``huggingface_hub`` releases return a partial snapshot folder from
    #: ``local_files_only=True``.
    required: tuple[RequiredEntry, ...] = ()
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

RequiredEntry = (
    str | tuple[str, ...] | SafetensorsWeights | RequiredIfConfig | ConfigObject | ConfigEquals
)

CONFIG = "config.json"


def _alternatives(entry: str | tuple[str, ...]) -> tuple[str, ...]:
    """A ``required`` entry as its globs: a string is one glob, taken literally."""
    return (entry,) if isinstance(entry, str) else tuple(entry)


def describe_required(entry: RequiredEntry) -> str:
    """``entry`` as the words an error message uses for it."""
    if isinstance(entry, SafetensorsWeights):
        npz = ", or *.npz" if entry.npz_fallback else ""
        return f"{entry.pattern} weights (every shard of a sharded set, exactly the files {entry.index} names{npz})"
    if isinstance(entry, RequiredIfConfig):
        return f"{' and '.join(entry.files)} (config.json {entry.key} is {entry.equals!r})"
    if isinstance(entry, ConfigObject):
        return f"{CONFIG} (a JSON object)"
    if isinstance(entry, ConfigEquals):
        return f"{CONFIG} (a JSON object whose {entry.key} is {entry.equals!r})"
    return " or ".join(_alternatives(entry))


_SHARD_RE = re.compile(r"(?P<stem>.+)-(?P<n>[0-9]{5})-of-(?P<total>[0-9]{5})(?P<ext>\.[^.]+)")


def _shard_sets_complete(names: Iterable[str]) -> bool:
    """Every Hugging Face shard set among ``names`` is whole (see
    :class:`SafetensorsWeights`); names not in the shard form are not checked."""
    sets: dict[tuple[str, str], set[int]] = {}
    totals: dict[tuple[str, str], int] = {}
    for name in names:
        m = _SHARD_RE.fullmatch(name)
        if m is None:
            continue
        key = (m["stem"], m["ext"])
        total = int(m["total"])
        if totals.setdefault(key, total) != total:
            return False  # one stem, two different totals: two checkpoints mixed
        sets.setdefault(key, set()).add(int(m["n"]))
    return all(sets[key] == set(range(1, totals[key] + 1)) for key in sets)


def _glob_matches(name: str, pattern: str) -> bool:
    """``name`` matches ``pattern`` as ``glob`` matches it: a leading-dot name
    only when the pattern starts with a dot (``glob.glob`` skips hidden files,
    and the loaders' patterns never start with one)."""
    if name.startswith(".") and not pattern.startswith("."):
        return False
    return fnmatch.fnmatchcase(name, pattern)


class FileState(enum.Enum):
    """What :func:`file_state` found at a path."""

    ABSENT = "absent"
    USABLE = "usable"
    UNUSABLE = "unusable"


def file_state(path: str | Path) -> FileState:
    """Classify ``path`` without opening it. The one rule for every file the
    completeness predicate reads or requires:

    - ``ABSENT``: no directory entry at all (``lstat`` finds nothing).
    - ``USABLE``: a regular file, or a symlink that resolves to one (a Hugging
      Face cache snapshot is a directory of symlinks into ``blobs/``), that
      this process may read.
    - ``UNUSABLE``: anything else that exists: a dangling or looping symlink, a
      directory, a FIFO, a socket, a device, an unreadable regular file. Present
      but unusable is never treated as absent, and such a path is never opened,
      so a FIFO cannot block the check.
    """
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return FileState.ABSENT
    except OSError:
        return FileState.UNUSABLE
    if stat.S_ISLNK(st.st_mode):
        try:
            st = os.stat(path)
        except OSError:
            return FileState.UNUSABLE
    if not stat.S_ISREG(st.st_mode) or not os.access(path, os.R_OK):
        return FileState.UNUSABLE
    return FileState.USABLE


def _usable(path: Path) -> bool:
    return file_state(path) is FileState.USABLE


def _read_json(path: Path) -> object:
    """``path`` parsed as JSON; ``None`` when it is not usable
    (:func:`file_state`) or does not parse."""
    if not _usable(path):
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None  # vanished, not UTF-8, not JSON, or nested past the parser


def read_json_object(path: str | Path) -> dict | None:
    """``path`` parsed as a JSON object; ``None`` when it is absent, unusable
    (:func:`file_state`), does not parse, or is not an object. The one
    ``config.json`` read for the predicate, ``prefetch``'s ``resolve`` step and
    the Kyutai loader, so they cannot disagree about one file."""
    doc = _read_json(Path(path))
    return doc if isinstance(doc, dict) else None


def _index_names(index: Path) -> set[str] | None:
    """The file names ``index``'s ``weight_map`` lists; ``None`` when the index
    is unreadable, malformed, empty or lists a non-string."""
    doc = _read_json(index)
    weight_map = doc.get("weight_map") if isinstance(doc, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    names = list(weight_map.values())
    if not all(isinstance(n, str) for n in names):
        return None
    return set(names)


def _weights_present(root: Path, entries: list[Path], entry: SafetensorsWeights) -> bool:
    """Whether ``root`` (whose top-level ``entries`` are given) meets ``entry``.
    Total: never raises for any directory or index content."""
    matched = [p for p in entries if p.name != entry.index and _glob_matches(p.name, entry.pattern)]
    if not all(_usable(p) for p in matched):
        return False
    weights = {p.name for p in matched}
    index = root / entry.index
    index_state = file_state(index)
    if index_state is FileState.UNUSABLE:
        return False
    if index_state is FileState.USABLE:
        # Compared as a set of names against what is on disk: a path, a glob or
        # a non-weight file in the index can never equal a top-level weight file.
        return _index_names(index) == weights and _shard_sets_complete(weights)
    if weights:
        return _shard_sets_complete(weights)
    npz = [p for p in entries if _glob_matches(p.name, "*.npz")]
    return (
        entry.npz_fallback
        and bool(npz)
        and all(_usable(p) for p in npz)
        and _shard_sets_complete(p.name for p in npz)
    )


def _config_requires(root: Path, entry: RequiredIfConfig | ConfigEquals) -> bool:
    """Whether ``root/config.json`` is an object whose ``entry.key`` equals
    ``entry.equals`` (see :class:`RequiredIfConfig` for why anything else is
    ``False``)."""
    doc = read_json_object(root / CONFIG)
    return doc is not None and entry.key in doc and doc[entry.key] == entry.equals


def missing_required(path: str | Path, required: tuple[RequiredEntry, ...]) -> list[str]:
    """``describe_required`` of every ``required`` entry ``path`` does not meet
    (all of them when ``path`` is not a directory or cannot be listed). Total:
    never raises for any directory content."""
    root = Path(path)
    try:
        if not root.is_dir():
            raise NotADirectoryError(root)
        entries = list(root.iterdir())
        names = [str(p.relative_to(root)) for p in root.rglob("*") if _usable(p)]
    except OSError:
        return [describe_required(e) for e in required]

    def globs_met(entry: str | tuple[str, ...]) -> bool:
        return any(fnmatch.fnmatch(n, alt) for n in names for alt in _alternatives(entry))

    missing = []
    for entry in required:
        try:
            if isinstance(entry, SafetensorsWeights):
                met = _weights_present(root, entries, entry)
            elif isinstance(entry, RequiredIfConfig):
                met = not _config_requires(root, entry) or all(globs_met(f) for f in entry.files)
            elif isinstance(entry, ConfigEquals):
                met = _config_requires(root, entry)
            elif isinstance(entry, ConfigObject):
                met = read_json_object(root / CONFIG) is not None
            else:
                met = globs_met(entry)
        except OSError:
            met = False
        if not met:
            missing.append(describe_required(entry))
    return missing


def snapshot_complete(path: str | Path, required: tuple[RequiredEntry, ...]) -> bool:
    """Every ``required`` entry is met: a glob matches a usable file
    (:func:`file_state`), a tuple entry needs any one of its globs, and a
    :class:`SafetensorsWeights`, :class:`RequiredIfConfig`, :class:`ConfigObject`
    or :class:`ConfigEquals` entry as that class defines it."""
    return not missing_required(path, required)


# --- local path ------------------------------------------------------------------


def local_model_path(model: str) -> Path:
    """The directory a local ``--model`` reference names, ``~`` expanded.

    ``~user/...`` for a user with no home directory makes ``expanduser`` raise
    ``RuntimeError``; that reference is kept as written, so it is reported as a
    missing local directory (``cached: false`` / ``ModelInvalidError``) rather
    than a crash. Whether ``model`` is local at all is
    ``stt_server.backends.model_is_local``'s decision.
    """
    try:
        return Path(model).expanduser()
    except RuntimeError:
        return Path(model)
