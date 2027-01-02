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
  reference to an absolute directory. Whether a reference is local is decided by
  ``stt_server.backends.model_is_local`` (it needs the registry), so this module
  imports nothing from the backends.
"""

from __future__ import annotations

import contextlib
import enum
import errno
import fnmatch
import glob
import json
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar


class _Entry:
    """What every ``required`` entry offers the three callers
    (:func:`_check_required`, :func:`describe_required`, :func:`missing_required`):
    ``validate`` (refuse a malformed entry), ``describe`` (the words an error
    message uses) and ``met`` (whether a snapshot directory satisfies it).

    ``needs_config`` marks an entry that calls a bad ``config.json`` met and
    leaves it to a config entry; ``provides_config`` marks that config entry.
    The "needs one" rule is over the whole ``required`` tuple, so it lives in
    :func:`_check_required`."""

    needs_config: ClassVar[bool] = False
    provides_config: ClassVar[bool] = False

    def validate(self, *, source: str) -> None:
        """``ValueError`` if the entry is malformed. Default: nothing to check."""

    def describe(self) -> str:
        raise NotImplementedError

    def met(self, root: Path, entries: list[Path]) -> bool:
        """Whether ``root`` (whose top-level ``entries`` are given) meets the
        entry. May raise ``OSError``; :func:`missing_required` treats that as
        unmet."""
        raise NotImplementedError


@dataclass(frozen=True)
class _PlainFile(_Entry):
    """A ``required`` entry written as a string: one literal file name that must
    be a usable file (:func:`file_state`). The one place a bare string is handled
    (:func:`_entry` wraps it)."""

    name: str

    def validate(self, *, source: str) -> None:
        check_plain_filenames((self.name,), source=source)

    def describe(self) -> str:
        return self.name

    def met(self, root: Path, entries: list[Path]) -> bool:
        return _usable(root / self.name)


@dataclass(frozen=True)
class SafetensorsWeights(_Entry):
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
    ``*.safetensors``, else every ``*.npz``) and merge them with ``dict.update``.
    A missing shard leaves tensors out (random weights unless the load is
    strict), and an extra file overwrites tensors of the same name.
    ``npz_fallback`` mirrors the generic loader's ``*.npz`` fallback.

    The check is at the level of file names: it never reads which tensors a
    file holds. ``_mlx_loader.load_checked`` loads strictly, so a file that
    lacks a parameter fails at load; a loader with no strict mode (mlx-whisper,
    parakeet-mlx) gets no tensor-level check.

    Limit: with no index, what a plain (non-shard-form) file holds cannot be
    read off its name. A stale extra file is accepted, and so is a lone
    ``fp8_scales.safetensors`` that the generic loader would take as the
    weights. A Hub snapshot holds one revision's files, so this concerns
    hand-made local directories.
    """

    index: str = "model.safetensors.index.json"
    pattern: str = "*.safetensors"
    npz_fallback: bool = False
    #: The loader builds its glob from the directory's own path (``glob.glob(
    #: str(dir / "*.safetensors"))``), so a ``*``, ``?`` or ``[`` in that path is
    #: a pattern: ``/models/run[1]`` is searched as ``/models/run1``. Such a
    #: directory is unmet, because the loader would read another directory or
    #: none. A loader that globs relative to the directory (``Path.glob``) is
    #: unaffected.
    globbed_path: bool = False

    def describe(self) -> str:
        npz = ", or *.npz" if self.npz_fallback else ""
        path = "; the directory path must not contain *, ? or [" if self.globbed_path else ""
        return f"{self.pattern} weights (every shard of a sharded set, exactly the files {self.index} names{npz}{path})"

    def met(self, root: Path, entries: list[Path]) -> bool:
        """Total: never raises for any directory or index content."""
        if self.globbed_path and glob.has_magic(str(root)):
            return False
        matched = [
            p for p in entries if p.name != self.index and _glob_matches(p.name, self.pattern)
        ]
        if not all(_usable(p) for p in matched):
            return False
        weights = {p.name for p in matched}
        index = root / self.index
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
            self.npz_fallback
            and bool(npz)
            and all(_usable(p) for p in npz)
            and _shard_sets_complete(p.name for p in npz)
        )


@dataclass(frozen=True)
class RequiredIfConfig(_Entry):
    """A ``required`` entry that applies only to one checkpoint format: when the
    snapshot's ``config.json`` is a JSON object whose ``key`` equals ``equals``,
    every name in ``files`` must be a usable file (the same rule as a plain
    string entry). Example: mlx-audio's Nemotron loader reads ``tokenizer.json``
    and ``processor_config.json`` only for ``model_type: nemotron_asr_streaming``.

    Not triggered (met) when ``config.json`` is absent, unusable, not JSON or
    not an object, or when the value differs. That is deliberate: ``config.json``
    has its own ``required`` entry (:class:`ConfigObject` or :class:`ConfigIn`,
    which :class:`SnapshotSpec` insists on) and its own load error, so reporting
    these files as well would name a second, guessed cause for one fault.
    """

    key: str
    equals: object
    files: tuple[str, ...]

    needs_config: ClassVar[bool] = True

    def validate(self, *, source: str) -> None:
        check_plain_filenames(self.files, source=source)

    def describe(self) -> str:
        return f"{' and '.join(self.files)} (config.json {self.key} is {self.equals!r})"

    def met(self, root: Path, entries: list[Path]) -> bool:
        return not _config_value_in(root, self.key, (self.equals,)) or all(
            _usable(root / f) for f in self.files
        )


@dataclass(frozen=True)
class FirstExisting(_Entry):
    """A ``required`` entry for a loader that opens the first of ``names`` that
    exists, the way ``Path.exists`` sees it (following a symlink, so a dangling
    link does not exist and the next name is tried). Met when that first
    existing name is usable (:func:`file_state`); unmet when it is not, even if
    a later name is usable, because the loader never falls back past a name
    that exists. Unmet when none exists. ``mlx_whisper`` opens
    ``weights.safetensors`` whenever it exists, else ``weights.npz``.

    A type of its own rather than "any one of": a later alternative is used only
    when every earlier one is absent, so "any one usable" would accept a
    snapshot whose loader opens a directory or a FIFO."""

    names: tuple[str, ...]

    def validate(self, *, source: str) -> None:
        check_plain_filenames(self.names, source=source)
        if not self.names:
            raise ValueError(f"{source}: FirstExisting names no file")

    def describe(self) -> str:
        return " (or, when it does not exist, ".join(self.names) + ")" * (len(self.names) - 1)

    def met(self, root: Path, entries: list[Path]) -> bool:
        for name in self.names:
            if os.path.exists(root / name):
                return _usable(root / name)
        return False


@dataclass(frozen=True)
class UsableIfPresent(_Entry):
    """A ``required`` entry for files a loader opens only when they are there
    (Cohere's ``processor_config.json``; mlx-audio's ``hf_quant_config.json``
    sidecar). Absent is met; present in any form, it must be usable
    (:func:`file_state`): a directory, a FIFO, an unreadable file or a dangling
    link is unmet. The loaders skip a dangling link; it is refused anyway, as
    one rule for every file the check reads, and no export ships one.

    ``json_objects`` names the files among ``files`` the loader parses and then
    indexes (``.get``), so a present one must also parse to a JSON object: a
    readable ``[]`` passes the loader's open and then fails its ``.get``.
    ``nested_objects`` lists ``(file, key)`` pairs the loader indexes one level
    further: when that file holds an object with ``key``, the value must be an
    object. The check goes no deeper than the loaders' own first indexing."""

    files: tuple[str, ...]
    json_objects: tuple[str, ...] = ()
    nested_objects: tuple[tuple[str, str], ...] = ()

    def validate(self, *, source: str) -> None:
        check_plain_filenames(self.files, source=source)
        named = {f for f, _ in self.nested_objects} | set(self.json_objects)
        if not named <= set(self.files) or not {f for f, _ in self.nested_objects} <= set(
            self.json_objects
        ):
            raise ValueError(
                f"{source}: UsableIfPresent json_objects/nested_objects must name its files"
            )

    def describe(self) -> str:
        objects = f"; {' and '.join(self.json_objects)} a JSON object" if self.json_objects else ""
        return f"{' and '.join(self.files)} (usable when present{objects})"

    def met(self, root: Path, entries: list[Path]) -> bool:
        if any(file_state(root / f) is FileState.UNUSABLE for f in self.files):
            return False
        for name in self.json_objects:
            if (
                file_state(root / name) is FileState.USABLE
                and read_json_object(root / name) is None
            ):
                return False
        for name, key in self.nested_objects:
            doc = read_json_object(root / name)
            if doc is not None and key in doc and not isinstance(doc[key], dict):
                return False
        return True


@dataclass(frozen=True)
class NotPhonon(_Entry):
    """A ``required`` entry for a backend that loads through ``mlx_audio.stt.load``
    and must not be redirected to its Phonon transport: met when ``config.json``
    has no Phonon ``config_schema`` and no ``packed_manifest.json`` exists in any
    form. Refusing any manifest, rather than modelling which ones mlx-audio
    takes as Phonon, keeps a stale one from changing what loads.

    Like :class:`RequiredIfConfig`, met when ``config.json`` is not a JSON
    object: its own entry reports that."""

    #: ``mlx_audio.stt.load`` loads a snapshot as Phonon (``is_phonon_model``),
    #: whatever ``model_type`` says, when ``config.json`` carries this schema or
    #: a ``packed_manifest.json`` names a packed format.
    PHONON_CONFIG_SCHEMA: ClassVar[str] = "fermion.phonon/1"
    PACKED_MANIFEST: ClassVar[str] = "packed_manifest.json"
    needs_config: ClassVar[bool] = True

    def describe(self) -> str:
        return f"a checkpoint mlx-audio does not load as Phonon (no {self.PACKED_MANIFEST})"

    def met(self, root: Path, entries: list[Path]) -> bool:
        doc = read_json_object(root / CONFIG)
        if doc is not None and doc.get("config_schema") == self.PHONON_CONFIG_SCHEMA:
            return False
        return file_state(root / self.PACKED_MANIFEST) is FileState.ABSENT


@dataclass(frozen=True)
class ConfigObject(_Entry):
    """A ``required`` entry for a ``config.json`` the loader parses as a mapping:
    met only when it is usable (:func:`file_state`) and parses to a JSON object.
    Absent, unusable, not UTF-8, not JSON, or valid JSON that is not an object
    are all unmet, so ``prefetch --check`` never calls ready a snapshot whose
    loader would fail on its config."""

    provides_config: ClassVar[bool] = True

    def describe(self) -> str:
        return f"{CONFIG} (a JSON object)"

    def met(self, root: Path, entries: list[Path]) -> bool:
        return read_json_object(root / CONFIG) is not None


@dataclass(frozen=True)
class ConfigIn(_Entry):
    """A ``required`` entry naming the checkpoint's architecture: met only when
    ``config.json`` meets :class:`ConfigObject` and its ``key`` is one of
    ``values``. A missing key or any other value is unmet.

    Why: ``mlx_audio.stt.load`` picks the model class from ``config.json``
    (``model_type``), not from the backend that asked, so a checkpoint of
    another architecture with the right file names would load and serve under
    the wrong backend, silently ignoring that backend's options, or run model
    code the backend was never written for."""

    key: str
    values: tuple[object, ...]

    provides_config: ClassVar[bool] = True

    def describe(self) -> str:
        return f"{CONFIG} (a JSON object whose {self.key} is one of {list(self.values)!r})"

    def met(self, root: Path, entries: list[Path]) -> bool:
        return _config_value_in(root, self.key, self.values)


@dataclass(frozen=True)
class SnapshotSpec:
    """One model snapshot a backend needs before it can decode offline (a Hugging
    Face snapshot unless ``check``/``fetch`` are set)."""

    repo_id: str
    revision: str | None = None  # None = the repo's main branch, as the loaders use
    #: ``None`` downloads the whole repo (what ``mlx_whisper`` does).
    allow_patterns: tuple[str, ...] | None = None
    #: What must be on disk for the snapshot to count as cached. Every entry is
    #: checked against the snapshot's top-level entries only. A string is one
    #: literal file name (no glob, no path) that must be a usable file
    #: (:func:`file_state`); a hidden name matches only when named. The typed
    #: entries: :class:`SafetensorsWeights` (a possibly sharded checkpoint,
    #: matched as ``glob.glob`` matches its pattern), :class:`FirstExisting`
    #: (the first of several names that exists), :class:`UsableIfPresent`
    #: (opened only if present), :class:`RequiredIfConfig` (one ``config.json``
    #: format only), :class:`NotPhonon`, and :class:`ConfigObject` /
    #: :class:`ConfigIn` (a parseable ``config.json``, of given architectures).
    #: Checked explicitly because older ``huggingface_hub`` releases return a
    #: partial snapshot folder from ``local_files_only=True``.
    required: tuple[RequiredEntry, ...] = ()
    kind: str = "model"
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
    #: One directory inside an ordinary Hub snapshot. ``required`` names the
    #: exact files loaded and counted by prefetch. Patterns are relative to the
    #: Hub repository. A local model directory already points at its files.
    hub_subdirectory: str | None = None
    #: The language pack these files hold, for a backend whose ``--model`` does
    #: not name it (``tinyasr``). Reported with the backend's identity.
    pack: str | None = None

    def backend_identity_metadata(self) -> dict[str, str]:
        """See ``stt_server.backend.identity_metadata``."""
        return {"pack": self.pack} if self.pack is not None else {}

    def __post_init__(self) -> None:
        # ``prefetch`` picks the check and the fetch path independently, so a spec
        # with only one would send the other down the Hugging Face path.
        if (self.check is None) != (self.fetch is None):
            raise ValueError(f"SnapshotSpec {self.repo_id!r}: set both check and fetch, or neither")
        if self.hub_subdirectory is not None:
            if (
                self.resolve is not None
                or self.check is not None
                or not self.required
                or not all(isinstance(name, str) for name in self.required)
            ):
                raise ValueError("hub_subdirectory requires a Hub snapshot with fixed file names")
            check_plain_filenames((self.hub_subdirectory,), source="hub_subdirectory")
        _check_required(self.required, source=f"SnapshotSpec {self.repo_id!r}")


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

RequiredEntry = str | _Entry

CONFIG = "config.json"


def _entry(required_entry: RequiredEntry, *, source: str = "required") -> _Entry:
    """``required_entry`` as an object with ``validate``/``describe``/``met``: a
    bare string becomes a plain-file entry (the one place strings are handled);
    anything that is not a known entry is a ``ValueError``."""
    if isinstance(required_entry, str):
        return _PlainFile(required_entry)
    if isinstance(required_entry, _Entry):
        return required_entry
    raise ValueError(f"{source}: unknown required entry {required_entry!r}")


def _check_required(required: tuple[RequiredEntry, ...], *, source: str) -> None:
    """``ValueError`` unless every entry is a known type with literal plain file
    names, and an entry that defers to the config entry has one."""
    entries = [_entry(e, source=source) for e in required]
    for e in entries:
        e.validate(source=source)
    if any(e.needs_config for e in entries) and not any(e.provides_config for e in entries):
        raise ValueError(f"{source}: a config-dependent entry needs ConfigObject or ConfigIn")


def describe_required(entry: RequiredEntry) -> str:
    """``entry`` as the words an error message uses for it."""
    return _entry(entry).describe()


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


def open_regular(path: str | Path) -> BinaryIO:
    """Open ``path`` to read; ``OSError`` unless it is a regular file.

    Opened once, non-blocking, and checked on the descriptor: a path swapped for
    a FIFO after :func:`file_state` looked at it fails instead of blocking."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", os.fspath(path))
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _read_json(path: Path) -> object:
    """``path`` parsed as UTF-8 JSON; ``None`` when it is not usable
    (:func:`file_state`) or does not parse.

    Read through :func:`open_regular`, so a path swapped after
    :func:`file_state` looked at it cannot block the read."""
    if not _usable(path):
        return None
    try:
        with open_regular(path) as stream:
            raw = stream.read()
    except OSError:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None  # not UTF-8, not JSON, or nested past the parser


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


def _config_value_in(root: Path, key: str, values: tuple[object, ...]) -> bool:
    """Whether ``root/config.json`` is an object whose ``key`` is one of
    ``values`` (see :class:`RequiredIfConfig` for why anything else is
    ``False``)."""
    doc = read_json_object(root / CONFIG)
    return doc is not None and key in doc and any(doc[key] == v for v in values)


def missing_required(path: str | Path, required: tuple[RequiredEntry, ...]) -> list[str]:
    """``describe_required`` of every ``required`` entry ``path`` does not meet
    (all of them when ``path`` is not a directory or cannot be listed). Total:
    never raises for any directory content."""
    root = Path(path)
    try:
        if not root.is_dir():
            raise NotADirectoryError(root)
        entries = list(root.iterdir())
    except OSError:
        return [describe_required(e) for e in required]

    missing = []
    for entry in required:
        e = _entry(entry)
        try:
            met = e.met(root, entries)
        except OSError:
            met = False
        if not met:
            missing.append(e.describe())
    return missing


def snapshot_complete(path: str | Path, required: tuple[RequiredEntry, ...]) -> bool:
    """Every ``required`` entry is met: a name is a usable file
    (:func:`file_state`), and a typed entry as its class defines it."""
    return not missing_required(path, required)


# --- local path ------------------------------------------------------------------


def local_model_path(model: str) -> Path:
    """The absolute directory a local ``--model`` reference names, ``~``
    expanded and made absolute against the working directory once, here, so
    no loader is ever handed a relative path it could take for a Hub id.

    ``~user/...`` for a user with no home directory makes ``expanduser`` raise
    ``RuntimeError``; that reference is kept as written, so it is reported as a
    missing local directory (``cached: false`` / ``ModelInvalidError``) rather
    than a crash. Whether ``model`` is local at all is
    ``stt_server.backends.model_is_local``'s decision.
    """
    try:
        return Path(model).expanduser().absolute()
    except RuntimeError:
        return Path(model).absolute()
