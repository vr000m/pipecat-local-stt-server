"""Corpus, WAV and word-edit helpers shared by the ASR benchmark commands.

Every helper raises an ordinary exception. A command turns it into its own exit.
"""

from __future__ import annotations

import os
import re
import stat
import sys
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from stt_server import protocol as P

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Directories known to hold PII-bearing corpora — refuse these by default.
# ``docs/benchmarks`` is anchored to the repo root (derived from this file's
# location), NOT the process cwd: the script is runnable by absolute path from
# anywhere, and a cwd-relative guard would silently fail to refuse the real
# PII corpus whenever the caller is outside the repo root.
_PII_CORPUS_ROOTS = (
    (_REPO_ROOT / "docs" / "benchmarks").resolve(),
    Path(os.path.expanduser("~/koda-data")).resolve(),
)

# The RIFF or data size a WAV header keeps when its writer could not seek back to
# fill it in, such as ffmpeg writing to a pipe. Audio with no recorded data size
# runs to the end of the RIFF chunk, or of the file when that size is unknown too.
_UNKNOWN_WAV_BYTES = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\w']+")


def normalize_words(text: str) -> list[str]:
    """Lowercase and split on runs outside word characters and apostrophes."""
    return [w for w in _WORD_RE.split(text.lower()) if w]


def word_edit_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return the Levenshtein word edit count and reference word count."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    # Classic edit-distance DP over the two token sequences.
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        curr = [i]
        for j, h in enumerate(hyp, start=1):
            cost = 0 if r == h else 1
            curr.append(
                min(
                    prev[j] + 1,  # deletion
                    curr[j - 1] + 1,  # insertion
                    prev[j - 1] + cost,  # substitution / match
                )
            )
        prev = curr
    return prev[-1], len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return WER, treating insertions against an empty reference as a full miss."""
    edits, words = word_edit_counts(reference, hypothesis)
    return edits / words if words else float(edits > 0)


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


@dataclass
class Utterance:
    stem: str
    audio_path: Path
    reference: str | None  # None when no .txt sidecar exists
    allow_pii: bool = False


class CorpusError(ValueError):
    """The selected corpus cannot be used."""


class CorpusPrivacyError(CorpusError):
    """The selected corpus path leads into a protected root."""


class NotRegularFileError(ValueError):
    """The input exists, but it is not a regular file."""


def open_regular_input(path: Path, *, dir_fd: int | None = None, nofollow: bool = False):
    flags = os.O_RDONLY | os.O_NONBLOCK
    if nofollow:
        flags |= os.O_NOFOLLOW
    # Opening a socket or an unreadable directory fails before fstat can name its
    # type. A symlink is left to O_NOFOLLOW, which refuses it.
    mode = os.stat(path, dir_fd=dir_fd, follow_symlinks=not nofollow).st_mode
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise NotRegularFileError(f"{path}: expected a regular file")
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NotRegularFileError(f"{path}: expected a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def open_wav_pcm16(path: Path, *, max_bytes: int | None = None, allow_pii: bool = False):
    with _open_corpus_input(path, allow_pii=allow_pii) as stream, wave.open(stream, "rb") as wf:
        if wf.getnchannels() != P.AUDIO_CHANNELS:
            raise ValueError(f"{path}: expected mono, got {wf.getnchannels()} ch")
        if wf.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {wf.getsampwidth() * 8}-bit")
        if wf.getframerate() != P.AUDIO_SAMPLE_RATE_HZ:
            raise ValueError(
                f"{path}: expected {P.AUDIO_SAMPLE_RATE_HZ} Hz, got {wf.getframerate()} Hz"
            )
        frame_bytes = P.AUDIO_CHANNELS * P.AUDIO_SAMPLE_WIDTH_BYTES
        riff = wf._data_chunk.file
        riff_bytes = riff.chunksize - riff.tell()
        file_bytes = os.fstat(stream.fileno()).st_size - stream.tell()
        # wave exposes only the rounded-down frame count through its public API.
        pcm_bytes = wf._data_chunk.chunksize
        if pcm_bytes == _UNKNOWN_WAV_BYTES:
            pcm_bytes = file_bytes if riff.chunksize == _UNKNOWN_WAV_BYTES else riff_bytes
        if pcm_bytes % frame_bytes:
            raise ValueError(f"{path}: PCM data size is not frame-aligned")
        if max_bytes is not None and not 0 < pcm_bytes <= max_bytes:
            raise ValueError(f"{path}: expected nonempty audio of supported audio size")
        if pcm_bytes > min(riff_bytes, file_bytes):
            raise ValueError(f"{path}: truncated PCM data")
        yield wf, pcm_bytes


def read_wav_pcm16(path: Path, *, max_bytes: int | None = None, allow_pii: bool = False) -> bytes:
    """Read 16 kHz mono PCM16LE, optionally enforcing a payload limit before reading."""
    with open_wav_pcm16(path, max_bytes=max_bytes, allow_pii=allow_pii) as (wf, pcm_bytes):
        pcm = wf.readframes(pcm_bytes // (wf.getnchannels() * wf.getsampwidth()))
        if len(pcm) != pcm_bytes:
            raise ValueError(f"{path}: truncated PCM data")
        return pcm


def _resolve_corpus_path(path: Path, *, allow_pii: bool) -> Path:
    target = path.resolve()
    if not allow_pii:
        for root in _PII_CORPUS_ROOTS:
            if target.is_relative_to(root):
                raise _protected_corpus_error(target, root)
    return target


def _protected_corpus_error(path: Path, root: Path) -> CorpusPrivacyError:
    return CorpusPrivacyError(
        f"refusing PII-bearing corpus path {path} (under {root}); "
        "pass --allow-pii-corpus to override"
    )


@contextmanager
def _open_corpus_directory(path: Path, *, allow_pii: bool):
    protected = {}
    if not allow_pii:
        for root in _PII_CORPUS_ROOTS:
            try:
                info = root.stat()
            except FileNotFoundError:
                continue
            protected[info.st_dev, info.st_ino] = root

    def check_directory(fd: int) -> None:
        if protected:
            info = os.fstat(fd)
            root = protected.get((info.st_dev, info.st_ino))
            if root is not None:
                raise _protected_corpus_error(path, root)

    # Traverse without requiring read permission on an ancestor. Each open
    # stays relative to its checked parent and refuses replacement symlinks.
    search = getattr(os, "O_SEARCH", None)
    if search is None:
        if sys.platform == "darwin":
            # Some Python.org builds omit both constants. Darwin's fcntl.h
            # defines O_SEARCH as O_EXEC (0x40000000) combined with O_DIRECTORY.
            search = getattr(os, "O_EXEC", 0x40000000)
        else:
            search = getattr(os, "O_PATH", os.O_RDONLY)
    flags = search | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor, flags)
    try:
        check_directory(directory)
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
            check_directory(directory)
        yield directory
    finally:
        os.close(directory)


def _open_corpus_input(path: Path, *, allow_pii: bool):
    target = _resolve_corpus_path(path, allow_pii=allow_pii)
    with _open_corpus_directory(target.parent, allow_pii=allow_pii) as directory:
        return open_regular_input(Path(target.name), dir_fd=directory, nofollow=True)


def load_corpus(
    corpus_dir: Path, *, allow_pii: bool, max_reference_bytes: int | None = None
) -> list[Utterance]:
    """Discover ``<stem>.wav`` / ``<stem>.txt`` pairs under ``corpus_dir``.

    Raises :class:`CorpusError` when it is missing, empty or protected.
    """
    corpus_dir = _resolve_corpus_path(corpus_dir, allow_pii=allow_pii)
    try:
        with _open_corpus_directory(corpus_dir, allow_pii=allow_pii) as directory:
            # Only enumeration needs a readable handle. Open it through the
            # checked descriptor so the listing still uses the same directory.
            readable = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            try:
                names = os.listdir(readable)
            finally:
                os.close(readable)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise CorpusError(f"corpus directory not found: {corpus_dir}") from exc
    wav_names = {name for name in names if name.endswith(".wav")}
    wav_paths = [corpus_dir / name for name in sorted(wav_names)]
    pairs = [
        (
            wav,
            _resolve_corpus_path(wav, allow_pii=allow_pii),
            _resolve_corpus_path(wav.with_suffix(".txt"), allow_pii=allow_pii),
        )
        for wav in wav_paths
    ]
    utterances: list[Utterance] = []
    for wav, audio, reference_path in pairs:
        try:
            with _open_corpus_input(reference_path, allow_pii=allow_pii) as stream:
                data = stream.read(-1 if max_reference_bytes is None else max_reference_bytes + 1)
            if max_reference_bytes is not None and len(data) > max_reference_bytes:
                raise ValueError(f"{wav.stem}: reference exceeds {max_reference_bytes} bytes")
            reference = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
        except (FileNotFoundError, NotRegularFileError):
            reference = None
        if reference is None:
            print(f"warning: {wav.name!r} has no .txt reference — latency-only", file=sys.stderr)
        utterances.append(
            Utterance(stem=wav.stem, audio_path=audio, reference=reference, allow_pii=allow_pii)
        )
    # Flag orphan references (a .txt with no audio).
    for name in sorted(names):
        if name.endswith(".txt") and Path(name).with_suffix(".wav").name not in wav_names:
            print(f"warning: {name!r} has no .wav audio — skipped", file=sys.stderr)
    if not utterances:
        raise CorpusError(f"no .wav utterances found in {corpus_dir}")
    return utterances
