"""Measure warm commit-to-first-text, corpus WER, and local model artifact size."""

from __future__ import annotations

import argparse
import asyncio
import errno
import fcntl
import hashlib
import ipaddress
import json
import os
import platform
import re
import sys
import time
import unicodedata
import wave
from collections.abc import AsyncIterator, Callable
from contextlib import contextmanager
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from string import punctuation
from uuid import uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
from websockets.uri import parse_uri

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from scripts._benchmark_lib import (
    CorpusError,
    load_corpus,
    normalize_words,
    open_regular_input,
    open_wav_pcm16,
    read_wav_pcm16,
    word_edit_counts,
)
from stt_server import protocol as P
from stt_server.auth import check_token_chars
from stt_server.backends import DEFAULT_TINYASR_PACK
from stt_server.backends.tinyasr import VAD_FILE
from stt_server.client import TranscriptionClient

SCHEMA = 1
LANGUAGE = "en"
FRAME_BYTES = P.AUDIO_SAMPLE_RATE_HZ * P.AUDIO_SAMPLE_WIDTH_BYTES
MAX_TEXT_BYTES = 16 * 1024
MAX_SCORING_WORDS = 2048
TEXT_EVENTS = {P.EVT_TRANSCRIPT_DELTA, P.EVT_TRANSCRIPT_COMPLETED}
SESSION_ALIASES = {P.EVT_TRANSCRIPTION_SESSION_CREATED, P.EVT_TRANSCRIPTION_SESSION_UPDATED}
ERROR_CODES = {code.value for code in P.ErrorCode}


class BenchmarkError(RuntimeError):
    """The measurement did not complete as specified."""


class _DirectConnect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        # A redirect would create another handshake carrying the bearer token.
        return exc


class _LocalClient(TranscriptionClient):
    def __init__(self, *, uri: str, auth_token: str | None):
        _check_local_uri(uri)
        super().__init__(uri=uri, auth_token=auth_token)

    async def connect(self) -> dict:
        # The shared client's transport is part of Koda's pinned import surface.
        assert self._uri is not None
        headers = {"Authorization": f"Bearer {self._auth_token}"} if self._auth_token else None
        self._ws = await _DirectConnect(
            self._uri, additional_headers=headers, max_size=P.MAX_APPEND_BYTES, proxy=None
        )
        hello = await self._recv_json()
        if not isinstance(hello, dict) or hello.get("type") != P.EVT_SERVER_HELLO:
            raise BenchmarkError("expected server.hello")
        created = await self._recv_json()
        if not isinstance(created, dict) or created.get("type") != P.EVT_SESSION_CREATED:
            raise BenchmarkError("expected session.created")
        return hello

    async def _recv_json(self) -> dict:
        assert self._ws is not None
        return _decode_frame(await self._ws.recv())

    async def events(self) -> AsyncIterator[dict]:
        assert self._ws is not None
        async for raw in self._ws:
            yield _decode_frame(raw)


def _invalid_json_constant(token: str) -> None:
    raise ValueError("non-finite JSON literal")


def _decode_frame(raw: str | bytes) -> dict:
    if not isinstance(raw, str):
        raise BenchmarkError("expected a WebSocket text frame")
    try:
        event = json.loads(raw, parse_constant=_invalid_json_constant)
    except (ValueError, RecursionError):
        raise BenchmarkError("invalid JSON WebSocket text frame") from None
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise BenchmarkError("expected a server event object with a string type")
    return event


def _check_local_uri(uri: str) -> None:
    error = "--uri must be a WebSocket URL with a numeric loopback address and no userinfo"
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in uri):
        raise BenchmarkError(error)
    try:
        endpoint = parse_uri(uri)
        address = ipaddress.ip_address(endpoint.host)
    except (WebSocketException, ValueError):
        raise BenchmarkError(error) from None
    if not address.is_loopback or "%" in endpoint.host or endpoint.username is not None:
        raise BenchmarkError(error)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact_inventory(paths: list[Path]) -> list[dict]:
    rows = []
    observed = set()
    for path in paths:
        if not path.is_file():
            raise BenchmarkError(f"missing model artifact: {path}")
        target = path.resolve()
        if target in observed:
            raise BenchmarkError(f"duplicate model artifact: {path}")
        observed.add(target)
        rows.append({"name": path.name, "bytes": path.stat().st_size})
    return rows


def _check_tinyasr_artifacts(pack: str, artifacts: list[dict]) -> None:
    """Refuse a model size that is not the measured pack's."""
    expected = sorted((f"{pack}.tzf.gz", VAD_FILE))
    if sorted(row["name"] for row in artifacts) != expected:
        raise BenchmarkError(f"TinyASR artifacts must be exactly {' and '.join(expected)}")


async def _receive(events: AsyncIterator[dict]) -> dict:
    async for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise BenchmarkError("expected a server event object with a string type")
        kind = event["type"]
        if kind in SESSION_ALIASES:
            continue
        if kind in (P.EVT_ERROR, P.EVT_TRANSCRIPT_FAILED):
            error = event.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            detail = code if isinstance(code, str) and code in ERROR_CODES else kind
            raise BenchmarkError(f"server error: {detail}")
        return event
    raise BenchmarkError("server disconnected before replying")


def _scoring_word_count(text: str, field: str) -> int:
    count = len(normalize_words(text))
    if count > MAX_SCORING_WORDS:
        raise BenchmarkError(f"{field} exceeds {MAX_SCORING_WORDS} words")
    return count


async def _utterance(
    client: TranscriptionClient, events: AsyncIterator[dict], pcm: bytes
) -> tuple[str, float | None]:
    for offset in range(0, len(pcm), FRAME_BYTES):
        await client.send_audio(pcm[offset : offset + FRAME_BYTES])
    start_ns = time.perf_counter_ns()
    await client.commit()
    ack = await _receive(events)
    item = ack.get("item_id")
    if ack.get("type") != P.EVT_AUDIO_COMMITTED or not isinstance(item, str) or not item:
        raise BenchmarkError("expected an audio commit acknowledgement with an item ID")

    first = None
    while True:
        event = await _receive(events)
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000
        kind = event.get("type")
        if kind not in TEXT_EVENTS or event.get("item_id") != item:
            raise BenchmarkError("unexpected event for the committed item")
        field = "delta" if kind == P.EVT_TRANSCRIPT_DELTA else "transcript"
        text = event.get(field)
        if not isinstance(text, str):
            raise BenchmarkError(f"expected a string {field} in the transcription event")
        if len(text) > MAX_TEXT_BYTES or len(text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise BenchmarkError(f"{field} exceeds {MAX_TEXT_BYTES} bytes")
        nonempty = bool(text.strip())
        if first is None and nonempty:
            first = elapsed
        if kind == P.EVT_TRANSCRIPT_COMPLETED:
            _scoring_word_count(text, field)
            return text, first if nonempty else None


async def _measure(args: argparse.Namespace, report: dict) -> None:
    try:
        corpus = load_corpus(args.corpus, allow_pii=False, max_reference_bytes=MAX_TEXT_BYTES)
    except CorpusError as exc:
        raise BenchmarkError(str(exc)) from exc
    for clip in corpus:
        if not _scoring_word_count(clip.reference or "", f"{clip.stem}: reference"):
            raise BenchmarkError(f"{clip.stem}: expected a nonempty reference")
        try:
            with open_wav_pcm16(clip.audio_path, max_bytes=P.MAX_UNCOMMITTED_BYTES):
                pass
        except (EOFError, wave.Error) as exc:
            raise BenchmarkError(
                f"{clip.audio_path}: invalid WAV ({exc or 'unexpected EOF'})"
            ) from exc
        except ValueError as exc:
            raise BenchmarkError(str(exc)) from exc

    token = (os.environ.get("STT_WS_TOKEN") or "").strip() or None
    if token is not None:
        # websockets logs a header value it refuses, which would print the token.
        check_token_chars(token, "STT_WS_TOKEN")
    client = _LocalClient(uri=args.uri, auth_token=token)
    try:
        async with asyncio.timeout(args.timeout):
            try:
                hello = await client.connect()
            except TimeoutError:
                raise
            except (OSError, RuntimeError, ValueError, WebSocketException):
                raise BenchmarkError("WebSocket connection or handshake failed") from None
            identity = hello.get("backend")
            if not isinstance(identity, dict) or (identity.get("name"), identity.get("model")) != (
                args.backend,
                args.model,
            ):
                raise BenchmarkError(
                    "server backend or model differs from the requested configuration"
                )
            if args.backend == "tinyasr":
                if identity.get("pack") != args.tinyasr_pack:
                    raise BenchmarkError(
                        "server TinyASR pack is missing or differs from the requested pack"
                    )
                report["tinyasr_pack"] = identity["pack"]
            await client.update_session(language=LANGUAGE)
            events = client.events()
            acknowledgement = await _receive(events)
            session = acknowledgement.get("session")
            updated = (
                session.get("input_audio_transcription") if isinstance(session, dict) else None
            )
            if (
                acknowledgement.get("type") != P.EVT_SESSION_UPDATED
                or not isinstance(updated, dict)
                or updated.get("language") != LANGUAGE
            ):
                raise BenchmarkError("server did not acknowledge the English session")

        for index, clip in enumerate(corpus):
            ref = clip.reference or ""
            pcm = read_wav_pcm16(clip.audio_path, max_bytes=P.MAX_UNCOMMITTED_BYTES)
            if index == 0:
                for _ in range(args.warmups):
                    async with asyncio.timeout(args.timeout):
                        await _utterance(client, events, pcm)
            async with asyncio.timeout(args.timeout):
                hypothesis, first_ms = await _utterance(client, events, pcm)
            edits, words = word_edit_counts(ref, hypothesis)
            report["samples"].append(
                {
                    "id": clip.stem,
                    "pcm_sha256": _digest(pcm),
                    "reference_sha256": _digest(ref.encode()),
                    "reference_words": words,
                    "word_edits": edits,
                    "ttft_ms": first_ms,
                }
            )
            del pcm
    except TimeoutError:
        raise
    except WebSocketException:
        raise BenchmarkError("WebSocket connection failed during measurement") from None
    finally:
        await client.close()


def _summarize(report: dict) -> dict:
    samples = report["samples"]
    edits = sum(sample["word_edits"] for sample in samples)
    words = sum(sample["reference_words"] for sample in samples)
    times = sorted(sample["ttft_ms"] for sample in samples if sample["ttft_ms"] is not None)
    return {
        "clips": len(samples),
        "word_edits": edits,
        "reference_words": words,
        "wer": edits / words,
        "ttft_samples": len(times),
        "ttft_p50_ms": median(times) if times else None,
        "ttft_p95_ms": times[ceil(len(times) * 0.95) - 1] if times else None,
        "model_bytes": sum(row["bytes"] for row in report["artifacts"]),
    }


def _is_text(value: object) -> bool:
    return isinstance(value, str)


def _is_name(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def _is_count(low: int, high: int = sys.maxsize) -> Callable[[object], bool]:
    return lambda value: type(value) is int and low <= value <= high


def _is_list_of(valid: Callable[[object], bool]) -> Callable[[object], bool]:
    return lambda value: isinstance(value, list) and bool(value) and all(map(valid, value))


def _is_record(fields: dict[str, Callable[[object], bool]]) -> Callable[[object], bool]:
    return lambda value: (
        isinstance(value, dict)
        and value.keys() == fields.keys()
        and all(valid(value[key]) for key, valid in fields.items())
    )


# Every field of a successful report, with the values ``measure`` can give it.
# Rules that span fields are in ``_signature``.
_REPORT_FIELDS = {
    "schema": _is_count(SCHEMA, SCHEMA),
    "status": lambda value: value == "ok",
    "label": _is_text,
    "backend": _is_text,
    "model": _is_text,
    "model_revision": _is_text,
    "runtime": _is_list_of(_is_text),
    "machine": _is_text,
    "platform": _is_text,
    "build": _is_text,
    "settings": _is_record(
        {
            "language": lambda value: value == LANGUAGE,
            "warmups": _is_count(1),
            "timeout_s": lambda value: _is_number(value) and value > 0,
            "frame_bytes": _is_count(FRAME_BYTES, FRAME_BYTES),
        }
    ),
    "samples": _is_list_of(
        _is_record(
            {
                "id": _is_name,
                "pcm_sha256": _is_digest,
                "reference_sha256": _is_digest,
                "reference_words": _is_count(1, MAX_SCORING_WORDS),
                # At most the longer of two texts that each hold this many words.
                "word_edits": _is_count(0, MAX_SCORING_WORDS),
                "ttft_ms": lambda value: value is None or _is_number(value),
            }
        )
    ),
    "artifacts": _is_list_of(_is_record({"name": _is_name, "bytes": _is_count(0)})),
    "summary": lambda value: isinstance(value, dict),
}


# A failed run has these only if it got that far. It never has a summary.
_OPTIONAL_FAILED_FIELDS = {"artifacts": _REPORT_FIELDS["artifacts"], "tinyasr_pack": _is_text}
_FAILED_FIELDS = {
    **{k: v for k, v in _REPORT_FIELDS.items() if k not in {"summary", "artifacts"}},
    "status": lambda value: value == "failed",
    "error": _is_text,
    "settings": lambda value: (
        isinstance(value, dict)
        and value.keys() == {"language", "warmups", "timeout_s", "frame_bytes"}
        and value["language"] == LANGUAGE
        and value["frame_bytes"] == FRAME_BYTES
    ),
    "samples": lambda value: isinstance(value, list),
}


def _is_failed_report(report: dict) -> bool:
    """Whether ``measure`` could have written this failed report, so may replace it."""
    fields = _FAILED_FIELDS | {
        key: valid for key, valid in _OPTIONAL_FAILED_FIELDS.items() if key in report
    }
    return _is_record(fields)(report)


def _signature(report: object) -> tuple:
    """Return what two comparable reports share, or refuse a report ``measure`` cannot write."""
    if not isinstance(report, dict) or report.get("status") != "ok":
        raise BenchmarkError("comparison requires successful reports with a supported schema")
    fields = dict(_REPORT_FIELDS)
    if report.get("backend") == "tinyasr":
        fields["tinyasr_pack"] = _is_text
    if report.keys() != fields.keys():
        raise BenchmarkError("report fields differ from those a successful measurement writes")
    for key, valid in fields.items():
        if not valid(report[key]):
            raise BenchmarkError(f"invalid report {key}")
    if report["backend"] == "tinyasr":
        _check_tinyasr_artifacts(report["tinyasr_pack"], report["artifacts"])
    samples = report["samples"]
    if len({row["id"] for row in samples}) != len(samples):
        raise BenchmarkError("report has duplicate clip ids")
    if any(
        row["ttft_ms"] is None and row["word_edits"] != row["reference_words"] for row in samples
    ):
        # Without text there is no TTFT, and every reference word is a deletion.
        raise BenchmarkError("report sample without TTFT must count every word as an edit")
    summary = _summarize(report)
    p50 = summary["ttft_p50_ms"]
    if report["summary"] != summary or (p50 is not None and not isfinite(p50)):
        raise BenchmarkError("report summary does not match its samples and artifacts")
    clips = [
        (row["id"], row["pcm_sha256"], row["reference_sha256"], row["reference_words"])
        for row in samples
    ]
    return report["build"], report["machine"], report["platform"], report["settings"], clips


def _compare(reports: list[dict]) -> list[tuple[str, dict]]:
    signature = None
    rows = []
    for report in reports:
        current = _signature(report)
        if signature is None:
            signature = current
        elif current != signature:
            raise BenchmarkError(
                "reports differ in build, host, settings, or ordered corpus hashes"
            )
        rows.append((report["label"], report["summary"]))
    return rows


def _filename_key(name: str) -> str:
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _check_output_overlap(args: argparse.Namespace, directory: int) -> OSError | None:
    """Reject known aliases and defer input errors until the output is reserved."""
    overlap = "--out overlaps a corpus or model input"
    missing = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}
    input_error = None
    try:
        entries = list(args.corpus.iterdir())
    except OSError as exc:
        entries = []
        if exc.errno not in missing:
            input_error = exc
    audio = [path for path in entries if path.name.endswith(".wav")]
    references = [path for path in entries if path.name.endswith(".txt")]
    inputs = [
        args.corpus,
        *args.artifact,
        *audio,
        *references,
        *(p.with_suffix(".txt") for p in audio),
    ]
    output = Path(os.path.realpath(args.out))
    output_parent = os.fstat(directory)
    output_name = _filename_key(args.out.name)
    try:
        output_stat = os.stat(args.out.name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        output_stat = None
    for path in inputs:
        target = Path(os.path.realpath(path))
        if target == output:
            raise BenchmarkError(overlap)
        corpus_wav = path == args.corpus and args.out.name.endswith(".wav")
        try:
            # A missing input has no inode to compare. Its resolved name
            # may alias the reservation on a case-insensitive volume.
            if (
                output_stat is None
                and _filename_key(target.name) == output_name
                and os.path.samestat(target.parent.stat(), output_parent)
            ):
                raise BenchmarkError(overlap)
            if output_stat is not None or corpus_wav:
                input_stat = path.stat()
                if corpus_wav and os.path.samestat(input_stat, output_parent):
                    raise BenchmarkError("--out must not create a WAV in the corpus directory")
                if output_stat is not None and os.path.samestat(input_stat, output_stat):
                    raise BenchmarkError(overlap)
        except OSError as exc:
            if exc.errno not in missing and input_error is None:
                input_error = exc
    return input_error


@contextmanager
def _locked_directory(directory: int):
    fcntl.flock(directory, fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(directory, fcntl.LOCK_UN)


def _read_output(directory: int, name: str) -> dict | None:
    try:
        with open_regular_input(Path(name), dir_fd=directory, nofollow=True) as stream:
            if os.fstat(stream.fileno()).st_nlink != 1:
                raise ValueError("hard-linked destination")
            report = json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as exc:
        raise BenchmarkError("--out must be absent or contain a year-end benchmark report") from exc

    if (
        isinstance(report, dict)
        and type(report.get("schema")) is int
        and report["schema"] == SCHEMA
    ):
        if report.get("status") == "running":
            token = report.get("run")
            if (
                report.keys() == {"schema", "status", "run"}
                and isinstance(token, str)
                and len(token) == 32
                and all(char in "0123456789abcdef" for char in token)
            ):
                return report
        elif report.get("status") == "ok":
            try:
                _signature(report)
            except BenchmarkError:
                pass
            else:
                return report
        elif _is_failed_report(report):
            return report
    raise BenchmarkError("--out must be absent or contain a year-end benchmark report")


def _publish_report(directory: int, name: str, report: dict, *, replaces: dict | None) -> None:
    """Publish ``report`` at ``name``, which must still hold ``replaces`` (``None``: absent)."""
    temporary = f".stt-report-{uuid4().hex}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if replaces is not None:
            # Other processes ignore the directory lock. Check after the slow
            # serialization, so only the rename itself is left unguarded.
            if _read_output(directory, name) != replaces:
                raise BenchmarkError("--out was superseded during measurement")
            os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        else:
            os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass


def _collect_report(args: argparse.Namespace, *, input_error: OSError | None = None) -> dict:
    report = {
        "schema": SCHEMA,
        "status": "failed",
        "label": args.label,
        "backend": args.backend,
        "model": args.model,
        "model_revision": args.model_revision,
        "runtime": args.runtime,
        "machine": args.machine,
        "platform": platform.platform(),
        "build": args.build,
        "settings": {
            "language": LANGUAGE,
            "warmups": args.warmups,
            "timeout_s": args.timeout if isfinite(args.timeout) else None,
            "frame_bytes": FRAME_BYTES,
        },
        "samples": [],
    }
    try:
        if input_error is not None:
            raise input_error
        if args.warmups < 1 or not isfinite(args.timeout) or args.timeout <= 0:
            raise BenchmarkError("warm-ups and timeout must be positive and finite")
        report["artifacts"] = _artifact_inventory(args.artifact)
        if args.backend == "tinyasr":
            _check_tinyasr_artifacts(args.tinyasr_pack, report["artifacts"])
        asyncio.run(_measure(args, report))
        measured = {**report, "summary": _summarize(report), "status": "ok"}
        # The comparison's own check, so the two cannot drift apart.
        _signature(measured)
        report = measured
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as exc:
        report["error"] = "server timed out" if isinstance(exc, TimeoutError) else str(exc)
        _print_error(report["error"])
    return report


def _print_error(error: object) -> None:
    print(
        "".join(char if char.isprintable() else ascii(char)[1:-1] for char in str(error)),
        file=sys.stderr,
    )


def _measure_command(args: argparse.Namespace) -> int:
    name = args.out.name
    reservation = {"schema": SCHEMA, "status": "running", "run": uuid4().hex}
    try:
        directory = os.open(args.out.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with _locked_directory(directory):
                input_error = _check_output_overlap(args, directory)
                previous = _read_output(directory, name)
                # Installing the reservation invalidates the old result and fences older writers.
                _publish_report(directory, name, reservation, replaces=previous)
            try:
                report = _collect_report(args, input_error=input_error)
                with _locked_directory(directory):
                    _publish_report(directory, name, report, replaces=reservation)
            except BaseException:
                with _locked_directory(directory):
                    try:
                        current = _read_output(directory, name)
                    except BenchmarkError:
                        current = None
                    if current == reservation:
                        os.unlink(name, dir_fd=directory)
                raise
        finally:
            os.close(directory)
    except (OSError, BenchmarkError) as exc:
        _print_error(exc)
        return 1
    return 0 if report["status"] == "ok" else 1


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def _markdown_label(label: str) -> str:
    safe = []
    for char in label:
        if char.isspace():
            safe.append(" ")
        elif unicodedata.category(char).startswith("C"):
            continue
        elif char in punctuation:
            safe.append(f"&#{ord(char)};")
        else:
            safe.append(char)
    return "".join(safe)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    measure = subcommands.add_parser("measure")
    for name in ("backend", "model", "label", "uri", "model-revision", "machine", "build"):
        measure.add_argument(f"--{name}", required=True)
    for name in ("corpus", "out"):
        measure.add_argument(f"--{name}", type=Path, required=True)
    measure.add_argument("--artifact", type=Path, action="append", required=True)
    measure.add_argument("--runtime", action="append", required=True)
    measure.add_argument("--timeout", type=float, default=60)
    measure.add_argument("--warmups", type=int, default=2)
    measure.add_argument("--tinyasr-pack", default=DEFAULT_TINYASR_PACK)
    compare = subcommands.add_parser("compare")
    compare.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "measure":
        return _measure_command(args)

    try:
        reports = []
        for path in args.reports:
            with open_regular_input(path) as stream:
                reports.append(json.load(stream))
        rows = _compare(reports)
    except (BenchmarkError, KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        _print_error(exc)
        return 1
    print("| Model | WER | TTFT p50 (ms) | TTFT p95 (ms) | TTFT samples | Model (MiB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, row in rows:
        print(
            f"| {_markdown_label(label)} | {row['wer']:.2%} | {_ms(row['ttft_p50_ms'])} | "
            f"{_ms(row['ttft_p95_ms'])} | {row['ttft_samples']}/{row['clips']} | "
            f"{row['model_bytes'] / 2**20:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
