"""Measure warm commit-to-first-text, corpus WER, and local model artifact size."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import json
import os
import platform
import sys
import time
import wave
from collections.abc import AsyncIterator
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from uuid import uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
from websockets.uri import parse_uri

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.benchmark_asr_ab import _read_wav_pcm16, load_corpus, word_edit_counts
from stt_server import protocol as P
from stt_server.client import TranscriptionClient

SCHEMA = 1
FRAME_BYTES = P.AUDIO_SAMPLE_RATE_HZ * P.AUDIO_SAMPLE_WIDTH_BYTES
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


async def _receive(events: AsyncIterator[dict]) -> dict:
    event = await anext(events, None)
    if event is None:
        raise BenchmarkError("server disconnected before replying")
    if event.get("type") in (P.EVT_ERROR, P.EVT_TRANSCRIPT_FAILED):
        error = event.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        detail = code if isinstance(code, str) and code in ERROR_CODES else event["type"]
        raise BenchmarkError(f"server error: {detail}")
    return event


async def _canonical_events(events: AsyncIterator[dict]) -> AsyncIterator[dict]:
    async for event in events:
        if event.get("type") not in SESSION_ALIASES:
            yield event


async def _utterance(
    client: TranscriptionClient, events: AsyncIterator[dict], pcm: bytes
) -> tuple[str, float | None]:
    for offset in range(0, len(pcm), FRAME_BYTES):
        await client.send_audio(pcm[offset : offset + FRAME_BYTES])
    start_ns = time.perf_counter_ns()
    await client.commit()
    ack = await _receive(events)
    item = ack.get("item_id")
    if ack.get("type") != P.EVT_AUDIO_COMMITTED or not item:
        raise BenchmarkError("expected an audio commit acknowledgement with an item ID")

    first = None
    while True:
        event = await _receive(events)
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000
        kind = event.get("type")
        if kind not in TEXT_EVENTS or event.get("item_id") != item:
            raise BenchmarkError("unexpected event for the committed item")
        text = event["delta" if kind == P.EVT_TRANSCRIPT_DELTA else "transcript"]
        if first is None and text.strip():
            first = elapsed
        if kind == P.EVT_TRANSCRIPT_COMPLETED:
            return text, first if text.strip() else None


async def _measure(args: argparse.Namespace, report: dict) -> None:
    try:
        corpus = load_corpus(args.corpus, allow_pii=False)
    except SystemExit as exc:
        raise BenchmarkError(str(exc)) from exc
    clips = []
    for clip in corpus:
        ref = clip.reference or ""
        try:
            pcm = _read_wav_pcm16(clip.audio_path)
        except (EOFError, wave.Error) as exc:
            raise BenchmarkError(
                f"{clip.audio_path}: invalid WAV ({exc or 'unexpected EOF'})"
            ) from exc
        _, words = word_edit_counts(ref, "")
        if not words or not pcm or len(pcm) > P.MAX_UNCOMMITTED_BYTES:
            raise BenchmarkError(
                f"{clip.stem}: expected nonempty reference and supported audio size"
            )
        clips.append((clip.stem, ref, pcm))
    if not clips:
        raise BenchmarkError("no utterances found")

    client = _LocalClient(uri=args.uri, auth_token=os.environ.get("STT_WS_TOKEN"))
    try:
        async with asyncio.timeout(args.timeout):
            try:
                hello = await client.connect()
            except TimeoutError:
                raise
            except (OSError, RuntimeError, ValueError, WebSocketException):
                raise BenchmarkError("WebSocket connection or handshake failed") from None
            identity = hello.get("backend", {})
            if (identity.get("name"), identity.get("model")) != (args.backend, args.model):
                raise BenchmarkError(
                    "server backend or model differs from the requested configuration"
                )
            await client.update_session(language="en")
            events = _canonical_events(client.events())
            acknowledgement = await _receive(events)
            updated = acknowledgement.get("session", {}).get("input_audio_transcription", {})
            if (
                acknowledgement.get("type") != P.EVT_SESSION_UPDATED
                or updated.get("language") != "en"
            ):
                raise BenchmarkError("server did not acknowledge the English session")

        for _ in range(args.warmups):
            async with asyncio.timeout(args.timeout):
                await _utterance(client, events, clips[0][2])
        for name, ref, pcm in clips:
            async with asyncio.timeout(args.timeout):
                hypothesis, first_ms = await _utterance(client, events, pcm)
            edits, words = word_edit_counts(ref, hypothesis)
            report["samples"].append(
                {
                    "id": name,
                    "pcm_sha256": _digest(pcm),
                    "reference_sha256": _digest(ref.encode()),
                    "reference_words": words,
                    "word_edits": edits,
                    "ttft_ms": first_ms,
                }
            )
    except TimeoutError:
        raise
    except (OSError, WebSocketException):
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


def _signature(report: dict) -> tuple:
    if report.get("schema") != SCHEMA or report.get("status") != "ok" or not report.get("samples"):
        raise BenchmarkError("comparison requires successful reports with a supported schema")
    clips = [(row["id"], row["pcm_sha256"], row["reference_sha256"]) for row in report["samples"]]
    return report["build"], report["machine"], report["platform"], report["settings"], clips


def _compare(reports: list[dict]) -> list[tuple[str, dict]]:
    signature = _signature(reports[0])
    rows = []
    for report in reports:
        if _signature(report) != signature:
            raise BenchmarkError(
                "reports differ in build, host, settings, or ordered corpus hashes"
            )
        rows.append((report["label"], _summarize(report)))
    return rows


def _invalidate_report(args: argparse.Namespace, directory: int) -> None:
    audio = list(args.corpus.glob("*.wav"))
    references = list(args.corpus.glob("*.txt")) + [path.with_suffix(".txt") for path in audio]
    inputs = {args.corpus, *audio, *references, *args.artifact}
    output = args.out.resolve()
    try:
        output_stat = os.stat(args.out.name, dir_fd=directory)
    except FileNotFoundError:
        output_stat = None
    for path in inputs:
        if path.resolve() == output:
            raise BenchmarkError("--out overlaps a corpus or model input")
        if output_stat is not None:
            try:
                if os.path.samestat(path.stat(), output_stat):
                    raise BenchmarkError("--out overlaps a corpus or model input")
            except FileNotFoundError:
                pass
    # An interrupted run must leave no previous successful report to compare.
    try:
        os.unlink(args.out.name, dir_fd=directory)
    except FileNotFoundError:
        pass


def _publish_report(directory: int, name: str, report: dict) -> None:
    temporary = f".stt-report-{uuid4().hex}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        # The rename never opens the destination and readers see complete JSON.
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    except BaseException:
        os.unlink(temporary, dir_fd=directory)
        raise


def _collect_report(args: argparse.Namespace) -> dict:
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
            "language": "en",
            "warmups": args.warmups,
            "timeout_s": args.timeout,
            "frame_bytes": FRAME_BYTES,
        },
        "samples": [],
    }
    try:
        if args.warmups < 1 or not isfinite(args.timeout) or args.timeout <= 0:
            raise BenchmarkError("warm-ups and timeout must be positive and finite")
        report["artifacts"] = _artifact_inventory(args.artifact)
        asyncio.run(_measure(args, report))
        report["summary"] = _summarize(report)
        report["status"] = "ok"
    except (OSError, RuntimeError, ValueError) as exc:
        report["error"] = "server timed out" if isinstance(exc, TimeoutError) else str(exc)
        print(report["error"], file=sys.stderr)
    return report


def _measure_command(args: argparse.Namespace) -> int:
    try:
        directory = os.open(args.out.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            _invalidate_report(args, directory)
            report = _collect_report(args)
            _publish_report(directory, args.out.name, report)
        finally:
            os.close(directory)
    except (OSError, BenchmarkError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0 if report["status"] == "ok" else 1


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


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
    compare = subcommands.add_parser("compare")
    compare.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "measure":
        return _measure_command(args)

    try:
        rows = _compare([json.loads(path.read_text(encoding="utf-8")) for path in args.reports])
    except (BenchmarkError, KeyError, TypeError, ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print("| Model | WER | TTFT p50 (ms) | TTFT p95 (ms) | TTFT samples | Model (MiB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, row in rows:
        print(
            f"| {label} | {row['wer']:.2%} | {_ms(row['ttft_p50_ms'])} | "
            f"{_ms(row['ttft_p95_ms'])} | {row['ttft_samples']}/{row['clips']} | "
            f"{row['model_bytes'] / 2**20:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
