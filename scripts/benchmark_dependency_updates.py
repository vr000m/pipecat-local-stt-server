#!/usr/bin/env python3
"""Measure or compare real ASR decodes across dependency updates."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import resource
import statistics
import sys
import time
import wave
from importlib.metadata import distributions
from pathlib import Path

MIB = 1024 * 1024


def read_clip(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16_000):
            raise ValueError(f"{path}: expected mono PCM16 at 16 kHz")
        pcm = wav.readframes(wav.getnframes())
    if not pcm:
        raise ValueError(f"{path}: audio is empty")
    return pcm


async def decode(backend, pcm: bytes) -> float:
    stream = await backend.open_stream()
    await stream.feed(pcm)
    started = time.perf_counter()
    await stream.end()
    async for event in stream.events():
        if event.kind == "completed" and event.text and event.text.strip():
            return (time.perf_counter() - started) * 1000
    raise RuntimeError(f"{backend.model}: decode did not complete with text")


async def measure(args: argparse.Namespace) -> None:
    from stt_server.backends import import_backend, pinned_revision

    loaded = import_backend(args.backend)
    model = args.model or loaded.entry.default_model
    revision = pinned_revision(model)
    if revision is None and args.backend != "moonshine":
        raise ValueError(f"{model}: benchmark a model with a pinned revision")
    if args.backend == "moonshine":
        from importlib.metadata import version

        revision = f"moonshine-voice {version('moonshine-voice')}"

    clips = [(path, read_clip(path)) for path in args.wav]
    backend = loaded.cls(model=model)
    results = []
    started = time.perf_counter()
    try:
        await backend.start()
        await decode(backend, clips[0][1])
        first_ms = (time.perf_counter() - started) * 1000
        for path, pcm in clips:
            await decode(backend, pcm)
            samples = [await decode(backend, pcm) for _ in range(args.samples)]
            results.append(
                {
                    "clip": path.name,
                    "sha256": hashlib.sha256(pcm).hexdigest(),
                    "seconds": len(pcm) / 32_000,
                    "warm_ms": samples,
                }
            )
    finally:
        await backend.close()

    # ru_maxrss is bytes on macOS and KiB on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "build": args.build,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "backend": args.backend,
        "model": model,
        "revision": revision,
        "first_ms": first_ms,
        "peak_rss_mib": rss * (1 if sys.platform == "darwin" else 1024) / MIB,
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
        "clips": results,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def compare(before: dict, after: dict, *, max_percent: float, min_ms: float) -> int:
    keys = ("platform", "python", "backend", "model", "revision")
    if any(before[key] != after[key] for key in keys):
        raise ValueError("baseline and candidate must use the same platform, Python, and model")
    old_clips, new_clips = before["clips"], after["clips"]
    if not old_clips or len(old_clips) != len(new_clips):
        raise ValueError("baseline and candidate require the same clips")
    print(f"{after['backend']} {after['model']} ({after['revision']})")
    print(f"First transcript: {before['first_ms']:.1f} -> {after['first_ms']:.1f} ms")
    failed = False
    for old, new in zip(old_clips, new_clips, strict=True):
        if old["sha256"] != new["sha256"]:
            raise ValueError(f"{old['clip']}: PCM differs")
        a, b = old["warm_ms"], new["warm_ms"]
        if (
            len(a) != len(b)
            or len(a) < 3
            or any(not math.isfinite(ms) or ms <= 0 for ms in (*a, *b))
        ):
            raise ValueError(
                "each comparison needs matching sets of at least three positive samples"
            )
        p50_old, p50_new = statistics.median(a), statistics.median(b)
        increase = p50_new - p50_old
        pct = 100 * increase / p50_old
        regression = increase > min_ms and pct > max_percent
        failed |= regression
        print(
            f"{new['clip']}: {p50_old:.1f} -> {p50_new:.1f} ms ({pct:+.1f}%), "
            f"ranges {min(a):.1f}–{max(a):.1f} / {min(b):.1f}–{max(b):.1f} ms"
            + (" [regression]" if regression else "")
        )
    old_rss, new_rss = before["peak_rss_mib"], after["peak_rss_mib"]
    memory_regression = new_rss - old_rss > 64 and new_rss > old_rss * (1 + max_percent / 100)
    failed |= memory_regression
    print(
        f"Peak process RSS: {old_rss:.0f} -> {new_rss:.0f} MiB"
        + (" [regression]" if memory_regression else "")
    )
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument(
        "--backend",
        choices=("mlx", "parakeet", "nemotron", "cohere", "kyutai", "moonshine"),
        required=True,
    )
    run.add_argument("--model")
    run.add_argument("--wav", type=Path, nargs="+", required=True)
    run.add_argument("--build", required=True, help="Commit or lockfile ID for the environment")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--samples", type=int, default=5)
    check = commands.add_parser("compare")
    check.add_argument("baseline", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--max-percent", type=float, default=10)
    check.add_argument("--min-ms", type=float, default=20)
    args = parser.parse_args()
    try:
        if args.command == "measure":
            if args.samples < 3:
                parser.error("--samples must be at least three")
            asyncio.run(measure(args))
            return 0
        if any(not math.isfinite(value) or value < 0 for value in (args.max_percent, args.min_ms)):
            parser.error("regression thresholds must be finite and nonnegative")
        before, after = (json.loads(path.read_text()) for path in (args.baseline, args.candidate))
        return compare(before, after, max_percent=args.max_percent, min_ms=args.min_ms)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
