"""Install the release wheel with hashes, prefetch into an empty cache, and decode offline."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

PROJECT = "pipecat-local-stt-server"
REPO = Path(__file__).resolve().parents[1]


def _run(*args, **kwargs):
    return subprocess.run(args, check=True, timeout=180, **kwargs)


def smoke(wheel: Path) -> None:
    version = wheel.name.split("-")[1]
    expected = f"pipecat_local_stt_server-{version}-py3-none-macosx_15_0_arm64.whl"
    if wheel.name != expected:
        raise ValueError(f"expected the Apple Silicon release wheel, got {wheel.name}")

    with tempfile.TemporaryDirectory(prefix="tinyasr-wheel-") as tmp:
        root = Path(tmp)
        env_path = root / "venv"
        wheelhouse = root / "wheels"
        pins = root / "constraints.txt"
        # Provide both release variants to test the installer's wheel preference.
        _run("uv", "build", "--wheel", "--out-dir", wheelhouse, cwd=REPO)
        shutil.copy2(wheel, wheelhouse)
        pure = wheelhouse / f"pipecat_local_stt_server-{version}-py3-none-any.whl"
        _run(
            "uv",
            "export",
            "--locked",
            "--extra",
            "tinyasr",
            "--no-dev",
            "--no-emit-project",
            "--no-header",
            "--output-file",
            pins,
            cwd=REPO,
            stdout=subprocess.DEVNULL,
        )
        with pins.open("a", encoding="utf-8") as out:
            hashes = " ".join(
                f"--hash=sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"
                for path in (wheel, pure)
            )
            out.write(f"\n{PROJECT}=={version} {hashes}\n")
        _run("uv", "venv", "--python", "3.12", env_path, cwd=root)
        python = env_path / "bin/python"
        _run(
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--find-links",
            wheelhouse,
            "--constraint",
            pins,
            "--require-hashes",
            "--no-build",
            f"{PROJECT}[tinyasr]=={version}",
            cwd=root,
        )

        # Keep the smoke isolated from the checkout, any previous model cache,
        # and developer config that could hide a missing packaged runtime.
        env = dict(
            os.environ,
            HF_HOME=str(root / "cache"),
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            PATH=os.defpath,
        )
        for name in (
            "PIPECAT_STT_TINYASR_LIBRARY",
            "PIPECAT_STT_TINYASR_PACK",
            "HUGGINGFACE_HUB_CACHE",
            "HF_HUB_CACHE",
            "HF_HUB_OFFLINE",
            "PIPECAT_STT_AUTH_TOKEN",
            "KODA_STT_AUTH_TOKEN",
        ):
            env.pop(name, None)
        _run(python, "-I", __file__, "--installed", cwd=root, env=env)
        print(f"wheel SHA-256 {hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}")


def installed() -> None:
    import stt_server

    package = Path(stt_server.__file__).resolve().parent
    if not package.is_relative_to(Path(sys.prefix).resolve()) or sys.version_info[:2] != (3, 12):
        raise RuntimeError("expected the installed STT server in the clean Python 3.12 environment")
    runtime = package / "_native/tinyasr"
    manifest = json.loads((runtime / "runtime.json").read_text())
    digest = hashlib.sha256((runtime / "libtinyasr.dylib").read_bytes()).hexdigest()
    if digest != manifest["sha256"] or manifest["abi"] != 10:
        raise RuntimeError("TinyASR wheel runtime does not match its manifest")

    fetched = _run(
        sys.executable,
        "-I",
        "-m",
        "stt_server",
        "prefetch",
        "--backend",
        "tinyasr",
        "--json",
        stdout=subprocess.PIPE,
        text=True,
    )
    events = [json.loads(line) for line in fetched.stdout.splitlines()]
    if not events or events[-1].get("event") != "complete" or not events[-1].get("cached"):
        raise RuntimeError(f"TinyASR model prefetch did not complete: {events!r}")
    print(f"Prefetch complete: {events[-1]['size_bytes']} model bytes")

    _run("/usr/bin/say", "-o", "speech.aiff", "Hello. This is a smoke test of the speech server.")
    _run(
        "/usr/bin/afconvert",
        "-f",
        "WAVE",
        "-d",
        "LEI16@16000",
        "-c",
        "1",
        "speech.aiff",
        "speech.wav",
    )
    with wave.open("speech.wav", "rb") as speech:
        pcm = speech.readframes(speech.getnframes())
    asyncio.run(_decode_offline(pcm))


async def _decode_offline(pcm: bytes) -> None:
    from stt_server import protocol as P
    from stt_server.client import TranscriptionClient

    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-m",
        "stt_server",
        "serve",
        "--supervised",
        "--backend",
        "tinyasr",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        env=dict(os.environ, HF_HUB_OFFLINE="1"),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(60):
            assert process.stdout is not None
            while line := await process.stdout.readline():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "error":
                    raise RuntimeError(f"TinyASR startup failed: {event!r}")
                if event.get("event") == "ready":
                    if event.get("backend") != "tinyasr":
                        raise RuntimeError(f"unexpected backend in ready: {event!r}")
                    break
            else:
                raise RuntimeError("TinyASR stopped before supervised ready")

            async with TranscriptionClient(host="127.0.0.1", port=event["port"]) as client:
                await client.update_session(language="en")
                for offset in range(0, len(pcm), 3200):
                    await client.send_audio(pcm[offset : offset + 3200])
                await client.commit()
                async for event in client.events():
                    if event["type"] in {P.EVT_ERROR, P.EVT_TRANSCRIPT_FAILED}:
                        raise RuntimeError(f"TinyASR transcription failed: {event!r}")
                    if event["type"] == P.EVT_TRANSCRIPT_COMPLETED:
                        transcript = event["transcript"]
                        if "smoke test" not in transcript.casefold():
                            raise RuntimeError(
                                f"expected the smoke test phrase, heard {transcript!r}"
                            )
                        print(f"Offline TinyASR transcript: {transcript}")
                        break
                else:
                    raise RuntimeError("TinyASR disconnected before completing transcription")
    finally:
        assert process.stdin is not None
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=10)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"TinyASR server exited with {process.returncode}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--installed"]:
        installed()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("wheel", type=Path)
        smoke(parser.parse_args().wheel.resolve())
