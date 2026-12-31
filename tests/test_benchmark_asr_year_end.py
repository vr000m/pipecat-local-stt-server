from __future__ import annotations

import argparse
import asyncio
import copy
import json
import wave

import pytest
from websockets.exceptions import ConnectionClosedError, InvalidHandshake

from scripts import benchmark_asr_year_end as B
from stt_server import protocol as P
from stt_server.backend import EchoBackend
from stt_server.server import ServerConfig, TranscriptionServer


def event(kind, **payload):
    return {"type": kind, **payload}


class StubClient:
    async def send_audio(self, data):
        assert data

    async def commit(self):
        pass


async def events(*items):
    for item in items:
        yield item


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcript_events", "first_ms"),
    [
        (
            [
                event(P.EVT_TRANSCRIPT_DELTA, item_id="item", delta=" "),
                event(P.EVT_TRANSCRIPT_DELTA, item_id="item", delta="words"),
                event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="words"),
            ],
            3,
        ),
        ([event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="words")], 2),
        ([event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="")], None),
    ],
)
async def test_first_nonempty_wire_text(monkeypatch, transcript_events, first_ms):
    times = iter([0, 2_000_000, 3_000_000, 4_000_000])
    monkeypatch.setattr(B.time, "perf_counter_ns", lambda: next(times))
    text, actual = await B._utterance(
        StubClient(),
        events(event(P.EVT_AUDIO_COMMITTED, item_id="item"), *transcript_events),
        b"\0\0",
    )
    assert text == transcript_events[-1]["transcript"]
    assert actual == first_ms


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([event(P.EVT_ERROR, error={"code": "buffer_overflow"})], "buffer_overflow"),
        ([event(P.EVT_AUDIO_COMMITTED, item_id="item")], "disconnected"),
        (
            [
                event(P.EVT_AUDIO_COMMITTED, item_id="item"),
                event(P.EVT_TRANSCRIPT_COMPLETED, item_id="other", transcript="words"),
            ],
            "committed item",
        ),
    ],
)
async def test_invalid_commit_does_not_produce_a_measurement(items, message):
    with pytest.raises(B.BenchmarkError, match=message):
        await B._utterance(StubClient(), events(*items), b"\0\0")


def test_artifact_inventory_follows_symlink_and_counts_only_named_files(tmp_path):
    blob = tmp_path / "blob"
    blob.write_bytes(b"weights")
    weights = tmp_path / "model.safetensors"
    weights.symlink_to(blob)
    vad = tmp_path / "vad"
    vad.write_bytes(b"vad")
    (tmp_path / "README.md").write_text("Ignored")
    assert B._artifact_inventory([weights, vad]) == [
        {"name": "model.safetensors", "bytes": 7},
        {"name": "vad", "bytes": 3},
    ]
    with pytest.raises(B.BenchmarkError, match="duplicate"):
        B._artifact_inventory([weights, blob])


def _report():
    return {
        "schema": B.SCHEMA,
        "status": "ok",
        "build": "build",
        "machine": "machine",
        "platform": "platform",
        "settings": {"warmups": 2},
        "label": "sample",
        "artifacts": [{"name": "weights", "bytes": 10}],
        "samples": [
            {
                "id": "a",
                "pcm_sha256": "a",
                "reference_sha256": "a",
                "word_edits": 1,
                "reference_words": 1,
                "ttft_ms": None,
            },
            {
                "id": "b",
                "pcm_sha256": "b",
                "reference_sha256": "b",
                "word_edits": 1,
                "reference_words": 9,
                "ttft_ms": 20,
            },
        ],
    }


def test_corpus_wer_and_empty_completion():
    (label, row), *_ = B._compare([_report(), _report()])
    assert label == "sample"
    assert row["wer"] == 0.2
    assert row["model_bytes"] == 10
    assert row["ttft_samples"] == 1
    assert row["ttft_p95_ms"] == row["ttft_p50_ms"] == 20


@pytest.mark.parametrize("change", ["status", "build", "warmups", "pcm_sha256", "reference_sha256"])
def test_compare_rejects_ineligible_or_mismatched_reports(change):
    original = _report()
    altered = copy.deepcopy(original)
    if change == "warmups":
        altered["settings"][change] = 5
    elif change.endswith("sha256"):
        altered["samples"][0][change] = "changed"
    else:
        altered[change] = "changed"
    with pytest.raises(B.BenchmarkError):
        B._compare([original, altered])


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("missing corpus", "corpus directory not found"),
        ("invalid WAV", "clip.wav: invalid WAV"),
        ("invalid URI", "isn't a valid URI"),
        (InvalidHandshake("HTTP 403"), "HTTP 403"),
        (ConnectionClosedError(None, None), "no close frame"),
        (KeyboardInterrupt(), None),
    ],
)
def test_failed_rerun_invalidates_previous_success(tmp_path, monkeypatch, failure, error):
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))
    artifact = tmp_path / "weights"
    artifact.touch()
    corpus = tmp_path / "corpus"
    if failure != "missing corpus":
        corpus.mkdir()
        wav_path = corpus / "clip.wav"
        if failure == "invalid WAV":
            wav_path.touch()
        else:
            with wave.open(str(wav_path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\0\0")
        (corpus / "clip.txt").write_text("reference")

    if isinstance(failure, BaseException):

        async def fail(*args):
            assert not out.exists()
            raise failure

        monkeypatch.setattr(B, "_measure", fail)

    argv = [
        "measure",
        "--backend",
        "echo",
        "--model",
        "test",
        "--label",
        "test",
        "--uri",
        "not-a-uri",
        "--model-revision",
        "test",
        "--machine",
        "test",
        "--build",
        "test",
        "--runtime",
        "test",
        "--corpus",
        str(corpus),
        "--out",
        str(out),
        "--artifact",
        str(artifact),
    ]
    if isinstance(failure, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            B.main(argv)
        assert not out.exists()
    else:
        assert B.main(argv) == 1
        report = json.loads(out.read_text())
        assert report["status"] == "failed"
        assert error in report["error"]
    assert B.main(["compare", str(out), str(out)]) == 1


@pytest.mark.asyncio
async def test_measure_round_trips_real_server_events(tmp_path):
    with wave.open(str(tmp_path / "clip.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 100)
    (tmp_path / "clip.txt").write_text("echo 200")
    server = TranscriptionServer(EchoBackend(), ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        args = argparse.Namespace(
            backend="echo",
            model=None,
            uri=f"ws://127.0.0.1:{server.listening_port()}",
            corpus=tmp_path,
            warmups=1,
            timeout=3,
        )
        report = {"samples": []}
        await B._measure(args, report)
        (sample,) = report["samples"]
        assert sample["word_edits"] == 0
        assert sample["ttft_ms"] >= 0
    finally:
        await server.shutdown()


@pytest.mark.asyncio
async def test_receive_obeys_measurement_timeout():
    async def stalled():
        await asyncio.Event().wait()
        yield {}

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await B._receive(stalled())
