from __future__ import annotations

import argparse
import asyncio
import copy
import errno
import http
import json
import os
import socket
import stat
import subprocess
import sys
import wave

import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError, InvalidHandshake, InvalidURI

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
    ("reply", "error"),
    [
        (event(P.EVT_TRANSCRIPT_DELTA, item_id="item", delta="é" * 8193), "16384 bytes"),
        (
            event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="a" * 16385),
            "16384 bytes",
        ),
        (event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="a " * 2049), "2048 words"),
    ],
)
async def test_utterance_rejects_oversized_transcript(reply, error):
    replies = events(event(P.EVT_AUDIO_COMMITTED, item_id="item"), reply)
    with pytest.raises(B.BenchmarkError, match=error):
        await B._utterance(StubClient(), replies, b"\0\0")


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
        (
            [
                event(P.EVT_TRANSCRIPT_DELTA, item_id="item", delta="words"),
                event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="  "),
            ],
            None,
        ),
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


def _digest(char):
    return char * 64


def _summarized(report):
    return {**report, "summary": B._summarize(report)}


def _report():
    report = {
        "schema": B.SCHEMA,
        "status": "ok",
        "backend": "echo",
        "model": "model",
        "model_revision": "revision",
        "runtime": ["runtime"],
        "build": "build",
        "machine": "machine",
        "platform": "platform",
        "settings": {"language": "en", "warmups": 2, "timeout_s": 60, "frame_bytes": B.FRAME_BYTES},
        "label": "sample",
        "artifacts": [{"name": "weights", "bytes": 10}],
        "samples": [
            {
                "id": "a",
                "pcm_sha256": _digest("a"),
                "reference_sha256": _digest("a"),
                "word_edits": 1,
                "reference_words": 1,
                "ttft_ms": None,
            },
            {
                "id": "b",
                "pcm_sha256": _digest("b"),
                "reference_sha256": _digest("b"),
                "word_edits": 1,
                "reference_words": 9,
                "ttft_ms": 20,
            },
        ],
    }
    return _summarized(report)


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
        altered["samples"][0][change] = _digest("c")
    else:
        altered[change] = "changed"
    with pytest.raises(B.BenchmarkError):
        B._compare([original, altered])


def _measure_argv(corpus, artifact, out, uri="ws://127.0.0.1:1"):
    return [
        "measure",
        "--backend",
        "echo",
        "--model",
        "test",
        "--label",
        "test",
        "--uri",
        uri,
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


def _write_corpus(corpus):
    corpus.mkdir(exist_ok=True)
    path = corpus / "clip.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 100)
    (corpus / "clip.txt").write_text("echo 200")
    return path


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("missing corpus", "corpus directory not found"),
        ("invalid WAV", "clip.wav: invalid WAV"),
        ("invalid URI", "loopback"),
        (InvalidHandshake("HTTP 403"), "connection"),
        (ConnectionClosedError(None, None), "connection"),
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
            assert json.loads(out.read_text())["status"] == "running"
            raise failure

        if isinstance(failure, KeyboardInterrupt):
            monkeypatch.setattr(B, "_measure", fail)
        else:
            monkeypatch.setattr(B._LocalClient, "connect", fail)

    uri = "not-a-uri" if failure == "invalid URI" else "ws://127.0.0.1:1"
    argv = _measure_argv(corpus, artifact, out, uri)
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


@pytest.mark.parametrize("remaining", [0, 121, 200])
def test_measure_validates_wav_before_connecting(tmp_path, monkeypatch, remaining):
    corpus = tmp_path / "corpus"
    wav = _write_corpus(corpus)
    wav.write_bytes(wav.read_bytes()[: 44 + remaining])
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    connected = []

    async def connect(self):
        connected.append(True)
        raise RuntimeError("transport reached")

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    report = json.loads(out.read_text())
    assert report["samples"] == []
    assert bool(connected) is (remaining == 200)
    if remaining != 200:
        assert "truncated PCM data" in report["error"]


def test_measure_rejects_pcm_past_riff_boundary_before_connecting(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    audio = _write_corpus(corpus)
    data = audio.read_bytes()
    audio.write_bytes(data[:4] + (len(data) - 10).to_bytes(4, "little") + data[8:])
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    monkeypatch.setattr(B, "_LocalClient", lambda **kw: pytest.fail("unexpected WebSocket client"))
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    assert "truncated PCM data" in json.loads(out.read_text())["error"]


@pytest.mark.parametrize("timeout", ["nan", "inf", "-inf"])
def test_invalid_timeout_produces_strict_json(tmp_path, timeout):
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))
    argv = _measure_argv(tmp_path / "corpus", tmp_path / "weights", out)
    assert B.main([*argv, f"--timeout={timeout}"]) == 1
    report = json.loads(out.read_text(), parse_constant=B._invalid_json_constant)
    assert report["status"] == "failed"
    assert report["settings"]["timeout_s"] is None
    assert B.main(["compare", str(out)]) == 1


@pytest.mark.parametrize("kind", ["artifact", "corpus"])
def test_inaccessible_input_invalidates_previous_success(tmp_path, monkeypatch, kind):
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))
    artifact = tmp_path / "weights"
    artifact.touch()
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    inaccessible = {"artifact": artifact, "corpus": corpus}[kind]
    stat_path = type(inaccessible).stat

    def deny(path, *args, **kwargs):
        if path == inaccessible:
            raise PermissionError(errno.EACCES, "permission denied", str(path))
        return stat_path(path, *args, **kwargs)

    monkeypatch.setattr(type(inaccessible), "stat", deny)
    monkeypatch.setattr(B, "_LocalClient", lambda **kw: pytest.fail("unexpected WebSocket client"))
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    report = json.loads(out.read_text())
    assert report["status"] == "failed"
    assert "permission denied" in report["error"]
    assert B.main(["compare", str(out)]) == 1


def test_report_reservation_does_not_create_a_clip(tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    alias = tmp_path / "corpus-alias"
    alias.symlink_to(corpus, target_is_directory=True)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = alias / "report.wav"
    assert B.main(_measure_argv(corpus, artifact, out, "invalid")) == 1
    assert not out.exists()


@pytest.mark.parametrize("alias", ["case", "unicode", "dangling_reference"])
def test_report_reservation_does_not_create_a_missing_reference(tmp_path, capsys, alias):
    corpus = tmp_path / "corpus"
    clip = _write_corpus(corpus)
    clip.with_suffix(".txt").unlink()
    parent = tmp_path / "corpus-alias"
    parent.symlink_to(corpus, target_is_directory=True)
    out = parent / "CLIP.TXT"
    if alias == "unicode":
        clip.rename(corpus / "café.wav")
        out = parent / "cafe\u0301.txt"
    elif alias == "dangling_reference":
        out = tmp_path / "REPORT.JSON"
        clip.with_suffix(".txt").symlink_to(tmp_path / "report.json")
    artifact = tmp_path / "weights"
    artifact.touch()

    assert B.main(_measure_argv(corpus, artifact, out, "invalid")) == 1
    assert "--out overlaps a corpus or model input" in capsys.readouterr().err
    assert not out.exists()


def test_report_name_in_a_separate_directory_can_match_a_missing_reference(tmp_path):
    corpus = tmp_path / "corpus"
    clip = _write_corpus(corpus)
    reference = clip.with_suffix(".txt")
    reference.unlink()
    out = tmp_path / "CLIP.TXT"
    artifact = tmp_path / "weights"
    artifact.touch()

    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    report = json.loads(out.read_text())
    assert report["status"] == "failed"
    assert "expected a nonempty reference" in report["error"]
    assert not reference.exists()


@pytest.mark.parametrize(
    ("reference", "error"),
    [("é" * 8193, "16384 bytes"), ("a " * 2049, "2048 words")],
)
def test_oversized_reference_is_rejected_before_connecting(tmp_path, monkeypatch, reference, error):
    corpus = tmp_path / "corpus"
    clip = _write_corpus(corpus)
    clip.with_suffix(".txt").write_text(reference, encoding="utf-8")
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    monkeypatch.setattr(B, "_LocalClient", lambda **kw: pytest.fail("unexpected WebSocket client"))
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    assert error in json.loads(out.read_text())["error"]


@pytest.mark.parametrize("input_kind", ["artifact", "audio", "reference"])
@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink", "input-symlink"])
def test_report_output_cannot_alias_input(tmp_path, monkeypatch, input_kind, alias):
    corpus = tmp_path / "corpus"
    wav = _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.write_bytes(b"weights")
    source = {"artifact": artifact, "audio": wav, "reference": wav.with_suffix(".txt")}[input_kind]
    original = source.read_bytes()
    out = source
    if alias == "relative":
        monkeypatch.chdir(tmp_path)
        out = source.relative_to(tmp_path)
    elif alias == "symlink":
        out = tmp_path / "report.json"
        out.symlink_to(source)
    elif alias == "hardlink":
        out = tmp_path / "report.json"
        os.link(source, out)
    elif alias == "input-symlink":
        out = tmp_path / "report.json"
        source.rename(out)
        source.symlink_to(out)
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    assert source.read_bytes() == out.read_bytes() == original


@pytest.mark.parametrize("outcome", ["success", "failure", "interrupt"])
def test_report_publication_does_not_follow_replaced_path(tmp_path, monkeypatch, outcome):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.write_bytes(b"weights")
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))
    protected = tmp_path / "protected"
    protected.write_text("keep this")

    async def measure(args, report):
        assert json.loads(out.read_text())["status"] == "running"
        if outcome == "interrupt":
            raise KeyboardInterrupt()
        out.unlink()
        out.symlink_to(protected)
        if outcome == "failure":
            raise B.BenchmarkError("measurement failed")
        report["samples"] = _report()["samples"]

    monkeypatch.setattr(B, "_measure", measure)
    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            B.main(_measure_argv(corpus, artifact, out))
        assert not out.exists()
    else:
        assert B.main(_measure_argv(corpus, artifact, out)) == 1
        assert out.is_symlink()
        assert out.read_text() == "keep this"
    assert protected.read_text() == "keep this"
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        ["corpus", "protected", "weights"] + ([] if outcome == "interrupt" else ["report.json"])
    )


@pytest.mark.parametrize("stage", ["reservation", "report"])
@pytest.mark.parametrize("change", ["unrelated", "symlink", "removed"])
def test_output_changed_during_serialization_is_not_overwritten(
    tmp_path, monkeypatch, stage, change
):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("keep this")
    dump = json.dump

    def change_output(report, stream, **kwargs):
        dump(report, stream, **kwargs)
        if (report["status"] == "running") == (stage == "reservation"):
            if change == "unrelated":
                unrelated.rename(out)
            else:
                out.unlink()
                if change == "symlink":
                    out.symlink_to(unrelated)

    monkeypatch.setattr(B.json, "dump", change_output)
    assert B.main(_measure_argv(corpus, artifact, out, "invalid")) == 1
    if change == "removed":
        assert not out.exists()
    else:
        assert out.read_text() == "keep this"
        assert out.is_symlink() == (change == "symlink")
    assert not list(tmp_path.glob(".stt-report-*"))


def test_interrupted_json_write_cleans_up_without_publishing(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))

    dump = json.dump

    def interrupt(report, stream, **kwargs):
        if report["status"] == "running":
            return dump(report, stream, **kwargs)
        stream.write('{"status": "ok"')
        raise KeyboardInterrupt()

    monkeypatch.setattr(B.json, "dump", interrupt)
    with pytest.raises(KeyboardInterrupt):
        B.main(_measure_argv(corpus, artifact, out, "invalid"))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["corpus", "weights"]


@pytest.mark.parametrize(
    "uri",
    [
        "ws://example.invalid/",
        "wss://example.invalid/",
        "ws://localhost:80/",
        "ws://127.0.0.1.evil.invalid/",
        "ws://private-user:private-password@127.0.0.1/",
        "ws://127.0.0.1:bad/",
        "https://127.0.0.1/",
    ],
)
@pytest.mark.parametrize("token", [None, "private-token"])
def test_nonlocal_or_invalid_uri_is_rejected_without_disclosing_credentials(
    tmp_path, monkeypatch, capsys, uri, token
):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    if token is not None:
        monkeypatch.setenv("STT_WS_TOKEN", token)
    else:
        monkeypatch.delenv("STT_WS_TOKEN", raising=False)

    async def connect(self):
        pytest.fail("connection attempted for a disallowed URI")

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    assert B.main(_measure_argv(corpus, artifact, out, uri)) == 1
    report = json.loads(out.read_text())
    assert report["status"] == "failed"
    assert "loopback" in report["error"]
    written = out.read_text() + capsys.readouterr().err
    assert all(
        value not in written for value in ("private-user", "private-password", "private-token")
    )


def test_connection_exceptions_are_redacted(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    monkeypatch.setenv("STT_WS_TOKEN", "private-token")

    async def connect(self):
        raise InvalidURI("ws://127.0.0.1/?secret=private-token", "private detail")

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    written = out.read_text() + capsys.readouterr().err
    assert "connection" in written
    assert "private-token" not in written
    assert "private detail" not in written


def test_unusable_token_is_refused_without_disclosing_it(tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    # A subprocess: websockets logs through logging's stderr fallback, which
    # pytest's own log handler would replace.
    with socket.create_server(("127.0.0.1", 0)) as listener:
        uri = f"ws://127.0.0.1:{listener.getsockname()[1]}"
        result = subprocess.run(
            [sys.executable, str(B.__file__), *_measure_argv(corpus, artifact, out, uri)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={**os.environ, "STT_WS_TOKEN": "private\ntoken"},
        )
    assert result.returncode == 1
    assert "STT_WS_TOKEN" in json.loads(out.read_text())["error"]
    written = out.read_text() + result.stdout + result.stderr
    assert "private" not in written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw", "sent"), [(" token\n", "token"), ("token", "token"), (" \n", None), ("", None)]
)
async def test_token_whitespace_is_stripped_like_the_other_clients(
    tmp_path, monkeypatch, raw, sent
):
    _write_corpus(tmp_path)
    monkeypatch.setenv("STT_WS_TOKEN", raw)
    tokens = []

    async def connect(self):
        tokens.append(self._auth_token)
        raise OSError

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    with pytest.raises(B.BenchmarkError, match="connection"):
        await B._measure(_measure_args("ws://127.0.0.1:1", tmp_path), {"samples": []})
    assert tokens == [sent]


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


def _measure_args(uri, corpus):
    return argparse.Namespace(
        backend="echo", model=None, uri=uri, corpus=corpus, warmups=1, timeout=3
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical_creation", [False, True])
@pytest.mark.parametrize("creation_alias", [False, True])
@pytest.mark.parametrize("update_alias", [False, True])
@pytest.mark.parametrize("canonical_update", [False, True])
async def test_measure_consumes_canonical_events_with_optional_aliases(
    tmp_path, monkeypatch, canonical_creation, creation_alias, update_alias, canonical_update
):
    _write_corpus(tmp_path)
    monkeypatch.delenv("STT_WS_TOKEN", raising=False)

    async def handler(ws):
        async def send(kind, **payload):
            await ws.send(json.dumps(event(kind, **payload)))

        await send(P.EVT_SERVER_HELLO, backend={"name": "echo", "model": None})
        if canonical_creation:
            await send(P.EVT_SESSION_CREATED)
        if creation_alias:
            await send(P.EVT_TRANSCRIPTION_SESSION_CREATED)
        if not canonical_creation:
            return
        assert json.loads(await ws.recv())["type"] == P.EVT_SESSION_UPDATE
        session = {"input_audio_transcription": {"language": "en"}}
        if canonical_update:
            await send(P.EVT_SESSION_UPDATED, session=session)
        if update_alias:
            await send(P.EVT_TRANSCRIPTION_SESSION_UPDATED, session=session)
        if not canonical_update:
            return
        for _ in range(2):
            assert isinstance(await ws.recv(), bytes)
            assert json.loads(await ws.recv())["type"] == P.EVT_AUDIO_COMMIT
            await send(P.EVT_AUDIO_COMMITTED, item_id="item")
            await send(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="echo 200")

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        report = {"samples": []}
        args = _measure_args(f"ws://127.0.0.1:{port}", tmp_path)
        if canonical_creation and canonical_update:
            await B._measure(args, report)
            assert report["samples"][0]["word_edits"] == 0
        else:
            with pytest.raises(B.BenchmarkError):
                await B._measure(args, report)
            assert report["samples"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["same-origin", "other-loopback"])
async def test_measure_never_follows_redirects(tmp_path, monkeypatch, form):
    _write_corpus(tmp_path)
    monkeypatch.setenv("STT_WS_TOKEN", "test-loopback-token")
    requests = []

    async def handler(ws):
        await ws.wait_closed()

    def record(connection, request):
        requests.append((request.path, request.headers.get("Authorization")))

    async with serve(handler, "127.0.0.1", 0, process_request=record) as target:
        port = target.sockets[0].getsockname()[1]

        def redirect(connection, request):
            record(connection, request)
            if request.path != "/redirected":
                response = connection.respond(http.HTTPStatus.TEMPORARY_REDIRECT, "redirect")
                response.headers["Location"] = (
                    "/redirected" if form == "same-origin" else f"ws://127.0.0.1:{port}/redirected"
                )
                return response

        async with serve(handler, "127.0.0.1", 0, process_request=redirect) as server:
            origin_port = server.sockets[0].getsockname()[1]
            args = _measure_args(f"ws://127.0.0.1:{origin_port}", tmp_path)
            with pytest.raises((B.BenchmarkError, TimeoutError)):
                await B._measure(args, {"samples": []})
    assert requests == [("/", "Bearer test-loopback-token")]


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
async def test_measure_bypasses_ambient_proxy(tmp_path, monkeypatch, host):
    _write_corpus(tmp_path)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("STT_WS_TOKEN", raising=False)
    requests = []

    async def proxy(reader, writer):
        requests.append(await reader.read(4096))
        writer.close()
        await writer.wait_closed()

    server = TranscriptionServer(EchoBackend(), ServerConfig(host=host, port=0))
    await server.start()
    try:
        async with await asyncio.start_server(proxy, "127.0.0.1", 0) as trap:
            port = trap.sockets[0].getsockname()[1]
            monkeypatch.setenv("ws_proxy", f"http://127.0.0.1:{port}")
            address = f"[{host}]" if ":" in host else host
            args = _measure_args(f"ws://{address}:{server.listening_port()}", tmp_path)
            report = {"samples": []}
            await B._measure(args, report)
            assert report["samples"][0]["word_edits"] == 0
            assert requests == []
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


@pytest.mark.parametrize("kind", ["directory", "audio", "reference", "clean", "clean_links"])
@pytest.mark.parametrize("allow_pii", [False, True])
def test_shared_corpus_checks_resolved_targets(tmp_path, monkeypatch, kind, allow_pii):
    from scripts import _benchmark_lib as lib

    blocked = tmp_path / "blocked"
    _write_corpus(blocked)
    monkeypatch.setattr(lib, "_PII_CORPUS_ROOTS", (blocked,))
    corpus = tmp_path / "corpus"
    if kind == "directory":
        corpus.symlink_to(blocked, target_is_directory=True)
    elif kind == "clean_links":
        corpus.mkdir()
        clean = tmp_path / "clean"
        _write_corpus(clean)
        for name in ("clip.wav", "clip.txt"):
            (corpus / name).symlink_to(clean / name)
    else:
        _write_corpus(corpus)
        if kind in ("audio", "reference"):
            name = "clip.wav" if kind == "audio" else "clip.txt"
            (corpus / name).unlink()
            (corpus / name).symlink_to(blocked / name)
    if allow_pii or kind in ("clean", "clean_links"):
        (clip,) = lib.load_corpus(corpus, allow_pii=allow_pii)
        assert lib.read_wav_pcm16(clip.audio_path, allow_pii=clip.allow_pii) == b"\0" * 200
        assert clip.reference == "echo 200"
    else:

        def unexpected_read(*args, **kwargs):
            pytest.fail("reference read before resolved corpus paths were checked")

        monkeypatch.setattr(type(corpus), "read_text", unexpected_read)
        with pytest.raises(lib.CorpusError, match="refusing PII-bearing corpus"):
            lib.load_corpus(corpus, allow_pii=allow_pii)


@pytest.mark.parametrize("declared", [200, 201, 202])
@pytest.mark.parametrize("actual", [199, 200, 201, 202])
def test_pcm_data_chunk_alignment_and_length(tmp_path, declared, actual):
    from scripts import _benchmark_lib as lib

    wav = _write_corpus(tmp_path)
    header = bytearray(wav.read_bytes()[:44])
    header[4:8] = (36 + declared + declared % 2).to_bytes(4, "little")
    header[40:44] = declared.to_bytes(4, "little")
    wav.write_bytes(header + b"\0" * actual)
    if declared % 2 or actual < declared:
        with pytest.raises(ValueError, match="PCM data"):
            lib.read_wav_pcm16(wav)
    else:
        assert lib.read_wav_pcm16(wav) == b"\0" * declared


@pytest.mark.parametrize("riff", ["finite", "unknown"])
@pytest.mark.parametrize("data", ["finite", "unknown"])
@pytest.mark.parametrize("actual", [200, 100, 199, 202])
def test_wav_accepts_only_the_audio_its_sizes_declare(tmp_path, riff, data, actual):
    from scripts import _benchmark_lib as lib

    wav = _write_corpus(tmp_path)
    header = bytearray(wav.read_bytes()[:44])
    if riff == "unknown":
        header[4:8] = b"\xff" * 4
    if data == "unknown":
        header[40:44] = b"\xff" * 4
    wav.write_bytes(header + b"\1" * actual)
    if riff == data == "unknown":
        # No size was recorded, so a short file is indistinguishable from a complete one.
        expected, error = actual, "not frame-aligned" if actual % 2 else None
    else:
        expected, error = 200, "truncated PCM data" if actual < 200 else None
    if error:
        with pytest.raises(ValueError, match=error):
            lib.read_wav_pcm16(wav)
    else:
        assert lib.read_wav_pcm16(wav) == b"\1" * expected


@pytest.mark.parametrize("actual", [0, 199, 200, 202])
def test_wav_written_to_a_pipe_is_read_to_end_of_file(tmp_path, actual):
    from scripts import _benchmark_lib as lib

    wav = _write_corpus(tmp_path)
    header = bytearray(wav.read_bytes()[:44])
    header[4:8] = header[40:44] = b"\xff" * 4
    wav.write_bytes(header + b"\1" * actual)
    if actual % 2:
        with pytest.raises(ValueError, match="not frame-aligned"):
            lib.read_wav_pcm16(wav)
        return
    assert lib.read_wav_pcm16(wav) == b"\1" * actual
    # The payload limit applies to the real size, not to the unset one.
    if actual == 200:
        assert lib.read_wav_pcm16(wav, max_bytes=200) == b"\1" * 200
    else:
        with pytest.raises(ValueError, match="supported audio size"):
            lib.read_wav_pcm16(wav, max_bytes=200)


@pytest.mark.parametrize(
    ("hello", "reply"),
    [
        (event(P.EVT_SERVER_HELLO, backend=[]), None),
        (None, []),
        (None, event([], item_id="item")),
        (None, event(P.EVT_SESSION_UPDATED, session=[])),
        (None, event(P.EVT_SESSION_UPDATED, session={"input_audio_transcription": []})),
        (None, [event(P.EVT_AUDIO_COMMITTED, item_id=5)]),
        (None, [event(P.EVT_AUDIO_COMMITTED, item_id="item"), []]),
        (
            None,
            [
                event(P.EVT_AUDIO_COMMITTED, item_id="item"),
                event(P.EVT_TRANSCRIPT_DELTA, item_id="item", delta=[]),
            ],
        ),
        (
            None,
            [
                event(P.EVT_AUDIO_COMMITTED, item_id="item"),
                event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item"),
            ],
        ),
        (
            None,
            [
                event(P.EVT_AUDIO_COMMITTED, item_id="item"),
                event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript=None),
            ],
        ),
    ],
)
def test_malformed_event_publishes_failed_report(tmp_path, monkeypatch, hello, reply):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))

    async def connect(self):
        return hello or event(P.EVT_SERVER_HELLO, backend={"name": "echo", "model": "test"})

    async def receive(self):
        if isinstance(reply, list) and reply:
            yield event(
                P.EVT_SESSION_UPDATED, session={"input_audio_transcription": {"language": "en"}}
            )
            for item in reply:
                yield item
        else:
            yield reply

    async def noop(self, *args, **kwargs):
        pass

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    monkeypatch.setattr(B._LocalClient, "events", receive)
    for name in ("update_session", "send_audio", "commit"):
        monkeypatch.setattr(B._LocalClient, name, noop)
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    failed = json.loads(out.read_text())
    assert failed["status"] == "failed"
    assert failed["samples"] == []


# Invariant: compare accepts exactly the successful reports measure can write, and
# the output reservation takes over only those. State space: every field of a report
# the runner wrote x {missing, each kind of value it cannot write, each boundary it can}.
def _stub_server(monkeypatch, *transcripts, model="test", **identity):
    """Answer the warm-ups and then each clip with the given final transcripts."""
    replies = [
        event(P.EVT_SESSION_UPDATED, session={"input_audio_transcription": {"language": "en"}})
    ]
    for transcript in (transcripts[0], transcripts[0], *transcripts):
        replies.append(event(P.EVT_AUDIO_COMMITTED, item_id="item"))
        replies.append(event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript=transcript))

    async def connect(self):
        return event(P.EVT_SERVER_HELLO, backend={"name": "echo", "model": model, **identity})

    async def noop(self, *args, **kwargs):
        pass

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    monkeypatch.setattr(B._LocalClient, "events", lambda self: events(*replies))
    for name in ("update_session", "send_audio", "commit"):
        monkeypatch.setattr(B._LocalClient, name, noop)


def _tinyasr_artifacts(tmp_path, *packs, vad=True):
    """The ``--artifact`` arguments for recognizers and the VAD, with the files written."""
    argv = []
    for name in [f"{pack}.tzf.gz" for pack in packs] + [B.VAD_FILE] * vad:
        (tmp_path / name).write_bytes(b"weights")
        argv += ["--artifact", str(tmp_path / name)]
    return argv


# Invariant: a TinyASR report's model size is that of the pack the server loaded.
@pytest.mark.parametrize(
    ("packs", "vad", "accepted"),
    [
        (["en-es"], True, True),
        (["en-ru-uk"], True, False),
        (["en-es", "en-ru-uk"], True, False),
        (["en-es"], False, False),
        ([], True, False),
    ],
)
def test_tinyasr_artifacts_must_be_the_measured_pack(
    tmp_path, monkeypatch, capsys, packs, vad, accepted
):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    _stub_server(monkeypatch, "echo 200", name="tinyasr", pack="en-es")
    out = tmp_path / "report.json"
    argv = _measure_argv(corpus, tmp_path, out)
    argv[argv.index("--backend") + 1] = "tinyasr"
    argv[-2:] = [*_tinyasr_artifacts(tmp_path, *packs, vad=vad), "--tinyasr-pack", "en-es"]
    assert (B.main(argv) == 0) == accepted
    assert accepted or "en-es.tzf.gz and silero_vad.onnx.gz" in capsys.readouterr().err
    # A failed run's report can still be replaced.
    assert (B.main(argv) == 0) == accepted


# Invariant: a failed report may be replaced only if measure could have written it.
# State space: each field of a generated failure x {missing, wrong type}, and extras.
def test_reservation_replaces_only_failures_measure_can_write(tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    argv = _measure_argv(corpus, artifact, out, "invalid")
    assert B.main(argv) == 1
    failed = json.loads(out.read_text())
    required = failed.keys() - {"artifacts"}
    foreign = [
        {**failed, **change}
        for change in (
            {"extra": 1},
            {"settings": {}},
            {"summary": {}},
            {"artifacts": "weights"},
            {"tinyasr_pack": 1},
        )
    ]
    for key in required:
        foreign.append({name: value for name, value in failed.items() if name != key})
        foreign.append({**failed, key: None})
    for report in foreign:
        content = json.dumps(report)
        out.write_text(content)
        assert B.main(argv) == 1
        assert out.read_text() == content
    for timeout in ("nan", "0"):
        out.write_text(json.dumps(failed))
        assert B.main([*argv, "--timeout", timeout, "--warmups", "0"]) == 1
        written = out.read_text()
        assert B.main([*argv, "--label", timeout]) == 1
        assert out.read_text() != written


def _written_report(tmp_path, monkeypatch, *clips, backend="echo"):
    """The report the measure command writes for ``(reference, transcript)`` clips."""
    corpus = tmp_path / "corpus"
    audio = _write_corpus(corpus).read_bytes()
    for path in list(corpus.iterdir()):
        path.unlink()
    for index, (reference, _) in enumerate(clips):
        (corpus / f"clip-{index}.wav").write_bytes(audio)
        (corpus / f"clip-{index}.txt").write_text(reference)
    artifact = tmp_path / "weights"
    artifact.write_bytes(b"weights")
    identity = {"name": backend}
    if backend == "tinyasr":
        identity["pack"] = B.DEFAULT_TINYASR_PACK
    _stub_server(monkeypatch, *(transcript for _, transcript in clips), **identity)
    out = tmp_path / "report.json"
    argv = _measure_argv(corpus, artifact, out)
    argv[argv.index("--backend") + 1] = backend
    if backend == "tinyasr":
        argv[-2:] = _tinyasr_artifacts(tmp_path, B.DEFAULT_TINYASR_PACK)
    assert B.main(argv) == 0
    return out, json.loads(out.read_text())


def _paths(value, prefix=()):
    """Every field of a report. A list stands for its first row."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield (*prefix, key)
            yield from _paths(item, (*prefix, key))
    elif isinstance(value, list) and value and isinstance(value[0], dict):
        yield from _paths(value[0], (*prefix, 0))


def _accepted(path, report):
    path.write_text(json.dumps(report))
    compared = B.main(["compare", str(path)]) == 0
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert B._read_output(directory, path.name) == json.loads(path.read_text())
    except B.BenchmarkError:
        assert not compared
    else:
        assert compared
    finally:
        os.close(directory)
    return compared


_TEXT = (None, 5, ["text"])
_NUMBER = (None, True, "1", -1, float("nan"), float("inf"), 10**500)
_COUNT = (None, True, "1", 1.5, -1)
_SHA256 = (None, 5, "", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n")
_MAX = B.MAX_SCORING_WORDS
_FIELDS = {
    # field: (values the runner cannot write, values it can)
    ("schema",): ((None, True, "1", 1.0, B.SCHEMA + 1), ()),
    ("status",): ((None, "failed", "running"), ()),
    ("label",): (_TEXT, ("", "a | b\n")),
    ("backend",): ((*_TEXT, "echo"), ()),
    ("model",): (_TEXT, ("", "org/model")),
    ("model_revision",): (_TEXT, ("", "main")),
    ("runtime",): ((None, "text", [], [5]), (["a=1", "b=2"],)),
    ("machine",): (_TEXT, ("",)),
    ("platform",): (_TEXT, ("",)),
    ("build",): (_TEXT, ("",)),
    ("tinyasr_pack",): ((*_TEXT, "fr-de"), ()),
    ("settings",): ((None, []), ()),
    ("settings", "language"): ((*_TEXT, "de"), ()),
    ("settings", "warmups"): ((*_COUNT, 0), (1, 50)),
    ("settings", "timeout_s"): ((*_NUMBER, 0), (0.5, sys.float_info.max)),
    ("settings", "frame_bytes"): ((*_COUNT, B.FRAME_BYTES + 1, float(B.FRAME_BYTES)), ()),
    ("samples",): ((None, {}, [], [None]), ()),
    ("samples", 0, "id"): ((None, 5, "", "clip-1"), (".wav", "b")),
    ("samples", 0, "pcm_sha256"): (_SHA256, (_digest("0"),)),
    ("samples", 0, "reference_sha256"): (_SHA256, (_digest("0"),)),
    ("samples", 0, "reference_words"): ((*_COUNT, 0, _MAX + 1), (1, _MAX)),
    ("samples", 0, "word_edits"): ((*_COUNT, _MAX + 1, 1_000_000), (0, _MAX)),
    ("samples", 0, "ttft_ms"): (_NUMBER, (0.0, 0.25)),
    ("artifacts",): ((None, {}, [], [None]), ()),
    ("artifacts", 0, "name"): ((None, 5, "", "other", "fr-de.tzf.gz"), ()),
    ("artifacts", 0, "bytes"): ((*_COUNT, sys.maxsize + 1), (0, sys.maxsize)),
    ("summary",): ((None, []), ()),
    **{
        ("summary", key): ((None, "1", -1), ())
        for key in (
            "clips",
            "word_edits",
            "reference_words",
            "wer",
            "ttft_samples",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "model_bytes",
        )
    },
}


def test_compare_accepts_exactly_what_measure_can_write(tmp_path, monkeypatch, capsys):
    out, written = _written_report(
        tmp_path, monkeypatch, ("one two", "one three"), ("one two", ""), backend="tinyasr"
    )
    assert _accepted(out, written)
    assert set(_paths(written)) == set(_FIELDS)

    def changed(field, value, *, missing=False):
        report = copy.deepcopy(written)
        parent = report
        for key in field[:-1]:
            parent = parent[key]
        if missing:
            del parent[field[-1]]
        else:
            parent[field[-1]] = value
        if field[0] in {"samples", "artifacts"}:
            # Keep the summary in step, so only the field's own check can refuse it.
            try:
                report = _summarized(report)
            except (ArithmeticError, IndexError, KeyError, TypeError):
                pass
        return report

    wrong = []
    for field, (refused, accepted) in _FIELDS.items():
        cases = [(changed(field, None, missing=True), False, "missing")]
        cases += [(changed(field, value), False, value) for value in refused]
        cases += [(changed(field, value), True, value) for value in accepted]
        if len(field) == 1 or field[-1] in {"language", "id", "name", "clips"}:
            cases.append((changed((*field[:-1], "extra"), 1), False, "extra field"))
        for report, expected, value in cases:
            if _accepted(out, report) != expected:
                wrong.append((field, str(value)[:20], expected))
    assert not wrong
    assert _accepted(out, {**changed(("tinyasr_pack",), None, missing=True), "backend": "echo"})


@pytest.mark.parametrize("words", [1, 9, _MAX])
@pytest.mark.parametrize("ttft_ms", [None, 20])
def test_edits_are_bounded_by_the_words_the_runner_scores(tmp_path, ttft_ms, words):
    for edits in {0, words - 1, words, words + 1, _MAX, _MAX + 1}:
        report = _report()
        report["samples"][1].update(ttft_ms=ttft_ms, reference_words=words, word_edits=edits)
        # Without text every reference word is a deletion.
        valid = edits == words if ttft_ms is None else edits <= _MAX
        assert _accepted(tmp_path / "report.json", _summarized(report)) == valid, edits


@pytest.mark.parametrize(
    ("reference", "transcript", "edits"),
    [
        (1, 0, 1),
        (1, _MAX, _MAX),
        (_MAX, 0, _MAX),
        (_MAX, 1, _MAX),
    ],
)
def test_runner_reports_at_the_scoring_limits_are_accepted(
    tmp_path, monkeypatch, reference, transcript, edits
):
    clip = ("r " * reference, "h " * transcript)
    out, report = _written_report(tmp_path, monkeypatch, clip)
    assert report["samples"][0]["word_edits"] == edits
    assert _accepted(out, report)


def test_measure_never_publishes_a_success_the_comparison_refuses(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()

    async def measure(args, report):
        report["samples"] = [_report()["samples"][0]] * 2

    monkeypatch.setattr(B, "_measure", measure)
    out = tmp_path / "report.json"
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    report = json.loads(out.read_text())
    assert report["status"] == "failed"
    assert "duplicate" in report["error"]


@pytest.mark.parametrize("bad", [[], None, 5])
def test_compare_rejects_a_document_that_is_not_a_report(tmp_path, bad):
    assert not _accepted(tmp_path / "report.json", bad)


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [None, "", " ", "words"])
@pytest.mark.parametrize("transcript", ["", " \n\x1c\u2028", "...", "words", "one two three"])
async def test_every_measured_sample_is_one_the_comparison_accepts(
    tmp_path, monkeypatch, delta, transcript
):
    _write_corpus(tmp_path)
    utterance = [event(P.EVT_AUDIO_COMMITTED, item_id="item")]
    if delta is not None:
        utterance.append(event(P.EVT_TRANSCRIPT_DELTA, item_id="item", delta=delta))
    utterance.append(event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript=transcript))
    session = event(
        P.EVT_SESSION_UPDATED, session={"input_audio_transcription": {"language": "en"}}
    )

    async def connect(self):
        return event(P.EVT_SERVER_HELLO, backend={"name": "echo", "model": None})

    async def noop(self, *args, **kwargs):
        pass

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    monkeypatch.setattr(B._LocalClient, "events", lambda self: events(session, *utterance * 2))
    for name in ("update_session", "send_audio", "commit"):
        monkeypatch.setattr(B._LocalClient, name, noop)
    report = {**_report(), "samples": []}
    await B._measure(_measure_args("ws://127.0.0.1:1", tmp_path), report)
    (sample,) = report["samples"]
    assert (sample["ttft_ms"] is None) == (not transcript.strip())
    assert B._compare([_summarized(report)])


def test_compare_prints_labels_as_single_safe_table_cells(tmp_path, capsys):
    report = _report()
    report["label"] = "TinyASR \\ | row\n\x1b[33m\x85\u202e\u2028 [model]<b>"
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert B.main(["compare", str(path)]) == 0
    output = capsys.readouterr().out
    header, divider, row = output.splitlines()
    assert row.count("|") == header.count("|") == divider.count("|")
    assert "[model]" not in row
    assert "<b>" not in row
    assert "\x1b" not in row
    assert "\u202e" not in row


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["en-ru-uk", "en-es"])
@pytest.mark.parametrize("loaded", [None, "en-ru-uk", "en-es"])
async def test_pack_identity_checked_before_session_or_measurement(
    tmp_path, monkeypatch, loaded, requested
):
    _write_corpus(tmp_path)
    args = _measure_args("ws://127.0.0.1:1", tmp_path)
    args.backend = "tinyasr"
    args.model = "test"
    args.tinyasr_pack = requested
    metadata = {"name": args.backend, "model": args.model}
    if loaded is not None:
        metadata["pack"] = loaded
    updated = []

    async def connect(self):
        return event(P.EVT_SERVER_HELLO, backend=metadata)

    async def update(self, **kwargs):
        updated.append(kwargs)
        raise B.BenchmarkError("identity accepted")

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    monkeypatch.setattr(B._LocalClient, "update_session", update)
    error = "identity accepted" if loaded == requested else "TinyASR pack"
    report = {"samples": []}
    with pytest.raises(B.BenchmarkError, match=error):
        await B._measure(args, report)
    assert bool(updated) == (loaded == requested)
    assert report.get("tinyasr_pack") == (loaded if loaded == requested else None)
    assert report["samples"] == []


@pytest.mark.parametrize("raw", [b"binary", "{not JSON", '{"type": NaN}'])
@pytest.mark.asyncio
async def test_malformed_wire_frames_fail_even_when_followed_by_completion(monkeypatch, raw):
    class Socket:
        async def __aiter__(self):
            yield json.dumps(event(P.EVT_AUDIO_COMMITTED, item_id="item"))
            yield raw
            yield json.dumps(event(P.EVT_TRANSCRIPT_COMPLETED, item_id="item", transcript="words"))

    client = B._LocalClient(uri="ws://127.0.0.1:1", auth_token=None)
    client._ws = Socket()
    with pytest.raises(B.BenchmarkError):
        await B._utterance(StubClient(), client.events(), b"\0\0")


def test_oversized_clip_is_rejected_before_requesting_pcm(tmp_path, monkeypatch):
    _write_corpus(tmp_path)
    monkeypatch.setattr(P, "MAX_UNCOMMITTED_BYTES", 198)

    def readframes(*args):
        pytest.fail("attempted oversized PCM read")

    monkeypatch.setattr(wave.Wave_read, "readframes", readframes)
    with pytest.raises(B.BenchmarkError, match="supported audio size"):
        asyncio.run(B._measure(_measure_args("ws://127.0.0.1:1", tmp_path), {"samples": []}))


@pytest.mark.parametrize(
    "kind",
    [
        "unrelated",
        "arbitrary-json",
        "lookalike-json",
        "invalid-success",
        "invalid-failure",
        "output-loop",
    ],
)
def test_output_reservation_refuses_unowned_entries(tmp_path, kind):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    if kind == "output-loop":
        out.symlink_to(out.name)
    else:
        content = {
            "unrelated": "keep me",
            "arbitrary-json": '{"status": "ok", "schema": 1}',
            "lookalike-json": '{"status": "failed", "schema": true}',
            "invalid-success": json.dumps({**_report(), "samples": []}),
            "invalid-failure": json.dumps({**_report(), "status": "failed"}),
        }[kind]
        out.write_text(content)
    assert B.main(_measure_argv(corpus, artifact, out, "invalid")) == 1
    if kind == "output-loop":
        assert os.readlink(out) == out.name
    else:
        assert out.read_text() == content


def test_output_reservation_recognizes_a_generated_failure_report(tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    argv = _measure_argv(corpus, artifact, out, "invalid")
    assert B.main(argv) == 1
    assert json.loads(out.read_text())["status"] == "failed"
    argv[argv.index("--label") + 1] = "retry"
    assert B.main(argv) == 1
    report = json.loads(out.read_text())
    assert (report["label"], report["status"]) == ("retry", "failed")


@pytest.mark.parametrize("input_kind", ["audio", "reference", "artifact", "corpus"])
def test_input_symlink_loop_invalidates_previous_success(tmp_path, input_kind):
    corpus = tmp_path / "corpus"
    audio = _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    inputs = {"audio": audio, "reference": audio.with_suffix(".txt"), "artifact": artifact}
    if input_kind == "corpus":
        corpus = tmp_path / "loop-corpus"
        target = corpus
    else:
        target = inputs[input_kind]
        target.unlink()
    target.symlink_to(target.name)
    out = tmp_path / "report.json"
    out.write_text(json.dumps(_report()))
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    assert B.main(["compare", str(out)]) == 1


@pytest.mark.parametrize("newer", ["interrupt", "failure", "success"])
def test_superseded_run_cannot_publish(tmp_path, monkeypatch, newer):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    older_argv = _measure_argv(corpus, artifact, out)
    newer_argv = older_argv.copy()
    newer_argv[newer_argv.index("--label") + 1] = "newer"

    async def measure(args, report):
        if args.label == "newer":
            if newer == "interrupt":
                raise KeyboardInterrupt
            if newer == "failure":
                raise B.BenchmarkError("newer failed")
        report["samples"] = _report()["samples"]

    collect = B._collect_report
    entered = False

    def interleave(args, **kwargs):
        nonlocal entered
        if not entered:
            entered = True
            if newer == "interrupt":
                with pytest.raises(KeyboardInterrupt):
                    B.main(newer_argv)
            else:
                assert B.main(newer_argv) == (newer == "failure")
        return collect(args, **kwargs)

    monkeypatch.setattr(B, "_measure", measure)
    monkeypatch.setattr(B, "_collect_report", interleave)
    assert B.main(older_argv) == 1
    if newer == "interrupt":
        assert not out.exists()
    else:
        report = json.loads(out.read_text())
        assert report["label"] == "newer"
        assert report["status"] == ("failed" if newer == "failure" else "ok")


def test_benchmark_diagnostics_escape_terminal_controls(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    audio = _write_corpus(corpus)
    hostile = audio.with_stem("control\x1b[2J\u202e")
    audio.rename(hostile)
    audio.with_suffix(".txt").rename(hostile.with_suffix(".txt"))
    hostile.write_bytes(b"invalid WAV")
    artifact = tmp_path / "weights"
    artifact.touch()
    assert B.main(_measure_argv(corpus, artifact, tmp_path / "report.json")) == 1
    stderr = capsys.readouterr().err
    assert "control" in stderr
    assert "\x1b" not in stderr
    assert "\u202e" not in stderr


@pytest.mark.parametrize("kind", ["audio", "reference", "report", "comparison"])
def test_nonregular_inputs_fail_without_opening_a_fifo_for_blocking_io(tmp_path, kind):
    corpus = tmp_path / "corpus"
    audio = _write_corpus(corpus)
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    fifo = {
        "audio": audio,
        "reference": audio.with_suffix(".txt"),
        "report": out,
        "comparison": out,
    }[kind]
    fifo.unlink(missing_ok=True)
    os.mkfifo(fifo)
    argv = ["compare", str(out)] if kind == "comparison" else _measure_argv(corpus, artifact, out)
    result = subprocess.run(
        [sys.executable, str(B.__file__), *argv], capture_output=True, timeout=5, check=False
    )
    assert result.returncode == 1
    if kind in {"audio", "reference"}:
        assert json.loads(out.read_text())["status"] == "failed"
    assert stat.S_ISFIFO(fifo.stat().st_mode)


def test_measure_requires_a_reference_that_is_a_file(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    reference = _write_corpus(corpus).with_suffix(".txt")
    reference.unlink()
    reference.mkdir()
    artifact = tmp_path / "weights"
    artifact.touch()
    out = tmp_path / "report.json"
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    report = json.loads(out.read_text())
    assert (report["status"], report["error"]) == ("failed", "clip: expected a nonempty reference")


@pytest.mark.asyncio
async def test_measure_reads_one_pcm_at_a_time_and_reuses_first_clip_for_warmup(
    tmp_path, monkeypatch
):
    audio = _write_corpus(tmp_path)
    second = audio.with_stem("later")
    second.write_bytes(audio.read_bytes())
    second.with_suffix(".txt").write_text("echo 200")
    monkeypatch.setattr(P, "MAX_UNCOMMITTED_BYTES", 200)
    read = B.read_wav_pcm16
    active = 0
    reads = []
    utterances = []

    class PCM(bytes):
        def __del__(self):
            nonlocal active
            active -= 1

    def read_checked(path, *, max_bytes):
        nonlocal active
        assert active == 0
        data = read(path, max_bytes=max_bytes)
        active += 1
        reads.append(path)
        return PCM(data)

    async def connect(self):
        return event(P.EVT_SERVER_HELLO, backend={"name": "echo", "model": None})

    async def noop(*args, **kwargs):
        pass

    async def updates(self):
        yield event(
            P.EVT_SESSION_UPDATED, session={"input_audio_transcription": {"language": "en"}}
        )

    async def utterance(client, events, pcm):
        assert active == 1
        utterances.append(reads[-1])
        return "echo 200", 1.0

    monkeypatch.setattr(B, "read_wav_pcm16", read_checked)
    monkeypatch.setattr(B, "_utterance", utterance)
    monkeypatch.setattr(B._LocalClient, "connect", connect)
    monkeypatch.setattr(B._LocalClient, "update_session", noop)
    monkeypatch.setattr(B._LocalClient, "events", updates)
    report = {"samples": []}
    await B._measure(_measure_args("ws://127.0.0.1:1", tmp_path), report)
    assert active == 0
    assert reads == [audio, second]
    assert utterances == [audio, audio, second]
    assert [row["id"] for row in report["samples"]] == [audio.stem, second.stem]


@pytest.mark.asyncio
async def test_measure_rechecks_corpus_privacy_after_audio_preflight(tmp_path, monkeypatch):
    from scripts import _benchmark_lib as lib

    audio = _write_corpus(tmp_path / "corpus")
    protected = tmp_path / "protected"
    blocked_audio = _write_corpus(protected)
    monkeypatch.setattr(lib, "_PII_CORPUS_ROOTS", (protected.resolve(),))

    async def connect(self):
        audio.unlink()
        audio.symlink_to(blocked_audio)
        return event(P.EVT_SERVER_HELLO, backend={"name": "echo", "model": None})

    async def update(self, **kwargs):
        pass

    async def updates(self):
        yield event(
            P.EVT_SESSION_UPDATED, session={"input_audio_transcription": {"language": "en"}}
        )

    async def unexpected_utterance(*args):
        pytest.fail("audio opened after preflight must pass the corpus privacy check")

    monkeypatch.setattr(B._LocalClient, "connect", connect)
    monkeypatch.setattr(B._LocalClient, "update_session", update)
    monkeypatch.setattr(B._LocalClient, "events", updates)
    monkeypatch.setattr(B, "_utterance", unexpected_utterance)
    report = {"samples": []}
    with pytest.raises(ValueError, match="refusing PII-bearing corpus"):
        await B._measure(_measure_args("ws://127.0.0.1:1", audio.parent), report)
    assert report["samples"] == []


# Invariant: the shared corpus reader raises ordinary exceptions, and each command
# turns a refused corpus into its own failure with the same text. State space:
# command {A/B, year-end} x refusal {missing, a file, empty, protected}.
@pytest.mark.parametrize("command", ["ab", "year_end"])
@pytest.mark.parametrize("refusal", ["missing", "file", "empty", "protected"])
def test_each_command_reports_a_refused_corpus(tmp_path, monkeypatch, capsys, command, refusal):
    from scripts import _benchmark_lib as lib
    from scripts import benchmark_asr_ab as ab

    corpus = tmp_path / "corpus"
    expected = f"corpus directory not found: {corpus.resolve()}"
    if refusal == "file":
        corpus.write_text("")
    elif refusal == "empty":
        corpus.mkdir()
        expected = f"no .wav utterances found in {corpus.resolve()}"
    elif refusal == "protected":
        _write_corpus(corpus)
        root = tmp_path.resolve()
        monkeypatch.setattr(lib, "_PII_CORPUS_ROOTS", (root,))
        expected = (
            f"refusing PII-bearing corpus path {corpus.resolve()} (under {root}); "
            "pass --allow-pii-corpus to override"
        )
    with pytest.raises(lib.CorpusError) as error:
        lib.load_corpus(corpus, allow_pii=False)
    assert str(error.value) == expected
    if command == "ab":
        with pytest.raises(SystemExit) as stopped:
            ab.main(["--corpus", str(corpus)])
        assert stopped.value.code == expected
        return
    artifact = tmp_path / "model"
    artifact.write_bytes(b"model")
    out = tmp_path / "reports" / "report.json"
    out.parent.mkdir()
    assert B.main(_measure_argv(corpus, artifact, out)) == 1
    assert json.loads(out.read_text())["error"] == expected
