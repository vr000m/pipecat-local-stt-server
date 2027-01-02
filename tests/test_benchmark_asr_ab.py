"""Unit tests for the pure helpers in ``scripts/benchmark_asr_ab.py``.

The A/B benchmark is an operator tool that replays a corpus against two live
``stt_server`` instances; that end-to-end path is *not* CI-testable. These
tests cover only the pure, deterministic helpers:

* ``word_error_rate`` — Levenshtein-based WER over normalised tokens, plus the
  empty-reference edge cases;
* ``load_corpus`` — pair discovery, orphan handling, the missing-directory and
  empty-corpus errors, and the PII-corpus-root guard;
* ``_read_wav_pcm16`` — format validation against the pinned 16 kHz/mono/16-bit
  wire shape;
* ``_aggregate`` — mean/median WER + latency aggregation and failure counting;
* ``run_benchmark``'s fail-fast guard — both endpoints must be reachable, which
  is exercisable with closed/nonexistent socket paths;
* ``_fmt`` and ``Endpoint.describe`` — trivial formatting helpers.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import socket
import sys
import wave
from pathlib import Path

import pytest

from scripts._benchmark_lib import (
    CorpusError,
    Utterance,
    load_corpus,
    normalize_words,
    read_wav_pcm16,
    word_error_rate,
)
from scripts.benchmark_asr_ab import (
    DecodeResult,
    Endpoint,
    _aggregate,
    _build_endpoints,
    _fmt,
    run_benchmark,
)

# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------


def test_wer_identical_is_zero():
    assert word_error_rate("the quick brown fox", "the quick brown fox") == 0.0


def test_wer_is_case_and_punctuation_insensitive():
    assert word_error_rate("The quick, brown FOX!", "the quick brown fox") == 0.0


def test_wer_single_substitution():
    # one of four tokens wrong => 1/4
    assert word_error_rate("the quick brown fox", "the quick green fox") == pytest.approx(0.25)


def test_wer_single_deletion():
    # hypothesis dropped one of four tokens => 1 deletion / 4 ref tokens
    assert word_error_rate("the quick brown fox", "the quick fox") == pytest.approx(0.25)


def test_wer_single_insertion():
    # hypothesis added one token => 1 insertion / 4 ref tokens
    assert word_error_rate("the quick brown fox", "the quick brown red fox") == pytest.approx(0.25)


def test_wer_full_mismatch():
    assert word_error_rate("alpha beta", "gamma delta") == pytest.approx(1.0)


def test_wer_empty_reference_and_empty_hypothesis_is_zero():
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("   ", "") == 0.0


def test_wer_empty_reference_nonempty_hypothesis_is_one():
    # undefined denominator => treated as a full miss
    assert word_error_rate("", "stray words") == 1.0


def test_wer_can_exceed_nothing_but_caps_sensibly():
    # empty hypothesis against a 3-token reference => 3 deletions / 3 = 1.0
    assert word_error_rate("one two three", "") == pytest.approx(1.0)


def test_normalize_collapses_and_strips():
    assert normalize_words("  Hello,   WORLD!! it's  fine ") == ["hello", "world", "it's", "fine"]


# ---------------------------------------------------------------------------
# _read_wav_pcm16
# ---------------------------------------------------------------------------


def _write_wav(
    path: Path,
    *,
    channels: int = 1,
    sampwidth: int = 2,
    framerate: int = 16000,
    nframes: int = 16000,
) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(b"\x00" * nframes * channels * sampwidth)
    return path


def test_read_wav_pcm16_accepts_canonical_format(tmp_path):
    wav = _write_wav(tmp_path / "ok.wav", nframes=8000)
    pcm = read_wav_pcm16(wav)
    assert pcm == b"\x00" * 8000 * 2


def test_read_wav_pcm16_rejects_stereo(tmp_path):
    wav = _write_wav(tmp_path / "stereo.wav", channels=2)
    with pytest.raises(ValueError, match="expected mono"):
        read_wav_pcm16(wav)


def test_read_wav_pcm16_rejects_non_16bit(tmp_path):
    wav = _write_wav(tmp_path / "wide.wav", sampwidth=1)
    with pytest.raises(ValueError, match="expected 16-bit"):
        read_wav_pcm16(wav)


def test_read_wav_pcm16_rejects_wrong_sample_rate(tmp_path):
    wav = _write_wav(tmp_path / "fast.wav", framerate=44100)
    with pytest.raises(ValueError, match="expected 16000 Hz"):
        read_wav_pcm16(wav)


# ---------------------------------------------------------------------------
# load_corpus
# ---------------------------------------------------------------------------


def test_load_corpus_discovers_pairs(tmp_path):
    _write_wav(tmp_path / "a.wav")
    (tmp_path / "a.txt").write_text("hello world\n", encoding="utf-8")
    _write_wav(tmp_path / "b.wav")
    (tmp_path / "b.txt").write_text("  second  ", encoding="utf-8")

    utts = load_corpus(tmp_path, allow_pii=False)

    assert [u.stem for u in utts] == ["a", "b"]
    assert utts[0].reference == "hello world"
    # leading/trailing whitespace is stripped from references
    assert utts[1].reference == "second"


def test_load_corpus_wav_without_txt_is_latency_only(tmp_path):
    _write_wav(tmp_path / "noref.wav")
    utts = load_corpus(tmp_path, allow_pii=False)
    assert len(utts) == 1
    assert utts[0].reference is None


def test_load_corpus_orphan_txt_is_skipped(tmp_path):
    _write_wav(tmp_path / "a.wav")
    (tmp_path / "a.txt").write_text("ref", encoding="utf-8")
    (tmp_path / "orphan.txt").write_text("no audio here", encoding="utf-8")

    utts = load_corpus(tmp_path, allow_pii=False)
    # orphan .txt contributes nothing
    assert [u.stem for u in utts] == ["a"]


def test_load_corpus_missing_directory_raises(tmp_path):
    with pytest.raises(CorpusError, match="corpus directory not found"):
        load_corpus(tmp_path / "does-not-exist", allow_pii=False)


def test_load_corpus_empty_directory_raises(tmp_path):
    with pytest.raises(CorpusError, match="no .wav utterances"):
        load_corpus(tmp_path, allow_pii=False)


def test_load_corpus_refuses_pii_root(tmp_path, monkeypatch):
    from scripts import _benchmark_lib

    pii_root = tmp_path / "koda-data"
    sub = pii_root / "audio"
    sub.mkdir(parents=True)
    _write_wav(sub / "x.wav")
    monkeypatch.setattr(_benchmark_lib, "_PII_CORPUS_ROOTS", (pii_root.resolve(),))

    # directory under a PII root is refused without the override...
    with pytest.raises(CorpusError, match="refusing PII-bearing corpus"):
        load_corpus(sub, allow_pii=False)
    # the PII root itself is also refused
    with pytest.raises(CorpusError, match="refusing PII-bearing corpus"):
        load_corpus(pii_root, allow_pii=False)


def test_load_corpus_pii_root_allowed_with_override(tmp_path, monkeypatch):
    import scripts.benchmark_asr_ab as mod
    from scripts import _benchmark_lib

    pii_root = tmp_path / "koda-data"
    sub = pii_root / "audio"
    sub.mkdir(parents=True)
    _write_wav(sub / "x.wav")
    monkeypatch.setattr(_benchmark_lib, "_PII_CORPUS_ROOTS", (pii_root.resolve(),))

    utts = load_corpus(sub, allow_pii=True)
    assert [u.stem for u in utts] == ["x"]

    async def ready(*args):
        return None

    played = []

    async def decode(endpoint, pcm):
        played.append((endpoint.name, len(pcm)))
        return _result()

    monkeypatch.setattr(mod, "_probe", ready)
    monkeypatch.setattr(mod, "decode_utterance", decode)
    asyncio.run(run_benchmark(utts, Endpoint("whisper"), Endpoint("parakeet")))
    assert played == [("whisper", 32000), ("parakeet", 32000)]


def test_corpus_guard_checks_directory_identity(tmp_path, monkeypatch):
    from scripts import _benchmark_lib

    blocked = tmp_path / "protected"
    blocked.mkdir()
    _write_wav(blocked / "clip.wav")
    alias = blocked.with_name("PROTECTED")
    if not alias.is_dir() or alias.resolve() == blocked.resolve():
        pytest.skip("filesystem does not expose a case-only path alias")
    monkeypatch.setattr(_benchmark_lib, "_PII_CORPUS_ROOTS", (blocked.resolve(),))

    with pytest.raises(CorpusError, match="refusing PII-bearing corpus"):
        load_corpus(alias, allow_pii=False)
    assert len(load_corpus(alias, allow_pii=True)) == 1


@pytest.mark.parametrize("search_directory", ["ancestor", "sidecar_parent"])
@pytest.mark.parametrize(
    "darwin_fallback",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(sys.platform != "darwin", reason="macOS open flags"),
            id="without-python-search-flags",
        ),
    ],
)
def test_corpus_can_traverse_a_search_only_directory(
    tmp_path, monkeypatch, search_directory, darwin_fallback
):
    if darwin_fallback:
        monkeypatch.delattr(os, "O_SEARCH", raising=False)
        monkeypatch.delattr(os, "O_EXEC", raising=False)
    parent = tmp_path / "parent"
    parent.mkdir()
    corpus = parent / "corpus" if search_directory == "ancestor" else tmp_path / "corpus"
    corpus.mkdir()
    _write_wav(corpus / "clip.wav", nframes=20)
    reference = corpus / "clip.txt"
    if search_directory == "sidecar_parent":
        reference.symlink_to(parent / reference.name)
    reference.write_text("public fixture", encoding="utf-8")
    parent.chmod(0o100)
    try:
        if os.access(parent, os.R_OK):
            pytest.skip("directory read permissions are not enforced for this process")
        (clip,) = load_corpus(corpus, allow_pii=False)
        assert clip.reference == "public fixture"
        assert read_wav_pcm16(clip.audio_path) == bytes(40)
    finally:
        parent.chmod(0o700)


# Invariant: a reference is the text of a regular file, and a sidecar that is anything
# else leaves its clip latency-only, as if it were absent. It is never read, blocked on
# or excused from the privacy guard. State space: sidecar kind x {in place, through a
# symlink} x target {allowed, protected}.
_NOT_A_REFERENCE = ["absent", "directory", "unreadable-directory", "fifo", "socket"]


def _make_sidecar(path, kind):
    if kind == "file":
        path.write_text("reference")
    elif kind.endswith("directory"):
        path.mkdir(mode=0o000 if kind.startswith("unreadable") else 0o700)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "socket":
        with contextlib.chdir(path.parent), socket.socket(socket.AF_UNIX) as listener:
            listener.bind(path.name)  # the absolute path can exceed the socket name limit


@pytest.mark.parametrize("kind", ["file", *_NOT_A_REFERENCE])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("protected", [False, True])
def test_sidecar_that_is_not_a_file_is_latency_only(
    tmp_path, monkeypatch, request, capsys, kind, linked, protected
):
    from scripts import _benchmark_lib

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_wav(corpus / "clip.wav")
    _write_wav(corpus / "other.wav")
    (corpus / "other.txt").write_text("other reference")
    targets = tmp_path / "targets"
    targets.mkdir()
    sidecar = corpus / "clip.txt"
    target = targets / "target" if linked else sidecar
    _make_sidecar(target, kind)
    if kind == "unreadable-directory":
        request.addfinalizer(lambda: target.chmod(0o700))  # so pytest can remove it
    if linked:
        sidecar.symlink_to(target)
    if protected:
        monkeypatch.setattr(_benchmark_lib, "_PII_CORPUS_ROOTS", (targets.resolve(),))
    if protected and linked:
        with pytest.raises(CorpusError, match="refusing PII-bearing corpus"):
            load_corpus(corpus, allow_pii=False)
        return
    clip, other = load_corpus(corpus, allow_pii=False)
    assert clip.reference == ("reference" if kind == "file" else None)
    assert other.reference == "other reference"
    assert ("'clip.wav' has no .txt reference" in capsys.readouterr().err) == (kind != "file")


@pytest.mark.parametrize("entry", ["reference", "audio", "audio_parent"])
def test_corpus_read_rejects_replacement_at_open(tmp_path, monkeypatch, entry):
    from scripts import _benchmark_lib

    blocked = tmp_path / "protected"
    blocked.mkdir()
    _write_wav(blocked / "clip.wav")
    (blocked / "clip.txt").write_text("protected fixture")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    audio = _write_wav(corpus / "clip.wav")
    reference = corpus / "clip.txt"
    reference.write_text("public fixture")
    monkeypatch.setattr(_benchmark_lib, "_PII_CORPUS_ROOTS", (blocked.resolve(),))
    if entry != "reference":
        (clip,) = load_corpus(corpus, allow_pii=False)
        audio = clip.audio_path

    replaced = False
    open_file = os.open

    def replace_at_open(path, flags, *args, **kwargs):
        nonlocal replaced
        name = Path(path)
        leaf = reference if entry == "reference" else audio
        if not replaced and (
            name.name == leaf.name or entry == "audio_parent" and name == Path("corpus")
        ):
            replaced = True
            if entry == "audio_parent":
                corpus.rename(tmp_path / "original")
                corpus.symlink_to(blocked, target_is_directory=True)
            else:
                leaf.unlink()
                leaf.symlink_to(blocked / leaf.name)
        return open_file(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_at_open)
    with pytest.raises(OSError) as error:
        if entry == "reference":
            load_corpus(corpus, allow_pii=False)
        else:
            read_wav_pcm16(audio)
    assert replaced
    assert error.value.errno in (errno.ELOOP, errno.ENOTDIR)


# ---------------------------------------------------------------------------
# _aggregate
# ---------------------------------------------------------------------------


def _result(transcript="", latency=1.0, failed=False):
    return DecodeResult(transcript=transcript, latency_s=latency, failed=failed)


def test_aggregate_computes_mean_and_median():
    results = [
        (_result("the quick brown fox", latency=1.0), "the quick brown fox"),  # wer 0.0
        (_result("the quick green fox", latency=3.0), "the quick brown fox"),  # wer 0.25
    ]
    agg = _aggregate("whisper", results)

    assert agg.name == "whisper"
    assert agg.utterances == 2
    assert agg.failures == 0
    assert agg.mean_wer == pytest.approx(0.125)
    assert agg.median_wer == pytest.approx(0.125)
    assert agg.mean_latency_s == pytest.approx(2.0)
    assert agg.median_latency_s == pytest.approx(2.0)


def test_aggregate_excludes_failures_from_stats():
    results = [
        (_result("hello world", latency=1.0), "hello world"),  # wer 0.0
        (_result(failed=True, latency=9.0), "ignored ref"),  # excluded
    ]
    agg = _aggregate("parakeet", results)

    assert agg.utterances == 2
    assert agg.failures == 1
    # only the non-failed utterance feeds WER + latency
    assert agg.mean_wer == pytest.approx(0.0)
    assert agg.mean_latency_s == pytest.approx(1.0)


def test_aggregate_latency_only_utterance_has_no_wer():
    # a successful decode with no reference contributes latency but not WER
    results = [(_result("anything", latency=2.5), None)]
    agg = _aggregate("whisper", results)

    assert agg.failures == 0
    assert agg.mean_wer is None
    assert agg.median_wer is None
    assert agg.mean_latency_s == pytest.approx(2.5)


def test_aggregate_all_failures_yields_no_stats():
    results = [
        (_result(failed=True), "ref a"),
        (_result(failed=True), "ref b"),
    ]
    agg = _aggregate("whisper", results)

    assert agg.utterances == 2
    assert agg.failures == 2
    assert agg.mean_wer is None
    assert agg.mean_latency_s is None


def test_aggregate_empty_results():
    agg = _aggregate("whisper", [])
    assert agg.utterances == 0
    assert agg.failures == 0
    assert agg.mean_wer is None
    assert agg.mean_latency_s is None


# ---------------------------------------------------------------------------
# Fail-fast guard in run_benchmark
# ---------------------------------------------------------------------------


def test_run_benchmark_fails_fast_when_both_unreachable(tmp_path):
    # nonexistent socket paths => neither endpoint answers a connect handshake
    whisper = Endpoint(name="whisper", socket_path=str(tmp_path / "whisper.sock"))
    parakeet = Endpoint(name="parakeet", socket_path=str(tmp_path / "parakeet.sock"))
    utt = Utterance(stem="x", audio_path=tmp_path / "x.wav", reference="ref")

    with pytest.raises(SystemExit) as exc:
        asyncio.run(run_benchmark([utt], whisper, parakeet))

    msg = str(exc.value)
    assert "BOTH servers reachable" in msg
    # both endpoints are named in the unreachable list
    assert "whisper" in msg and "parakeet" in msg


def test_run_benchmark_fails_fast_when_one_unreachable(tmp_path, monkeypatch):
    # Make the whisper probe "succeed" while parakeet's socket is dead — the
    # A/B benchmark must still refuse rather than silently bench one ASR.
    import scripts.benchmark_asr_ab as mod

    async def _fake_probe(endpoint, expected_backend):
        return None if endpoint.name == "whisper" else "ConnectionRefusedError: dead"

    monkeypatch.setattr(mod, "_probe", _fake_probe)

    whisper = Endpoint(name="whisper", socket_path=str(tmp_path / "whisper.sock"))
    parakeet = Endpoint(name="parakeet", socket_path=str(tmp_path / "parakeet.sock"))
    utt = Utterance(stem="x", audio_path=tmp_path / "x.wav", reference="ref")

    with pytest.raises(SystemExit) as exc:
        asyncio.run(run_benchmark([utt], whisper, parakeet))

    msg = str(exc.value)
    assert "BOTH servers reachable" in msg
    # only parakeet is listed as unreachable
    assert "parakeet" in msg
    assert "whisper (" not in msg


def test_run_benchmark_fails_closed_on_backend_identity_mismatch(tmp_path, monkeypatch):
    # A socket that answers the handshake but reports a different ASR than its
    # label claims (stale LaunchAgent, swapped socket, mis-exported KODA_STT_*)
    # must abort the run — never emit a mislabeled comparison.
    import scripts.benchmark_asr_ab as mod

    async def _fake_probe(endpoint, expected_backend):
        # The "parakeet" endpoint is actually running mlx — identity mismatch.
        if endpoint.name == "parakeet":
            return (
                "endpoint reports backend 'mlx', expected 'parakeet' "
                "— this socket is not running the ASR its label claims"
            )
        return None

    monkeypatch.setattr(mod, "_probe", _fake_probe)

    whisper = Endpoint(name="whisper", socket_path=str(tmp_path / "whisper.sock"))
    parakeet = Endpoint(name="parakeet", socket_path=str(tmp_path / "parakeet.sock"))
    utt = Utterance(stem="x", audio_path=tmp_path / "x.wav", reference="ref")

    with pytest.raises(SystemExit) as exc:
        asyncio.run(run_benchmark([utt], whisper, parakeet))

    msg = str(exc.value)
    assert "running the ASR their labels claim" in msg
    assert "not running the ASR its label claims" in msg
    assert "parakeet" in msg


# ---------------------------------------------------------------------------
# Endpoint / formatting helpers
# ---------------------------------------------------------------------------


def test_fmt_handles_none_and_floats():
    assert _fmt(None) == "n/a"
    assert _fmt(0.12345) == "0.123"
    assert _fmt(1.0) == "1.000"


def test_endpoint_describe_prefers_uri():
    ep = Endpoint(name="whisper", socket_path="/tmp/s.sock", uri="ws://127.0.0.1:8765/")
    assert ep.describe() == "ws://127.0.0.1:8765/"


def test_endpoint_describe_falls_back_to_socket():
    ep = Endpoint(name="whisper", socket_path="/tmp/s.sock")
    assert ep.describe() == "/tmp/s.sock"


def test_endpoint_describe_unset():
    ep = Endpoint(name="whisper")
    assert ep.describe() == "<unset>"


# ---------------------------------------------------------------------------
# _build_endpoints
# ---------------------------------------------------------------------------


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_build_endpoints_uses_sockets_by_default(monkeypatch):
    monkeypatch.delenv("STT_WS_TOKEN", raising=False)
    args = _Args(
        whisper_socket="/tmp/w.sock",
        parakeet_socket="/tmp/p.sock",
        whisper_uri=None,
        parakeet_uri=None,
    )
    whisper, parakeet = _build_endpoints(args)

    assert whisper.socket_path == "/tmp/w.sock"
    assert whisper.uri is None
    assert parakeet.socket_path == "/tmp/p.sock"
    assert whisper.auth_token is None


def test_build_endpoints_uri_overrides_socket(monkeypatch):
    monkeypatch.setenv("STT_WS_TOKEN", "  secret  ")
    args = _Args(
        whisper_socket="/tmp/w.sock",
        parakeet_socket="/tmp/p.sock",
        whisper_uri="ws://127.0.0.1:8765/",
        parakeet_uri=None,
    )
    whisper, parakeet = _build_endpoints(args)

    # a URI nulls out the socket path for that endpoint
    assert whisper.socket_path is None
    assert whisper.uri == "ws://127.0.0.1:8765/"
    # the other endpoint keeps its socket
    assert parakeet.socket_path == "/tmp/p.sock"
    assert parakeet.uri is None
    # the shared auth token is trimmed
    assert whisper.auth_token == "secret"
    assert parakeet.auth_token == "secret"
