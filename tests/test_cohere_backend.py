"""Tests for the Cohere Transcribe 2 STT backend.

``mlx_audio`` is stubbed via ``sys.modules`` so CI never downloads a model. Pins:

  * a non-empty decode yields one ``delta`` + one ``completed``; empty or
    whitespace-only text yields ``completed`` only;
  * decode and load failures propagate (no ``failed`` event kind);
  * audio reaches ``generate()`` as a float32 array scaled to [-1, 1), never a
    temp file (utterance audio is PII);
  * ``language`` normalisation: ``None``/blank/``auto`` -> ``"auto"``, supported
    codes are lower-cased, unsupported codes raise;
  * ``transcript_mode`` is forwarded, read from ``PIPECAT_STT_COHERE_TRANSCRIPT_MODE``
    when not passed, and validated;
  * the pinned revision is passed to ``load`` for both live-tested checkpoints;
  * ``start()`` rejects an mlx-audio older than 0.6.10;
  * ``cancel()`` before ``end()`` yields nothing; overlapping decodes serialise.

Audio is synthetic PCM16LE; no binary fixtures are committed.
"""

from __future__ import annotations

import asyncio
import importlib.metadata as md
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stt_server import backends

_SAMPLE_RATE_HZ = 16_000


class _FakeResult:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeCohereModel:
    def __init__(self) -> None:
        self.return_text = "hello from cohere"
        self.raise_on_generate: BaseException | None = None
        self.calls: list[dict[str, Any]] = []
        self.gate: threading.Event | None = None
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def generate(self, audio: Any, **kwargs: Any) -> _FakeResult:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append({"audio": audio, **kwargs})
            if self.gate is not None:
                self.gate.wait(timeout=5)
            if self.raise_on_generate is not None:
                raise self.raise_on_generate
            return _FakeResult(self.return_text)
        finally:
            with self._lock:
                self.active -= 1


class _FakeSTTModule(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mlx_audio.stt")
        self.model = _FakeCohereModel()
        self.load_calls: list[tuple[str, dict[str, Any]]] = []
        self.raise_on_load: BaseException | None = None

    def load(self, model_id: str, **kwargs: Any) -> _FakeCohereModel:
        self.load_calls.append((model_id, kwargs))
        if self.raise_on_load is not None:
            raise self.raise_on_load
        return self.model


@pytest.fixture
def fake(monkeypatch):
    stt = _FakeSTTModule()
    pkg = types.ModuleType("mlx_audio")
    pkg.stt = stt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    monkeypatch.delitem(sys.modules, "stt_server.backends.cohere", raising=False)
    monkeypatch.delenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", raising=False)
    real_version = md.version
    monkeypatch.setattr(md, "version", lambda n: "0.6.10" if n == "mlx-audio" else real_version(n))
    return stt


@pytest.fixture
def mod(fake):
    import stt_server.backends.cohere as m

    return m


def _pcm(seconds: float = 1.0, amplitude: int = 800) -> bytes:
    return (np.ones(int(seconds * _SAMPLE_RATE_HZ), dtype=np.int16) * amplitude).tobytes()


async def _drive(backend, *, language: str | None = "en", audio: bytes | None = None):
    stream = await backend.open_stream(language=language)
    await stream.feed(_pcm() if audio is None else audio)
    await stream.end()
    return stream, [ev async for ev in stream.events()]


# --- protocol / identity ----------------------------------------------------


def test_satisfies_protocols_and_identity(mod):
    from stt_server.backend import TranscriptionBackend

    b = mod.CohereBackend(model="fake-cohere")
    assert isinstance(b, TranscriptionBackend)
    assert (b.backend_name, b.model) == ("cohere", "fake-cohere")


async def test_stream_satisfies_backend_stream(mod):
    from stt_server.backend import BackendStream

    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")
    assert isinstance(s, BackendStream)
    await s.cancel()


def test_no_failed_event_kind(mod):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert 'kind="failed"' not in src


def test_init_does_not_load_model(mod, fake):
    mod.CohereBackend(model="fake-cohere")
    assert fake.load_calls == []


# --- event contract ---------------------------------------------------------


async def test_non_empty_decode_yields_delta_then_completed(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    await b.start()
    _, events = await _drive(b)
    assert [(e.kind, e.text) for e in events] == [
        ("delta", "hello from cohere"),
        ("completed", "hello from cohere"),
    ]


@pytest.mark.parametrize("text", ["", "   \n"])
async def test_empty_decode_yields_completed_only(mod, fake, text):
    fake.model.return_text = text
    b = mod.CohereBackend(model="fake-cohere")
    _, events = await _drive(b)
    assert [(e.kind, e.text) for e in events] == [("completed", "")]


async def test_no_audio_yields_completed_without_decoding(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")
    await s.end()
    assert [(e.kind, e.text) for e in [ev async for ev in s.events()]] == [("completed", "")]
    assert fake.model.calls == []


async def test_decode_failure_propagates(mod, fake):
    fake.model.raise_on_generate = RuntimeError("boom")
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")
    await s.feed(_pcm())
    with pytest.raises(RuntimeError, match="boom"):
        await s.end()


async def test_load_failure_propagates(mod, fake):
    fake.raise_on_load = OSError("no weights")
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")
    await s.feed(_pcm())
    with pytest.raises(OSError, match="no weights"):
        await s.end()


async def test_cancel_before_end_yields_nothing(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")
    await s.feed(_pcm())
    await s.cancel()
    await s.end()
    assert [ev async for ev in s.events()] == []
    assert fake.model.calls == []


# --- audio hand-off ---------------------------------------------------------


async def test_audio_is_float32_array_scaled_not_a_file(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    await _drive(b, audio=_pcm(0.5, amplitude=16384))
    call = fake.model.calls[0]
    audio = call["audio"]
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
    assert audio.shape == (8000,)
    assert float(audio[0]) == pytest.approx(0.5)
    assert call["sample_rate"] == _SAMPLE_RATE_HZ


async def test_long_audio_is_not_truncated(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    await _drive(b, audio=_pcm(70.0))
    assert fake.model.calls[0]["audio"].shape == (70 * _SAMPLE_RATE_HZ,)


# --- language ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        ("  ", "auto"),
        ("auto", "auto"),
        ("AUTO", "auto"),
        ("en", "en"),
        (" EN ", "en"),
        ("ja", "ja"),
    ],
)
async def test_language_normalisation(mod, fake, given, expected):
    b = mod.CohereBackend(model="fake-cohere")
    await _drive(b, language=given)
    assert fake.model.calls[0]["language"] == expected


@pytest.mark.parametrize("bad", ["hi", "xx", "english"])
async def test_unsupported_language_fails_the_decode(mod, fake, bad):
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language=bad)
    await s.feed(_pcm())
    with pytest.raises(ValueError, match="unsupported language"):
        await s.end()
    assert fake.model.calls == []


async def test_unsupported_language_does_not_poison_next_decode(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    bad = await b.open_stream(language="hi")
    await bad.feed(_pcm())
    with pytest.raises(ValueError):
        await bad.end()
    _, events = await _drive(b, language="en")
    assert events[-1].kind == "completed"


def test_supported_languages_are_the_fourteen_documented(mod):
    assert len(mod.SUPPORTED_LANGUAGES) == 14
    assert {"en", "fr", "zh", "ja"} <= mod.SUPPORTED_LANGUAGES


# --- transcript_mode --------------------------------------------------------


async def test_default_transcript_mode_is_clean(mod, fake):
    await _drive(mod.CohereBackend(model="fake-cohere"))
    assert fake.model.calls[0]["transcript_mode"] == "clean"


async def test_transcript_mode_kwarg_wins_over_env(mod, fake, monkeypatch):
    monkeypatch.setenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", "clean")
    await _drive(mod.CohereBackend(model="fake-cohere", transcript_mode="verbatim"))
    assert fake.model.calls[0]["transcript_mode"] == "verbatim"


async def test_transcript_mode_from_env(mod, fake, monkeypatch):
    monkeypatch.setenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", " Verbatim ")
    await _drive(mod.CohereBackend(model="fake-cohere"))
    assert fake.model.calls[0]["transcript_mode"] == "verbatim"


def test_blank_env_falls_back_to_clean(mod, fake, monkeypatch):
    monkeypatch.setenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", "  ")
    assert mod.CohereBackend(model="fake-cohere")._transcript_mode == "clean"


@pytest.mark.parametrize("bad", ["loud", "Clean2"])
def test_invalid_transcript_mode_rejected(mod, bad, monkeypatch):
    with pytest.raises(ValueError, match="transcript_mode"):
        mod.CohereBackend(model="fake-cohere", transcript_mode=bad)
    monkeypatch.setenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", bad)
    with pytest.raises(ValueError, match="transcript_mode"):
        mod.CohereBackend(model="fake-cohere")


# --- pinning / prefetch -----------------------------------------------------


@pytest.mark.parametrize("name", ["DEFAULT_COHERE_MODEL", "COHERE_NANO_MODEL"])
async def test_load_receives_pinned_revision(mod, fake, name):
    model_id = getattr(backends, name)
    await _drive(mod.CohereBackend(model=model_id))
    assert fake.load_calls == [(model_id, {"revision": backends.PINNED_REVISIONS[model_id]})]


async def test_unpinned_model_follows_main(mod, fake):
    await _drive(mod.CohereBackend(model="someone/else"))
    assert fake.load_calls == [("someone/else", {"revision": None})]


async def test_model_loaded_once_across_decodes(mod, fake):
    b = mod.CohereBackend(model="fake-cohere")
    await _drive(b)
    await _drive(b)
    assert len(fake.load_calls) == 1


def test_prefetch_specs_use_pin_and_default(mod):
    (spec,) = mod.prefetch_specs(None)
    assert spec.repo_id == backends.DEFAULT_COHERE_MODEL
    assert spec.revision == backends.PINNED_REVISIONS[backends.DEFAULT_COHERE_MODEL]
    (nano,) = mod.prefetch_specs(backends.COHERE_NANO_MODEL)
    assert nano.revision == backends.PINNED_REVISIONS[backends.COHERE_NANO_MODEL]


def test_registry_entry():
    entry = backends.BACKENDS["cohere"]
    assert entry.default_model == backends.DEFAULT_COHERE_MODEL


# --- start() ----------------------------------------------------------------


async def test_start_rejects_old_mlx_audio(mod, monkeypatch):
    monkeypatch.setattr(md, "version", lambda n: "0.6.9")
    with pytest.raises(ModuleNotFoundError, match=r"mlx-audio>=0\.6\.10"):
        await mod.CohereBackend(model="fake-cohere").start()


@pytest.mark.parametrize("v", ["0.6.10", "0.6.11", "0.7.0", "1.0", "0.6.10.dev1"])
async def test_start_accepts_new_enough_mlx_audio(mod, monkeypatch, v):
    monkeypatch.setattr(md, "version", lambda n: v)
    await mod.CohereBackend(model="fake-cohere").start()


async def test_start_without_extra_is_actionable(mod, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", None)
    with pytest.raises(ModuleNotFoundError, match="uv sync --extra cohere"):
        await mod.CohereBackend(model="fake-cohere").start()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.6.10", (0, 6, 10)), ("0.6.10.dev1", (0, 6, 10)), ("0.6.10rc1", (0, 6, 10)), ("1", (1,))],
)
def test_version_tuple(raw, expected):
    from stt_server.backends._mlx_audio import version_tuple

    assert version_tuple(raw) == expected


# --- concurrency ------------------------------------------------------------


async def test_overlapping_decodes_serialise(mod, fake):
    fake.model.gate = threading.Event()
    b = mod.CohereBackend(model="fake-cohere")

    async def one():
        s = await b.open_stream(language="en")
        await s.feed(_pcm())
        await s.end()

    t1, t2 = asyncio.create_task(one()), asyncio.create_task(one())
    await asyncio.sleep(0.3)
    fake.model.gate.set()
    await asyncio.gather(t1, t2)
    assert fake.model.max_active == 1
    assert len(fake.model.calls) == 2


async def test_cancelled_while_queued_on_thread_lock_is_not_decoded(mod, fake):
    """A stream cancelled after its decode thread queued on the thread lock decodes nothing."""
    fake.model.gate = threading.Event()
    b = mod.CohereBackend(model="fake-cohere")

    first = await b.open_stream(language="en")
    await first.feed(_pcm())
    first_end = asyncio.create_task(first.end())
    await asyncio.sleep(0.2)  # first decode holds the thread lock on the gate
    first_end.cancel()  # frees the asyncio lock; its thread still holds the thread lock
    await asyncio.sleep(0)

    second = await b.open_stream(language="en")
    await second.feed(_pcm())
    second_end = asyncio.create_task(second.end())
    await asyncio.sleep(0.2)  # second decode thread now blocks on the thread lock
    await second.cancel()

    fake.model.gate.set()
    await asyncio.wait_for(second_end, timeout=3.0)
    assert len(fake.model.calls) == 1  # only the first decode reached generate()
    assert [ev async for ev in second.events()] == []
    assert b._wait_inflight_drained(1.0) is True  # in-flight count back to zero


async def test_close_waits_for_inflight_decode(mod, fake):
    fake.model.gate = threading.Event()
    b = mod.CohereBackend(model="fake-cohere")
    stream = await b.open_stream(language="en")
    await stream.feed(_pcm())
    end_task = asyncio.create_task(stream.end())
    await asyncio.sleep(0.2)  # decode is blocked on the gate, in flight
    assert b._wait_inflight_drained(0.01) is False

    asyncio.get_running_loop().call_later(0.3, fake.model.gate.set)
    await asyncio.wait_for(b.close(), timeout=3.5)

    assert fake.model.gate.is_set()  # close() did not return before the decode could finish
    await asyncio.wait_for(end_task, timeout=3.0)
    assert b._wait_inflight_drained(0) is True


async def test_close_warns_when_decode_outlives_the_drain(mod, fake, caplog):
    fake.model.gate = threading.Event()
    b = mod.CohereBackend(model="fake-cohere")
    stream = await b.open_stream(language="en")
    await stream.feed(_pcm())
    end_task = asyncio.create_task(stream.end())
    await asyncio.sleep(0.2)
    try:
        with caplog.at_level("WARNING", logger="stt_server.backends.cohere"):
            await b._drain_inflight("cohere", mod.logger, timeout_s=0.1)
        assert "in-flight decode did not finish" in caplog.text
    finally:
        fake.model.gate.set()
        await asyncio.wait_for(end_task, timeout=3.0)


# --- prefetch completeness --------------------------------------------------

_LOADER_FILES = frozenset({"config.json", "model.safetensors", "tokenizer.json"})
_EXTRAS = frozenset(
    {"fp8_scales.safetensors", "tokenizer_config.json", "alignment_tokenizer/x.json"}
)


@pytest.mark.parametrize("repo_name", ["default", "nano"])
@pytest.mark.parametrize("drop", sorted(_LOADER_FILES | {None}, key=str))
def test_prefetch_required_tracks_what_the_loader_opens(mod, tmp_path, repo_name, drop):
    """Complete iff ``config.json``, a ``model*.safetensors`` and ``tokenizer.json`` exist.

    ``fp8_scales.safetensors`` ships in both pinned snapshots; it is calibration
    metadata the loader ignores, so it must never stand in for the weights.
    """
    from stt_server.prefetch import _complete

    model = backends.DEFAULT_COHERE_MODEL if repo_name == "default" else backends.COHERE_NANO_MODEL
    (spec,) = mod.prefetch_specs(model)
    for name in (_LOADER_FILES - {drop}) | _EXTRAS:
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    assert _complete(tmp_path, spec.required) is (drop is None)


def test_prefetch_required_accepts_sharded_weights(mod, tmp_path):
    from stt_server.prefetch import _complete

    (spec,) = mod.prefetch_specs(None)
    for name in ("config.json", "tokenizer.json", "model-00001-of-00002.safetensors"):
        (tmp_path / name).write_text("x")
    assert _complete(tmp_path, spec.required) is True


def test_prefetch_required_rejects_calibration_file_only(mod, tmp_path):
    from stt_server.prefetch import _complete

    (spec,) = mod.prefetch_specs(None)
    for name in ("config.json", "fp8_scales.safetensors"):
        (tmp_path / name).write_text("x")
    assert _complete(tmp_path, spec.required) is False
