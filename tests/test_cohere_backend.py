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


# Language space -> the code passed to ``generate()`` or a loud failure. A region
# tag (``-`` or ``_``, any case) reduces to its primary subtag, which must itself
# be supported; the model's only Chinese prompt token is ``zh``.
@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("pt-BR", "pt"),
        ("en-US", "en"),
        ("EN-us", "en"),
        ("zh-CN", "zh"),
        ("zh-TW", "zh"),
        ("zh-Hant-TW", "zh"),
        ("zh_tw", "zh"),
        (" De_AT ", "de"),
        ("hi-IN", None),
        ("xx-YY", None),
        ("english-US", None),
        ("-en", None),
        ("auto-US", None),
    ],
)
async def test_region_tags_reduce_to_a_supported_primary_subtag(mod, fake, given, expected):
    b = mod.CohereBackend(model="fake-cohere")
    if expected is None:
        s = await b.open_stream(language=given)
        await s.feed(_pcm())
        with pytest.raises(ValueError, match="unsupported language"):
            await s.end()
        assert fake.model.calls == []
    else:
        await _drive(b, language=given)
        assert fake.model.calls[0]["language"] == expected


def test_every_supported_code_with_any_region_is_accepted(mod):
    for code in mod.SUPPORTED_LANGUAGES:
        for tag in (code, code.upper(), f"{code}-XX", f"{code.upper()}_xx", f" {code}-Latn-XX "):
            assert mod._normalize_language(tag) == code, tag


@pytest.mark.parametrize("bad", [123, 1.5, ["en"]])
def test_non_string_language_fails_loudly(mod, bad):
    with pytest.raises(TypeError, match="must be a string"):
        mod._normalize_language(bad)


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


def _mlx_audio_floor(extra: str) -> tuple[int, ...]:
    import re
    import tomllib

    from stt_server.backends._mlx_audio import version_tuple

    root = Path(__file__).resolve().parent.parent
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["optional-dependencies"][
        extra
    ]
    (spec,) = [d for d in deps if re.match(r"mlx-audio\b", d)]
    match = re.fullmatch(r"mlx-audio\s*>=\s*([0-9][0-9.]*)", spec)
    assert match, f"{extra}: expected a plain lower bound, got {spec!r}"
    return version_tuple(match.group(1))


def test_cohere_extra_floor_is_the_backend_floor():
    """pyproject's ``cohere`` extra and ``start()`` / the installer probe agree."""
    from stt_server.backends._mlx_audio import COHERE_MIN_MLX_AUDIO

    assert _mlx_audio_floor("cohere") == COHERE_MIN_MLX_AUDIO


def test_nemotron_extra_does_not_contradict_the_cohere_floor():
    """Both extras share ``.venv`` and resolve to one mlx-audio: nemotron's bound
    must admit the cohere floor, and the lock must satisfy both."""
    import tomllib

    from stt_server.backends._mlx_audio import COHERE_MIN_MLX_AUDIO, version_tuple

    assert _mlx_audio_floor("nemotron") <= COHERE_MIN_MLX_AUDIO
    root = Path(__file__).resolve().parent.parent
    conflicts = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["uv"]["conflicts"]
    assert not any({"cohere", "nemotron"} <= {c.get("extra") for c in group} for group in conflicts)
    lock = tomllib.loads((root / "uv.lock").read_text())
    (locked,) = [p["version"] for p in lock["package"] if p["name"] == "mlx-audio"]
    assert version_tuple(locked) >= COHERE_MIN_MLX_AUDIO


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


class _AudioSpy(bytearray):
    """A stream buffer that records every read of its bytes (a buffer export:
    ``bytes()``, ``np.frombuffer``), i.e. every copy of the utterance audio."""

    def __init__(self, on_export=None) -> None:
        super().__init__()
        self.exports = 0
        self._on_export = on_export

    def __buffer__(self, flags):
        self.exports += 1
        if self._on_export is not None:
            self._on_export()
        return super().__buffer__(flags)


# Cancellation contract: a stream cancelled at any stage starts no work that
# stage has not already begun. Stage -> (audio copied and converted, generate()
# reached). The result of a cancelled stream is never emitted, and the in-flight
# count always returns to zero.
_CANCEL_STAGES = {
    "before end": (False, False),
    "queued for the slot": (False, False),
    "during the lazy load": (False, False),
    "during the audio conversion": (True, False),
    "during generate": (True, True),
}


@pytest.mark.parametrize("stage", list(_CANCEL_STAGES) + ["never"])
async def test_cancellation_is_checked_at_every_stage(mod, fake, stage, monkeypatch):
    conversions = []
    real_frombuffer = np.frombuffer
    monkeypatch.setattr(
        np, "frombuffer", lambda *a, **k: conversions.append(1) or real_frombuffer(*a, **k)
    )
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")
    load_gate = threading.Event()
    if stage == "during the lazy load":
        real_load = fake.load

        def slow_load(model_id, **kw):
            load_gate.wait(5)
            return real_load(model_id, **kw)

        fake.load = slow_load
    if stage == "during generate":
        fake.model.gate = threading.Event()
    spy = _AudioSpy(
        (lambda: asyncio.run(s.cancel())) if stage == "during the audio conversion" else None
    )
    s._buf = spy
    await s.feed(_pcm())
    if stage == "queued for the slot":
        b._thread_lock.acquire()  # another decode is running
    if stage == "before end":
        await s.cancel()
    end = asyncio.create_task(s.end())
    await asyncio.sleep(0.2)
    if stage in ("queued for the slot", "during the lazy load", "during generate"):
        await s.cancel()
    if stage == "queued for the slot":
        # The queued thread gives up while the other decode still holds the lock.
        assert await asyncio.to_thread(b._wait_inflight_drained, 1.0) is True
        b._thread_lock.release()
    load_gate.set()
    if fake.model.gate is not None:
        fake.model.gate.set()
    await asyncio.wait_for(end, timeout=3.0)
    events = [(e.kind, e.text) for e in [ev async for ev in s.events()]]
    assert b._wait_inflight_drained(1.0) is True
    if stage == "never":
        assert spy.exports >= 1 and len(conversions) == 1 and len(fake.model.calls) == 1
        assert events == [("delta", "hello from cohere"), ("completed", "hello from cohere")]
        return
    copied, generated = _CANCEL_STAGES[stage]
    assert (spy.exports > 0) is copied, spy.exports
    assert len(conversions) == int(copied)
    assert (len(fake.model.calls) == 1) is generated
    assert events == []


async def test_cancelled_streams_hold_no_audio_while_a_decode_runs(mod, fake):
    """Cancelling streams queued behind a running decode leaves no decode thread
    and no copy of their audio waiting for it (Codex's probe: three cancelled
    300 s streams used to hold ~38 MB each behind one lock)."""
    fake.model.gate = threading.Event()
    b = mod.CohereBackend(model="fake-cohere")
    first = await b.open_stream(language="en")
    await first.feed(_pcm())
    first_end = asyncio.create_task(first.end())
    await asyncio.sleep(0.2)  # first decode is in generate(), holding the slot
    first_end.cancel()  # as the server does: the awaiter goes, the thread stays
    await first.cancel()
    await asyncio.gather(first_end, return_exceptions=True)

    spies = []
    for _ in range(3):
        s = await b.open_stream(language="en")
        s._buf = spy = _AudioSpy()
        await s.feed(_pcm(10.0))
        task = asyncio.create_task(s.end())
        await asyncio.sleep(0.1)
        task.cancel()
        await s.cancel()
        await asyncio.gather(task, return_exceptions=True)
        spies.append((s, spy))
    await asyncio.sleep(0.3)
    try:
        threads = [t for t in threading.enumerate() if t.name == "cohere-decode"]
        assert len(threads) == 1, "cancelled streams left decode threads queued on the slot"
        assert [spy.exports for _, spy in spies] == [0, 0, 0], "a cancelled stream copied audio"
        assert all(len(s._buf) == 0 for s, _ in spies), "a cancelled stream kept its buffer"
    finally:
        fake.model.gate.set()
    assert await asyncio.to_thread(b._wait_inflight_drained, 2.0) is True
    assert len(fake.model.calls) == 1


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


_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
_INDEX = "model.safetensors.index.json"


def _index_text(shards=_SHARDS) -> str:
    import json

    return json.dumps({"metadata": {}, "weight_map": {f"w{i}": s for i, s in enumerate(shards)}})


# Weight layouts -> whether the snapshot counts as cached. The loader reads every
# ``model*.safetensors`` it finds without checking the index, so a sharded
# checkpoint counts only with every shard its index names; with no index, only
# the single ``model.safetensors`` does. ``fp8_scales.safetensors`` (in both
# pinned snapshots) is never weights.
_WEIGHT_LAYOUTS = {
    "single file": ({"model.safetensors": "x"}, True),
    "sharded complete": ({_INDEX: _index_text(), **dict.fromkeys(_SHARDS, "x")}, True),
    "sharded partial": ({_INDEX: _index_text(), _SHARDS[0]: "x"}, False),
    "index, no shards": ({_INDEX: _index_text()}, False),
    "shard without index": ({_SHARDS[0]: "x"}, False),
    "all shards, no index": (dict.fromkeys(_SHARDS, "x"), False),
    "index with single file but its shards missing": (
        {_INDEX: _index_text(), "model.safetensors": "x"},
        False,
    ),
    "index naming no shards": ({_INDEX: _index_text(()), "model.safetensors": "x"}, False),
    "corrupt index": ({_INDEX: "{not json", **dict.fromkeys(_SHARDS, "x")}, False),
    "index naming a path outside the snapshot": (
        {_INDEX: _index_text(("../model.safetensors",)), "model.safetensors": "x"},
        False,
    ),
    "fp8_scales only": ({"fp8_scales.safetensors": "x"}, False),
    "no weights": ({}, False),
}


@pytest.mark.parametrize("repo_name", ["default", "nano"])
@pytest.mark.parametrize("layout", sorted(_WEIGHT_LAYOUTS))
def test_prefetch_required_needs_every_shard(mod, tmp_path, repo_name, layout):
    from stt_server.prefetch import _complete

    model = backends.DEFAULT_COHERE_MODEL if repo_name == "default" else backends.COHERE_NANO_MODEL
    (spec,) = mod.prefetch_specs(model)
    files, cached = _WEIGHT_LAYOUTS[layout]
    for name, text in {"config.json": "{}", "tokenizer.json": "{}", **files}.items():
        (tmp_path / name).write_text(text)
    assert _complete(tmp_path, spec.required) is cached


def test_prefetch_required_rejects_calibration_file_only(mod, tmp_path):
    from stt_server.prefetch import _complete

    (spec,) = mod.prefetch_specs(None)
    for name in ("config.json", "fp8_scales.safetensors"):
        (tmp_path / name).write_text("x")
    assert _complete(tmp_path, spec.required) is False
