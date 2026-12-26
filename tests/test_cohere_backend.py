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
  * ``start()`` rejects an mlx-audio older than 0.6.13;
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
from _fake_mlx_loader import mlx_audio_class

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

    def parameters(self) -> dict:
        return {"weights": "fake-cohere-parameters"}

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


mlx_audio_class(_FakeCohereModel, "cohere_asr_v2")


class _FakeSTTModule(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mlx_audio.stt")
        self.model = _FakeCohereModel()
        self.load_calls: list[tuple[Any, dict[str, Any]]] = []
        self.raise_on_load: BaseException | None = None
        self.snapshot: Any = None  # the ``_fake_mlx_loader`` recorder

    def load(self, model_path: Any, **kwargs: Any) -> _FakeCohereModel:
        self.load_calls.append((model_path, kwargs))
        if self.raise_on_load is not None:
            raise self.raise_on_load
        return self.model


@pytest.fixture
def fake(monkeypatch, tmp_path):
    from _fake_mlx_loader import install

    stt = _FakeSTTModule()
    stt.snapshot = install(monkeypatch, tmp_path / "snapshot")
    pkg = types.ModuleType("mlx_audio")
    pkg.stt = stt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    monkeypatch.delitem(sys.modules, "stt_server.backends.cohere", raising=False)
    monkeypatch.delenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", raising=False)
    real_version = md.version
    monkeypatch.setattr(md, "version", lambda n: "0.6.13" if n == "mlx-audio" else real_version(n))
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


# The rejected value is client-controlled and the server logs the error and sends
# it to the client: the message quotes no part of the client's string.
_HOSTILE_LANGUAGES = {
    "short code": "hi",
    "plain word": "english",
    "long word": "x" * 9,
    "huge": "y" * 100_000,
    "newline": "hi\nFORGED log line",
    "control chars": "h\x1b[31mi",
    "nul": "hi\x00",
    "carriage return in region": "xx-\rforged",
    "quote": "x'y",
    "non-ascii": "\u0127i",
    "digits": "x1",
}


@pytest.mark.parametrize("case", sorted(_HOSTILE_LANGUAGES))
def test_unsupported_language_message_never_quotes_the_raw_value(mod, case):
    # Old: a short plain primary subtag ('hi', 'english', 'xx') was quoted. New: no
    # client text is quoted at all, the primary subtag included.
    raw = _HOSTILE_LANGUAGES[case]
    with pytest.raises(ValueError, match="unsupported language") as exc:
        mod._normalize_language(raw)
    message = str(exc.value)
    assert all(c.isprintable() for c in message), message
    assert len(message) < 200
    for language in sorted(mod.SUPPORTED_LANGUAGES):
        assert repr(language) in message  # the supported list stays
    assert "unsupported language (" in message, message
    primary = raw.strip().replace("_", "-").split("-", 1)[0]
    assert repr(primary) not in message
    assert raw not in message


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
    from stt_server.errors import ConfigError

    with pytest.raises(ConfigError, match="transcript mode"):
        mod.CohereBackend(model="fake-cohere", transcript_mode=bad)
    monkeypatch.setenv("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", bad)
    with pytest.raises(ConfigError, match="transcript mode"):
        mod.CohereBackend(model="fake-cohere")


# --- pinning / prefetch -----------------------------------------------------


@pytest.mark.parametrize("name", ["DEFAULT_COHERE_MODEL", "COHERE_NANO_MODEL"])
async def test_load_receives_pinned_revision(mod, fake, name):
    """The pinned snapshot is resolved here and ``load`` gets its directory as an
    absolute string (a relative one would let a same-named local directory win;
    a ``Path`` makes mlx-audio split on a ``hub`` component), the architecture
    named outright with no name hints, and strict loading."""
    model_id = getattr(backends, name)
    await _drive(mod.CohereBackend(model=model_id))
    assert fake.snapshot.downloads == [(model_id, backends.PINNED_REVISIONS[model_id])]
    kwargs = {"strict": True, "model_type": "cohere_asr_v2", "model_name_parts": []}
    assert fake.load_calls == [(str(fake.snapshot.root), kwargs)]
    assert Path(fake.load_calls[0][0]).is_absolute()


async def test_unpinned_model_follows_main(mod, fake):
    await _drive(mod.CohereBackend(model="someone/else"))
    assert fake.snapshot.downloads == [("someone/else", None)]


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
    monkeypatch.setattr(md, "version", lambda n: "0.6.12")
    with pytest.raises(ModuleNotFoundError, match=r"mlx-audio>=0\.6\.13"):
        await mod.CohereBackend(model="fake-cohere").start()


# PEP 440 ordering: a pre-release or dev build of the floor sorts below it.
_FLOOR_CELLS = {
    "0.6.9": False,
    "0.6.10": False,
    "0.6.11": False,
    "0.6.11.post1": False,
    "0.6.12.dev1": False,
    "0.6.12a1": False,
    "0.6.12b2": False,
    "0.6.12rc1": False,
    "0.6.12": False,
    "0.6.12.post1": False,
    "0.6.13.dev1": False,
    "0.6.13a1": False,
    "0.6.13b2": False,
    "0.6.13rc1": False,
    "0.6.13": True,
    "0.6.13.post1": True,
    "0.6.13+local.1": True,
    "0.7.0": True,
    "1.0": True,
    # The epoch is the most significant component; none means 0.
    "1!0.6.9": True,
    "1!0.1": True,
    "0!0.6.13": True,
    "0!0.6.12": False,
    "v1!0.6.9": True,
    "!0.6.12": False,
    "1!": False,
    "not-a-version": False,
}


@pytest.mark.parametrize(("v", "ok"), sorted(_FLOOR_CELLS.items()))
async def test_start_enforces_the_floor_under_pep440(mod, monkeypatch, v, ok):
    monkeypatch.setattr(md, "version", lambda n: v)
    backend = mod.CohereBackend(model="fake-cohere")
    if ok:
        await backend.start()
    else:
        with pytest.raises(ModuleNotFoundError, match=r"mlx-audio>=0\.6\.13"):
            await backend.start()


@pytest.mark.parametrize(("v", "ok"), sorted(_FLOOR_CELLS.items()))
def test_meets_floor_table(v, ok):
    from stt_server.backends._mlx_audio import COHERE_MIN_MLX_AUDIO, meets_floor

    assert meets_floor(v, COHERE_MIN_MLX_AUDIO) is ok


async def test_start_without_extra_is_actionable(mod, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", None)
    with pytest.raises(ModuleNotFoundError, match="uv sync --extra cohere"):
        await mod.CohereBackend(model="fake-cohere").start()


def test_version_key_orders_as_pep440():
    from stt_server.backends._mlx_audio import version_key

    ordered = [
        "0.6.9",
        "0.6.10.dev1",
        "0.6.10a1",
        "0.6.10b2",
        "0.6.10rc1",
        "0.6.10",
        "0.6.10.post1",
        "0.6.11.dev1",
        "0.6.11",
        "0.7.0",
    ]
    keys = [version_key(v) for v in ordered]
    assert keys == sorted(keys) and len(set(map(repr, keys))) == len(keys)
    assert version_key("1.0") == version_key("1") and version_key("junk") is None
    assert version_key("0!0.6.10") == version_key("0.6.10")
    assert version_key("1!0.0.1") > version_key("99.0")


# Every ordering cell, checked against ``packaging`` where it is installed: the
# stdlib key must order exactly as PEP 440 does, epochs included.
_PEP440_SAMPLES = (
    *("0.6.9", "0.6.10.dev1", "0.6.10a1", "0.6.10b2", "0.6.10rc1", "0.6.10"),
    *("0.6.10.post1", "0.6.10.post1.dev2", "0.6.10-1", "0.6.11.dev1", "0.6.11", "0.7.0"),
    *("1", "1.0.post0", "99.0", "0!0.6.10", "1!0.0.1", "1!0.6.10rc1", "1!0.6.10"),
    *("2!0.1", "V1.2", "1.2+local"),
)


def test_version_key_agrees_with_packaging_on_every_pair():
    version = pytest.importorskip("packaging.version")
    from stt_server.backends._mlx_audio import version_key

    for a in _PEP440_SAMPLES:
        for b in _PEP440_SAMPLES:
            va, vb = version.Version(a), version.Version(b)
            if va.local or vb.local:
                continue  # the floor check ignores local labels
            ka, kb = version_key(a), version_key(b)
            assert (ka < kb, ka == kb) == (va < vb, va == vb), (a, b)


def _mlx_audio_floor(extra: str) -> tuple[int, ...]:
    import re
    import tomllib

    root = Path(__file__).resolve().parent.parent
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["optional-dependencies"][
        extra
    ]
    (spec,) = [d for d in deps if re.match(r"mlx-audio\b", d)]
    match = re.fullmatch(r"mlx-audio\s*>=\s*([0-9][0-9.]*)", spec)
    assert match, f"{extra}: expected a plain lower bound, got {spec!r}"
    return tuple(int(p) for p in match.group(1).split("."))


def test_cohere_extra_floor_is_the_backend_floor():
    """pyproject's ``cohere`` extra and ``start()`` / the installer probe agree."""
    from stt_server.backends._mlx_audio import COHERE_MIN_MLX_AUDIO

    assert _mlx_audio_floor("cohere") == COHERE_MIN_MLX_AUDIO


def test_nemotron_extra_does_not_contradict_the_cohere_floor():
    """Both extras share ``.venv`` and resolve to one mlx-audio: nemotron's bound
    must admit the cohere floor, and the lock must satisfy both."""
    import tomllib

    from stt_server.backends._mlx_audio import COHERE_MIN_MLX_AUDIO, meets_floor

    assert _mlx_audio_floor("nemotron") == COHERE_MIN_MLX_AUDIO
    root = Path(__file__).resolve().parent.parent
    conflicts = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["uv"]["conflicts"]
    assert not any({"cohere", "nemotron"} <= {c.get("extra") for c in group} for group in conflicts)
    lock = tomllib.loads((root / "uv.lock").read_text())
    (locked,) = [p["version"] for p in lock["package"] if p["name"] == "mlx-audio"]
    assert meets_floor(locked, COHERE_MIN_MLX_AUDIO)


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
# stage has not already begun. Stage -> (audio copied, audio converted,
# generate() reached). The result of a cancelled stream is never emitted, and
# the in-flight count always returns to zero.
_CANCEL_STAGES = {
    "before end": (False, False, False),
    "queued for the slot": (False, False, False),
    "during the lazy load": (False, False, False),
    "during the audio copy": (True, False, False),
    "during the audio conversion": (True, True, False),
    "during generate": (True, True, True),
}


@pytest.mark.parametrize("stage", list(_CANCEL_STAGES) + ["never"])
async def test_cancellation_is_checked_at_every_stage(mod, fake, stage, monkeypatch):
    conversions = []
    real_frombuffer = np.frombuffer
    b = mod.CohereBackend(model="fake-cohere")
    s = await b.open_stream(language="en")

    def frombuffer(*a, **k):
        conversions.append(1)
        if stage == "during the audio conversion":
            asyncio.run(s.cancel())
        return real_frombuffer(*a, **k)

    monkeypatch.setattr(np, "frombuffer", frombuffer)
    load_gate = threading.Event()
    if stage == "during the lazy load":
        real_load = fake.load

        def slow_load(model_path, **kw):
            load_gate.wait(5)
            return real_load(model_path, **kw)

        fake.load = slow_load
    if stage == "during generate":
        fake.model.gate = threading.Event()
    spy = _AudioSpy((lambda: asyncio.run(s.cancel())) if stage == "during the audio copy" else None)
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
    copied, converted, generated = _CANCEL_STAGES[stage]
    assert (spy.exports > 0) is copied, spy.exports
    assert len(conversions) == int(converted)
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


_COHERE_CONFIG = '{"model_type": "cohere_asr_v2"}'
# config.json content -> whether it is the Cohere config the loader needs.
# ``mlx_audio.stt.load`` parses it and picks the model class from ``model_type``.
_CONFIGS = {
    "cohere": (_COHERE_CONFIG, True),
    "not JSON": ("x", False),
    "not an object": ('["cohere_asr_v2"]', False),
    "no model_type": ('{"architectures": ["CohereAsrV2ForConditionalGeneration"]}', False),
    "another architecture (Qwen3-ASR)": ('{"model_type": "qwen3_asr"}', False),
    "older Cohere architecture": ('{"model_type": "cohere_asr"}', False),
    "model_type not a string": ('{"model_type": ["cohere_asr_v2"]}', False),
}


@pytest.mark.parametrize("repo_name", ["default", "nano"])
@pytest.mark.parametrize("drop", sorted(_LOADER_FILES | {None}, key=str))
@pytest.mark.parametrize("config", sorted(_CONFIGS))
def test_prefetch_required_tracks_what_the_loader_opens(mod, tmp_path, repo_name, drop, config):
    """Complete iff ``config.json`` is a Cohere config, and a ``model*.safetensors``
    and ``tokenizer.json`` exist.

    ``fp8_scales.safetensors`` ships in both pinned snapshots; it is calibration
    metadata the loader ignores, so it must never stand in for the weights. A
    config the loader cannot parse, or of another architecture, never passes.
    """
    from stt_server.snapshot import snapshot_complete as _complete

    text, is_cohere = _CONFIGS[config]
    model = backends.DEFAULT_COHERE_MODEL if repo_name == "default" else backends.COHERE_NANO_MODEL
    (spec,) = mod.prefetch_specs(model)
    for name in (_LOADER_FILES - {drop}) | _EXTRAS:
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text if name == "config.json" else "x")
    assert _complete(tmp_path, spec.required) is (drop is None and is_cohere)


def test_prefetch_required_rejects_calibration_file_only(mod, tmp_path):
    from stt_server.snapshot import snapshot_complete as _complete

    (spec,) = mod.prefetch_specs(None)
    (tmp_path / "config.json").write_text(_COHERE_CONFIG)
    (tmp_path / "fp8_scales.safetensors").write_text("x")
    assert _complete(tmp_path, spec.required) is False


@pytest.mark.parametrize("model", [backends.DEFAULT_COHERE_MODEL, backends.COHERE_NANO_MODEL])
def test_required_model_type_is_the_pinned_checkpoints_own(mod, model):
    """``COHERE_CONFIG`` names the ``model_type`` the pinned snapshots carry, read
    from the local Hugging Face cache (never downloaded; skipped when absent)."""
    import json
    import os

    hub = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    snap = (
        hub / f"models--{model.replace('/', '--')}" / "snapshots" / backends.PINNED_REVISIONS[model]
    )
    if not (snap / "config.json").is_file():
        pytest.skip(f"{model} is not in the local Hugging Face cache")
    config = json.loads((snap / "config.json").read_text())
    assert config[mod.COHERE_CONFIG.key] in mod.COHERE_CONFIG.values
    assert set(mod.COHERE_CONFIG.values) == set(mod.COHERE_ARCHITECTURES)


@pytest.mark.parametrize("config", sorted(c for c, (_t, ok) in _CONFIGS.items() if not ok))
def test_serve_refuses_a_checkpoint_that_is_not_cohere(fake, mod, config):
    """A snapshot with every Cohere file name but another architecture's (or an
    unparseable) ``config.json`` fails at load as ModelInvalidError, before
    ``mlx_audio`` picks a model class from it: never served as "cohere" with
    ``transcript_mode`` silently ignored."""
    from stt_server import supervise

    (fake.snapshot.root / "config.json").write_text(_CONFIGS[config][0])
    with pytest.raises(FileNotFoundError, match="model_type") as exc:
        mod.CohereBackend()._get_model()
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
    assert fake.load_calls == []
