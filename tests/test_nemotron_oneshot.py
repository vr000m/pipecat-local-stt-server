"""Nemotron one-shot decode (``stt_server.backends._nemotron_oneshot``).

mlx-audio 0.6.x ``generate()`` encodes a Nemotron 3.5 utterance in streaming chunks,
1.5x-4x slower than the single encoder pass 0.4.x used. The backend decodes short
utterances in one pass itself and falls back to ``generate()`` otherwise. These tests
cover when it applies, every fallback, the arithmetic of the call, and (gated) a live
decode. ``mlx`` / ``mlx_audio`` are faked, so they run without the extra.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import re
import subprocess
import sys
import types
import wave
from types import SimpleNamespace

import numpy as np
import pytest

_RATE = 16_000
_BYTES_PER_SECOND = _RATE * 2


def _pcm_seconds(seconds: float) -> bytes:
    return (np.ones(int(seconds * _RATE), dtype=np.int16) * 800).tobytes()


# ---------------------------------------------------------------------------
# oneshot_applies: which models take the one-shot path
# ---------------------------------------------------------------------------


class _StreamingEraModel:
    """Shape of mlx-audio 0.6.x ``NemotronASR`` for a Nemotron 3.5 checkpoint."""

    buffered = False
    encoder_config = SimpleNamespace(att_context_style="chunked_limited")
    encoder = object()
    default_att_context_size = [56, 13]
    preprocessor_config = object()

    def apply_prompt(self, encoded, language):  # pragma: no cover - never called here
        return encoded

    def generate(self, audio, *, language=None, chunk_duration=30.0, **kwargs):
        raise AssertionError("not called by the applicability check")


@pytest.fixture
def oneshot():
    from stt_server.backends import _nemotron_oneshot

    return _nemotron_oneshot


def test_applies_to_a_streaming_era_chunked_limited_model(oneshot):
    assert oneshot.oneshot_applies(_StreamingEraModel()) is True


def test_does_not_apply_when_generate_has_no_chunk_duration(oneshot):
    """mlx-audio 0.4.x: ``generate()`` is already one-shot."""
    model = _StreamingEraModel()
    model.generate = lambda audio, *, language=None, **kw: None  # type: ignore[method-assign]
    assert oneshot.oneshot_applies(model) is False


def test_does_not_apply_to_buffered_unified_checkpoints(oneshot):
    model = _StreamingEraModel()
    model.buffered = True
    assert oneshot.oneshot_applies(model) is False


def test_does_not_apply_to_other_attention_styles(oneshot):
    model = _StreamingEraModel()
    model.encoder_config = SimpleNamespace(att_context_style="chunked_limited_with_rc")
    assert oneshot.oneshot_applies(model) is False


@pytest.mark.parametrize(
    "missing", ["encoder", "apply_prompt", "default_att_context_size", "preprocessor_config"]
)
def test_does_not_apply_when_an_internal_it_reads_is_missing(oneshot, missing):
    class Model(_StreamingEraModel):
        pass

    model = Model()
    # Shadow the attribute so ``hasattr`` fails.
    setattr(Model, missing, property(lambda self: (_ for _ in ()).throw(AttributeError(missing))))
    assert oneshot.oneshot_applies(model) is False


def test_does_not_apply_to_an_object_without_generate(oneshot):
    assert oneshot.oneshot_applies(object()) is False


# ---------------------------------------------------------------------------
# transcribe_oneshot: the call it makes (mx / mlx_audio faked)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_mlx(monkeypatch):
    """Fake ``mlx.core`` (numpy-backed) and the three mlx_audio modules it imports."""
    state = SimpleNamespace(clear_cache_calls=0, mel_inputs=[], decode_inputs=[], eval_calls=0)

    mx = types.ModuleType("mlx.core")
    mx.array = np.asarray  # type: ignore[attr-defined]
    mx.expand_dims = np.expand_dims  # type: ignore[attr-defined]

    def _eval(*arrays):
        state.eval_calls += 1

    def _clear_cache():
        state.clear_cache_calls += 1

    mx.eval = _eval  # type: ignore[attr-defined]
    mx.clear_cache = _clear_cache  # type: ignore[attr-defined]
    mlx = types.ModuleType("mlx")
    mlx.core = mx  # type: ignore[attr-defined]

    audio_mod = types.ModuleType("mlx_audio.stt.models.nemotron_asr.audio")

    def log_mel_spectrogram(samples, cfg):
        state.mel_inputs.append((samples, cfg))
        return np.zeros((40, 8), dtype=np.float32)  # 2-D: the helper adds the batch axis

    audio_mod.log_mel_spectrogram = log_mel_spectrogram  # type: ignore[attr-defined]

    rnnt_mod = types.ModuleType("mlx_audio.stt.models.nemotron_asr.rnnt")

    class GreedyDecoderState:
        raise_on_decode: BaseException | None = None

        def __init__(self, model):
            self.model = model

        def decode(self, encoded, start):
            state.decode_inputs.append((encoded, start))
            if GreedyDecoderState.raise_on_decode is not None:
                raise GreedyDecoderState.raise_on_decode
            return ["tok"]

    rnnt_mod.GreedyDecoderState = GreedyDecoderState  # type: ignore[attr-defined]
    state.decoder_cls = GreedyDecoderState

    align_mod = types.ModuleType("mlx_audio.stt.models.nemo.alignment")
    align_mod.tokens_to_sentences = lambda hyp: hyp  # type: ignore[attr-defined]
    align_mod.sentences_to_result = lambda sentences: SimpleNamespace(  # type: ignore[attr-defined]
        text="  hello world  "
    )

    for name, mod in {
        "mlx": mlx,
        "mlx.core": mx,
        "mlx_audio": types.ModuleType("mlx_audio"),
        "mlx_audio.stt": types.ModuleType("mlx_audio.stt"),
        "mlx_audio.stt.models": types.ModuleType("mlx_audio.stt.models"),
        "mlx_audio.stt.models.nemo": types.ModuleType("mlx_audio.stt.models.nemo"),
        "mlx_audio.stt.models.nemo.alignment": align_mod,
        "mlx_audio.stt.models.nemotron_asr": types.ModuleType("mlx_audio.stt.models.nemotron_asr"),
        "mlx_audio.stt.models.nemotron_asr.audio": audio_mod,
        "mlx_audio.stt.models.nemotron_asr.rnnt": rnnt_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    # The helper caches its import phase; the fakes must not leak into other tests.
    from stt_server.backends import _nemotron_oneshot

    _nemotron_oneshot._load_internals.cache_clear()
    yield state
    _nemotron_oneshot._load_internals.cache_clear()


class _EncodingModel:
    """Records the one-shot calls: encoder -> apply_prompt -> (greedy decoder)."""

    default_att_context_size = [56, 13]
    preprocessor_config = "pre-cfg"

    def __init__(self):
        self.calls: list[tuple] = []

    def encoder(self, mel, att_context_size):
        self.calls.append(("encoder", mel.shape, att_context_size))
        return np.zeros((1, 10, 4), dtype=np.float32), np.array([7])

    def apply_prompt(self, encoded, language):
        self.calls.append(("apply_prompt", encoded.shape, language))
        return encoded


def test_transcribe_runs_encoder_prompt_decoder_in_order(oneshot, fake_mlx):
    model = _EncodingModel()
    text = oneshot.transcribe_oneshot(model, _pcm_seconds(1.0), "en-US")

    assert text == "hello world"  # stripped
    assert [c[0] for c in model.calls] == ["encoder", "apply_prompt"]
    assert model.calls[0][1] == (1, 40, 8)  # batch axis added to the 2-D mel
    assert model.calls[0][2] == [56, 13]  # the model's own default context
    assert model.calls[1][2] == "en-US"
    # The decoder only sees the frames the encoder reports as valid (lengths[0] == 7).
    ((encoded, start),) = fake_mlx.decode_inputs
    assert encoded.shape == (1, 7, 4) and start == 0
    assert fake_mlx.eval_calls == 1


def test_transcribe_scales_pcm16_to_unit_float32(oneshot, fake_mlx):
    pcm = np.array([0, 16384, -32768, 32767], dtype="<i2").tobytes()
    oneshot.transcribe_oneshot(_EncodingModel(), pcm, "auto")
    samples, cfg = fake_mlx.mel_inputs[0]
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples, [0.0, 0.5, -1.0, 32767 / 32768])
    assert cfg == "pre-cfg"


def test_transcribe_clears_the_cache_even_when_decoding_raises(oneshot, fake_mlx):
    fake_mlx.decoder_cls.raise_on_decode = RuntimeError("metal oom")
    try:
        with pytest.raises(RuntimeError, match="metal oom"):
            oneshot.transcribe_oneshot(_EncodingModel(), _pcm_seconds(0.5), "auto")
    finally:
        fake_mlx.decoder_cls.raise_on_decode = None
    assert fake_mlx.clear_cache_calls == 1


def test_a_missing_internal_module_raises_oneshot_unavailable(oneshot, fake_mlx, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "mlx_audio.stt.models.nemotron_asr.rnnt", None
    )  # -> ImportError
    oneshot._load_internals.cache_clear()
    with pytest.raises(oneshot.OneshotUnavailable, match="ModuleNotFoundError"):
        oneshot.transcribe_oneshot(_EncodingModel(), _pcm_seconds(0.5), "auto")


def test_a_moved_attribute_raises_oneshot_unavailable(oneshot, fake_mlx, monkeypatch):
    audio_mod = sys.modules["mlx_audio.stt.models.nemotron_asr.audio"]
    monkeypatch.delattr(audio_mod, "log_mel_spectrogram")  # from-import -> ImportError
    oneshot._load_internals.cache_clear()
    with pytest.raises(oneshot.OneshotUnavailable):
        oneshot.transcribe_oneshot(_EncodingModel(), _pcm_seconds(0.5), "auto")


@pytest.mark.parametrize(
    "exc", [AttributeError("lower"), TypeError("unhashable"), ValueError("bad language")]
)
def test_errors_from_the_decode_itself_propagate_unwrapped(oneshot, fake_mlx, exc):
    """Only the import phase may say "unavailable"; a decode error stays what it was."""

    class BadLanguageModel(_EncodingModel):
        def apply_prompt(self, encoded, language):
            raise exc

    with pytest.raises(type(exc)) as info:
        oneshot.transcribe_oneshot(BadLanguageModel(), _pcm_seconds(0.5), "auto")
    assert not isinstance(info.value, oneshot.OneshotUnavailable)
    assert fake_mlx.clear_cache_calls == 1


# ---------------------------------------------------------------------------
# NemotronBackend: when it uses the one-shot path and how it falls back
# ---------------------------------------------------------------------------


class _GenerateModel:
    """Stands in for the loaded model; records ``generate()`` calls."""

    def __init__(self):
        self.generate_calls = 0

    def generate(self, path, *, language=None, **kwargs):
        self.generate_calls += 1
        return SimpleNamespace(text="from generate")


@pytest.fixture
def backend_env(monkeypatch):
    """A NemotronBackend over a fake mlx_audio, with the one-shot helper recorded."""
    model = _GenerateModel()
    stt = types.ModuleType("mlx_audio.stt")
    stt.load = lambda model_id, *a, **kw: model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    monkeypatch.delitem(sys.modules, "stt_server.backends.nemotron", raising=False)
    from stt_server.backends import nemotron

    env = SimpleNamespace(
        model=model,
        nemotron=nemotron,
        oneshot_calls=[],
        applies=True,
        oneshot_result="from oneshot",
    )
    env.raise_in_oneshot = None

    def fake_applies(m):
        return env.applies

    def fake_transcribe(m, pcm, language):
        env.oneshot_calls.append((len(pcm), language))
        if env.raise_in_oneshot is not None:
            raise env.raise_in_oneshot
        return env.oneshot_result

    monkeypatch.setattr(nemotron._oneshot, "oneshot_applies", fake_applies)
    monkeypatch.setattr(nemotron._oneshot, "transcribe_oneshot", fake_transcribe)
    return env


async def _decode(backend, pcm: bytes, language: str | None = "en") -> str:
    stream = await backend.open_stream(language=language)
    await stream.feed(pcm)
    await stream.end()
    return [e async for e in stream.events()][-1].text


def _run(coro):
    return asyncio.run(coro)


def test_short_utterance_uses_one_shot(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        text = _run(_decode(backend, _pcm_seconds(2.0)))
    finally:
        backend.abort()
    assert text == "from oneshot"
    assert backend_env.model.generate_calls == 0
    assert backend_env.oneshot_calls == [(2 * _BYTES_PER_SECOND, "en")]


def test_one_shot_path_never_writes_the_utterance_to_disk(backend_env, monkeypatch):
    """Raw utterance audio is PII: only the ``generate()`` path may materialise a WAV.
    (The temp dir is empty after any decode, so check the write attempt, not the dir.)"""

    def no_wav(*args, **kwargs):
        raise AssertionError("the one-shot path must not create a temp WAV")

    monkeypatch.setattr(backend_env.nemotron.tempfile, "mkstemp", no_wav)
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        text = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert text == "from oneshot"


def test_language_defaults_to_auto_when_the_client_sends_none(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        _run(_decode(backend, _pcm_seconds(1.0), language=None))
    finally:
        backend.abort()
    assert backend_env.oneshot_calls[0][1] == "auto"


def test_utterance_at_the_limit_is_one_shot_and_just_over_uses_generate(backend_env):
    from stt_server.backends._nemotron_oneshot import ONESHOT_MAX_SECONDS

    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        at_limit = _run(_decode(backend, _pcm_seconds(ONESHOT_MAX_SECONDS)))
        over = _run(_decode(backend, _pcm_seconds(ONESHOT_MAX_SECONDS + 1)))
    finally:
        backend.abort()
    assert (at_limit, over) == ("from oneshot", "from generate")
    assert backend_env.model.generate_calls == 1


def test_a_blip_too_short_for_the_mel_front_end_goes_quietly_to_generate(backend_env, caplog):
    """Real mlx-audio raises ``ValueError`` below a few hundred samples; ``generate()``
    returns "" for them, so they must not log a one-shot failure."""
    from stt_server.backends._nemotron_oneshot import ONESHOT_MIN_SECONDS

    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level("WARNING", logger="stt_server.backends.nemotron"):
            short = _run(_decode(backend, _pcm_seconds(ONESHOT_MIN_SECONDS / 2)))
            at_floor = _run(_decode(backend, _pcm_seconds(ONESHOT_MIN_SECONDS)))
    finally:
        backend.abort()
    assert (short, at_floor) == ("from generate", "from oneshot")
    assert backend_env.model.generate_calls == 1
    assert caplog.records == []


def test_model_the_helper_does_not_apply_to_uses_generate(backend_env):
    backend_env.applies = False
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        text = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert text == "from generate"
    assert backend_env.oneshot_calls == []


def test_a_one_off_failure_falls_back_and_keeps_one_shot_enabled(backend_env):
    backend_env.raise_in_oneshot = RuntimeError("metal oom")
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        first = _run(_decode(backend, _pcm_seconds(1.0)))
        backend_env.raise_in_oneshot = None
        second = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert (first, second) == ("from generate", "from oneshot")
    assert backend._oneshot_disabled is False


def test_unavailable_internals_disable_one_shot_for_the_process(backend_env):
    from stt_server.backends._nemotron_oneshot import OneshotUnavailable

    backend_env.raise_in_oneshot = OneshotUnavailable("ImportError: moved")
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        first = _run(_decode(backend, _pcm_seconds(1.0)))
        second = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert (first, second) == ("from generate", "from generate")
    assert backend._oneshot_disabled is True
    assert len(backend_env.oneshot_calls) == 1, "must not retry once disabled"


@pytest.mark.parametrize(
    "exc",
    [
        ImportError("x"),
        AttributeError("'int' object has no attribute 'lower'"),
        TypeError("unhashable type: 'list'"),
        ValueError("Language 'xx' is not supported by this model"),
        RuntimeError("metal oom"),
    ],
)
def test_a_decode_failure_never_disables_one_shot_for_other_sessions(backend_env, exc):
    """A client can cause these (e.g. a bad ``language``); none may turn the fast
    path off for every later session."""
    backend_env.raise_in_oneshot = exc
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        failed = _run(_decode(backend, _pcm_seconds(1.0)))
        backend_env.raise_in_oneshot = None
        later = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert (failed, later) == ("from generate", "from oneshot")
    assert backend._oneshot_disabled is False


@pytest.mark.parametrize("language", [123, ["en"], {"x": 1}, 1.5, True])
def test_a_non_string_language_goes_to_generate_and_leaves_one_shot_on(backend_env, language):
    """The server stores whatever JSON the client sent as ``language``."""
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        bad = _run(_decode(backend, _pcm_seconds(1.0), language=language))
        good = _run(_decode(backend, _pcm_seconds(1.0), language="en"))
    finally:
        backend.abort()
    assert (bad, good) == ("from generate", "from oneshot")
    assert backend._oneshot_disabled is False
    assert [c[1] for c in backend_env.oneshot_calls] == ["en"], "one-shot must not see it"


def test_an_odd_trailing_byte_is_dropped_before_the_one_shot_call(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        _run(_decode(backend, _pcm_seconds(1.0) + b"\x01"))
    finally:
        backend.abort()
    assert backend_env.oneshot_calls[0][0] % 2 == 0


def test_each_decode_logs_audio_seconds_decode_time_and_path_without_the_text(backend_env, caplog):
    """Debug line for sizing the one-shot cap from real traffic; never the transcript."""
    import logging

    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level(logging.DEBUG, logger="stt_server.backends.nemotron"):
            _run(_decode(backend, _pcm_seconds(2.0)))
            backend_env.applies = False
            _run(_decode(backend, _pcm_seconds(1.0), language="xx-secret-lang"))
    finally:
        backend.abort()
    lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("nemotron decode:")
    ]
    assert len(lines) == 2
    assert re.fullmatch(
        r"nemotron decode: audio_s=2\.00 decode_s=\d+\.\d{3} path=oneshot", lines[0]
    )
    assert re.fullmatch(
        r"nemotron decode: audio_s=1\.00 decode_s=\d+\.\d{3} path=generate", lines[1]
    )
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "from oneshot" not in joined and "from generate" not in joined, "transcript leaked"
    assert "xx-secret-lang" not in joined


def test_empty_audio_decodes_to_nothing_without_touching_either_path(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        text = _run(_decode(backend, b""))
    finally:
        backend.abort()
    assert text == ""
    assert backend_env.oneshot_calls == [] and backend_env.model.generate_calls == 0


# ---------------------------------------------------------------------------
# Live: the real model, when the extra and the weights are present
# ---------------------------------------------------------------------------


def _live_model_available() -> bool:
    if sys.platform != "darwin" or importlib.util.find_spec("mlx_audio") is None:
        return False
    try:
        from huggingface_hub import snapshot_download

        from stt_server.backends import DEFAULT_NEMOTRON_MODEL, pinned_revision
        from stt_server.backends.nemotron import _MLX_AUDIO_ALLOW_PATTERNS

        # The patterns matter: the cache holds only the files mlx-audio fetches, and
        # huggingface-hub 2.x raises IncompleteSnapshotError for the whole repo.
        snapshot_download(
            DEFAULT_NEMOTRON_MODEL,
            revision=pinned_revision(DEFAULT_NEMOTRON_MODEL),
            allow_patterns=_MLX_AUDIO_ALLOW_PATTERNS,
            local_files_only=True,
        )
        return True
    except Exception:
        return False


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).split()


@pytest.mark.skipif(
    not _live_model_available(), reason="needs the nemotron extra, macOS and cached weights"
)
def test_live_one_shot_matches_generate_and_is_not_slower(tmp_path):
    """On the real model the backend's text matches ``generate()`` (ignoring
    punctuation, which differs between mlx-audio's paths) and it is not slower."""
    import time

    aiff, wav_path = tmp_path / "clip.aiff", tmp_path / "clip.wav"
    sentence = (
        "The quarterly report shows that revenue grew by twelve percent, driven mostly "
        "by the new subscription tier, while support costs stayed roughly flat."
    )
    subprocess.run(["say", "-o", str(aiff), sentence], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav_path)],
        check=True,
    )
    with wave.open(str(wav_path)) as w:
        pcm = w.readframes(w.getnframes())

    from stt_server.backends.nemotron import NemotronBackend

    backend = NemotronBackend()

    async def run():
        await backend.start()
        await _decode(backend, pcm, language="auto")  # warm up (model load)
        t0 = time.perf_counter()
        backend_text = await _decode(backend, pcm, language="auto")
        backend_s = time.perf_counter() - t0
        model = backend._get_model()
        streaming_era = "chunk_duration" in inspect.signature(model.generate).parameters
        t0 = time.perf_counter()
        generate_text = model.generate(str(wav_path), language="auto").text.strip()
        generate_s = time.perf_counter() - t0
        await backend.close()
        return backend_text, backend_s, generate_text, generate_s, streaming_era

    backend_text, backend_s, generate_text, generate_s, streaming_era = _run(run())
    assert "quarterly" in backend_text.lower()
    assert _words(backend_text) == _words(generate_text)
    # Not a benchmark: only that the fast path is not a regression on this machine.
    assert backend_s <= generate_s * 1.25
    # On a streaming-era mlx-audio the one-shot path must actually have engaged:
    # ``generate()`` is 1.5x-4x slower there, so the backend is clearly faster.
    # (0.4.x ``generate()`` is already one-shot; both paths are then the same.)
    if streaming_era:
        assert backend_s < generate_s * 0.8, (backend_s, generate_s)
