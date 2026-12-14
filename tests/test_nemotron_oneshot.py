"""Nemotron one-shot decode (``stt_server.backends._nemotron_oneshot``).

mlx-audio 0.6.x ``generate()`` encodes a Nemotron 3.5 utterance in streaming chunks,
1.5x-4x slower than the single encoder pass 0.4.x used. The backend decodes short
utterances in one pass itself and falls back to ``generate()`` otherwise. These tests
cover when it applies (decided once, at model load), every fallback, the arithmetic of
the call, and (gated) a live decode. ``mlx`` / ``mlx_audio`` are faked, so they run without the extra.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import inspect
import itertools
import logging
import re
import subprocess
import sys
import time
import types
import wave
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from _fake_mlx_loader import CONFIGS, mlx_audio_class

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

    def __init__(self):
        self.preprocessor_config = SimpleNamespace(sample_rate=_RATE)

    def apply_prompt(self, encoded, language):  # pragma: no cover - never called here
        return encoded

    def generate(self, audio, *, language=None, chunk_duration=30.0, **kwargs):
        raise AssertionError("not called by the applicability check")


@pytest.fixture
def oneshot():
    from stt_server.backends import _nemotron_oneshot

    return _nemotron_oneshot


def test_applies_to_a_streaming_era_chunked_limited_model(oneshot):
    assert oneshot.oneshot_applies(_StreamingEraModel(), sample_rate=_RATE) is True


def test_does_not_apply_when_generate_has_no_chunk_duration(oneshot):
    """mlx-audio 0.4.x: ``generate()`` is already one-shot."""
    model = _StreamingEraModel()
    model.generate = lambda audio, *, language=None, **kw: None  # type: ignore[method-assign]
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is False


def test_does_not_apply_to_buffered_unified_checkpoints(oneshot):
    model = _StreamingEraModel()
    model.buffered = True
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is False


def test_does_not_apply_to_other_attention_styles(oneshot):
    model = _StreamingEraModel()
    model.encoder_config = SimpleNamespace(att_context_style="chunked_limited_with_rc")
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is False


@pytest.mark.parametrize(
    "missing", ["encoder", "apply_prompt", "default_att_context_size", "preprocessor_config"]
)
def test_does_not_apply_when_an_internal_it_reads_is_missing(oneshot, missing):
    class Model(_StreamingEraModel):
        pass

    model = Model()
    model.__dict__.pop(missing, None)
    # Shadow the attribute so ``hasattr`` fails.
    setattr(Model, missing, property(lambda self: (_ for _ in ()).throw(AttributeError(missing))))
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is False


def test_does_not_apply_to_an_object_without_generate(oneshot):
    assert oneshot.oneshot_applies(object(), sample_rate=_RATE) is False


def test_does_not_apply_when_the_checkpoint_expects_another_sample_rate(oneshot):
    """``generate()`` resamples a file to the checkpoint's rate; the one-shot path
    feeds the 16 kHz wire audio straight to the mel front end."""
    model = _StreamingEraModel()
    model.preprocessor_config = SimpleNamespace(sample_rate=8_000)
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is False


def test_does_not_apply_when_the_checkpoint_sample_rate_is_unknown(oneshot):
    model = _StreamingEraModel()
    model.preprocessor_config = SimpleNamespace()
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is False


@pytest.mark.parametrize(
    "context, applies",
    [
        ([56, 13], True),  # the default checkpoint: 4 chunks of 14 frames
        ([70, 13], True),  # 5 chunks of 14
        ((56, 13), True),
        ([0, 13], True),  # no left context in either encoder
        ([56, 0], True),  # 1-frame chunks
        ([55, 13], False),  # full-encoder mask keeps 42 frames, streaming keeps 55
        ([57, 13], False),
        ([-1, 13], False),  # unlimited left context: streaming cache does not match
        ([-14, 13], False),  # a negative multiple is still not a window
        ([56, -1], False),  # zero-frame chunks
        ([56], False),
        ([56, 13, 0], False),  # the buffered three-value form
        (None, False),
        ("ab", False),
        ([56.0, 13], False),
        ([True, False], False),
    ],
)
def test_applies_only_when_both_encoders_see_the_same_left_context(oneshot, context, applies):
    """mlx-audio's full-encoder mask rounds the left context down to whole
    ``right + 1``-frame chunks; ``generate()``'s streaming cache keeps every frame."""
    model = _StreamingEraModel()
    model.default_att_context_size = context
    assert oneshot.oneshot_applies(model, sample_rate=_RATE) is applies


# ---------------------------------------------------------------------------
# transcribe_oneshot / probe: the call they make (mx / mlx_audio faked)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_mlx(monkeypatch):
    """Fake ``mlx.core`` (numpy-backed) and the three mlx_audio modules it imports.

    ``state.track(array)`` registers an array whose liveness ``mx.clear_cache()``
    records in ``state.alive_at_clear``.
    """
    state = SimpleNamespace(
        clear_cache_calls=0, mel_inputs=[], decode_inputs=[], eval_calls=0, tracked=[]
    )
    state.alive_at_clear = []
    state.track = lambda array: state.tracked.append(weakref.ref(array))

    mx = types.ModuleType("mlx.core")
    mx.array = np.asarray  # type: ignore[attr-defined]
    mx.expand_dims = np.expand_dims  # type: ignore[attr-defined]

    def _eval(*arrays):
        state.eval_calls += 1

    def _clear_cache():
        state.clear_cache_calls += 1
        state.alive_at_clear.append(sum(ref() is not None for ref in state.tracked))

    mx.eval = _eval  # type: ignore[attr-defined]
    mx.clear_cache = _clear_cache  # type: ignore[attr-defined]
    mlx = types.ModuleType("mlx")
    mlx.core = mx  # type: ignore[attr-defined]

    audio_mod = types.ModuleType("mlx_audio.stt.models.nemotron_asr.audio")

    def log_mel_spectrogram(samples, cfg):
        state.mel_inputs.append((samples, cfg))
        mel = np.zeros((40, 8), dtype=np.float32)  # 2-D: the helper adds the batch axis
        state.track(mel)
        return mel

    audio_mod.log_mel_spectrogram = log_mel_spectrogram  # type: ignore[attr-defined]

    rnnt_mod = types.ModuleType("mlx_audio.stt.models.nemotron_asr.rnnt")

    class GreedyDecoderState:
        raise_on_decode: BaseException | None = None

        def __init__(self, model):
            self.model = model

        def decode(self, encoded, start):
            # Values, not the array: holding it would keep the encoder output alive.
            state.decode_inputs.append((encoded.shape, float(encoded.min()), start))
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
    return state


class _EncodingModel:
    """Records the one-shot calls: encoder -> apply_prompt -> (greedy decoder).

    ``apply_prompt`` returns a new array (input + 1) so a test can tell whether the
    decoder received the prompted encoding or the raw one.
    """

    default_att_context_size = [56, 13]
    preprocessor_config = "pre-cfg"

    def __init__(self, track=lambda array: None):
        self.calls: list[tuple] = []
        self._track = track

    def encoder(self, mel, att_context_size):
        self.calls.append(("encoder", mel.shape, att_context_size))
        encoded, lengths = np.zeros((1, 10, 4), dtype=np.float32), np.array([7])
        self._track(encoded)
        self._track(lengths)
        return encoded, lengths

    def apply_prompt(self, encoded, language):
        self.calls.append(("apply_prompt", encoded.shape, language))
        prompted = encoded + 1.0
        self._track(prompted)
        return prompted


def test_transcribe_runs_encoder_prompt_decoder_in_order(oneshot, fake_mlx):
    model = _EncodingModel()
    text = oneshot.transcribe_oneshot(model, _pcm_seconds(1.0), "en-US")

    assert text == "hello world"  # stripped
    assert [c[0] for c in model.calls] == ["encoder", "apply_prompt"]
    assert model.calls[0][1] == (1, 40, 8)  # batch axis added to the 2-D mel
    assert model.calls[0][2] == [56, 13]  # the model's own default context
    assert model.calls[1][2] == "en-US"
    # The decoder sees apply_prompt's output (all ones), not the raw encoding, and
    # only the frames the encoder reports as valid (lengths[0] == 7).
    ((shape, first_value, start),) = fake_mlx.decode_inputs
    assert shape == (1, 7, 4) and start == 0
    assert first_value == 1.0, "decoder must receive the prompted encoding"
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


@pytest.mark.parametrize("raises", [False, True])
def test_transcribe_releases_its_arrays_before_clearing_the_cache(oneshot, fake_mlx, raises):
    """An array still referenced at ``clear_cache()`` returns its buffer to the MLX
    cache when it is freed later, where it stays while the server is idle."""
    if raises:
        fake_mlx.decoder_cls.raise_on_decode = RuntimeError("metal oom")
    try:
        with contextlib.suppress(RuntimeError):
            oneshot.transcribe_oneshot(
                _EncodingModel(track=fake_mlx.track), _pcm_seconds(0.5), "auto"
            )
    finally:
        fake_mlx.decoder_cls.raise_on_decode = None
    assert len(fake_mlx.tracked) == 4  # mel, encoded, lengths, prompted
    assert fake_mlx.alive_at_clear == [0]


def test_a_missing_internal_module_raises_oneshot_unavailable(oneshot, fake_mlx, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "mlx_audio.stt.models.nemotron_asr.rnnt", None
    )  # -> ImportError
    with pytest.raises(oneshot.OneshotUnavailable, match="ModuleNotFoundError"):
        oneshot.transcribe_oneshot(_EncodingModel(), _pcm_seconds(0.5), "auto")


def test_a_moved_attribute_raises_oneshot_unavailable(oneshot, fake_mlx, monkeypatch):
    audio_mod = sys.modules["mlx_audio.stt.models.nemotron_asr.audio"]
    monkeypatch.delattr(audio_mod, "log_mel_spectrogram")  # from-import -> ImportError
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


def test_probe_decodes_a_fixed_quiet_input_in_the_given_language(oneshot, fake_mlx):
    first, second = _EncodingModel(), _EncodingModel()
    oneshot.probe(first, "auto")
    oneshot.probe(second, "auto")

    assert first.calls[1][2] == "auto"
    (a, _), (b, _) = fake_mlx.mel_inputs
    assert a.shape == (8_000,)  # 0.5 s at 16 kHz
    np.testing.assert_array_equal(a, b)  # deterministic: no input can vary it
    assert 0 < np.abs(a).max() <= 64 / 32768


def test_probe_propagates_a_failure(oneshot, fake_mlx):
    fake_mlx.decoder_cls.raise_on_decode = TypeError("decode() signature changed")
    try:
        with pytest.raises(TypeError):
            oneshot.probe(_EncodingModel(), "auto")
    finally:
        fake_mlx.decoder_cls.raise_on_decode = None


# ---------------------------------------------------------------------------
# NemotronBackend: when it uses the one-shot path and how it falls back
# ---------------------------------------------------------------------------


class _GenerateModel(_StreamingEraModel):
    """Stands in for the loaded model: a streaming-era shape that records
    ``generate()`` calls."""

    def __init__(self):
        super().__init__()
        self.generate_calls = 0

    def parameters(self):
        return {}

    def generate(self, path, *, language=None, chunk_duration=30.0, **kwargs):
        self.generate_calls += 1
        return SimpleNamespace(text="from generate")


mlx_audio_class(_GenerateModel, "nemotron_asr")


@pytest.fixture
def backend_env(monkeypatch, tmp_path):
    """A NemotronBackend over a fake mlx_audio, with the one-shot helper recorded.

    ``env.applies`` forces ``oneshot_applies`` (``None``: the real check against
    ``env.model``); ``env.probe_raises`` fails the load-time probe;
    ``env.raise_in_oneshot`` fails per-utterance decodes; ``env.on_oneshot`` runs
    inside each per-utterance one-shot call.
    """
    from _fake_mlx_loader import install

    install(monkeypatch, tmp_path / "snapshot", config=CONFIGS["nemotron"])
    model = _GenerateModel()
    stt = types.ModuleType("mlx_audio.stt")
    stt.load = lambda model_path, *a, **kw: model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    monkeypatch.delitem(sys.modules, "stt_server.backends.nemotron", raising=False)
    from stt_server.backends import nemotron

    env = SimpleNamespace(
        model=model,
        nemotron=nemotron,
        oneshot_calls=[],
        probe_calls=[],
        applies=None,
        probe_raises=None,
        raise_in_oneshot=None,
        on_oneshot=None,
        oneshot_result="from oneshot",
    )
    real_applies = nemotron._oneshot.oneshot_applies

    def fake_applies(m, *, sample_rate):
        if env.applies is None:
            return real_applies(m, sample_rate=sample_rate)
        return env.applies

    def fake_probe(m, language):
        env.probe_calls.append(language)
        if env.probe_raises is not None:
            raise env.probe_raises

    def fake_transcribe(m, pcm, language):
        env.oneshot_calls.append((len(pcm), language))
        if env.on_oneshot is not None:
            env.on_oneshot()
        if env.raise_in_oneshot is not None:
            raise env.raise_in_oneshot
        return env.oneshot_result

    monkeypatch.setattr(nemotron._oneshot, "oneshot_applies", fake_applies)
    monkeypatch.setattr(nemotron._oneshot, "probe", fake_probe)
    monkeypatch.setattr(nemotron._oneshot, "transcribe_oneshot", fake_transcribe)
    return env


async def _decode(backend, pcm: bytes, language: str | None = "en") -> str:
    stream = await backend.open_stream(language=language)
    await stream.feed(pcm)
    await stream.end()
    return [e async for e in stream.events()][-1].text


def _run(coro):
    return asyncio.run(coro)


def _no_wav(*args, **kwargs):
    raise AssertionError("this path must not create a temp WAV")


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
    monkeypatch.setattr(backend_env.nemotron.tempfile, "mkstemp", _no_wav)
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
    assert backend_env.oneshot_calls == [] and backend_env.probe_calls == []


@pytest.mark.parametrize("rate_cfg", [SimpleNamespace(sample_rate=8_000), SimpleNamespace()])
def test_a_checkpoint_not_at_the_wire_sample_rate_uses_generate(backend_env, rate_cfg):
    backend_env.model.preprocessor_config = rate_cfg
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        text = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert text == "from generate"
    assert backend._oneshot_enabled is False
    assert backend_env.oneshot_calls == [] and backend_env.probe_calls == []


def test_the_probe_runs_once_at_model_load_in_the_default_language(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        _run(_decode(backend, _pcm_seconds(1.0), language="xx-client"))
        _run(_decode(backend, _pcm_seconds(1.0), language="en"))
    finally:
        backend.abort()
    assert backend_env.probe_calls == ["auto"], "fixed language, once per model load"
    assert backend._oneshot_enabled is True


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ({"en": 0, "auto": 1}, "auto"),
        ({"en": 0}, ""),
        ({"auto-US": 0, "fr": 1}, ""),
        (None, "auto"),
    ],
)
def test_the_probe_and_default_decodes_use_a_language_the_checkpoint_accepts(
    backend_env, keys, expected
):
    if keys is not None:
        backend_env.model.prompt_dictionary = keys
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        _run(_decode(backend, _pcm_seconds(1.0), language=None))
    finally:
        backend.abort()
    assert backend_env.probe_calls == [expected]
    assert [lang for _, lang in backend_env.oneshot_calls] == [expected]


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda o: o.OneshotUnavailable("ImportError: moved"),
        lambda o: TypeError("decode() got an unexpected keyword argument"),
        lambda o: RuntimeError("metal oom"),
    ],
)
def test_a_failed_probe_disables_one_shot_for_the_process(backend_env, caplog, exc_factory):
    """Upstream drift costs one probe at load, not a wasted encoder pass, a warning
    and a fallback on every utterance."""
    backend_env.probe_raises = exc_factory(backend_env.nemotron._oneshot)
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level("WARNING", logger="stt_server.backends.nemotron"):
            texts = [_run(_decode(backend, _pcm_seconds(1.0))) for _ in range(3)]
    finally:
        backend.abort()
    assert texts == ["from generate"] * 3
    assert backend._oneshot_enabled is False
    assert backend_env.oneshot_calls == [], "must not try per utterance once disabled"
    assert backend_env.probe_calls == ["auto"]
    (record,) = caplog.records
    assert type(backend_env.probe_raises).__name__ in record.getMessage()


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
    assert backend._oneshot_enabled is True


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
    assert backend._oneshot_enabled is True


def test_an_unavailable_error_during_a_decode_does_not_disable_one_shot(backend_env):
    """Only the load-time probe decides; per utterance every failure is one-off."""
    backend_env.raise_in_oneshot = backend_env.nemotron._oneshot.OneshotUnavailable("x")
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        failed = _run(_decode(backend, _pcm_seconds(1.0)))
        backend_env.raise_in_oneshot = None
        later = _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    assert (failed, later) == ("from generate", "from oneshot")


@pytest.mark.parametrize("language", [123, ["en"], {"x": 1}, 1.5, True])
def test_a_non_string_language_raises_type_error_and_leaves_one_shot_on(backend_env, language):
    """The server rejects a non-string ``language`` with ``INVALID_CONFIG`` first; a
    direct ``open_stream`` caller gets stage 1's ``TypeError`` before either decode path."""
    # Old: the value reached generate() and the decode returned "from generate".
    # New: TypeError at stage 1, neither one-shot nor generate() runs.
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with pytest.raises(TypeError):
            _run(_decode(backend, _pcm_seconds(1.0), language=language))
        assert backend_env.model.generate_calls == 0
        good = _run(_decode(backend, _pcm_seconds(1.0), language="en"))
    finally:
        backend.abort()
    assert good == "from oneshot"
    assert backend._oneshot_enabled is True
    assert [c[1] for c in backend_env.oneshot_calls] == ["en"], "one-shot must not see it"


def test_a_failure_log_never_carries_the_client_language(backend_env, caplog):
    """mlx-audio's ``ValueError`` quotes the requested language, so neither the
    message nor a traceback may be logged, at any level."""
    secret = "xx-secret-lang"
    backend_env.raise_in_oneshot = ValueError(f"Language '{secret}' is not supported")
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level("DEBUG", logger="stt_server.backends.nemotron"):
            text = _run(_decode(backend, _pcm_seconds(1.0), language=secret))
    finally:
        backend.abort()
    assert text == "from generate"
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "ValueError" in warnings[0].getMessage()
    assert all(r.exc_info is None for r in caplog.records)
    assert secret not in caplog.text


def test_a_cancelled_stream_whose_one_shot_fails_starts_no_second_decode(
    backend_env, monkeypatch, caplog
):
    """After ``cancel()`` nobody reads the result: no ``generate()``, no temp WAV
    holding the audio, no warning for the dropped request."""
    monkeypatch.setattr(backend_env.nemotron.tempfile, "mkstemp", _no_wav)
    backend_env.raise_in_oneshot = RuntimeError("metal oom")
    backend = backend_env.nemotron.NemotronBackend(model="fake")

    async def run():
        stream = await backend.open_stream(language="en")
        await stream.feed(_pcm_seconds(1.0))
        # ``cancel()`` only sets flags; run it from the decode thread mid-attempt.
        backend_env.on_oneshot = lambda: asyncio.run(stream.cancel())
        await stream.end()
        return [e async for e in stream.events()]

    try:
        with caplog.at_level("WARNING", logger="stt_server.backends.nemotron"):
            events = _run(run())
    finally:
        backend.abort()
    assert events == []
    assert len(backend_env.oneshot_calls) == 1
    assert backend_env.model.generate_calls == 0
    assert caplog.records == []


def test_a_stream_cancelled_while_waiting_for_the_lock_starts_no_decode(backend_env, monkeypatch):
    """A stream cancelled while another decode holds the shared lock must not run
    an encoder pass (up to 60 s of work under that lock) once it gets the lock."""
    monkeypatch.setattr(backend_env.nemotron.tempfile, "mkstemp", _no_wav)
    backend = backend_env.nemotron.NemotronBackend(model="fake")

    async def run():
        stream = await backend.open_stream(language="en")
        await stream.feed(_pcm_seconds(1.0))
        backend._thread_lock.acquire()
        try:
            task = asyncio.create_task(stream.end())
            # In flight: past ``end()``'s own cancel check, its thread at the lock.
            while backend._inflight_count == 0:
                await asyncio.sleep(0.001)
            await stream.cancel()
        finally:
            backend._thread_lock.release()
        await task
        return [e async for e in stream.events()]

    try:
        events = _run(run())
    finally:
        backend.abort()
    assert events == []
    assert backend_env.oneshot_calls == []
    assert backend_env.model.generate_calls == 0


class _ModelWhoseCheckRaises(_GenerateModel):
    @property
    def buffered(self):
        raise RuntimeError("xx-secret-detail")


mlx_audio_class(_ModelWhoseCheckRaises, "nemotron_asr")


def test_a_check_that_raises_at_load_still_loads_and_uses_generate(backend_env, caplog):
    """Any exception from the load-time applicability check disables one-shot with
    one warning naming the type only; the model still loads and decodes."""
    backend_env.model.__class__ = _ModelWhoseCheckRaises
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level("WARNING", logger="stt_server.backends.nemotron"):
            texts = [_run(_decode(backend, _pcm_seconds(1.0))) for _ in range(2)]
    finally:
        backend.abort()
    assert texts == ["from generate"] * 2
    assert backend._oneshot_enabled is False
    assert backend_env.oneshot_calls == [] and backend_env.probe_calls == []
    (record,) = caplog.records
    assert "RuntimeError" in record.getMessage()
    assert "xx-secret-detail" not in caplog.text


def test_an_odd_trailing_byte_is_dropped_before_the_one_shot_call(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        _run(_decode(backend, _pcm_seconds(1.0) + b"\x01"))
    finally:
        backend.abort()
    assert backend_env.oneshot_calls[0][0] % 2 == 0


def _decode_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("nemotron decode:")]


def test_each_decode_logs_audio_seconds_decode_time_and_path_without_the_text(backend_env, caplog):
    """Debug line for sizing the one-shot cap from real traffic; never the transcript."""
    one_shot_backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level(logging.DEBUG, logger="stt_server.backends.nemotron"):
            _run(_decode(one_shot_backend, _pcm_seconds(2.0)))
            _run(_decode(one_shot_backend, _pcm_seconds(1.0), language="xx-secret-lang"))
            _run(_decode(one_shot_backend, _pcm_seconds(61.0)))
    finally:
        one_shot_backend.abort()
    lines = _decode_lines(caplog)
    assert len(lines) == 3
    assert re.fullmatch(
        r"nemotron decode: audio_s=2\.00 decode_s=\d+\.\d{3} path=oneshot", lines[0]
    )
    assert re.fullmatch(
        r"nemotron decode: audio_s=1\.00 decode_s=\d+\.\d{3} path=oneshot", lines[1]
    )
    assert re.fullmatch(
        r"nemotron decode: audio_s=61\.00 decode_s=\d+\.\d{3} path=generate", lines[2]
    )
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "from oneshot" not in joined and "from generate" not in joined, "transcript leaked"
    assert "xx-secret-lang" not in joined


def test_the_decode_line_after_a_fallback_times_generate_alone(backend_env, caplog):
    """A failed one-shot attempt's time must not be charged to ``path=generate``."""

    def slow_failure():
        time.sleep(0.3)

    backend_env.on_oneshot = slow_failure
    backend_env.raise_in_oneshot = RuntimeError("metal oom")
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level(logging.DEBUG, logger="stt_server.backends.nemotron"):
            _run(_decode(backend, _pcm_seconds(1.0)))
    finally:
        backend.abort()
    (line,) = _decode_lines(caplog)
    match = re.fullmatch(
        r"nemotron decode: audio_s=1\.00 decode_s=(\d+\.\d{3}) path=generate", line
    )
    assert match and float(match.group(1)) < 0.3, line


def test_a_decode_that_raises_writes_no_decode_line(backend_env, caplog):
    def boom(*args, **kwargs):
        raise RuntimeError("generate failed")

    backend_env.model.generate = boom  # type: ignore[method-assign]
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        with caplog.at_level(logging.DEBUG, logger="stt_server.backends.nemotron"):
            with pytest.raises(RuntimeError, match="generate failed"):
                _run(_decode(backend, _pcm_seconds(61.0)))
    finally:
        backend.abort()
    assert _decode_lines(caplog) == []


def test_empty_audio_decodes_to_nothing_without_touching_either_path(backend_env):
    backend = backend_env.nemotron.NemotronBackend(model="fake")
    try:
        text = _run(_decode(backend, b""))
    finally:
        backend.abort()
    assert text == ""
    assert backend_env.oneshot_calls == [] and backend_env.model.generate_calls == 0


# ---------------------------------------------------------------------------
# The whole decision space, one cell per combination
# ---------------------------------------------------------------------------

_SPACE = list(
    itertools.product(
        [False, True],  # buffered checkpoint (oneshot_applies is False)
        [_RATE, 8_000, None],  # checkpoint sample rate (None: not reported)
        [True, False],  # load-time probe passes
        ["en", 123],  # client language: str / non-str
        [0.02, 1.0, 61.0],  # seconds: below floor / in band / above cap
        [False, True],  # the per-utterance one-shot decode raises
        [False, True],  # the stream is cancelled mid-decode
    )
)


@pytest.mark.parametrize(
    "buffered, rate, probe_ok, language, seconds, raises, cancelled",
    _SPACE,
    ids=["-".join(map(str, cell)) for cell in _SPACE],
)
def test_decision_space(
    backend_env, monkeypatch, caplog, buffered, rate, probe_ok, language, seconds, raises, cancelled
):
    """The one-shot path is enabled iff the model applies at the wire rate and the
    fixed probe passes; it runs iff enabled, the stream is live, the language is a str
    and the length is in band; ``generate()`` runs iff the stream is live, the language
    is a str and one-shot did not produce the text; a non-str language raises
    ``TypeError`` (stage 1, after the model load); and nothing per utterance changes
    whether the path is enabled. (Cancellation here lands after the model load, before
    either decode.)"""
    model = backend_env.model
    model.buffered = buffered
    model.preprocessor_config = (
        SimpleNamespace() if rate is None else SimpleNamespace(sample_rate=rate)
    )
    backend_env.probe_raises = None if probe_ok else RuntimeError("probe failed")
    backend_env.raise_in_oneshot = RuntimeError("decode failed") if raises else None
    wavs: list[str] = []
    real_mkstemp = backend_env.nemotron.tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        wavs.append(path)
        return fd, path

    monkeypatch.setattr(backend_env.nemotron.tempfile, "mkstemp", recording_mkstemp)

    applies = not buffered and rate == _RATE
    enabled = applies and probe_ok
    # Old: a non-str language went to generate() (generated unless cancelled). New: it
    # raises TypeError at stage 1 in every cell, cancelled or not, so nothing decodes.
    rejected = not isinstance(language, str)
    attempted = enabled and not cancelled and not rejected and 0.05 <= seconds <= 60.0
    generated = not cancelled and not rejected and (not attempted or raises)

    backend = backend_env.nemotron.NemotronBackend(model="fake")

    async def run():
        stream = await backend.open_stream(language=language)
        await stream.feed(_pcm_seconds(seconds))
        if cancelled:
            real_get_model = backend._get_model

            def get_model_then_cancel():
                loaded = real_get_model()
                asyncio.run(stream.cancel())
                return loaded

            backend._get_model = get_model_then_cancel
        try:
            await stream.end()
            return [e async for e in stream.events()]
        finally:
            backend.__dict__.pop("_get_model", None)

    try:
        with caplog.at_level("WARNING", logger="stt_server.backends.nemotron"):
            if rejected:
                with pytest.raises(TypeError):
                    _run(run())
            else:
                events = _run(run())
        assert backend._oneshot_enabled is enabled
        assert backend_env.probe_calls == (["auto"] if applies else [])
        assert len(backend_env.oneshot_calls) == int(attempted)
        assert model.generate_calls == int(generated)
        assert len(wavs) == int(generated), "only generate() may write the audio to disk"
        if rejected:
            assert model.generate_calls == 0 and backend_env.oneshot_calls == []
        elif cancelled:
            assert events == []
        else:
            expected = "from oneshot" if attempted and not raises else "from generate"
            assert events[-1].text == expected
        assert "123" not in caplog.text and "'en'" not in caplog.text

        # A later, ordinary utterance: the cell must not have changed the decision.
        backend_env.raise_in_oneshot = None
        later = _run(_decode(backend, _pcm_seconds(1.0), language="en"))
    finally:
        backend.abort()
    assert later == ("from oneshot" if enabled else "from generate")
    assert backend._oneshot_enabled is enabled
    assert len(backend_env.probe_calls) == int(applies), "the probe runs once per load"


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
def test_live_one_shot_matches_generate_and_is_not_slower(tmp_path, caplog):
    """On the real model the backend's text matches ``generate()`` (ignoring
    punctuation, which differs between mlx-audio's paths) and it is not slower; on a
    streaming-era mlx-audio the measured decode itself took the one-shot path. Not a
    benchmark: it asserts no speed-up figure."""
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
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="stt_server.backends.nemotron"):
            t0 = time.perf_counter()
            backend_text = await _decode(backend, pcm, language="auto")
            backend_s = time.perf_counter() - t0
        model = backend._get_model()
        streaming_era = "chunk_duration" in inspect.signature(model.generate).parameters
        # The load-time probe passed on the real model (16 kHz front end, internals intact).
        assert backend._oneshot_enabled is streaming_era
        # Untimed warm-up of the reference path so the baseline is steady-state (on
        # 0.6.x the backend calls above never touched the streaming decoder).
        model.generate(str(wav_path), language="auto")
        t0 = time.perf_counter()
        generate_text = model.generate(str(wav_path), language="auto").text.strip()
        generate_s = time.perf_counter() - t0
        await backend.close()
        return backend_text, backend_s, generate_text, generate_s, streaming_era

    backend_text, backend_s, generate_text, generate_s, streaming_era = _run(run())
    # The measured decode's own path, from its DEBUG line: a one-shot failure that
    # fell back to ``generate()`` would log ``path=generate``. (0.4.x ``generate()``
    # is already one-shot, so the backend never enables its own path there.)
    (line,) = _decode_lines(caplog)
    assert line.endswith("path=oneshot" if streaming_era else "path=generate"), line
    assert "quarterly" in backend_text.lower()
    assert _words(backend_text) == _words(generate_text)
    # Not a benchmark: only that the fast path is not a regression on this machine.
    assert backend_s <= generate_s * 1.25
    # 0.6.x ``generate()`` streams, so the one-shot path should also be clearly faster;
    # this checks it is, not by how much.
    if streaming_era:
        assert backend_s < generate_s * 0.8, (backend_s, generate_s)
