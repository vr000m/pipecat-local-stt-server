"""One-shot (whole-utterance) decode for Nemotron 3.5 on a streaming-era mlx-audio.

Why this exists
---------------
mlx-audio 0.4.x ``generate()`` ran the encoder once over the whole file, then the
greedy RNN-T decoder. Later releases (measured on 0.6.x) route ``generate()`` (and
``decode()``) for a ``chunked_limited`` checkpoint such as Nemotron 3.5 through a
cache-aware streaming encoder instead: about 1.1 s per chunk, all 24 layers per chunk. That bounds memory
but makes ``generate()`` 1.5x-4x slower than 0.4.x on a complete utterance, growing
with its length. A server that decodes after end-of-turn has the whole utterance and
pays the streaming cost for nothing. Upstream report:
https://github.com/Neywa-Labs/mlx-audio/issues/1285

This module re-runs the one-shot steps those releases still contain (the
non-streaming branch of ``decode()``: ``encoder`` -> ``apply_prompt`` ->
``GreedyDecoderState``). It depends on mlx-audio internals, so the backend decides
once per process, right after the model loads, whether to use it: the model must
pass :func:`oneshot_applies` and a :func:`probe` decode of a fixed synthetic input
must succeed. Each per-utterance :func:`transcribe_oneshot` call still runs inside a
``try`` whose fallback is the normal ``model.generate()``.

``chunk_duration`` in ``generate()``'s signature is the marker for "``generate()``
streams". Remove this workaround once upstream ``generate()`` decodes a whole
utterance in one encoder pass again (mlx-audio#1285).

The probe proves only that these private steps still run, not that their text still
matches ``generate()``: re-run the live parity test
``test_live_one_shot_matches_generate_and_is_not_slower`` (which needs the weights
cached) whenever ``uv.lock`` bumps mlx-audio.

The one-shot pass is the full-file encoder that mlx-audio 0.4.x ``generate()`` used,
so for the final partial chunk of an utterance its attention can differ slightly from
0.6.x streaming ``generate()`` (streaming puts all remaining frames in one attention
chunk; the full encoder masks fixed chunks). This matches this server's behaviour
before the streaming change, and the text matched on the verified clips (the live
parity test checks it). ``_same_window_as_streaming`` covers only the left-context
window, not this tail difference.

Memory is the trade-off the streaming path exists for. Measured on Apple silicon
with mlx 0.32 / mlx-audio 0.6.10: peak about 2.8 GB at 30 s and 3.0 GB at 60 s for
one-shot, against a flat 2.2 GB for ``generate()``. Earlier single runs reached
3.5 GB at 120 s and 6.2 GB at 300 s. Callers therefore use this only up to
:data:`ONESHOT_MAX_SECONDS` and fall back to ``generate()`` above it.
"""

from __future__ import annotations

import inspect
import traceback
from types import SimpleNamespace
from typing import Any

# Longest utterance decoded one-shot; longer audio uses the bounded-memory streaming
# ``generate()``. Dictation utterances are far shorter. mlx-audio's own Nemotron
# Unified path uses the same 60 s offline limit (``OFFLINE_MAX_SECONDS``).
ONESHOT_MAX_SECONDS = 60.0

# Shortest utterance worth the one-shot path. The mel front end raises ``ValueError``
# ("Input is too short ... for n_fft=512") below a few hundred samples (observed at
# 50 samples, fine at 400); ``generate()`` returns "" for those, so the caller sends
# them there instead of logging a spurious one-shot failure. 50 ms holds no speech.
ONESHOT_MIN_SECONDS = 0.05

# What ``generate()`` needs to look like for the one-shot path to apply.
_REQUIRED_ATTRS = ("encoder", "apply_prompt", "default_att_context_size", "preprocessor_config")

# Probe input: 0.5 s of quiet, seeded noise at 16 kHz. Fixed, so nothing a client
# sends can change whether the one-shot path is enabled.
_PROBE_SAMPLES = 8_000
_PROBE_SEED = 1285


def oneshot_applies(model: Any, *, sample_rate: int) -> bool:
    """Whether ``model`` is a streaming-era ``chunked_limited`` Nemotron checkpoint
    whose front end takes ``sample_rate`` audio as it is.

    False for anything else, so the caller uses ``generate()``:

    * an mlx-audio whose ``generate()`` has no ``chunk_duration`` parameter (0.4.x):
      its ``generate()`` is already one-shot;
    * a buffered checkpoint (Nemotron Unified): it takes a different offline path;
    * a model missing any attribute the one-shot steps read;
    * a checkpoint whose preprocessor sample rate is not ``sample_rate`` or is
      unknown: ``generate()`` resamples a file to that rate, the one-shot path
      does not;
    * a ``default_att_context_size`` that is not ``[left, right]`` with ``left`` a
      whole number of ``right + 1``-frame chunks: the one-shot encoder's mask rounds
      ``left`` down to whole chunks while ``generate()``'s streaming cache keeps all
      ``left`` frames, so later chunks would attend to different frames.
    """
    try:
        if "chunk_duration" not in inspect.signature(model.generate).parameters:
            return False
    except (TypeError, ValueError, AttributeError):
        return False
    if getattr(model, "buffered", False):
        return False
    style = getattr(getattr(model, "encoder_config", None), "att_context_style", None)
    if style != "chunked_limited":
        return False
    if not all(hasattr(model, name) for name in _REQUIRED_ATTRS):
        return False
    if not _same_window_as_streaming(model.default_att_context_size):
        return False
    return getattr(model.preprocessor_config, "sample_rate", None) == sample_rate


def _same_window_as_streaming(att_context_size: Any) -> bool:
    """Whether the full encoder and the streaming encoder see the same left context.

    mlx-audio's ``create_chunked_limited_mask`` keeps ``left // (right + 1)`` whole
    chunks; ``ConformerStreamingState`` caches the last ``left`` frames. The two agree
    only when ``left`` is a non-negative multiple of ``right + 1``.
    """
    try:
        left, right = att_context_size
    except (TypeError, ValueError):
        return False
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (left, right)):
        return False
    return left >= 0 and right >= 0 and left % (right + 1) == 0


class OneshotUnavailable(RuntimeError):
    """The mlx-audio internals the one-shot path needs are missing or have moved.

    Raised only by the import/lookup phase, never by a decode.
    """


def _load_internals() -> SimpleNamespace:
    """Import the mlx-audio pieces; ``OneshotUnavailable`` if they are gone."""
    try:
        import mlx.core as mx  # type: ignore
        from mlx_audio.stt.models.nemo.alignment import (  # type: ignore
            sentences_to_result,
            tokens_to_sentences,
        )
        from mlx_audio.stt.models.nemotron_asr.audio import (  # type: ignore
            log_mel_spectrogram,
        )
        from mlx_audio.stt.models.nemotron_asr.rnnt import GreedyDecoderState  # type: ignore
    except (ImportError, AttributeError) as exc:
        raise OneshotUnavailable(f"{type(exc).__name__}: {exc}") from exc
    return SimpleNamespace(
        mx=mx,
        sentences_to_result=sentences_to_result,
        tokens_to_sentences=tokens_to_sentences,
        log_mel_spectrogram=log_mel_spectrogram,
        GreedyDecoderState=GreedyDecoderState,
    )


def _decode(k: SimpleNamespace, model: Any, pcm: bytes, language: str) -> str:
    import numpy as np  # type: ignore

    mx = k.mx
    # PCM16LE -> float32 in [-1, 1), the scaling ``load_audio`` applies to a WAV.
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    mel = k.log_mel_spectrogram(mx.array(samples), model.preprocessor_config)
    if mel.ndim == 2:
        mel = mx.expand_dims(mel, 0)
    encoded, lengths = model.encoder(mel, att_context_size=model.default_att_context_size)
    encoded = model.apply_prompt(encoded, language)
    mx.eval(encoded, lengths)
    hypothesis = k.GreedyDecoderState(model).decode(encoded[:, : int(lengths[0])], 0)
    return k.sentences_to_result(k.tokens_to_sentences(hypothesis)).text.strip()


def transcribe_oneshot(model: Any, pcm: bytes, language: str) -> str:
    """Decode ``pcm`` (PCM16LE mono 16 kHz) in one encoder pass; return the text.

    Mirrors the non-streaming branch of ``NemotronASR.decode()`` (mlx-audio 0.6.10).

    Raises :class:`OneshotUnavailable` if the internals are missing. Anything raised
    while decoding propagates unchanged (``language`` is already a key of the
    model's prompt dictionary, resolved by the backend, or ``""`` for "no
    language": mlx-audio then takes the checkpoint's ``default_language``): the
    caller falls back to ``generate()`` for that utterance only.
    """
    k = _load_internals()
    try:
        # The arrays live only in ``_decode``'s frame, so they are freed before the
        # cache is cleared below; otherwise their buffers return to the MLX cache
        # after the clear and stay there while the server is idle.
        return _decode(k, model, pcm, language)
    except BaseException as exc:
        # A traceback keeps every frame's locals (the arrays) alive.
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        k.mx.clear_cache()


def probe(model: Any, language: str) -> None:
    """Decode a fixed synthetic input once; raises whatever the one-shot path raises.

    The backend runs this right after loading the model and disables the one-shot
    path for the process if it raises, so upstream drift (moved imports, changed
    signatures) costs one failed probe instead of a failed attempt per utterance.
    """
    import numpy as np  # type: ignore

    rng = np.random.default_rng(_PROBE_SEED)
    pcm = rng.integers(-64, 64, _PROBE_SAMPLES, dtype=np.int16).astype("<i2").tobytes()
    transcribe_oneshot(model, pcm, language)
