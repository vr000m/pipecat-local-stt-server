"""One-shot (whole-utterance) decode for Nemotron 3.5 on streaming-era mlx-audio (0.6.x).

Why this exists
---------------
mlx-audio 0.4.x ``generate()`` ran the encoder once over the whole file, then the
greedy RNN-T decoder. From 0.6.x ``generate()`` (and ``decode()``) route a
``chunked_limited`` checkpoint such as Nemotron 3.5 through a cache-aware streaming
encoder instead: about 1.1 s per chunk, all 24 layers per chunk. That bounds memory
(about 2 GB flat) but is 1.5x-4x slower on a complete utterance, growing with its
length. A server that decodes after end-of-turn has the whole utterance and pays the
streaming cost for nothing. Upstream report:
https://github.com/Neywa-Labs/mlx-audio/issues/1285

This module re-runs the one-shot steps that 0.6.x still contains (the
non-streaming branch of ``decode()``: ``encoder`` -> ``apply_prompt`` ->
``GreedyDecoderState``). It depends on mlx-audio internals, so every use is
feature-detected and :func:`transcribe_oneshot` is only ever called inside a
``try`` whose fallback is the normal ``model.generate()``.

Memory is the trade-off the streaming path exists for. Measured on Apple silicon
with mlx 0.32 / mlx-audio 0.6.10: peak 2.7 GB at 36 s, 3.5 GB at 120 s and 6.2 GB
at 300 s for one-shot, against a flat 2.0 GB for streaming. Callers therefore use
this only up to :data:`ONESHOT_MAX_SECONDS` and fall back to ``generate()`` above it.
"""

from __future__ import annotations

import functools
import inspect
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


def oneshot_applies(model: Any) -> bool:
    """Whether ``model`` is a streaming-era ``chunked_limited`` Nemotron checkpoint.

    False for anything else, so the caller uses ``generate()``:

    * an mlx-audio whose ``generate()`` has no ``chunk_duration`` parameter (0.4.x):
      its ``generate()`` is already one-shot;
    * a buffered checkpoint (Nemotron Unified): it takes a different offline path;
    * a model missing any attribute the one-shot steps read.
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
    return all(hasattr(model, name) for name in _REQUIRED_ATTRS)


class OneshotUnavailable(RuntimeError):
    """The mlx-audio internals the one-shot path needs are missing or have moved.

    Raised only by the import/lookup phase, never by a decode, so a caller can
    disable the path for the process without a request being able to trigger it.
    """


@functools.cache
def _load_internals() -> SimpleNamespace:
    """Import the mlx-audio pieces once; ``OneshotUnavailable`` if they are gone."""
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


def transcribe_oneshot(model: Any, pcm: bytes, language: str) -> str:
    """Decode ``pcm`` (PCM16LE mono 16 kHz) in one encoder pass; return the text.

    Mirrors the non-streaming branch of mlx-audio 0.6.x ``NemotronASR.decode()``.

    Raises :class:`OneshotUnavailable` if the internals are missing (the caller
    disables the path for the process). Anything raised while decoding propagates
    unchanged, including ``AttributeError`` / ``TypeError`` / ``ValueError`` from a
    bad client-supplied ``language``: the caller falls back to ``generate()`` for
    that utterance only and must not read it as the internals having moved.
    """
    import numpy as np  # type: ignore

    k = _load_internals()
    mx = k.mx
    # PCM16LE -> float32 in [-1, 1), the scaling ``load_audio`` applies to a WAV.
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    try:
        mel = k.log_mel_spectrogram(mx.array(samples), model.preprocessor_config)
        if mel.ndim == 2:
            mel = mx.expand_dims(mel, 0)
        encoded, lengths = model.encoder(mel, att_context_size=model.default_att_context_size)
        encoded = model.apply_prompt(encoded, language)
        mx.eval(encoded, lengths)
        hypothesis = k.GreedyDecoderState(model).decode(encoded[:, : int(lengths[0])], 0)
        return k.sentences_to_result(k.tokens_to_sentences(hypothesis)).text.strip()
    finally:
        # The one-shot encoder holds large activations; release them before the next
        # decode (``generate()`` does the same).
        mx.clear_cache()
