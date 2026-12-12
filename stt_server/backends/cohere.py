"""Cohere Transcribe 2 backend for Apple Silicon via ``mlx-audio``.

V1 is commit-oriented, like every other backend: buffer PCM16LE until ``end()``,
run one offline ``generate()``, emit one ``delta`` (non-empty text only) plus one
``completed``. Transcribe 2 has no native streaming.

Mirrors ``nemotron.py`` (same package, same ``load()``, same decode guards), with
two deliberate differences:

* mlx-audio's Cohere model accepts a NumPy array, so the buffered audio is passed
  as a float32 array rather than materialised as a temp WAV. Raw utterance audio
  (PII) therefore never touches disk, and there is no temp dir and no ``abort()``.
* ``transcript_mode`` ("clean" drops fillers and repeats; "verbatim" keeps them).

Language: Transcribe 2 takes one of 14 codes, or ``"auto"`` / ``None`` to detect.
The cross-backend ``"auto"``/blank maps to ``"auto"``, and a region tag to its
primary subtag (``en-US`` -> ``en``). mlx-audio returns no
detected-language label. Cohere recommends passing the language explicitly for
clips under 4 s.

Needs ``mlx-audio>=0.6.10`` (the first release carrying ``cohere_asr_v2``).
Live-verified on mlx-audio 0.6.10 with both the 2B and Nano checkpoints.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncGenerator

from ..backend import TranscriptEvent
from ..env import env_first
from ..protocol import AUDIO_SAMPLE_RATE_HZ
from ..snapshot import SafetensorsWeights, SnapshotSpec, download_phase
from . import DEFAULT_COHERE_MODEL, pinned_revision
from ._mlx_audio import (
    ALLOW_PATTERNS,
    COHERE_MIN_MLX_AUDIO,
    cohere_floor_met,
    installed_version,
)
from ._thread_util import DecodeGuardMixin, decode_slot

logger = logging.getLogger("stt_server.backends.cohere")

# The 14 languages Transcribe 2 was trained on (model card).
SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


def _normalize_language(language: str | None) -> str:
    """``None``/blank/``"auto"`` -> ``"auto"`` (detect); otherwise a supported code.

    A BCP-47 tag reduces to its primary subtag (``en-US`` and ``en_us`` -> ``en``,
    ``zh-TW`` -> ``zh``): the server passes the client's value verbatim, and the
    model has one prompt token per language (``<|zh|>`` is its only Chinese one).
    """
    if language is None:
        return "auto"
    if not isinstance(language, str):
        raise TypeError(f"cohere: language must be a string, not {type(language).__name__}")
    code = language.strip().lower()
    if code in ("", "auto"):
        return "auto"
    primary = code.replace("_", "-").split("-", 1)[0]
    # An unsupported code raises (surfacing as transcript.failed / BACKEND_ERROR),
    # as mlx-audio itself does ("Unsupported language: hi"), so the failure is
    # loud and names the supported set instead of silently mis-transcribing.
    if primary not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"cohere: unsupported language {language!r} (supported: {sorted(SUPPORTED_LANGUAGES)})"
        )
    return primary


class _CohereStream:
    def __init__(
        self,
        language: str | None,
        decode_lock: asyncio.Lock,
        thread_lock: threading.Lock,
        backend: CohereBackend,
    ) -> None:
        self._language = language
        self._buf = bytearray()
        self._ended = False
        self._cancelled = False
        self._result: str | None = None
        self._decode_lock = decode_lock
        self._thread_lock = thread_lock
        self._backend = backend

    async def feed(self, chunk: bytes) -> None:
        if self._cancelled:
            return
        self._buf.extend(chunk)

    async def end(self) -> None:
        if self._ended or self._cancelled:
            return
        self._ended = True
        # Serialize decodes across sessions: one cached MLX model, and MLX/Metal is
        # not safe for concurrent calls against it. See ``_NemotronStream.end``.
        async with self._decode_lock:
            if self._cancelled:
                return
            self._result = await self._backend._run_guarded_decode(
                self._decode_sync, thread_name="cohere-decode"
            )

    async def cancel(self) -> None:
        self._cancelled = True
        self._ended = True
        # The decode thread references this stream until it exits, so the
        # buffer is dropped here rather than when the stream is collected.
        self._buf = bytearray()

    def _is_cancelled(self) -> bool:
        return self._cancelled

    def _decode_sync(self) -> str:
        # Decrement the in-flight counter on every exit path so ``close()``'s
        # drain is correct. Load and decode failures raise from here and are
        # turned into ``transcript.failed`` by the server; the backend never
        # invents a ``failed`` event kind.
        try:
            # Nobody reads a cancelled stream's result, so each stage that costs
            # memory or holds the slot re-checks cancellation: the slot wait
            # (``decode_slot``), the lazy load and the audio conversion.
            # The whole decode, the first-ever ``load`` included, runs in the
            # slot, so it cannot race another thread's ``generate`` on Metal.
            with decode_slot(self._thread_lock, self._is_cancelled) as granted:
                if not granted or not self._buf:
                    return ""
                # Validated on the decode thread so a bad code fails this decode,
                # not ``open_stream`` (same marshalling path as any decode error).
                language = _normalize_language(self._language)
                model = self._backend._get_model()  # lazy load; may raise
                if self._is_cancelled():
                    return ""

                import numpy as np  # type: ignore

                # PCM16LE mono 16 kHz (pinned by the wire protocol) -> float32 [-1, 1).
                audio = np.frombuffer(bytes(self._buf), dtype="<i2").astype(np.float32) / 32768.0
                if self._is_cancelled():
                    return ""
                # Array input + ``sample_rate``, ``language`` and ``transcript_mode``,
                # verified live on 0.6.10. Long audio is split into 35 s windows by
                # mlx-audio itself, so no chunking here.
                result = model.generate(
                    audio,
                    sample_rate=AUDIO_SAMPLE_RATE_HZ,
                    language=language,
                    transcript_mode=self._backend._transcript_mode,
                )
            return (getattr(result, "text", "") or "").strip()
        finally:
            self._backend._mark_inflight_end()

    async def events(self) -> AsyncGenerator[TranscriptEvent, None]:
        if self._cancelled or self._result is None:
            return
        text = self._result
        # Empty-decode contract shared by every backend: ``delta`` only on
        # non-empty text, ``completed`` always.
        if text:
            yield TranscriptEvent(kind="delta", text=text)
        yield TranscriptEvent(kind="completed", text=text)


class CohereBackend(DecodeGuardMixin):
    """ASR backend backed by Cohere Transcribe 2 / 2 Nano via ``mlx-audio``."""

    backend_name = "cohere"

    def __init__(
        self,
        *,
        model: str = DEFAULT_COHERE_MODEL,
        # ``None`` reads ``PIPECAT_STT_COHERE_TRANSCRIPT_MODE`` (default "clean").
        # "clean" drops fillers ("um", "uh", "you know") and most stutters, which
        # suits dictation and agent input; "verbatim" keeps them (the model's own
        # default). Live-checked on both checkpoints with scripted TTS fillers.
        transcript_mode: str | None = None,
    ) -> None:
        if transcript_mode is None:
            transcript_mode = (
                (env_first("PIPECAT_STT_COHERE_TRANSCRIPT_MODE", default="clean") or "clean")
                .strip()
                .lower()
            )
        if transcript_mode not in ("clean", "verbatim"):
            raise ValueError(
                f"cohere: transcript_mode must be 'clean' or 'verbatim', not {transcript_mode!r}"
            )
        self._model_id = model
        self.model = model  # identity for the server.hello / server.status field
        self._transcript_mode = transcript_mode
        self._model = None  # loaded on first decode, under ``_model_lock``
        self._model_lock = threading.Lock()
        self._init_decode_guards()

    def _get_model(self):
        """Lazily load the model on first decode (decode daemon thread)."""
        with self._model_lock:
            if self._model is None:
                from mlx_audio.stt import load  # type: ignore

                with download_phase():
                    self._model = load(self._model_id, revision=pinned_revision(self._model_id))
            return self._model

    async def start(self) -> None:
        # Fail fast, before the socket binds, with an actionable message instead
        # of a LaunchAgent crash-loop. ImportError (not just ModuleNotFoundError)
        # also covers version skew, e.g. mlx-audio older than 0.6.10.
        try:
            from mlx_audio.stt import load  # type: ignore # noqa: F401
        except ImportError as exc:
            missing = getattr(exc, "name", None) or "mlx_audio"
            raise ModuleNotFoundError(
                f"the 'cohere' extra is not installed or failed to import "
                f"({missing}) -- run: uv sync --extra cohere --inexact"
            ) from exc
        # An older mlx-audio imports fine but has no ``cohere_asr_v2``, so ``load()``
        # would only fail on the first decode; fail here instead. The installer's
        # probe makes the same call (``cohere_floor_met``).
        if not cohere_floor_met():
            raise ModuleNotFoundError(
                f"cohere needs mlx-audio>={'.'.join(map(str, COHERE_MIN_MLX_AUDIO))} "
                f"(found {installed_version()}) -- run: uv sync --extra cohere --inexact"
            )

    async def open_stream(self, *, language: str | None = None) -> _CohereStream:
        return _CohereStream(language, self._decode_lock, self._thread_lock, self)

    async def close(self) -> None:
        # Bounded drain of any in-flight decode so Metal work flushes before exit
        # (same crash class and same drain as the other MLX backends).
        await self._drain_inflight("cohere", logger)


def prefetch_specs(model: str | None) -> list[SnapshotSpec]:
    """Snapshots ``python -m stt_server prefetch --backend cohere`` fetches."""
    repo = model or DEFAULT_COHERE_MODEL
    return [
        SnapshotSpec(
            repo,
            revision=pinned_revision(repo),
            allow_patterns=ALLOW_PATTERNS,
            # What the loader opens: the ``model*.safetensors`` weights and
            # ``tokenizer.json``. It loads whichever weight files it finds without
            # checking them against the index, so every shard is required. Both
            # pinned checkpoints ship one ``model.safetensors``; their
            # ``fp8_scales.safetensors`` is calibration metadata, never weights.
            required=("config.json", SafetensorsWeights("model.safetensors"), "tokenizer.json"),
        )
    ]
