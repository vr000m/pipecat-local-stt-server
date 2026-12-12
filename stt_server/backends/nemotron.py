"""Nemotron 3.5 ASR backend for Apple Silicon via ``mlx-audio``.

V1 is commit-oriented: we accumulate PCM16LE audio until ``end()`` is called,
then run a single offline decode and emit one ``delta`` plus one ``completed``
event. The decode is a one-shot encoder pass for utterances up to 60 s on a
streaming-era mlx-audio (see ``_nemotron_oneshot``; its ``generate()`` encodes in
slower streaming chunks) and ``generate()`` otherwise: audio under 50 ms or over
60 s, a model the one-shot path does not apply to or whose load-time check or probe
failed, or a failed one-shot decode of that utterance. True streaming partials are deferred
— ``mlx-audio`` exposes a ``stream_generate()`` entrypoint, but it is intentionally
unused until a streaming wire protocol lands; Nemotron runs after smart-turn, so it
always sees a complete utterance and an offline decode is sufficient.

Mirrors ``stt_server/backends/parakeet.py`` in structure: lazy import of the
optional ``mlx-audio`` package, a backend-scoped asyncio + threading decode
lock pair, an in-flight drain in ``close()`` for SIGTERM-mid-decode crash
isolation, and the same empty-decode contract (``delta`` only on non-empty
text, ``completed`` always).

Three-way ``language`` contract across backends:
  * ``parakeet`` accepts-and-ignores ``language`` (``parakeet.py:62-68``) —
    its TDT models are language-pinned by model id and ``transcribe`` exposes
    no per-call language kwarg;
  * ``mlx_whisper`` forwards ``language`` to its decoder, but first recasts the
    cross-backend ``"auto"``/blank sentinel to ``None`` (Whisper's own
    auto-detect; it has no ``"auto"`` token and would raise on one) — see
    ``mlx_whisper._normalize_language``;
  * ``nemotron`` (this module) forwards ``language`` to the decoder (either
    path) and, when the client sends ``None``, falls back to ``DEFAULT_NEMOTRON_LANGUAGE``
    (``"auto"`` — the model's own LID-over-40-locales default), so a client
    ``"auto"`` and a client ``None`` both reach the model's LID mode here.
There is deliberately no shared abstraction/registry — the per-call kwarg plus
the named ``DEFAULT_NEMOTRON_LANGUAGE`` constant is the minimal call. The net
effect across all three is that a uniform client ``"auto"`` (or ``None``) means
"auto-detect" everywhere, without the client needing to know the backend.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import tempfile
import threading
import time
import wave
from collections.abc import AsyncGenerator

from ..backend import TranscriptEvent
from ..protocol import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE_HZ,
    AUDIO_SAMPLE_WIDTH_BYTES,
)
from ..snapshot import SnapshotSpec, download_phase
from . import DEFAULT_NEMOTRON_MODEL, pinned_revision
from . import _nemotron_oneshot as _oneshot
from ._mlx_audio import ALLOW_PATTERNS as _MLX_AUDIO_ALLOW_PATTERNS
from ._thread_util import DecodeGuardMixin, decode_slot

logger = logging.getLogger("stt_server.backends.nemotron")

# Default model for ``--backend nemotron``: defined once in the backend
# registry (``backends/__init__.py``) and re-exported here.

# Default ``language`` forwarded to ``generate()`` when the client supplies no
# language. ``"auto"`` is a verified accepted prompt key AND the model's own
# default (language identification over 40+ locales). Named so the policy is a
# one-line swap (single source of truth, mirrors ``DEFAULT_NEMOTRON_MODEL``).
DEFAULT_NEMOTRON_LANGUAGE = "auto"

_BYTES_PER_SECOND = AUDIO_SAMPLE_RATE_HZ * AUDIO_SAMPLE_WIDTH_BYTES * AUDIO_CHANNELS


class _NemotronStream:
    def __init__(
        self,
        language: str | None,
        decode_lock: asyncio.Lock,
        thread_lock: threading.Lock,
        backend: NemotronBackend,
    ) -> None:
        # ``language`` IS forwarded to the decoder (unlike Parakeet, which
        # accepts-and-ignores it). Nemotron 3.5 ASR does per-call language
        # selection / identification, so the client-supplied value is honoured.
        # ``None`` means "client did not specify" -> at decode time we fall back
        # to ``DEFAULT_NEMOTRON_LANGUAGE`` ("auto") rather than passing ``None``,
        # keeping the model's LID default explicit at the call site.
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
        # Serialize decodes across all sessions: mlx-audio holds one cached
        # model and MLX/Metal is not safe for concurrent calls against it. The
        # asyncio lock orders decodes event-loop side; the threading lock held
        # inside ``_decode_sync`` keeps a second decode thread blocked even
        # when the awaiter here is cancelled. Same pattern as ``_ParakeetStream``.
        async with self._decode_lock:
            if self._cancelled:
                return
            # ``_run_guarded_decode`` marks in-flight BEFORE spawning the
            # daemon thread so ``backend.close()`` observes it immediately; the
            # daemon thread owns the decrement in a finally block.
            self._result = await self._backend._run_guarded_decode(
                self._decode_sync, thread_name="nemotron-decode"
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
        # Decrement the backend-scope in-flight counter in a finally so the
        # ``close()`` drain wait is correct across every exit path (normal
        # return, decode raising, cancellation).
        try:
            # First-decode model-load failure and per-utterance decode failure
            # both raise from inside this function; the exception is marshalled
            # back through the Future and propagates out of ``end()`` /
            # ``events()``. The backend never invents a ``failed`` event kind —
            # the server's ``except`` arm synthesises the wire
            # ``transcript.failed`` + ``BACKEND_ERROR``.
            # Effective language: forward the client value, falling back to the
            # named "auto" default when the client did not specify one.
            lang = self._language if self._language is not None else DEFAULT_NEMOTRON_LANGUAGE
            # The whole decode runs in the backend-scope slot, so a second
            # decode thread started after this stream's asyncio awaiter was
            # cancelled still blocks until this one completes, and a first-ever
            # ``load`` (Metal work) cannot race another thread's decode. The
            # audio is copied only inside the slot: a cancelled stream's thread
            # leaves the queue without one (``decode_slot``).
            with decode_slot(self._thread_lock, self._is_cancelled) as granted:
                if not granted or not self._buf:
                    return ""
                model = self._backend._get_model()  # lazy load; may raise
                if self._is_cancelled():
                    # Cancelled during the load: nobody will read the result, so
                    # start no decode (one-shot or generate()).
                    return ""
                pcm = bytes(self._buf)
                seconds = len(pcm) / _BYTES_PER_SECOND
                # Timed after the load so a first-decode model load is excluded.
                started = time.perf_counter()
                path = "oneshot"
                text = self._decode_oneshot(model, pcm, lang, seconds)
                if text is None:
                    if self._cancelled:
                        # Nobody will read the result; a second decode would only
                        # hold the shared lock and write the audio to disk.
                        return ""
                    path = "generate"
                    # Restarted so a failed one-shot attempt is not charged to generate().
                    started = time.perf_counter()
                    text = self._decode_via_generate(model, pcm, lang)
                # Utterance length and decode time only: no text (PII) and no
                # client-supplied language. Shows the real length distribution.
                logger.debug(
                    "nemotron decode: audio_s=%.2f decode_s=%.3f path=%s",
                    seconds,
                    time.perf_counter() - started,
                    path,
                )
            return text.strip()
        finally:
            self._backend._mark_inflight_end()

    def _decode_oneshot(self, model, pcm: bytes, lang: str, seconds: float) -> str | None:
        """Whole-utterance decode in one encoder pass, or ``None`` to use ``generate()``.

        A streaming-era mlx-audio ``generate()`` encodes a Nemotron 3.5 utterance in
        streaming chunks, 1.5x-4x slower on 0.6.x than the one pass 0.4.x did (see
        ``_nemotron_oneshot``). Runs only when the backend enabled the path at
        model load (``NemotronBackend._oneshot_enabled``) and the utterance is long
        enough for the mel front end yet short enough that the one-shot encoder's
        memory is bounded. Never raises and never changes whether the path is
        enabled: any failure returns ``None`` and the caller falls back to
        ``generate()`` for this utterance only.
        """
        if not self._backend._oneshot_enabled:
            return None
        # ``language`` is whatever JSON the client sent. A non-string reaches
        # ``apply_prompt`` and raises there; ``generate()`` then fails just this
        # session with a clear error, so leave it to that path.
        if not isinstance(lang, str):
            return None
        if not _oneshot.ONESHOT_MIN_SECONDS <= seconds <= _oneshot.ONESHOT_MAX_SECONDS:
            # Too short for the mel front end (``generate()`` yields "" quietly) or
            # long enough that one-shot memory is unbounded: ``generate()`` either way.
            return None
        try:
            # ``frombuffer`` needs a whole number of int16 samples.
            return _oneshot.transcribe_oneshot(model, pcm[: len(pcm) & ~1], lang)
        except Exception as exc:  # noqa: BLE001 -- includes a bad client ``language``
            # The type name only: mlx-audio's messages (and so any traceback) can
            # quote the client's ``language``.
            if not self._cancelled:
                logger.warning(
                    "nemotron: one-shot decode failed (%s); falling back to generate()",
                    type(exc).__name__,
                )
        return None

    def _decode_via_generate(self, model, pcm: bytes, lang: str) -> str:
        """Decode through mlx-audio's own ``generate()`` (bounded-memory streaming
        on a streaming-era mlx-audio, one-shot on 0.4.x)."""
        # mlx-audio's ``generate()`` takes a file *path* (it runs ``load_audio``
        # internally) — exactly like parakeet's ``transcribe(path)`` and unlike
        # ``mlx_whisper.transcribe`` it does NOT accept a raw audio array.
        # Materialise the buffered PCM16LE audio as a temp WAV and hand
        # generate() the path. The wire protocol pins channels / sample width /
        # rate upstream, so the WAV header is fully determined by the protocol
        # constants. The WAV holds raw utterance audio (PII); it is written inside
        # the backend's private 0o700 temp dir, never the world-listable system
        # temp dir — see ``NemotronBackend.__init__``.
        fd, wav_path = tempfile.mkstemp(suffix=".wav", dir=self._backend._tmpdir)
        os.close(fd)
        try:
            with wave.open(wav_path, "wb") as wav:
                wav.setnchannels(AUDIO_CHANNELS)
                wav.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
                wav.setframerate(AUDIO_SAMPLE_RATE_HZ)
                wav.writeframes(pcm)
            result = model.generate(wav_path, language=lang)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(wav_path)
        return getattr(result, "text", "") or ""

    async def events(self) -> AsyncGenerator[TranscriptEvent, None]:
        if self._cancelled or self._result is None:
            return
        text = self._result
        # Match the empty-decode contract: ``delta`` only when the transcript
        # text is non-empty (Nemotron on near-silence can produce empty text);
        # ``completed`` always.
        if text:
            yield TranscriptEvent(kind="delta", text=text)
        yield TranscriptEvent(kind="completed", text=text)


class NemotronBackend(DecodeGuardMixin):
    """ASR backend backed by NVIDIA Nemotron 3.5 ASR models via ``mlx-audio``."""

    backend_name = "nemotron"

    def __init__(self, *, model: str = DEFAULT_NEMOTRON_MODEL) -> None:
        self._model_id = model
        # Public identity for the server.hello / server.status `backend` field.
        self.model = model
        # The loaded mlx-audio model. ``None`` until the first decode — ``load``
        # is eager and pulls a multi-hundred-MB checkpoint, so it is deferred
        # out of ``start()`` (which only fails fast on a missing package).
        # Guarded by ``_model_lock`` so two concurrent first decodes load it
        # exactly once.
        self._model = None
        self._model_lock = threading.Lock()
        # Whether decodes try the one-shot path first (see ``_nemotron_oneshot``).
        # Written only by ``_get_model()`` when the model loads; nothing a client
        # sends can change it.
        self._oneshot_enabled = False
        # Decode-lock pair + in-flight counter (see ``DecodeGuardMixin``): the
        # lock pair is shared across every stream so concurrent sessions truly
        # serialize on the MLX/Metal side, and the in-flight counter backs the
        # bounded ``close()`` drain.
        self._init_decode_guards()
        # Private 0o700 temp dir for per-utterance decode WAVs. ``mkdtemp``
        # makes it owner-only-traversable, so raw utterance audio (PII) is
        # never written to the world-listable system temp dir and an orphaned
        # WAV (SIGKILL between mkstemp and unlink) stays unreadable by other
        # local users. Removed in ``close()``.
        self._tmpdir = tempfile.mkdtemp(prefix="pipecat-stt-nemotron-")

    def _get_model(self):
        """Lazily load the Nemotron model on first decode.

        Called from the decode daemon thread. ``load`` is eager and downloads a
        multi-hundred-MB checkpoint; deferring it here keeps ``start()`` cheap.
        A model-load failure raises here and propagates out of ``events()`` /
        ``end()`` exactly like a per-utterance decode failure — the server
        converts either into the wire ``transcript.failed``.
        """
        with self._model_lock:
            if self._model is None:
                from mlx_audio.stt import load  # type: ignore

                # Fetch-and-load only (not the decode): a bare network error
                # here is a model download failure.
                with download_phase():
                    # ``revision=None`` is mlx_audio's own default (the repo's
                    # ``main``); a pinned default loads its recorded commit.
                    self._model = load(self._model_id, revision=pinned_revision(self._model_id))
                self._oneshot_enabled = self._probe_oneshot(self._model)
            return self._model

    @staticmethod
    def _probe_oneshot(model) -> bool:
        """Decide once, at model load, whether decodes try the one-shot path.

        It needs a model :func:`_nemotron_oneshot.oneshot_applies` accepts at the
        wire sample rate, and a decode of a fixed synthetic input in the default
        language must succeed. The input is fixed, so no client can influence the
        outcome. A model the path does not apply to disables it silently; any
        exception from the check or the probe disables it with one warning, so the
        model still loads and every decode uses ``generate()``.
        """
        try:
            if not _oneshot.oneshot_applies(model, sample_rate=AUDIO_SAMPLE_RATE_HZ):
                return False
            _oneshot.probe(model, DEFAULT_NEMOTRON_LANGUAGE)
        except Exception as exc:  # noqa: BLE001 -- any failure means "use generate()"
            logger.warning(
                "nemotron: one-shot decode unavailable (%s); using generate()",
                type(exc).__name__,
            )
            # Safe to keep: the check and probe see only the model and a fixed input
            # and language, never a client's.
            logger.debug("nemotron: one-shot probe failure", exc_info=True)
            return False
        return True

    async def start(self) -> None:
        # ``abort()`` (run by the server when an earlier ``start()`` failed)
        # removes the private temp dir; recreate it so a retried start decodes.
        if not os.path.isdir(self._tmpdir):
            self._tmpdir = tempfile.mkdtemp(prefix="pipecat-stt-nemotron-")
        # Eager import; fail fast before the socket binds if the ``mlx-audio``
        # package is not installed. The model itself is NOT loaded here — see
        # ``_get_model``. Re-raise a missing module as an actionable message —
        # the bare ModuleNotFoundError is otherwise a cryptic crash-loop in the
        # LaunchAgent log. _cmd_serve turns this into ``stt_server: <msg>`` +
        # exit 1, and ``just stt-install nemotron`` self-heals it via _ensure-extra.
        try:
            from mlx_audio.stt import load  # type: ignore # noqa: F401
        except ImportError as exc:
            # Catch ImportError, not just ModuleNotFoundError: this is a
            # ``from mlx_audio.stt import load``, which raises a plain ImportError
            # (not a ModuleNotFoundError) when mlx_audio is present but the
            # symbol/submodule is missing (version skew) — that would otherwise
            # escape _cmd_serve and crash-loop as a bare traceback.
            missing = getattr(exc, "name", None) or "mlx_audio"
            raise ModuleNotFoundError(
                f"the 'nemotron' extra is not installed or failed to import "
                f"({missing}) — run: uv sync --extra nemotron --inexact"
            ) from exc

    async def open_stream(self, *, language: str | None = None) -> _NemotronStream:
        return _NemotronStream(language, self._decode_lock, self._thread_lock, self)

    def abort(self) -> None:
        """Synchronous, non-blocking cleanup for a hard process exit (no thread
        joins, no Metal drain): remove the private decode-WAV temp dir.
        ``ignore_errors`` keeps it best-effort -- a leftover dir is harmless
        (0o700, owner-only) and a fresh one is created on the next start.
        ``close()`` calls this after its drain."""
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    async def close(self) -> None:
        # Give any in-flight Nemotron decode a bounded window to finish flushing
        # Metal work before the process exits. The SIGTERM-mid-decode Metal
        # command-buffer assertion class is assumed-by-analogy for mlx-audio
        # (observed with MLX Whisper / parakeet; plausible but not verified for
        # this package) — the drain is a harmless no-op if it never reaches
        # mlx-audio. Same bounded drain as ``ParakeetBackend.close()``.
        await self._drain_inflight("nemotron", logger)
        self.abort()


def prefetch_specs(model: str | None) -> list[SnapshotSpec]:
    """Snapshots ``python -m stt_server prefetch --backend nemotron`` fetches."""
    return [
        SnapshotSpec(
            model or DEFAULT_NEMOTRON_MODEL,
            revision=pinned_revision(model or DEFAULT_NEMOTRON_MODEL),
            allow_patterns=_MLX_AUDIO_ALLOW_PATTERNS,
            required=("config.json", "*.safetensors"),
        )
    ]
