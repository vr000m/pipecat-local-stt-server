"""Parakeet (NVIDIA TDT) backend for Apple Silicon via ``parakeet-mlx``.

V1 is commit-oriented: we accumulate PCM16LE audio until ``end()`` is called,
then run a single decode and emit one ``delta`` plus one ``completed`` event.
True streaming partials are deferred — Parakeet runs after smart-turn, so it
always sees a complete utterance.

Mirrors ``stt_server/backends/mlx_whisper.py`` in structure: lazy import of the
optional ``parakeet_mlx`` extra, a backend-scoped asyncio + threading decode
lock pair, an in-flight drain in ``close()`` for SIGTERM-mid-decode crash
isolation, and the same empty-decode contract (``delta`` only on non-empty
text, ``completed`` always).
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
import threading
import wave

from ..protocol import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE_HZ,
    AUDIO_SAMPLE_WIDTH_BYTES,
)
from ..snapshot import SnapshotSpec, download_phase
from . import DEFAULT_PARAKEET_MODEL, pinned_revision
from ._mlx_loader import resolve_checked
from ._thread_util import BufferedDecodeStream, DecodeGuardMixin, materialize_parameters

logger = logging.getLogger("stt_server.backends.parakeet")

# Default model for ``--backend parakeet``: defined once in the backend
# registry (``backends/__init__.py``) and re-exported here.

# Parakeet's native attention window is ~24 s. ``parakeet_mlx``'s decode path
# implements chunk-and-concatenate (token-merge across overlapping chunks) when
# passed ``chunk_duration`` — so we hand it the chunking rather than capping or
# reimplementing the merge. 120 s window / 15 s overlap mirror the package's
# own CLI defaults; no audio is dropped at chunk boundaries. Utterances longer
# than the V1 wire ceiling (MAX_UNCOMMITTED_SECONDS = 300) are rejected by the
# server before they ever reach the backend, so chunking covers the full
# 24-300 s danger zone without truncation.
_CHUNK_DURATION_S = 120.0
_OVERLAP_DURATION_S = 15.0


# The two files ``parakeet_mlx.from_pretrained`` reads; prefetch and the pinned
# snapshot resolution fetch exactly these.
_WEIGHT_FILES = ("config.json", "model.safetensors")


class _ParakeetStream(BufferedDecodeStream):
    # ``language`` is accepted to satisfy the structural protocol but is NOT
    # forwarded to the decoder: Parakeet TDT models are language-pinned by the
    # model id (e.g. the multilingual ``-v3`` checkpoint), and
    # ``parakeet_mlx.transcribe`` exposes no per-call language kwarg. The
    # client-supplied ``language`` is therefore accepted and ignored — the
    # documented behaviour, recorded so the protocol match does not hide a
    # semantic mismatch.
    thread_name = "parakeet-decode"

    def _load(self):
        return self._backend._get_model()

    def _decode(self, model, pcm: bytes) -> str:
        # ``parakeet_mlx``'s ``transcribe()`` takes a file *path* (it runs
        # ``load_audio`` internally) — unlike ``mlx_whisper.transcribe`` it does
        # NOT accept a raw audio array. Materialise the buffered PCM16LE audio as
        # a temp WAV and hand transcribe() the path. The wire protocol pins
        # channels / sample width / rate upstream, so the WAV header is fully
        # determined by the protocol constants. The WAV holds raw utterance audio
        # (PII); it is written inside the backend's private 0o700 temp dir, never
        # the world-listable system temp dir — see ``ParakeetBackend.__init__``.
        fd, wav_path = tempfile.mkstemp(suffix=".wav", dir=self._backend._tmpdir)
        os.close(fd)
        try:
            with wave.open(wav_path, "wb") as wav:
                wav.setnchannels(AUDIO_CHANNELS)
                wav.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
                wav.setframerate(AUDIO_SAMPLE_RATE_HZ)
                wav.writeframes(pcm)
            if self._is_cancelled():
                return ""
            # ``chunk_duration`` hands parakeet-mlx its chunk-and-concatenate
            # path (cross-chunk token merge) so a 24-300 s utterance is chunked,
            # never truncated.
            result = model.transcribe(
                wav_path,
                chunk_duration=_CHUNK_DURATION_S,
                overlap_duration=_OVERLAP_DURATION_S,
            )
        finally:
            with contextlib.suppress(OSError):
                os.unlink(wav_path)
        return (getattr(result, "text", "") or "").strip()


class ParakeetBackend(DecodeGuardMixin):
    """ASR backend backed by NVIDIA Parakeet TDT models via ``parakeet-mlx``."""

    backend_name = "parakeet"

    def __init__(self, *, model: str = DEFAULT_PARAKEET_MODEL) -> None:
        self._model_id = model
        # Public identity for the server.hello / server.status `backend` field.
        self.model = model
        # The loaded parakeet-mlx model. ``None`` until the first decode —
        # ``from_pretrained`` is eager and pulls a ~1.5 GB checkpoint, so it is
        # deferred out of ``start()`` (which only fails fast on a missing
        # extra). Guarded by ``_model_lock`` so two concurrent first decodes
        # load it exactly once.
        self._model = None
        self._model_lock = threading.Lock()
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
        self._tmpdir = tempfile.mkdtemp(prefix="pipecat-stt-parakeet-")

    def _get_model(self):
        """Lazily load the Parakeet model on first decode.

        Called from the decode daemon thread. ``from_pretrained`` is eager and
        downloads a ~1.5 GB checkpoint; deferring it here keeps ``start()``
        cheap. A model-load failure raises here and propagates out of
        ``events()`` / ``end()`` exactly like a per-utterance decode failure —
        the server converts either into the wire ``transcript.failed``.
        """
        with self._model_lock:
            if self._model is None:
                from parakeet_mlx import from_pretrained  # type: ignore

                path = self._model_path()
                # Load only (not the decode): given a directory it fetches
                # nothing, but a bare network error here is still a model
                # download failure, not a backend one.
                with download_phase():
                    model = from_pretrained(path)
                # ``from_pretrained`` leaves some arrays lazy, bound to this
                # thread (see ``materialize_parameters``).
                materialize_parameters(model)
                self._model = model
            return self._model

    def _model_path(self) -> str:
        """The directory ``from_pretrained`` loads, resolved with the rule
        ``prefetch`` uses (``_mlx_loader.resolve_checked``): a local model as
        itself, any other id as its Hub snapshot (the two files
        ``from_pretrained`` reads; a pinned default at its pin, since
        ``from_pretrained`` has no revision argument), checked against
        ``prefetch_specs``' ``required``."""
        (spec,) = prefetch_specs(self._model_id)
        return str(
            resolve_checked(
                self._model_id,
                backend=self.backend_name,
                revision=spec.revision,
                allow_patterns=spec.allow_patterns,
                required=spec.required,
            )
        )

    async def start(self) -> None:
        # ``abort()`` (run by the server when an earlier ``start()`` failed)
        # removes the private temp dir; recreate it so a retried start decodes.
        if not os.path.isdir(self._tmpdir):
            self._tmpdir = tempfile.mkdtemp(prefix="pipecat-stt-parakeet-")
        # Eager import; fail fast if the ``parakeet`` extra is not
        # installed. The model itself is NOT loaded here — see ``_get_model``.
        # Re-raise a missing module as an actionable message (a bare
        # ModuleNotFoundError is otherwise a cryptic LaunchAgent crash-loop);
        # _cmd_serve turns this into ``stt_server: <msg>`` + exit 1, and
        # ``just stt-install parakeet`` self-heals it via _ensure-extra.
        try:
            import parakeet_mlx  # type: ignore # noqa: F401
        except ImportError as exc:
            # ImportError (not just ModuleNotFoundError) so a present-but-broken
            # parakeet_mlx also surfaces as an actionable message rather than
            # escaping _cmd_serve as a traceback.
            missing = getattr(exc, "name", None) or "parakeet_mlx"
            raise ModuleNotFoundError(
                f"the 'parakeet' extra is not installed or failed to import "
                f"({missing}) — run: uv sync --extra parakeet --inexact"
            ) from exc

    async def open_stream(self, *, language: str | None = None) -> _ParakeetStream:
        return _ParakeetStream(language, self)

    def abort(self) -> None:
        """Synchronous, non-blocking cleanup for a hard process exit (no thread
        joins, no Metal drain): remove the private decode-WAV temp dir.
        ``ignore_errors`` keeps it best-effort -- a leftover dir is harmless
        (0o700, owner-only) and a fresh one is created on the next start.
        ``close()`` calls this after its drain."""
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    async def close(self) -> None:
        # Give any in-flight Parakeet decode a bounded window to finish
        # flushing Metal work before the process exits. Without this, SIGTERM
        # during a decode can leave a Metal command buffer mid-commit and trip
        # ``-[IOGPUMetalCommandBuffer validate]`` at process exit. Same crash
        # class and same drain as ``MLXWhisperBackend.close()``.
        await self._drain_inflight("parakeet", logger)
        self.abort()


def prefetch_specs(model: str | None) -> list[SnapshotSpec]:
    """Snapshots ``python -m stt_server prefetch --backend parakeet`` fetches:
    the two files ``parakeet_mlx.from_pretrained`` downloads."""
    repo = model or DEFAULT_PARAKEET_MODEL
    return [
        SnapshotSpec(
            repo,
            revision=pinned_revision(repo),
            allow_patterns=_WEIGHT_FILES,
            required=_WEIGHT_FILES,
        )
    ]
