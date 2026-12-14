"""MLX Whisper backend for Apple Silicon.

V1 is commit-oriented: we accumulate PCM16LE audio until ``end()`` is called,
then run a single decode and emit one ``delta`` plus one ``completed`` event.
True streaming partials are deferred to future backends.

Language handling follows the shared contract in ``backends/_language.py``:
``None``/blank/``"auto"`` become ``None`` (Whisper's own auto-detect), and any
other value is matched against mlx-whisper's codes and names
(``WHISPER_LANGUAGE_SET``) before it reaches ``transcribe``.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from stt_server.env import env_bool_first, env_float_first
from stt_server.text_quality import dominant_unigram_ratio, is_degenerate

from ..snapshot import ConfigObject, FirstExisting, SnapshotSpec
from . import DEFAULT_MLX_MODEL, pinned_revision
from ._language import LanguageSet, resolve_language
from ._mlx_loader import resolve_checked
from ._thread_util import BufferedDecodeStream, DecodeGuardMixin
from ._whisper_languages import WHISPER_LANGUAGE_EXTRA_NAMES, WHISPER_LANGUAGES

logger = logging.getLogger("stt_server.backends.mlx")


# Whisper hallucination-suppression knobs. Defaults match OpenAI's reference
# Whisper EXCEPT condition_on_previous_text, which we disable: feeding the
# previous chunk's emitted text back as a decoder prompt creates a
# self-amplifying loop on hallucinated tokens (e.g. "subscription" walls
# from YouTube outro training data).
#
# Resolved at call time (not import time) so tests can monkeypatch env vars.
_BOOL_DEFAULT_CONDITION = False
_FLOAT_DEFAULT_COMPRESSION = 2.4
_FLOAT_DEFAULT_LOGPROB = -1.0
_FLOAT_DEFAULT_NO_SPEECH = 0.6


#: mlx-whisper's codes, with its language names as aliases (``english`` -> ``en``).
#: Region tags cut to the primary subtag (``en-US`` -> ``en``): Whisper has one
#: token per language.
WHISPER_LANGUAGE_SET = LanguageSet(
    "mlx",
    frozenset(WHISPER_LANGUAGES),
    aliases={
        **{name: code for code, name in WHISPER_LANGUAGES.items()},
        **WHISPER_LANGUAGE_EXTRA_NAMES,
    },
    cut_region=True,
)


def _normalize_language(language: str | None) -> str | None:
    """``None`` (Whisper's own auto-detect) or one of mlx-whisper's codes.

    The shared contract (``_language``): blank and ``"auto"`` mean detect, which
    Whisper asks for with ``language=None`` (it has no ``"auto"`` token and would
    raise on one). Anything else must match mlx-whisper's set, else
    ``UnsupportedLanguageError``.
    """
    return resolve_language(language, WHISPER_LANGUAGE_SET)


#: ``fp16`` passed to ``transcribe``; the model is loaded in the dtype it picks.
_FP16 = True


class _MLXStream(BufferedDecodeStream):
    thread_name = "mlx-decode"

    # ``_load`` resolves the snapshot (the first decode may download it) and
    # loads the model into ``mlx_whisper``'s cache, so a cancel during either
    # skips the decode: the audio is copied and converted only afterwards.
    # ``mlx_whisper``'s loader (``load_models.load_model``) evaluates the
    # parameters, so nothing stays bound to the loading thread.
    def _load(self) -> tuple[str, str | None]:
        # The language is resolved first, so an unsupported one costs no load.
        language = _normalize_language(self._language)
        return self._backend._load_model(), language

    def _decode(self, loaded: tuple[str, str | None], pcm: bytes) -> str:
        import mlx_whisper  # type: ignore

        model_path, language = loaded

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""
        # mlx_whisper.transcribe resamples internally using its own constant;
        # audio must already be at AUDIO_SAMPLE_RATE_HZ (16 kHz), which the
        # protocol enforces on the wire. Do not pass sample_rate — it's not a
        # valid DecodingOptions kwarg. Resolve suppression knobs at call time so
        # tests / operators can monkeypatch env vars without re-importing the
        # module. Canonical PIPECAT_STT_* name wins; the legacy KODA_STT_* name
        # is still honoured as a deprecated alias.
        condition_on_previous_text = env_bool_first(
            "PIPECAT_STT_WHISPER_CONDITION_ON_PREVIOUS_TEXT",
            "KODA_STT_WHISPER_CONDITION_ON_PREVIOUS_TEXT",
            default=_BOOL_DEFAULT_CONDITION,
        )
        compression_ratio_threshold = env_float_first(
            "PIPECAT_STT_WHISPER_COMPRESSION_RATIO_THRESHOLD",
            "KODA_STT_WHISPER_COMPRESSION_RATIO_THRESHOLD",
            default=_FLOAT_DEFAULT_COMPRESSION,
        )
        logprob_threshold = env_float_first(
            "PIPECAT_STT_WHISPER_LOGPROB_THRESHOLD",
            "KODA_STT_WHISPER_LOGPROB_THRESHOLD",
            default=_FLOAT_DEFAULT_LOGPROB,
        )
        no_speech_threshold = env_float_first(
            "PIPECAT_STT_WHISPER_NO_SPEECH_THRESHOLD",
            "KODA_STT_WHISPER_NO_SPEECH_THRESHOLD",
            default=_FLOAT_DEFAULT_NO_SPEECH,
        )
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=model_path,
            language=language,
            fp16=_FP16,
            verbose=False,
            condition_on_previous_text=condition_on_previous_text,
            compression_ratio_threshold=compression_ratio_threshold,
            logprob_threshold=logprob_threshold,
            no_speech_threshold=no_speech_threshold,
        )
        return _filter_degenerate(result)


def _filter_degenerate(result: dict) -> str:
    """The transcript of ``result`` with degenerate (one-token wall) output dropped."""
    # Post-decode degenerate-output filter. Whisper occasionally
    # emits a single segment that is one token repeated dozens of
    # times (e.g. "subscription subscription ...") even with the
    # decode-time suppression knobs in place. We catch those at the
    # segment level and replace the text with empty so the rest of
    # the pipeline treats the segment as silence.
    segments = result.get("segments") or []
    if segments:
        kept: list[str] = []
        for seg in segments:
            seg_text = seg.get("text") or ""
            if seg_text and is_degenerate(seg_text):
                ratio, token, total = dominant_unigram_ratio(seg_text)
                logger.warning(
                    "mlx_whisper.degenerate_dropped tokens=%d dominant=%r ratio=%.2f",
                    total,
                    token,
                    ratio,
                )
                continue
            kept.append(seg_text)
        # Build the on-wire return value AND the safety-net check
        # text from the same ``kept`` list, side-by-side, so a future
        # refactor of the segment loop cannot let them diverge.
        #
        # ``joined_kept`` is the on-wire return value — unmodified
        # ``"".join(kept)`` so downstream readers see exactly what
        # mlx_whisper produced (segments carry a leading space).
        #
        # ``check_text`` is a whitespace-normalised view used only
        # by the post-join safety net below. Whisper sometimes splits
        # a wall into multiple short segments (5-8 tokens each),
        # each below MIN_TOKENS and individually passing the per-
        # segment check; re-running ``is_degenerate`` on the joined
        # survivors catches the reconstructed wall. Normalised
        # separately so the safety net is robust if a future backend
        # ships space-trimmed segments.
        joined_kept = "".join(kept).strip()
        check_text = " ".join(s.strip() for s in kept if s.strip()).strip()
        if check_text and is_degenerate(check_text):
            ratio, token, total = dominant_unigram_ratio(check_text)
            logger.warning(
                "mlx_whisper.degenerate_dropped post-join tokens=%d dominant=%r ratio=%.2f",
                total,
                token,
                ratio,
            )
            return ""
        return joined_kept
    # Fallback: backend returned no segments (older mlx_whisper, or
    # no-speech path). Apply the filter to the joined text directly
    # so a wholly-degenerate decode is still suppressed.
    joined = result.get("text") or ""
    if joined and is_degenerate(joined):
        ratio, token, total = dominant_unigram_ratio(joined)
        logger.warning(
            "mlx_whisper.degenerate_dropped tokens=%d dominant=%r ratio=%.2f",
            total,
            token,
            ratio,
        )
        return ""
    return joined.strip()


class MLXWhisperBackend(DecodeGuardMixin):
    backend_name = "mlx"

    def __init__(self, *, model: str = DEFAULT_MLX_MODEL) -> None:
        self._model = model
        # Public identity for the server.hello / server.status `backend` field.
        self.model = model
        self._resolved_path: str | None = None
        self._resolve_lock = threading.Lock()
        # Decode-lock pair + in-flight counter (see ``DecodeGuardMixin``).
        # The counter is incremented BEFORE the decode thread is spawned (in
        # the coroutine's event-loop context) and decremented by the stream in
        # a finally block, so ``close()`` cannot return in the window between
        # ``Thread.start()`` and the thread reaching ``_thread_lock`` -- the
        # exact Metal-assertion window the bound exists to close.
        self._init_decode_guards()

    def _model_path(self) -> str:
        """The directory ``mlx_whisper`` is told to load, resolved once with the
        rule ``prefetch`` uses (``_mlx_loader.resolve_checked``): a local model
        as itself, any other id as its Hub snapshot (the whole repo, as
        ``mlx_whisper`` itself downloads; a pinned default at its pin), and
        checked against ``prefetch_specs``' ``required``. Called on the decode
        thread."""
        with self._resolve_lock:
            if self._resolved_path is None:
                (spec,) = prefetch_specs(self._model)
                self._resolved_path = str(resolve_checked(spec, backend=self.backend_name))
            return self._resolved_path

    def _load_model(self) -> str:
        """Resolve the snapshot and load the model into ``mlx_whisper``'s own
        cache (``ModelHolder``, keyed on path), which ``transcribe`` then reuses.
        Loading here, not inside ``transcribe``, puts the load before the audio
        copy and the cancellation check. Called on the decode thread."""
        path = self._model_path()
        import mlx.core as mx  # type: ignore
        from mlx_whisper.transcribe import ModelHolder  # type: ignore

        ModelHolder.get_model(path, mx.float16 if _FP16 else mx.float32)
        return path

    async def start(self) -> None:
        # Eager import; fail fast if the extra isn't installed. Re-raise a
        # missing module as an actionable message (a bare ModuleNotFoundError is
        # otherwise a cryptic LaunchAgent crash-loop); _cmd_serve turns this into
        # ``stt_server: <msg>`` + exit 1, and ``just stt-install whisper``
        # self-heals it via _ensure-extra.
        try:
            import mlx_whisper  # type: ignore # noqa: F401
        except ImportError as exc:
            # ImportError (not just ModuleNotFoundError) so a present-but-broken
            # mlx_whisper (e.g. its own transitive import fails) also surfaces as
            # an actionable message rather than escaping _cmd_serve as a traceback.
            missing = getattr(exc, "name", None) or "mlx_whisper"
            raise ModuleNotFoundError(
                f"the 'mlx' extra is not installed or failed to import "
                f"({missing}) — run: uv sync --extra mlx --inexact"
            ) from exc

    async def open_stream(self, *, language: str | None = None) -> _MLXStream:
        return _MLXStream(language, self)

    async def close(self) -> None:
        # Give any in-flight MLX decode a bounded window to finish flushing
        # Metal work before the process exits. Without this, SIGTERM during
        # a decode leaves the Metal command buffer mid-commit and the
        # process exit trips `-[IOGPUMetalCommandBuffer validate]: failed
        # assertion 'commit command buffer with uncommitted encoder'` —
        # measured on 2026-04-22.
        #
        # Waits on the in-flight counter reaching zero; the daemon thread
        # itself decrements in a finally block, so there is no race
        # between Thread.start() and the thread's first statement where
        # close() could observe "nothing in flight" and return early.
        await self._drain_inflight("mlx_whisper", logger)


def prefetch_specs(model: str | None) -> list[SnapshotSpec]:
    """Snapshots ``python -m stt_server prefetch --backend mlx`` fetches:
    ``mlx_whisper`` loads with an unfiltered ``snapshot_download``, so the whole
    repo. Complete means the exact files its loader opens: ``config.json``, which
    it parses as an object, and ``weights.safetensors`` whenever that exists,
    else ``weights.npz`` (``load_models.load_model``)."""
    return [
        SnapshotSpec(
            model or DEFAULT_MLX_MODEL,
            revision=pinned_revision(model or DEFAULT_MLX_MODEL),
            required=(ConfigObject(), FirstExisting(("weights.safetensors", "weights.npz"))),
        )
    ]
