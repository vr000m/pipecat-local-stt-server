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

Language follows the shared contract (``backends/_language.py``): ``None``,
blank and ``"auto"`` select ``DEFAULT_NEMOTRON_LANGUAGE`` (``"auto"``, the model's
own language identification; ``""`` when the checkpoint has no such key). Any
other value is matched against the keys of the loaded model's
``prompt_dictionary`` (:func:`nemotron_language_set`) with no region cut, since
``en-GB`` and ``en-US`` are different prompts and ``ja-JP`` and ``ja-JA`` both
exist, but with a unique ``<code>-`` prefix match (``af`` -> ``af-ZA``), as
mlx-audio itself does. The resolved key reaches ``generate()``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
import threading
import time
import wave
from dataclasses import replace

from ..protocol import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE_HZ,
    AUDIO_SAMPLE_WIDTH_BYTES,
)
from ..snapshot import (
    ConfigIn,
    NotPhonon,
    RequiredIfConfig,
    SafetensorsWeights,
    SnapshotSpec,
    UsableIfPresent,
)
from . import DEFAULT_NEMOTRON_MODEL, pinned_revision
from . import _nemotron_oneshot as _oneshot
from ._language import LanguageSet, UnsupportedLanguageError, match_language, normalize_language
from ._mlx_audio import ALLOW_PATTERNS as _MLX_AUDIO_ALLOW_PATTERNS
from ._mlx_loader import load_checked
from ._thread_util import BufferedDecodeStream, DecodeGuardMixin

logger = logging.getLogger("stt_server.backends.nemotron")

#: The weights ``mlx_audio``'s generic loader (``utils.load_weights``) reads:
#: every top-level ``*.safetensors``, else every top-level ``*.npz``. No
#: exclusion: that loader reads any ``*.safetensors`` as weights. It globs the
#: directory's path as a string, so the path must hold no glob character.
MLX_AUDIO_WEIGHTS = SafetensorsWeights(npz_fallback=True, globbed_path=True)
#: ``ModelConfig._from_hf`` opens these two files while building the config of
#: the ``nemotron_asr_streaming`` (Hugging Face export) format only; the pinned
#: default is ``nemotron_asr`` and does not ship them.
STREAMING_FILES = RequiredIfConfig(
    "model_type", "nemotron_asr_streaming", ("tokenizer.json", "processor_config.json")
)
#: The ``config.json`` ``model_type`` values this backend serves -> the
#: mlx-audio package that implements them (``stt.load`` maps the streaming
#: format onto ``nemotron_asr``; 0.5.9 is the first release that does,
#: and the extra's floor is 0.6.11). Anything else would load another
#: architecture's code under this backend, which decodes only through
#: ``nemotron_asr``'s ``generate()`` and one-shot encoder.
NEMOTRON_ARCHITECTURES = {"nemotron_asr": "nemotron_asr", "nemotron_asr_streaming": "nemotron_asr"}
#: mlx-audio's ``prepare_modelopt_weights`` reads this sidecar when present, and
#: indexes it (``.get``), so a present one must be a JSON object.
NEMOTRON_OPTIONAL = UsableIfPresent(
    ("hf_quant_config.json",), json_objects=("hf_quant_config.json",)
)


# What must be on disk before the model loads (checked by both ``prefetch`` and
# ``_get_model``): a ``config.json`` object of a Nemotron ``model_type``, and the
# weights. The pinned checkpoint ships one ``model.safetensors``; a ``--model``
# override may be sharded, and then every shard is required, or hold ``*.npz``
# weights, which mlx-audio's loader reads when no safetensors exist.
NEMOTRON_REQUIRED = (
    ConfigIn("model_type", tuple(NEMOTRON_ARCHITECTURES)),
    MLX_AUDIO_WEIGHTS,
    STREAMING_FILES,
    NEMOTRON_OPTIONAL,
    NotPhonon(),
)

# Default model for ``--backend nemotron``: defined once in the backend
# registry (``backends/__init__.py``) and re-exported here.

# Default ``language`` forwarded to ``generate()`` when the client supplies no
# language. ``"auto"`` is a verified accepted prompt key AND the model's own
# default (language identification over 40+ locales). Named so the policy is a
# one-line swap (single source of truth, mirrors ``DEFAULT_NEMOTRON_MODEL``).
DEFAULT_NEMOTRON_LANGUAGE = "auto"

_BYTES_PER_SECOND = AUDIO_SAMPLE_RATE_HZ * AUDIO_SAMPLE_WIDTH_BYTES * AUDIO_CHANNELS


# A model object without ``prompt_kernel`` (a test double) keeps its language set,
# which is the behaviour before the kernel check existed. mlx-audio's own model
# always defines the attribute, ``None`` when ``num_prompts`` is 0.
_MISSING = object()


def nemotron_language_set(model) -> LanguageSet | None:
    """The loaded model's ``prompt_dictionary`` keys as a ``LanguageSet``.

    ``None`` when mlx-audio ignores the language, so there is nothing to match
    against: the model has no prompt dictionary (prompt index 0), or no
    ``prompt_kernel`` (``apply_prompt`` returns the encoding before it resolves
    the language, and a checkpoint with ``prompt.num_prompts == 0`` can still
    carry a dictionary).
    """
    keys = getattr(model, "prompt_dictionary", None)
    if not isinstance(keys, dict) or not keys:
        return None
    if getattr(model, "prompt_kernel", _MISSING) is None:
        return None
    return LanguageSet(
        "nemotron", frozenset(k for k in keys if isinstance(k, str)), prefix_match=True
    )


class _NemotronStream(BufferedDecodeStream):
    thread_name = "nemotron-decode"

    def _load(self):
        model = self._backend._get_model()
        return model, self._backend._resolve_language(self._language)

    def _decode(self, loaded, pcm: bytes) -> str:
        model, lang = loaded
        seconds = len(pcm) / _BYTES_PER_SECOND
        # Timed after the load so a first-decode model load is excluded.
        started = time.perf_counter()
        path = "oneshot"
        text = self._decode_oneshot(model, pcm, lang, seconds)
        if text is None:
            if self._is_cancelled():
                # Nobody will read the result; a second decode would only hold
                # the shared lock and write the audio to disk.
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
        if not _oneshot.ONESHOT_MIN_SECONDS <= seconds <= _oneshot.ONESHOT_MAX_SECONDS:
            # Too short for the mel front end (``generate()`` yields "" quietly) or
            # long enough that one-shot memory is unbounded: ``generate()`` either way.
            return None
        try:
            # ``frombuffer`` needs a whole number of int16 samples.
            return _oneshot.transcribe_oneshot(model, pcm[: len(pcm) & ~1], lang)
        except Exception as exc:  # noqa: BLE001 -- any failure means "use generate()"
            # The type name only: mlx-audio's messages (and so any traceback) can
            # quote the language it was given.
            if not self._is_cancelled():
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
        # The model's ``prompt_dictionary`` keys, built when the model loads
        # (``None`` before, or when the model has none).
        self._language_set: LanguageSet | None = None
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
                # The spec prefetch checks: a pinned default at its commit, any
                # other id at ``main``. ``load_checked`` refuses an incomplete
                # snapshot before any weights load.
                (spec,) = prefetch_specs(self._model_id)
                self._model = load_checked(
                    spec, backend=self.backend_name, architectures=NEMOTRON_ARCHITECTURES
                )
                self._language_set = nemotron_language_set(self._model)
                self._oneshot_enabled = self._probe_oneshot(self._model, self._default_language())
            return self._model

    def _default_language(self) -> str:
        """What to send when the client names no language (after the model loaded).

        The checkpoint's own spelling of ``DEFAULT_NEMOTRON_LANGUAGE`` (a checkpoint
        may key it ``AUTO``): an exact key, else the one key equal ignoring case.
        Never a prefix match, which would turn ``"auto"`` into a regional ``"auto-US"``.
        ``DEFAULT_NEMOTRON_LANGUAGE`` itself when mlx-audio ignores the language.
        Otherwise ``""``: mlx-audio treats it as "no language" and takes the
        checkpoint's own ``default_language`` (``language or self.default_language``),
        where sending ``"auto"`` would be rejected as unsupported.
        """
        lset = self._language_set
        if lset is None:
            return DEFAULT_NEMOTRON_LANGUAGE
        try:
            # The shared ladder with the prefix step off (it would turn "auto" into
            # "auto-US"): an exact key, else the one key equal ignoring case.
            return match_language(DEFAULT_NEMOTRON_LANGUAGE, replace(lset, prefix_match=False))
        except UnsupportedLanguageError:
            return ""

    def _resolve_language(self, language: str | None) -> str:
        """The ``prompt_dictionary`` key for ``language`` (after the model loaded).

        ``None``/blank/``"auto"`` -> :meth:`_default_language`. A model without
        a prompt dictionary takes the trimmed value as is (mlx-audio ignores it).
        """
        lang = normalize_language(language)
        if lang is None:
            return self._default_language()
        if self._language_set is None:
            return lang
        return match_language(lang, self._language_set)

    @staticmethod
    def _probe_oneshot(model, language: str) -> bool:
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
            _oneshot.probe(model, language)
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
        return _NemotronStream(language, self)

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
            required=NEMOTRON_REQUIRED,
        )
    ]
