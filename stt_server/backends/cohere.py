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

import logging
import re
import threading

from ..env import env_first
from ..protocol import AUDIO_SAMPLE_RATE_HZ
from ..snapshot import ConfigIn, NotPhonon, SafetensorsWeights, SnapshotSpec, UsableIfPresent
from . import DEFAULT_COHERE_MODEL, normalize_cohere_transcript_mode, pinned_revision
from ._mlx_audio import (
    ALLOW_PATTERNS,
    COHERE_MIN_MLX_AUDIO,
    cohere_floor_met,
    installed_version,
)
from ._mlx_loader import load_checked
from ._thread_util import BufferedDecodeStream, DecodeGuardMixin

logger = logging.getLogger("stt_server.backends.cohere")

#: Cohere's own loader (``cohere_asr_v2.load_source_weights``) reads only
#: ``model*.safetensors``, which leaves out the calibration-only
#: ``fp8_scales.safetensors`` both pinned checkpoints ship, and never ``*.npz``.
COHERE_WEIGHTS = SafetensorsWeights(pattern="model*.safetensors")
#: The ``config.json`` ``model_type`` this backend serves -> the mlx-audio
#: package that implements it (``load_checked`` loads exactly that class).
COHERE_ARCHITECTURES = {"cohere_asr_v2": "cohere_asr_v2"}
#: ``mlx_audio.stt.load`` picks the architecture from ``config.json``, so a
#: checkpoint of another one (Qwen3-ASR, say) with these file names would load
#: and serve as "cohere" while ignoring ``transcript_mode``. Both pinned
#: checkpoints carry this ``model_type``.
COHERE_CONFIG = ConfigIn("model_type", tuple(COHERE_ARCHITECTURES))
#: Opened during load only when present: ``post_load_hook`` reads
#: ``processor_config.json`` (both pinned checkpoints ship it), and mlx-audio's
#: ``prepare_modelopt_weights`` reads an ``hf_quant_config.json`` sidecar. Both
#: are parsed and then indexed (``.get``), so a present one must be a JSON
#: object, and ``processor_config.json``'s ``feature_extractor`` too.
COHERE_OPTIONAL = UsableIfPresent(
    ("processor_config.json", "hf_quant_config.json"),
    json_objects=("processor_config.json", "hf_quant_config.json"),
    nested_objects=(("processor_config.json", "feature_extractor"),),
)
# What must be on disk before the model loads (checked by both ``prefetch`` and
# ``_get_model``): a Cohere config, the weights its loader reads
# (``model*.safetensors``, every shard when sharded), ``tokenizer.json``, usable
# optional files, and nothing that makes mlx-audio load it as Phonon instead.
COHERE_REQUIRED = (COHERE_CONFIG, COHERE_WEIGHTS, "tokenizer.json", COHERE_OPTIONAL, NotPhonon())

# The 14 languages Transcribe 2 was trained on (model card).
SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)

# A primary subtag short and plain enough to quote in a logged error message.
_SAFE_SUBTAG = re.compile(r"[a-z-]{1,8}")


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
        # The server logs this message, and ``language`` is whatever the client
        # sent (up to the message size limit, control characters included): quote
        # only a short, plain primary subtag, never the raw value.
        shown = f" {primary!r}" if _SAFE_SUBTAG.fullmatch(primary) else ""
        raise ValueError(
            f"cohere: unsupported language{shown} (supported: {sorted(SUPPORTED_LANGUAGES)})"
        )
    return primary


class _CohereStream(BufferedDecodeStream):
    thread_name = "cohere-decode"

    def _load(self) -> tuple[object, str]:
        # Validated on the decode thread so a bad code fails this decode, not
        # ``open_stream`` (same marshalling path as any decode error), and before
        # the lazy load so it costs no load.
        language = _normalize_language(self._language)
        return self._backend._get_model(), language

    def _decode(self, loaded: tuple[object, str], pcm: bytes) -> str:
        model, language = loaded
        import numpy as np  # type: ignore

        # PCM16LE mono 16 kHz (pinned by the wire protocol) -> float32 [-1, 1).
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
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
            transcript_mode = env_first("PIPECAT_STT_COHERE_TRANSCRIPT_MODE")
        # ``ConfigError`` on anything else: reported as configuration by the CLI.
        self._transcript_mode = normalize_cohere_transcript_mode(transcript_mode)
        self._model_id = model
        self.model = model  # identity for the server.hello / server.status field
        self._model = None  # loaded on first decode, under ``_model_lock``
        self._model_lock = threading.Lock()
        self._init_decode_guards()

    def _get_model(self):
        """Lazily load the model on first decode (decode daemon thread), from a
        snapshot that passed the completeness check (``load_checked``)."""
        with self._model_lock:
            if self._model is None:
                (spec,) = prefetch_specs(self._model_id)
                self._model = load_checked(
                    spec, backend=self.backend_name, architectures=COHERE_ARCHITECTURES
                )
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
        return _CohereStream(language, self)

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
            required=COHERE_REQUIRED,
        )
    ]
