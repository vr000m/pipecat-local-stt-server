"""Kyutai streaming STT backend for Apple Silicon via ``moshi_mlx``.

Kyutai's delayed-streams models (``kyutai/stt-1b-en_fr-mlx``: English and
French, CC-BY-4.0) run frame by frame: 24 kHz audio is encoded by the Mimi codec
into 80 ms frames, and the language model emits a text token per frame about
0.5 s behind the audio. V1 of this server is commit-oriented, so on ``end()``
the whole buffered utterance is resampled, padded as the model's ``stt_config``
asks (leading silence; trailing silence to flush the text delay), run through
Mimi + the LM, and returned as one ``delta`` plus one ``completed`` (the same
contract as the other backends). The LM's KV cache is a rotating window, so an
utterance can be any length. ``kyutai/stt-2.6b-en-mlx`` (English, larger and
slower; 1 s prefix, 2.5 s delay) loads the same way via ``--model``. The
reference loop is Kyutai's ``delayed-streams-modeling/scripts/stt_from_file_mlx.py``.

Mirrors ``parakeet.py`` in structure: a lazy import of the optional ``kyutai``
extra, a backend-scoped asyncio + threading decode-lock pair, daemon-thread
decodes, and an in-flight drain in ``close()`` (Metal work must not be torn
down mid-commit at SIGTERM).

``moshi_mlx`` pins ``mlx<0.27`` and ``huggingface-hub<0.29``, which conflict
with the other MLX extras, so ``kyutai`` is declared as a conflicting extra in
``pyproject.toml``: install it in its own environment.
"""

from __future__ import annotations

import logging
import threading

from .. import _hub
from ..snapshot import (
    SnapshotSpec,
    check_plain_filenames,
    download_phase,
    mark_model_invalid,
    read_json_object,
)
from . import DEFAULT_KYUTAI_MODEL, local_paths_refused, model_is_local, pinned_revision
from ._thread_util import BufferedDecodeStream, DecodeGuardMixin, materialize_parameters

logger = logging.getLogger("stt_server.backends.kyutai")

# ``DEFAULT_KYUTAI_MODEL`` is defined once in the backend registry
# (``backends/__init__.py``) and re-exported here.

# Model frame: 80 ms at Mimi's 24 kHz.
_MODEL_RATE_HZ = 24_000
_FRAME_SAMPLES = 1920
# Trailing silence flushes the text the model emits ``audio_delay_seconds`` behind
# the audio: that delay plus a second, and never less than the reference's 2 s.
_MIN_FLUSH_SECONDS = 2.0
# Text tokens that carry no text (padding / end of word markers).
_SKIP_TOKENS = (0, 3)


def resample_16k_to_24k(audio):
    """Polyphase 2:3 resample of a float32 array: zero-stuff x3, windowed-sinc
    low-pass at the source Nyquist, keep every second sample."""
    import numpy as np

    if audio.size == 0:
        return audio.astype(np.float32)
    up = np.zeros(audio.size * 3, dtype=np.float32)
    up[::3] = audio
    n = np.arange(-48, 49, dtype=np.float64)
    fc = 8000 / 48000  # 8 kHz source Nyquist at the 48 kHz intermediate rate
    taps = 2 * fc * np.sinc(2 * fc * n) * np.hamming(n.size) * 3
    return np.convolve(up, taps.astype(np.float32), mode="same")[::2]


class _KyutaiStream(BufferedDecodeStream):
    # ``language`` is accepted for the protocol and ignored: the model
    # transcribes English and French without a language prompt.
    thread_name = "kyutai-decode"

    def _load(self) -> dict:
        return self._backend._get_model()

    def _decode(self, loaded: dict, pcm: bytes) -> str:
        # The stream's cancellation event is checked once per model frame, so a
        # cancel stops an in-flight decode at the next frame and releases the
        # slot for the next client instead of running to the end.
        return self._backend._transcribe(pcm, cancel=self._cancel_event, model=loaded)


class KyutaiBackend(DecodeGuardMixin):
    """ASR backend backed by Kyutai's streaming STT models via ``moshi_mlx``."""

    backend_name = "kyutai"

    def __init__(self, *, model: str = DEFAULT_KYUTAI_MODEL) -> None:
        # The loader fetches by Hub id only (``_hub.file_download``): refuse a local
        # path here exactly as ``prefetch`` does, rather than sending it to the Hub.
        if model_is_local(model, self.backend_name):
            raise local_paths_refused(self.backend_name)
        (spec,) = prefetch_specs(model)
        self._model_id = spec.repo_id
        self._revision = spec.revision
        self.model = model
        # Loaded on the first decode (a ~2.4 GB checkpoint), like parakeet.
        self._loaded: dict | None = None
        self._model_lock = threading.Lock()
        # Decode-lock pair + in-flight counter (see ``DecodeGuardMixin``): the
        # lock pair is shared across every stream so concurrent sessions truly
        # serialize on the MLX/Metal side, and the in-flight counter backs the
        # bounded ``close()`` drain.
        self._init_decode_guards()

    def _get_model(self) -> dict:
        """Load config, Mimi, the LM and the tokenizer once (decode thread)."""
        with self._model_lock:
            if self._loaded is not None:
                return self._loaded
            import mlx.core as mx  # type: ignore
            import sentencepiece  # type: ignore
            from mlx import nn  # type: ignore
            from moshi_mlx import models, utils  # type: ignore

            with download_phase():
                config_path = _hub.file_download(
                    self._model_id, "config.json", revision=self._revision
                )
            # A fetched config that does not parse or name its files is an
            # unusable snapshot (``ModelInvalidError``), as in prefetch: neither
            # a download failure nor a bad endpoint (a bare ValueError).
            try:
                raw = read_json_object(config_path)
                if raw is None:
                    raise ValueError("kyutai config.json is missing, unusable or not a JSON object")
                # The same validated names prefetch fetches (``weight_files``).
                _config, mimi_name, moshi_name, tokenizer_name = weight_files(raw)
            except Exception as exc:
                mark_model_invalid(exc)
                raise
            with download_phase():
                mimi_weights = _hub.file_download(
                    self._model_id, mimi_name, revision=self._revision
                )
                lm_weights = _hub.file_download(self._model_id, moshi_name, revision=self._revision)
                tokenizer = _hub.file_download(
                    self._model_id, tokenizer_name, revision=self._revision
                )

            lm = models.Lm(models.LmConfig.from_config_dict(raw))
            lm.set_dtype(mx.bfloat16)
            if lm_weights.endswith(".q4.safetensors"):
                nn.quantize(lm, bits=4, group_size=32)
            elif lm_weights.endswith(".q8.safetensors"):
                nn.quantize(lm, bits=8, group_size=64)
            lm.load_weights(lm_weights, strict=True)
            mimi = models.mimi.Mimi(models.mimi_202407(32))
            mimi.load_pytorch_weights(str(mimi_weights), strict=True)
            # Nothing may stay bound to this thread (see ``materialize_parameters``).
            materialize_parameters(lm)
            materialize_parameters(mimi)
            lm.warmup()
            stt = raw.get("stt_config") or {}
            delay = float(stt.get("audio_delay_seconds", 0.5))
            self._loaded = {
                "prefix_samples": int(
                    float(stt.get("audio_silence_prefix_seconds", 0.0)) * _MODEL_RATE_HZ
                ),
                "flush_samples": int(max(_MIN_FLUSH_SECONDS, delay + 1.0) * _MODEL_RATE_HZ),
                "mx": mx,
                "models": models,
                "utils": utils,
                "lm": lm,
                "mimi": mimi,
                "tokenizer": sentencepiece.SentencePieceProcessor(tokenizer),  # type: ignore
            }
            logger.info("kyutai: loaded %s", self._model_id)
            return self._loaded

    def _transcribe(
        self, pcm16: bytes, cancel: threading.Event | None = None, model: dict | None = None
    ) -> str:
        """One utterance of pcm16 LE at 16 kHz -> text. Caller holds the thread lock.

        ``model`` is ``_get_model()``'s result; the stream passes the one its
        ``_load`` hook loaded before the audio was copied, and a direct caller
        (the live tests) may omit it. ``cancel`` is checked once per 80 ms frame;
        when set the loop returns ``""`` (the stream is cancelled, so the result
        is discarded) and the next decode resets the Mimi / LM state itself."""
        import numpy as np

        m = self._get_model() if model is None else model
        mx, models, utils = m["mx"], m["models"], m["utils"]
        audio = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        audio = np.concatenate(
            [
                np.zeros(m["prefix_samples"], dtype=np.float32),
                resample_16k_to_24k(audio),
                np.zeros(m["flush_samples"], dtype=np.float32),
            ]
        )
        frames = audio.size // _FRAME_SAMPLES
        x = mx.array(audio[None, : frames * _FRAME_SAMPLES])
        # Fresh streaming state per utterance: Mimi's encoder state and the LM's
        # KV cache (``LmGen`` does not reset it).
        m["mimi"].reset_all()
        for cache in m["lm"].transformer_cache:
            cache.reset()
        gen = models.LmGen(
            model=m["lm"],
            max_steps=frames + 8,
            text_sampler=utils.Sampler(top_k=25, temp=0),
            audio_sampler=utils.Sampler(top_k=250, temp=0.8),
            check=False,
        )
        pieces: list[str] = []
        for start in range(0, frames * _FRAME_SAMPLES, _FRAME_SAMPLES):
            if cancel is not None and cancel.is_set():
                return ""
            tokens = (
                m["mimi"].encode_step(x[:, None, start : start + _FRAME_SAMPLES]).transpose(0, 2, 1)
            )
            token = gen.step(tokens[0])[0].item()
            if token not in _SKIP_TOKENS:
                pieces.append(m["tokenizer"].id_to_piece(token).replace("▁", " "))
        return "".join(pieces).strip()

    async def start(self) -> None:
        # Fail fast if the extra is missing; the model loads on the first decode.
        try:
            import moshi_mlx  # type: ignore # noqa: F401
            import sentencepiece  # type: ignore # noqa: F401
        except ImportError as exc:
            missing = getattr(exc, "name", None) or "moshi_mlx"
            raise ModuleNotFoundError(
                f"the 'kyutai' extra is not installed or failed to import "
                f"({missing}) — run: uv sync --extra kyutai --inexact"
            ) from exc

    async def open_stream(self, *, language: str | None = None) -> _KyutaiStream:
        return _KyutaiStream(language, self)

    async def close(self) -> None:
        await self._drain_inflight("kyutai", logger)


def weight_files(config: dict) -> tuple[str, ...]:
    """The files ``_get_model`` loads, named by the repo's own ``config.json``.

    Mirrors ``_get_model`` exactly (``moshi_name`` defaults to
    ``model.safetensors`` and may be a ``.q4``/``.q8`` variant), so prefetch and
    the completeness check follow quantized repos instead of assuming one name.

    The names are untrusted remote input used as Hub filenames and as prefetch
    ``allow_patterns``/``fnmatch`` patterns, so each must be a literal plain
    filename (``ValueError`` otherwise: no ``/``, ``..`` or glob characters).
    """
    if not isinstance(config, dict):
        raise ValueError("kyutai config.json is not a JSON object")
    for key in ("mimi_name", "tokenizer_name"):
        if key not in config:
            raise KeyError(f"config.json has no {key!r}")
    return check_plain_filenames(
        (
            "config.json",
            config["mimi_name"],
            config.get("moshi_name", "model.safetensors"),
            config["tokenizer_name"],
        ),
        source="kyutai config.json",
    )


def prefetch_specs(model: str | None) -> list[SnapshotSpec]:
    """Snapshots ``python -m stt_server prefetch --backend kyutai`` fetches: the
    config, Mimi and LM weights and the tokenizer that ``_get_model`` loads. The
    weight filenames come from ``config.json`` (see ``weight_files``)."""
    return [
        SnapshotSpec(
            model or DEFAULT_KYUTAI_MODEL,
            revision=pinned_revision(model or DEFAULT_KYUTAI_MODEL),
            allow_patterns=("config.json",),
            required=("config.json",),
            resolve=weight_files,
        )
    ]
