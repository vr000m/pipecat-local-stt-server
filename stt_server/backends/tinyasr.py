"""Commit-oriented CPU recognition through TinyASR's official C API."""

from __future__ import annotations

import asyncio
import ctypes
import gzip
import json
import logging
import os
import threading
import weakref
import zlib
from collections.abc import Callable
from pathlib import Path

from ..errors import ConfigError
from ..snapshot import SnapshotSpec, mark_model_invalid, open_regular
from . import (
    DEFAULT_TINYASR_MODEL,
    TINYASR_LIBRARY_ENV,
    model_is_local,
    pinned_revision,
    selected_tinyasr_pack,
)
from ._language import LanguageSet, resolve_language
from ._mlx_loader import resolve_checked
from ._thread_util import BufferedDecodeStream, DecodeGuardMixin, _set_result_safe

logger = logging.getLogger(__name__)

VAD_FILE = "silero_vad.onnx.gz"
ABI_VERSION = 10
_ERROR_BYTES = 512
# The pinned INT4 recognizer and Silero VAD inflate to about 37 MiB and
# 2.1 MiB. Leave headroom for larger compatible packs and VAD exports.
_MAX_RECOGNIZER_BYTES = 256 * 1024**2
_MAX_VAD_BYTES = 16 * 1024**2
_BUNDLED_LIBRARY = Path(__file__).resolve().parents[1] / "_native/tinyasr/libtinyasr.dylib"


def prefetch_specs(model: str | None) -> list[SnapshotSpec]:
    repo = model or DEFAULT_TINYASR_MODEL
    pack = selected_tinyasr_pack()
    required = (f"{pack}.tzf.gz", VAD_FILE)
    return [
        SnapshotSpec(
            repo,
            revision=pinned_revision(repo),
            required=required,
            allow_patterns=tuple(f"models/{name}" for name in required),
            hub_subdirectory="models",
            pack=pack,
        )
    ]


def _bind(lib: ctypes.CDLL, name: str, args: tuple, result):
    try:
        func = getattr(lib, f"tinyasr_{name}")
    except AttributeError as exc:
        raise ConfigError(f"TinyASR library is missing tinyasr_{name}") from exc
    func.argtypes = args
    func.restype = result
    return func


def _check_dependencies(model: str) -> None:
    try:
        import numpy  # noqa: F401

        if not model_is_local(model, "tinyasr"):
            import huggingface_hub  # noqa: F401
    except ImportError as exc:
        raise ModuleNotFoundError(
            "the 'tinyasr' extra is required: uv sync --extra tinyasr --inexact"
        ) from exc


def _read_asset(path: Path, *, max_bytes: int) -> bytes:
    with open_regular(path) as stored, gzip.open(stored, "rb") as asset:
        data = asset.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"TinyASR asset {path.name} exceeds {max_bytes} decompressed bytes")
    return data


def _load_library() -> ctypes.CDLL:
    configured = os.environ.get(TINYASR_LIBRARY_ENV)
    library = Path(configured).absolute() if configured else _BUNDLED_LIBRARY
    if not configured and not library.is_file():
        raise ConfigError(
            f"TinyASR needs the macOS 15+ arm64 release wheel or {TINYASR_LIBRARY_ENV} "
            "set to an ABI 10 shared library"
        )
    try:
        lib = ctypes.CDLL(str(library))
    except OSError as exc:
        raise ConfigError(f"cannot open the TinyASR shared library {library}: {exc}") from exc
    version = _bind(lib, "version", (), ctypes.c_uint32)()
    if version != ABI_VERSION:
        raise ConfigError(f"TinyASR library ABI {version} is incompatible. Use ABI {ABI_VERSION}.")

    handle, string, size, uint = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    _bind(lib, "load", (string, size, string, size, string, size), handle)
    _bind(lib, "free", (handle,), None)
    _bind(lib, "lang_count", (handle,), uint)
    _bind(lib, "lang", (handle, uint), string)
    _bind(lib, "file_new", (handle, string, uint, string, size), handle)
    _bind(lib, "file_push", (handle, ctypes.POINTER(ctypes.c_float), size), None)
    _bind(lib, "file_finish", (handle,), None)
    _bind(lib, "file_next", (handle,), string)
    _bind(lib, "file_free", (handle,), None)
    return lib


def check_runtime(model: str) -> ctypes.CDLL:
    """Check what ``start()`` needs before it reads the model: the pack setting, the
    native library, which it returns, and the Python packages. An empty ``model`` is
    the default. A missing package raises ``ModuleNotFoundError``.

    The packages come last. ``just _ensure-extra`` repairs a venv that lacks only
    packages, and that replaces a release wheel, so a library that cannot load must
    be refused first.

    Public: a checkout's ``scripts/check_tinyasr_runtime.sh`` calls this in the
    release installed for the agent, which can be another version. Keep the name,
    the argument and that exception stable.
    """
    selected_tinyasr_pack()
    library = _load_library()
    _check_dependencies(model or DEFAULT_TINYASR_MODEL)
    return library


class _NativeModel:
    def __init__(self, lib: ctypes.CDLL, recognizer: bytes, vad: bytes, *, pack: str):
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        self.lib = lib
        self.pack = pack
        self.handle = lib.tinyasr_load(
            recognizer, len(recognizer), vad, len(vad), error, len(error)
        )
        if not self.handle:
            raise ValueError(error.value.decode("utf-8", errors="replace"))
        # Cover construction failures before a startup or decode worker can own the handle.
        self.close = weakref.finalize(self, lib.tinyasr_free, self.handle)
        self.close.atexit = False  # A daemon worker may still be inside the native API at exit.
        try:
            codes = tuple(
                lib.tinyasr_lang(self.handle, i).decode("utf-8")
                for i in range(lib.tinyasr_lang_count(self.handle))
            )
            if not codes:
                raise ValueError("model advertises no languages")
        except (AttributeError, ValueError):
            self.close()
            raise
        self.languages = LanguageSet(
            "tinyasr", frozenset(codes), cut_region=True, prefix_match=True
        )
        self.default_language = "en" if "en" in codes else codes[0]

    def decode(self, pcm: bytes, language: str | None, cancelled: Callable[[], bool]) -> str:
        import numpy as np

        code = resolve_language(language, self.languages) or self.default_language
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        samples /= 32768.0
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        file = self.lib.tinyasr_file_new(self.handle, code.encode("utf-8"), 0, error, len(error))
        if not file:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        try:
            data = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self.lib.tinyasr_file_push(file, data, samples.size)
            self.lib.tinyasr_file_finish(file)
            parts: list[str] = []
            while not cancelled() and (piece := self.lib.tinyasr_file_next(file)):
                for word in json.loads(piece):
                    if parts and not word.get("join"):
                        parts.append(" ")
                    parts.append(word["text"])
            return "".join(parts).strip()
        finally:
            self.lib.tinyasr_file_free(file)


class _TinyASRStream(BufferedDecodeStream):
    thread_name = "tinyasr-decode"

    def _load(self) -> _NativeModel:
        return self._backend._borrow_model()

    def _release(self, loaded: _NativeModel) -> None:
        self._backend._return_model(loaded)

    def _decode(self, loaded: _NativeModel, pcm: bytes) -> str:
        return loaded.decode(pcm, self._language, self._is_cancelled)


class TinyASRBackend(DecodeGuardMixin):
    backend_name = "tinyasr"

    def __init__(self, *, model: str | None = None):
        self.model = model or DEFAULT_TINYASR_MODEL
        self._native: _NativeModel | None = None
        self._decoding_model: _NativeModel | None = None
        self._starting: threading.Event | None = None
        self._model_lock = threading.Lock()
        self._init_decode_guards()

    @property
    def pack(self) -> str | None:
        with self._model_lock:
            return self._native.pack if self._native is not None else None

    def _borrow_model(self) -> _NativeModel:
        # The decode slot allows only one borrower. If abort detaches the model,
        # the borrower frees it after file cleanup and before leaving the slot.
        with self._model_lock:
            model = self._native
            if model is None:
                raise RuntimeError("TinyASR backend is not started")
            self._decoding_model = model
            return model

    def _return_model(self, model: _NativeModel) -> None:
        with self._model_lock:
            self._decoding_model = None
            detached = self._native is not model
        if detached:
            model.close()

    def _load_model(self) -> _NativeModel:
        lib = check_runtime(self.model)
        (spec,) = prefetch_specs(self.model)
        path = resolve_checked(spec, backend=self.backend_name)
        recognizer, vad = spec.required
        try:
            return _NativeModel(
                lib,
                _read_asset(path / recognizer, max_bytes=_MAX_RECOGNIZER_BYTES),
                _read_asset(path / vad, max_bytes=_MAX_VAD_BYTES),
                pack=spec.pack,
            )
        except (EOFError, OSError, ValueError, zlib.error) as exc:
            mark_model_invalid(exc)
            raise

    async def start(self) -> None:
        # Load now, not in the stream's ``_load`` like the other backends. A missing
        # library, wrong ABI or bad pack then fails before the server listens, and
        # ``server.hello`` can name the loaded pack. ``_load`` only borrows the model.
        decided = threading.Event()
        with self._model_lock:
            if self._native is not None:
                return
            if self._starting is not None:
                raise RuntimeError("TinyASR startup is already in progress")
            self._starting = decided

        loop = asyncio.get_running_loop()
        ready: asyncio.Future[_NativeModel] = loop.create_future()
        published = False

        def load() -> None:
            try:
                model = self._load_model()
                try:
                    # A ready future can still lose its waiter to cancellation.
                    loop.call_soon_threadsafe(_set_result_safe, ready, model)
                    decided.wait()
                finally:
                    if not published:
                        model.close()
            finally:
                self._mark_inflight_end()

        def load_finished(worker: asyncio.Future[None]) -> None:
            error = worker.exception()
            if error is not None and not ready.done():
                ready.set_exception(error)

        try:
            worker = self._run_guarded_decode(load, thread_name="tinyasr-load")
            worker.add_done_callback(load_finished)
            model = await ready
            with self._model_lock:
                if decided.is_set():
                    raise RuntimeError("TinyASR startup was aborted")
                self._native = model
                published = True
        finally:
            with self._model_lock:
                self._starting = None
                decided.set()

    async def open_stream(self, *, language: str | None = None) -> _TinyASRStream:
        return _TinyASRStream(language, self)

    def abort(self) -> None:
        def free_detached(model: _NativeModel) -> None:
            try:
                model.close()
            finally:
                self._mark_inflight_end()

        with self._model_lock:
            if self._starting is not None:
                self._starting.set()
            model, self._native = self._native, None
            if model is None or model is self._decoding_model:
                return
            self._mark_inflight_start()
            try:
                threading.Thread(
                    target=free_detached, args=(model,), daemon=True, name="tinyasr-free"
                ).start()
            except BaseException:
                self._native = model
                self._mark_inflight_end()
                raise

    async def close(self) -> None:
        self.abort()
        await self._drain_inflight(self.backend_name, logger)
