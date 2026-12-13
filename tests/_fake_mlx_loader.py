"""Test double for the snapshot side of ``stt_server.backends._mlx_loader``.

``resolve_checked`` resolves a Hub snapshot through ``_hub.snapshot_download`` (the
one seam ``prefetch`` uses too) and materialises parameters with ``mlx.core.eval``.
``install`` replaces the first with a recorder returning a complete local snapshot
and stubs ``mlx.core`` (CI may have no MLX), so backend tests exercise the real
completeness check and the real load path without the network.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

#: A complete snapshot for both ``mlx-audio`` backends (``COHERE_REQUIRED`` is
#: the superset).
COMPLETE_FILES = ("config.json", "model.safetensors", "tokenizer.json")
#: A ``config.json`` of each ``mlx-audio`` backend's own architecture (its
#: ``ConfigIn`` entry); ``mlx`` and ``parakeet`` take any JSON object.
CONFIGS = {
    "cohere": '{"model_type": "cohere_asr_v2"}',
    "nemotron": '{"model_type": "nemotron_asr"}',
}
CONFIG_TEXT = CONFIGS["cohere"]


def mlx_audio_class(cls: type, package: str) -> type:
    """``cls`` as if mlx-audio's ``package`` defined it: ``load_checked`` refuses
    a loaded model whose class comes from any other package."""
    cls.__module__ = f"mlx_audio.stt.models.{package}.{package}"
    return cls


def model_for(model_type: str) -> object:
    """A parameterless model of the class mlx-audio would load for ``model_type``."""
    from stt_server.backends.cohere import COHERE_ARCHITECTURES
    from stt_server.backends.nemotron import NEMOTRON_ARCHITECTURES

    package = {**COHERE_ARCHITECTURES, **NEMOTRON_ARCHITECTURES}[model_type]
    cls = mlx_audio_class(type("Model", (), {"parameters": lambda self: {}}), package)
    return cls()


class SnapshotRecorder:
    def __init__(self, root: Path) -> None:
        self.root = root
        #: ``(model_id, revision)`` per Hub resolution.
        self.downloads: list[tuple[str, str | None]] = []
        #: The ``allow_patterns`` of each Hub resolution, in order.
        self.patterns: list[tuple[str, ...] | None] = []
        #: What ``mlx.core.eval`` was given, in order.
        self.evals: list[object] = []
        self.raise_on_download: BaseException | None = None


def install(monkeypatch, root: Path, files=COMPLETE_FILES, config=CONFIG_TEXT) -> SnapshotRecorder:
    from stt_server import _hub

    root.mkdir(parents=True, exist_ok=True)
    for name in files:
        (root / name).write_text(config if name == "config.json" else "{}")
    rec = SnapshotRecorder(root)

    def snapshot_download(spec, *, local_files_only: bool = False) -> str:
        rec.downloads.append((spec.repo_id, spec.revision))
        rec.patterns.append(spec.allow_patterns)
        if rec.raise_on_download is not None:
            raise rec.raise_on_download
        return str(rec.root)

    monkeypatch.setattr(_hub, "snapshot_download", snapshot_download)
    core = types.ModuleType("mlx.core")
    core.eval = rec.evals.append  # type: ignore[attr-defined]
    core.float16 = "float16"  # type: ignore[attr-defined]
    core.float32 = "float32"  # type: ignore[attr-defined]
    mlx = types.ModuleType("mlx")
    mlx.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return rec


class WhisperModelLoads:
    """The ``mlx_whisper.transcribe.ModelHolder`` the Whisper backend fills before
    it calls ``transcribe``: records each ``get_model(path, dtype)`` in ``loads``
    and runs ``on_load()`` (a test's hook for acting mid-load)."""

    def __init__(self) -> None:
        self.loads: list[tuple[str, object]] = []
        self.on_load = lambda: None


def install_whisper_model_holder(monkeypatch) -> WhisperModelLoads:
    rec = WhisperModelLoads()

    class ModelHolder:
        @classmethod
        def get_model(cls, model_path: str, dtype: object) -> object:
            rec.loads.append((model_path, dtype))
            rec.on_load()
            return object()

    module = types.ModuleType("mlx_whisper.transcribe")
    module.ModelHolder = ModelHolder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", module)
    return rec
