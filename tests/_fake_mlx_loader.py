"""Test double for the snapshot side of ``stt_server.backends._mlx_loader``.

``resolve_checked`` resolves a Hub snapshot through ``_mlx_loader._snapshot_download``
and materialises parameters with ``mlx.core.eval``. ``install`` replaces the first
with a recorder returning a complete local snapshot and stubs ``mlx.core`` (CI
may have no MLX), so backend tests exercise the real completeness check and the
real load path without the network.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

#: A complete snapshot for both ``mlx-audio`` backends (``COHERE_REQUIRED`` is
#: the superset).
COMPLETE_FILES = ("config.json", "model.safetensors", "tokenizer.json")
#: A ``config.json`` every Hub backend accepts: a JSON object (``ConfigObject``)
#: of Cohere's architecture (``COHERE_CONFIG``), which no other backend checks.
CONFIG_TEXT = '{"model_type": "cohere_asr_v2"}'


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


def install(monkeypatch, root: Path, files=COMPLETE_FILES) -> SnapshotRecorder:
    from stt_server.backends import _mlx_loader

    root.mkdir(parents=True, exist_ok=True)
    for name in files:
        (root / name).write_text(CONFIG_TEXT if name == "config.json" else "{}")
    rec = SnapshotRecorder(root)

    def snapshot_download(model_id: str, revision: str | None, allow_patterns) -> str:
        rec.downloads.append((model_id, revision))
        rec.patterns.append(allow_patterns)
        if rec.raise_on_download is not None:
            raise rec.raise_on_download
        return str(rec.root)

    monkeypatch.setattr(_mlx_loader, "_snapshot_download", snapshot_download)
    core = types.ModuleType("mlx.core")
    core.eval = rec.evals.append  # type: ignore[attr-defined]
    mlx = types.ModuleType("mlx")
    mlx.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return rec
