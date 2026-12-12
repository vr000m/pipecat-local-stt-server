"""Snapshot completeness, defined once and enforced at serve time.

One predicate (``snapshot.snapshot_complete``) and one local-or-Hub rule
(``snapshot.is_local_model``) serve both ``prefetch`` and the ``mlx-audio``
loader (``_mlx_loader.load_checked``). These tables run every weight layout
through both, for every ``mlx-audio`` backend, and require the same answer:
a snapshot prefetch calls incomplete never reaches ``load``.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from stt_server import backends, supervise
from stt_server.backends import BACKENDS, PINNED_REVISIONS

# The backends that load through ``mlx_audio.stt.load``, and what each
# additionally requires beside its weights.
_MLX_AUDIO_BACKENDS = {"cohere": ("config.json", "tokenizer.json"), "nemotron": ("config.json",)}


def _backend_module(name):
    return backends.import_backend(name).module


_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
_INDEX = "model.safetensors.index.json"


def _index_text(shards=_SHARDS) -> str:
    import json

    return json.dumps({"metadata": {}, "weight_map": {f"w{i}": s for i, s in enumerate(shards)}})


# Weight layouts -> whether the snapshot counts as complete. mlx-audio loads
# every top-level ``*.safetensors`` it finds, non-strictly. With an index, every
# shard it names must be a top-level ``*.safetensors`` on disk (anything else in
# the map, or an unreadable index, is incomplete); with none, any top-level
# ``*.safetensors`` is weights. ``fp8_scales.safetensors`` (in both pinned
# snapshots) never is.
_WEIGHT_LAYOUTS = {
    "single file": ({"model.safetensors": "x"}, True),
    "single file under another name": ({"weights.safetensors": "x"}, True),
    "single file beside fp8_scales": (
        {"model.safetensors": "x", "fp8_scales.safetensors": "x"},
        True,
    ),
    "sharded complete": ({_INDEX: _index_text(), **dict.fromkeys(_SHARDS, "x")}, True),
    "sharded partial": ({_INDEX: _index_text(), _SHARDS[0]: "x"}, False),
    "index, no shards": ({_INDEX: _index_text()}, False),
    "shard without index": ({_SHARDS[0]: "x"}, True),
    "all shards, no index": (dict.fromkeys(_SHARDS, "x"), True),
    "index with single file but its shards missing": (
        {_INDEX: _index_text(), "model.safetensors": "x"},
        False,
    ),
    "index naming no shards": ({_INDEX: _index_text(()), "model.safetensors": "x"}, False),
    "corrupt index": ({_INDEX: "{not json", **dict.fromkeys(_SHARDS, "x")}, False),
    "index not an object": ({_INDEX: "[]", "model.safetensors": "x"}, False),
    "index weight_map not an object": (
        {_INDEX: '{"weight_map": ["model.safetensors"]}', "model.safetensors": "x"},
        False,
    ),
    "index naming config.json": ({_INDEX: _index_text(("config.json",))}, False),
    "index naming itself": ({_INDEX: _index_text((_INDEX,))}, False),
    "index naming fp8_scales": (
        {_INDEX: _index_text(("fp8_scales.safetensors",)), "fp8_scales.safetensors": "x"},
        False,
    ),
    "index naming a glob": (
        {_INDEX: _index_text(("*.safetensors",)), "model.safetensors": "x"},
        False,
    ),
    "index naming a path outside the snapshot": (
        {_INDEX: _index_text(("../model.safetensors",)), "model.safetensors": "x"},
        False,
    ),
    "fp8_scales only": ({"fp8_scales.safetensors": "x"}, False),
    "no weights": ({}, False),
}


def _write(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text)


class _Model:
    def parameters(self):
        return {}


@pytest.fixture
def fake_load(monkeypatch, tmp_path):
    """Fake ``mlx_audio.stt.load`` (recording what it was given) + Hub snapshot."""
    from _fake_mlx_loader import install

    rec = install(monkeypatch, tmp_path / "hub-snapshot", files=())
    rec.loads = []
    stt = types.ModuleType("mlx_audio.stt")
    stt.load = lambda path, **kw: rec.loads.append(path) or _Model()  # type: ignore[attr-defined]
    pkg = types.ModuleType("mlx_audio")
    pkg.stt = stt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    return rec


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
@pytest.mark.parametrize("layout", sorted(_WEIGHT_LAYOUTS))
def test_prefetch_and_serve_agree_on_every_layout(backend, layout, tmp_path, fake_load):
    """Cached iff complete, and the loader loads iff complete: an incomplete
    snapshot fails with ModelInvalidError naming what is missing, before load."""
    from stt_server.backends._mlx_loader import load_checked
    from stt_server.prefetch import check_spec, local_specs_for

    files, complete = _WEIGHT_LAYOUTS[layout]
    snap = tmp_path / "local"
    _write(snap, {"config.json": "{}", "tokenizer.json": "{}", **files})
    (spec,) = local_specs_for(backend, str(snap))
    assert check_spec(spec)["cached"] is complete
    required = _backend_module(backend).prefetch_specs(None)[0].required
    if complete:
        load_checked(str(snap), backend=backend, revision=None, required=required)
        assert fake_load.loads == [snap] and isinstance(fake_load.loads[0], Path)
        assert len(fake_load.evals) == 1, "loaded parameters were not materialised"
    else:
        with pytest.raises(FileNotFoundError, match="safetensors") as exc:
            load_checked(str(snap), backend=backend, revision=None, required=required)
        assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
        assert fake_load.loads == []


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
@pytest.mark.parametrize("drop", ["config.json", "tokenizer.json"])
def test_backend_serve_refuses_a_snapshot_missing_a_required_file(
    backend, drop, tmp_path, fake_load
):
    files = {"config.json": "{}", "tokenizer.json": "{}", "model.safetensors": "x"}
    del files[drop]
    _write(fake_load.root, files)
    required_here = drop in _MLX_AUDIO_BACKENDS[backend]
    b = getattr(_backend_module(backend), BACKENDS[backend].class_name)()
    try:
        if required_here:
            with pytest.raises(FileNotFoundError, match=drop.replace(".", r"\.")) as exc:
                b._get_model()
            assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
            assert fake_load.loads == []
        else:
            b._get_model()
            assert fake_load.loads == [fake_load.root]
    finally:
        getattr(b, "abort", lambda: None)()


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
def test_partial_sharded_default_snapshot_never_loads(backend, fake_load):
    """The pinned default resolved from the Hub cache is checked like a local dir."""
    _write(
        fake_load.root,
        {"config.json": "{}", "tokenizer.json": "{}", _INDEX: _index_text(), _SHARDS[0]: "x"},
    )
    b = getattr(_backend_module(backend), BACKENDS[backend].class_name)()
    try:
        with pytest.raises(FileNotFoundError) as exc:
            b._get_model()
    finally:
        getattr(b, "abort", lambda: None)()
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
    assert fake_load.loads == []
    default = BACKENDS[backend].default_model
    assert fake_load.downloads == [(default, PINNED_REVISIONS[default])]


@pytest.mark.parametrize(
    "model", [m for m in PINNED_REVISIONS if m.startswith(("CohereLabs/", "mlx-community/nemo"))]
)
def test_cwd_directory_named_like_a_pinned_default_never_replaces_it(
    model, tmp_path, monkeypatch, fake_load
):
    """A stray ``./CohereLabs/cohere-transcribe-2.0`` holding garbage is not loaded:
    the pinned id resolves to the Hub snapshot at its pin, in serve and prefetch."""
    backend = next(n for n in _MLX_AUDIO_BACKENDS if model.lower().find(n) != -1)
    cwd = tmp_path / "cwd"
    _write(cwd / model, {"config.json": "garbage", "model.safetensors": "garbage"})
    monkeypatch.chdir(cwd)
    _write(fake_load.root, {"config.json": "{}", "tokenizer.json": "{}", "model.safetensors": "x"})
    b = getattr(_backend_module(backend), BACKENDS[backend].class_name)(model=model)
    try:
        b._get_model()
    finally:
        getattr(b, "abort", lambda: None)()
    assert fake_load.downloads == [(model, PINNED_REVISIONS[model])]
    assert fake_load.loads == [fake_load.root]
    from stt_server.prefetch import is_local_model

    assert is_local_model(model, backend=backend) is False


# Every backend x every model form -> local path or Hub id. A pinned id is always
# a Hub id; an explicit path form is always local; a bare unpinned name that
# exists in the cwd is local only for a backend that takes local paths.
_MODEL_FORMS = {
    "pinned id, same-named dir in cwd": "pinned",
    "unpinned id, same-named dir in cwd": "org/unpinned",
    "unpinned id, no such dir": "org/absent",
    "absolute path": "/abs/path",
    "relative path": "./rel",
    "parent path": "../up",
    "home path": "~/model",
}


@pytest.mark.parametrize("backend", sorted(BACKENDS))
@pytest.mark.parametrize("form", sorted(_MODEL_FORMS))
def test_is_local_model_is_one_rule_for_every_backend(backend, form, tmp_path, monkeypatch):
    from stt_server.snapshot import is_local_model

    model = _MODEL_FORMS[form]
    if model == "pinned":
        model = next(iter(PINNED_REVISIONS))
    monkeypatch.chdir(tmp_path)
    (tmp_path / model if not model.startswith(("/", "~", ".")) else tmp_path).mkdir(
        parents=True, exist_ok=True
    )
    if model == "org/absent":
        (tmp_path / model).rmdir()
    explicit = model.startswith(("/", "./", "../", "~"))
    takes_paths = BACKENDS[backend].local_model_paths
    expected = explicit or (form.startswith("unpinned id, same-named") and takes_paths)
    assert is_local_model(model, backend=backend) is expected
