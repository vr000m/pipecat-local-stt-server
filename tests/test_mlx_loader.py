"""Snapshot completeness, defined once and enforced at serve time.

One predicate (``snapshot.snapshot_complete``) and one local-or-Hub rule
(``backends.model_is_local``) serve both ``prefetch`` and the backends' snapshot
resolution (``_mlx_loader.resolve_checked`` / ``load_checked``). These tables run
every weight layout through both, for every ``mlx-audio`` backend, and every
model form through both, for every Hub backend, and require the same answer: a
snapshot prefetch calls incomplete never reaches a loader.
"""

from __future__ import annotations

import asyncio
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
from _fake_mlx_loader import CONFIGS, install_whisper_model_holder, mlx_audio_class, model_for

from stt_server import backends, supervise
from stt_server.backends import BACKENDS, PINNED_REVISIONS

# The backends that load through ``mlx_audio.stt.load``, and what each
# additionally requires beside its weights.
_MLX_AUDIO_BACKENDS = {"cohere": ("config.json", "tokenizer.json"), "nemotron": ("config.json",)}
_CONFIG_TYPES = {"cohere": "cohere_asr_v2", "nemotron": "nemotron_asr"}
_ARCHITECTURES = {"cohere_asr_v2": "cohere_asr_v2", "nemotron_asr": "nemotron_asr"}


def _backend_module(name):
    return backends.import_backend(name).module


def _load_checked(spec, backend):
    """``load_checked`` as ``backend``'s ``_get_model`` calls it."""
    from stt_server.backends._mlx_loader import load_checked

    module = _backend_module(backend)
    served = getattr(module, "served_architectures", None)
    archs = served() if served else getattr(module, f"{backend.upper()}_ARCHITECTURES")
    return load_checked(spec, backend=backend, architectures=archs)


_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
_INDEX = "model.safetensors.index.json"


def _index_text(shards=_SHARDS) -> str:
    import json

    return json.dumps({"metadata": {}, "weight_map": {f"w{i}": s for i, s in enumerate(shards)}})


# Weight layouts -> whether the snapshot counts as complete, per backend
# (nemotron, cohere). Nemotron loads through mlx-audio's generic loader: every
# top-level ``*.safetensors``, else every ``*.npz``. Cohere's own loader reads only
# ``model*.safetensors`` (so never ``fp8_scales.safetensors``, which both pinned
# snapshots ship) and never ``*.npz``. Both load non-strictly, so a shard set must
# be whole: with an index, every name in its ``weight_map`` must be a top-level
# weight file on disk (any other JSON value, or an unreadable index, is
# incomplete); with none, every ``*-NNNNN-of-MMMMM`` set present must hold all M.
def _both(complete: bool) -> dict[str, bool]:
    return {"nemotron": complete, "cohere": complete}


def _index_values(*values) -> str:
    import json

    return json.dumps({"weight_map": {f"w{i}": v for i, v in enumerate(values)}})


_WEIGHT_LAYOUTS = {
    "single file": ({"model.safetensors": "x"}, _both(True)),
    "single file under another name": (
        {"weights.safetensors": "x"},
        {"nemotron": True, "cohere": False},
    ),
    "single file beside fp8_scales": (
        {"model.safetensors": "x", "fp8_scales.safetensors": "x"},
        _both(True),
    ),
    "sharded complete": ({_INDEX: _index_text(), **dict.fromkeys(_SHARDS, "x")}, _both(True)),
    "sharded partial": ({_INDEX: _index_text(), _SHARDS[0]: "x"}, _both(False)),
    "index, no shards": ({_INDEX: _index_text()}, _both(False)),
    "lone shard, no index": ({_SHARDS[0]: "x"}, _both(False)),
    "last shard alone, no index": ({_SHARDS[1]: "x"}, _both(False)),
    "lone shard beside a plain file, no index": (
        {_SHARDS[0]: "x", "model.safetensors": "x"},
        _both(False),
    ),
    "all shards, no index": (dict.fromkeys(_SHARDS, "x"), _both(True)),
    "one-shard set, no index": ({"model-00001-of-00001.safetensors": "x"}, _both(True)),
    "shards of two totals, no index": (
        {**dict.fromkeys(_SHARDS, "x"), "model-00001-of-00003.safetensors": "x"},
        _both(False),
    ),
    "shard numbered past its total, no index": (
        {**dict.fromkeys(_SHARDS, "x"), "model-00003-of-00002.safetensors": "x"},
        _both(False),
    ),
    "index naming part of a shard set": (
        {_INDEX: _index_text(_SHARDS[:1]), **dict.fromkeys(_SHARDS, "x")},
        _both(False),
    ),
    "index with single file but its shards missing": (
        {_INDEX: _index_text(), "model.safetensors": "x"},
        _both(False),
    ),
    "index naming no shards": ({_INDEX: _index_text(()), "model.safetensors": "x"}, _both(False)),
    "corrupt index": ({_INDEX: "{not json", **dict.fromkeys(_SHARDS, "x")}, _both(False)),
    "index not UTF-8": ({_INDEX: b"\xff\xfe", "model.safetensors": "x"}, _both(False)),
    "index nested past the parser": (
        {_INDEX: "[" * 100_000, "model.safetensors": "x"},
        _both(False),
    ),
    "index not an object": ({_INDEX: "[]", "model.safetensors": "x"}, _both(False)),
    "index null": ({_INDEX: "null", "model.safetensors": "x"}, _both(False)),
    "index without weight_map": ({_INDEX: "{}", "model.safetensors": "x"}, _both(False)),
    "index weight_map not an object": (
        {_INDEX: '{"weight_map": ["model.safetensors"]}', "model.safetensors": "x"},
        _both(False),
    ),
    "index weight_map a string": (
        {_INDEX: '{"weight_map": "model.safetensors"}', "model.safetensors": "x"},
        _both(False),
    ),
    # Every JSON type a ``weight_map`` value can take besides a plain name.
    **{
        f"index weight_map value {kind}": (
            {_INDEX: _index_values("model.safetensors", value), "model.safetensors": "x"},
            _both(False),
        )
        for kind, value in {
            "an array": [],
            "a non-empty array": ["model.safetensors"],
            "an object": {},
            "an integer": 1,
            "a float": 1.5,
            "null": None,
            "true": True,
            "empty": "",
            "a nested path": "sub/model.safetensors",
        }.items()
    },
    "index naming config.json": ({_INDEX: _index_text(("config.json",))}, _both(False)),
    "index naming itself": ({_INDEX: _index_text((_INDEX,))}, _both(False)),
    "index naming fp8_scales": (
        {_INDEX: _index_text(("fp8_scales.safetensors",)), "fp8_scales.safetensors": "x"},
        {"nemotron": True, "cohere": False},
    ),
    "index naming a glob": (
        {_INDEX: _index_text(("*.safetensors",)), "model.safetensors": "x"},
        _both(False),
    ),
    "index naming a path outside the snapshot": (
        {_INDEX: _index_text(("../model.safetensors",)), "model.safetensors": "x"},
        _both(False),
    ),
    # The generic loader reads any ``*.safetensors`` as weights; Cohere's never
    # reads this one.
    "fp8_scales only": ({"fp8_scales.safetensors": "x"}, {"nemotron": True, "cohere": False}),
    "npz only": ({"model.npz": "x"}, {"nemotron": True, "cohere": False}),
    "npz beside a single file": ({"model.npz": "x", "model.safetensors": "x"}, _both(True)),
    # Safetensors present: the generic loader ignores the npz, so the shard rule applies.
    "npz beside a lone shard": ({"model.npz": "x", _SHARDS[0]: "x"}, _both(False)),
    "npz beside a partial index": (
        {"model.npz": "x", _INDEX: _index_text(), _SHARDS[0]: "x"},
        _both(False),
    ),
    "npz in a subdirectory only": ({"sub/model.npz": "x"}, _both(False)),
    "no weights": ({}, _both(False)),
}


def _write(root: Path, files: dict[str, str | bytes]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            (root / name).write_bytes(text)
        else:
            (root / name).write_text(text)


@pytest.fixture
def fake_load(monkeypatch, tmp_path):
    """Fake ``mlx_audio.stt.load`` (recording what it was given) + Hub snapshot."""
    from _fake_mlx_loader import install

    rec = install(monkeypatch, tmp_path / "hub-snapshot", files=())
    rec.loads = []
    rec.load_kwargs = []

    def load(path, **kw):
        rec.loads.append(path)
        rec.load_kwargs.append(kw)
        return model_for(kw["model_type"])

    stt = types.ModuleType("mlx_audio.stt")
    stt.load = load  # type: ignore[attr-defined]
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
    from stt_server.prefetch import check_spec, local_specs_for

    files, by_backend = _WEIGHT_LAYOUTS[layout]
    complete = by_backend[backend]
    snap = tmp_path / "local"
    _write(snap, {"config.json": CONFIGS[backend], "tokenizer.json": "{}", **files})
    (spec,) = local_specs_for(backend, str(snap))
    assert check_spec(spec)["cached"] is complete
    (serve_spec,) = _backend_module(backend).prefetch_specs(str(snap))
    if complete:
        _load_checked(serve_spec, backend)
        # An absolute string: never read as a Hub id, never split on ``hub``.
        assert fake_load.loads == [str(snap)] and Path(fake_load.loads[0]).is_absolute()
        # The architecture named outright, no name hints, strict loading.
        assert fake_load.load_kwargs == [
            {"strict": True, "model_type": _CONFIG_TYPES[backend], "model_name_parts": []}
        ]
        assert len(fake_load.evals) == 1, "loaded parameters were not materialised"
    else:
        with pytest.raises(FileNotFoundError, match="safetensors") as exc:
            _load_checked(serve_spec, backend)
        assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
        assert fake_load.loads == []


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
@pytest.mark.parametrize("drop", ["config.json", "tokenizer.json"])
def test_backend_serve_refuses_a_snapshot_missing_a_required_file(
    backend, drop, tmp_path, fake_load
):
    files = {"config.json": CONFIGS[backend], "tokenizer.json": "{}", "model.safetensors": "x"}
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
            assert fake_load.loads == [str(fake_load.root)]
    finally:
        getattr(b, "abort", lambda: None)()


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
def test_partial_sharded_default_snapshot_never_loads(backend, fake_load):
    """The pinned default resolved from the Hub cache is checked like a local dir."""
    _write(
        fake_load.root,
        {
            "config.json": CONFIGS[backend],
            "tokenizer.json": "{}",
            _INDEX: _index_text(),
            _SHARDS[0]: "x",
        },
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


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
@pytest.mark.parametrize("form", ["absolute", "relative"])
def test_a_local_checkpoint_in_a_directory_named_hub_loads(backend, form, tmp_path, monkeypatch):
    """``mlx_audio.stt.load`` is given an absolute string. Given a ``Path``, its
    ``get_model_name_parts`` looks for the component after ``hub`` and raises
    ``IndexError`` when ``hub`` is the last one, although prefetch calls the same
    directory cached. The real function runs when ``mlx_audio`` is importable."""
    from _fake_mlx_loader import install

    from stt_server.prefetch import check_spec, local_specs_for

    try:
        from mlx_audio.utils import get_model_name_parts
    except ImportError:
        get_model_name_parts = None
    install(monkeypatch, tmp_path / "unused-hub-snapshot", files=())
    snap = tmp_path / "models" / "hub"
    _write(
        snap, {"config.json": CONFIGS[backend], "tokenizer.json": "{}", "model.safetensors": "x"}
    )
    monkeypatch.chdir(tmp_path)
    model = str(snap) if form == "absolute" else "./models/hub"
    loads: list = []

    def load(path, **kw):
        loads.append(path)
        if get_model_name_parts is not None:
            get_model_name_parts(path)  # the first thing the real ``load`` does
        assert isinstance(path, str) and Path(path).is_absolute()
        return model_for(kw["model_type"])

    stt = types.ModuleType("mlx_audio.stt")
    stt.load = load  # type: ignore[attr-defined]
    pkg = types.ModuleType("mlx_audio")
    pkg.stt = stt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    (spec,) = local_specs_for(backend, model)
    assert check_spec(spec)["cached"] is True
    (serve_spec,) = _backend_module(backend).prefetch_specs(model)
    _load_checked(serve_spec, backend)
    assert loads == [str(snap)]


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
    _write(
        fake_load.root,
        {"config.json": CONFIGS[backend], "tokenizer.json": "{}", "model.safetensors": "x"},
    )
    b = getattr(_backend_module(backend), BACKENDS[backend].class_name)(model=model)
    try:
        b._get_model()
    finally:
        getattr(b, "abort", lambda: None)()
    assert fake_load.downloads == [(model, PINNED_REVISIONS[model])]
    assert fake_load.loads == [str(fake_load.root)]
    from stt_server.backends import model_is_local

    assert model_is_local(model, backend) is False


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
def test_model_is_local_is_one_rule_for_every_backend(backend, form, tmp_path, monkeypatch):
    from stt_server.backends import model_is_local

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
    assert model_is_local(model, backend) is expected


def test_snapshot_layer_imports_nothing_from_the_backends():
    """``snapshot`` is the layer the backends import: it never reaches up into
    ``stt_server.backends``."""
    import ast

    from stt_server import snapshot

    tree = ast.parse(Path(snapshot.__file__).read_text())
    imported = [
        (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    assert not [m for m in imported if "backends" in m], imported
    # Every relative import is to a sibling stdlib-only module, never the package.
    relative = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level]
    assert relative == [], [ast.dump(n) for n in relative]


# --- one snapshot resolution for every Hub backend ---------------------------------
#
# ``mlx`` (mlx-whisper), ``parakeet``, ``nemotron`` and ``cohere`` all resolve their
# snapshot through ``_mlx_loader.resolve_checked``. Invariant: for every model form,
# serve resolves exactly what ``prefetch`` calls the model (a local path, or the Hub
# snapshot of that id at its pin with the backend's own patterns), and a cancel
# landing while the snapshot resolves never starts inference.

_HUB_BACKENDS = ("cohere", "mlx", "nemotron", "parakeet")


def _hub_files(backend: str) -> dict[str, str]:
    """Enough for ``backend``'s ``required`` (its own architecture's config)."""
    return {
        "config.json": CONFIGS.get(backend, "{}"),
        "tokenizer.json": "{}",
        "model.safetensors": "x",
        "weights.safetensors": "x",
    }


class _Recorder:
    """What a backend's library was asked to load and decode."""

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.decodes = 0

    def model(self):
        rec = self

        class Model:
            def parameters(self):
                return {}

            def transcribe(self, *_a, **_k):
                rec.decodes += 1
                return types.SimpleNamespace(text="hi")

            def generate(self, *_a, **_k):
                rec.decodes += 1
                return types.SimpleNamespace(text="hi")

        return Model()


@pytest.fixture
def hub_libraries(monkeypatch, fake_load):
    """Fake ``mlx_whisper``, ``parakeet_mlx`` and ``mlx_audio.stt.load``, recording
    the path each was given (as ``str``) and every decode."""
    rec = _Recorder()

    def transcribe(_audio, *, path_or_hf_repo, **_k):
        rec.loaded.append(str(path_or_hf_repo))
        rec.decodes += 1
        return {"text": "hi"}

    def load_into(path, **_k):
        rec.loaded.append(str(path))
        return rec.model()

    def mlx_audio_load(path, **kw):
        rec.loaded.append(str(path))
        return mlx_audio_class(type(rec.model()), _ARCHITECTURES[kw["model_type"]])()

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe))
    install_whisper_model_holder(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "parakeet_mlx", types.SimpleNamespace(from_pretrained=load_into)
    )
    sys.modules["mlx_audio.stt"].load = mlx_audio_load  # type: ignore[attr-defined]
    rec.hub = fake_load
    return rec


def _hub_backend(name: str, model: str | None = None):
    cls = getattr(_backend_module(name), BACKENDS[name].class_name)
    return cls() if model is None else cls(model=model)


async def _decode_once(backend) -> object:
    stream = await backend.open_stream(language=None)
    await stream.feed(b"\x01\x00" * 16000)
    await stream.end()
    return stream


_SERVE_FORMS = (
    "pinned id, same-named dir in cwd",
    "unpinned id",
    "absolute path",
    "bare existing dir name",
    "home path",
    "unknown user's home path",
)


@pytest.mark.parametrize("backend", _HUB_BACKENDS)
@pytest.mark.parametrize("form", _SERVE_FORMS)
def test_serve_resolves_what_prefetch_reports(backend, form, tmp_path, monkeypatch, hub_libraries):
    _write(hub_libraries.hub.root, _hub_files(backend))
    from stt_server.backends import model_is_local
    from stt_server.prefetch import local_specs_for, specs_for

    cwd, home = tmp_path / "cwd", tmp_path / "home"
    monkeypatch.chdir(_mkdir(cwd))
    monkeypatch.setenv("HOME", str(_mkdir(home)))
    pinned = next(m for m in PINNED_REVISIONS if BACKENDS[backend].default_model == m)
    model = {
        "pinned id, same-named dir in cwd": pinned,
        "unpinned id": "org/unpinned",
        "absolute path": str(tmp_path / "abs"),
        "bare existing dir name": "localdir",
        "home path": "~/m",
        "unknown user's home path": "~no-such-user-xyzzy/m",
    }[form]
    for local in (cwd / pinned, tmp_path / "abs", cwd / "localdir", home / "m"):
        _write(local, _hub_files(backend))
    b = _hub_backend(backend, model)
    try:
        if model_is_local(model, backend):
            (spec,) = local_specs_for(backend, model)
            if form == "unknown user's home path":
                with pytest.raises(FileNotFoundError) as exc:
                    asyncio.run(_decode_once(b))
                assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
                assert hub_libraries.loaded == []
            else:
                asyncio.run(_decode_once(b))
                # Every library is given the absolute path (``local_model_path``).
                assert hub_libraries.loaded == [spec.local_path]
                assert Path(spec.local_path).is_absolute()
            assert hub_libraries.hub.downloads == []
        else:
            (spec,) = specs_for(backend, model)
            asyncio.run(_decode_once(b))
            assert hub_libraries.hub.downloads == [(spec.repo_id, spec.revision)]
            assert hub_libraries.hub.patterns == [spec.allow_patterns]
            assert hub_libraries.loaded == [str(hub_libraries.hub.root)]
    finally:
        getattr(b, "abort", lambda: None)()
    # The forms whose answer is fixed by the rule, whatever the backend.
    expect_local = form not in ("pinned id, same-named dir in cwd", "unpinned id")
    assert model_is_local(model, backend) is expect_local


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.mark.parametrize("backend", _HUB_BACKENDS)
def test_cancel_while_the_snapshot_resolves_never_starts_inference(
    backend, monkeypatch, hub_libraries
):
    """The first decode downloads the snapshot inside the stream's ``_load``: a
    cancel landing then leaves the decode unstarted, on every Hub backend."""
    from stt_server import _hub

    _write(hub_libraries.hub.root, _hub_files(backend))
    b = _hub_backend(backend)
    holder: dict = {}
    real = _hub.snapshot_download

    def cancel_during_download(*args, **kw):
        asyncio.run_coroutine_threadsafe(holder["stream"].cancel(), holder["loop"]).result(5)
        return real(*args, **kw)

    monkeypatch.setattr(_hub, "snapshot_download", cancel_during_download)

    async def run():
        holder["loop"] = asyncio.get_running_loop()
        stream = await b.open_stream(language=None)
        holder["stream"] = stream
        await stream.feed(b"\x01\x00" * 16000)
        await stream.end()
        return [e async for e in stream.events()]

    try:
        events = asyncio.run(run())
    finally:
        getattr(b, "abort", lambda: None)()
    assert hub_libraries.hub.downloads, "the snapshot was not resolved in this decode"
    assert hub_libraries.decodes == 0, "inference ran after the cancel"
    assert events == []


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
@pytest.mark.parametrize("unreadable", ["index", "snapshot directory"])
def test_unreadable_snapshot_is_incomplete_not_a_crash(backend, unreadable, tmp_path, fake_load):
    """The completeness check is total: an index or directory it cannot read is
    ``cached: false`` and ModelInvalidError, never an exception of its own."""
    from stt_server.prefetch import check_spec, local_specs_for

    snap = tmp_path / "local"
    _write(
        snap,
        {
            "config.json": CONFIGS[backend],
            "tokenizer.json": "{}",
            _INDEX: _index_text(),
            **dict.fromkeys(_SHARDS, "x"),
        },
    )
    target = snap / _INDEX if unreadable == "index" else snap
    target.chmod(0)
    try:
        (spec,) = local_specs_for(backend, str(snap))
        assert check_spec(spec)["cached"] is False
        (serve_spec,) = _backend_module(backend).prefetch_specs(str(snap))
        with pytest.raises(FileNotFoundError) as exc:
            _load_checked(serve_spec, backend)
        assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
        assert fake_load.loads == []
    finally:
        target.chmod(0o700)


# --- what resolve_checked accepts -------------------------------------------------


@pytest.mark.parametrize("field", ["local_path", "resolve", "check and fetch"])
def test_resolve_checked_refuses_spec_fields_it_does_not_apply(field, fake_load):
    """``prefetch`` honours ``local_path``/``resolve``/``check``/``fetch``;
    serve-time resolution does not (local or Hub is ``model_is_local``'s
    decision alone), so a spec carrying one is refused instead of silently
    diverging."""
    from stt_server.backends._mlx_loader import resolve_checked

    (spec,) = _backend_module("cohere").prefetch_specs(None)
    if field == "local_path":
        spec = replace(spec, local_path="/elsewhere")
    elif field == "resolve":
        spec = replace(spec, resolve=lambda _config: ("config.json",))
    else:
        spec = replace(spec, check=lambda _s: None, fetch=lambda _s, _p: "")
    with pytest.raises(ValueError, match="does not support"):
        resolve_checked(spec, backend="cohere")
    assert fake_load.downloads == []


# --- the path every loader is given ------------------------------------------------


@pytest.mark.parametrize("backend", _HUB_BACKENDS)
@pytest.mark.parametrize("model", ["./models/org/name", "models/org/name"])
def test_a_relative_local_model_reaches_the_loader_absolute(
    backend, model, tmp_path, monkeypatch, hub_libraries
):
    """After ``chdir``, a relative local reference reaches ``mlx_whisper``,
    ``parakeet_mlx`` and ``mlx_audio`` as an absolute path: ``str(Path("./org/x"))``
    is ``"org/x"``, which those loaders would fetch from the Hub, unpinned, if the
    directory vanished or the working directory changed before load."""
    from stt_server.backends import model_is_local

    cwd = _mkdir(tmp_path / "cwd")
    monkeypatch.chdir(cwd)
    _write(cwd / "models" / "org" / "name", _hub_files(backend))
    if not model_is_local(model, backend):
        pytest.skip("a bare org/name is a Hub id for this backend")
    b = _hub_backend(backend, model)
    try:
        asyncio.run(_decode_once(b))
    finally:
        getattr(b, "abort", lambda: None)()
    assert hub_libraries.loaded == [str(cwd / "models" / "org" / "name")]
    assert Path(hub_libraries.loaded[0]).is_absolute()
    assert hub_libraries.hub.downloads == []


# --- what mlx-audio is allowed to load for a backend ------------------------------


_PHONON_MARKERS = {
    "Phonon config schema": ({"config_schema": "fermion.phonon/1"}, {}),
    "Phonon packed manifest": ({}, {"packed_manifest.json": '{"format": "sttg1a-x"}'}),
    "stale non-Phonon manifest": ({}, {"packed_manifest.json": '{"format": "other"}'}),
}


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
@pytest.mark.parametrize("marker", sorted(_PHONON_MARKERS))
def test_a_checkpoint_mlx_audio_would_load_as_phonon_is_refused_before_load(
    backend, marker, tmp_path, fake_load
):
    """``mlx_audio.stt.load`` takes a snapshot as Phonon from its config schema or
    a packed manifest, overriding ``model_type``: prefetch calls it not cached and
    serving refuses it (ModelInvalidError) before ``load`` runs."""
    import json

    from stt_server.prefetch import check_spec, local_specs_for

    extra_config, extra_files = _PHONON_MARKERS[marker]
    config = {**json.loads(CONFIGS[backend]), **extra_config}
    snap = tmp_path / "local"
    _write(
        snap,
        {"config.json": json.dumps(config), "tokenizer.json": "{}", "model.safetensors": "x"}
        | extra_files,
    )
    (spec,) = local_specs_for(backend, str(snap))
    assert check_spec(spec)["cached"] is False
    (serve_spec,) = _backend_module(backend).prefetch_specs(str(snap))
    with pytest.raises(FileNotFoundError, match="Phonon") as exc:
        _load_checked(serve_spec, backend)
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
    assert fake_load.loads == []


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
def test_a_model_of_another_class_is_refused_after_load(backend, tmp_path, fake_load):
    """Whatever mlx-audio returns, a model whose class is not from the backend's
    own package never reaches a decode (ModelInvalidError)."""
    snap = tmp_path / "local"
    _write(
        snap, {"config.json": CONFIGS[backend], "tokenizer.json": "{}", "model.safetensors": "x"}
    )
    sys.modules["mlx_audio.stt"].load = lambda path, **kw: mlx_audio_class(  # type: ignore[attr-defined]
        type("Model", (), {"parameters": lambda self: {}}), "phonon"
    )()
    (serve_spec,) = _backend_module(backend).prefetch_specs(str(snap))
    with pytest.raises(ValueError, match="phonon") as exc:
        _load_checked(serve_spec, backend)
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
    assert fake_load.evals == []


_OTHER_ARCHITECTURES = {
    "no model_type (name fallback)": "{}",
    "architecture key only": '{"architecture": "nemotron_asr"}',
    "another architecture": '{"model_type": "qwen3_asr"}',
    "a remote-code architecture": '{"model_type": "granite_speech"}',
    "model_type not a string": '{"model_type": ["nemotron_asr"]}',
}


@pytest.mark.parametrize("config", sorted(_OTHER_ARCHITECTURES))
def test_nemotron_serves_only_its_own_model_types(config, tmp_path, fake_load):
    """Prefetch and serving agree: a Nemotron snapshot whose ``config.json`` does
    not name a Nemotron ``model_type`` is not cached and is refused before load.
    mlx-audio would otherwise load whatever class that config (or, with no
    ``model_type``, the directory's name) selects."""
    from stt_server.prefetch import check_spec, local_specs_for

    snap = tmp_path / "owner" / "nemotron_asr"
    _write(snap, {"config.json": _OTHER_ARCHITECTURES[config], "model.safetensors": "x"})
    (spec,) = local_specs_for("nemotron", str(snap))
    assert check_spec(spec)["cached"] is False
    (serve_spec,) = _backend_module("nemotron").prefetch_specs(str(snap))
    with pytest.raises(FileNotFoundError, match="model_type") as exc:
        _load_checked(serve_spec, "nemotron")
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
    assert fake_load.loads == []


def test_nemotron_streaming_format_loads_as_nemotron_asr(tmp_path, fake_load):
    """The Hugging Face export's ``model_type`` is passed as is; mlx-audio maps it
    onto ``nemotron_asr`` (``stt.utils.load_model``)."""
    snap = tmp_path / "local"
    _write(
        snap,
        {
            "config.json": '{"model_type": "nemotron_asr_streaming"}',
            "tokenizer.json": "{}",
            "processor_config.json": "{}",
            "model.safetensors": "x",
        },
    )
    sys.modules["mlx_audio.stt"].load = lambda path, **kw: model_for(kw["model_type"])  # type: ignore[attr-defined]
    (serve_spec,) = _backend_module("nemotron").prefetch_specs(str(snap))
    _load_checked(serve_spec, "nemotron")


def test_nemotron_streaming_format_is_unmet_on_an_mlx_audio_that_cannot_load_it(
    tmp_path, fake_load, monkeypatch
):
    """mlx-audio 0.4.4 (the extra's floor) has no mapping for the streaming
    export, so the check must not report it cached and the load must refuse it,
    while the pinned ``nemotron_asr`` format still serves."""
    from stt_server.prefetch import check_spec, local_specs_for

    monkeypatch.setattr("stt_server.backends.nemotron.nemotron_streaming_loadable", lambda: False)
    streaming = tmp_path / "streaming"
    _write(
        streaming,
        {
            "config.json": '{"model_type": "nemotron_asr_streaming"}',
            "tokenizer.json": "{}",
            "processor_config.json": "{}",
            "model.safetensors": "x",
        },
    )
    (spec,) = local_specs_for("nemotron", str(streaming))
    assert check_spec(spec)["cached"] is False
    (serve_spec,) = _backend_module("nemotron").prefetch_specs(str(streaming))
    with pytest.raises(FileNotFoundError, match="model_type") as exc:
        _load_checked(serve_spec, "nemotron")
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"
    assert fake_load.loads == []
    plain = tmp_path / "plain"
    _write(plain, {"config.json": '{"model_type": "nemotron_asr"}', "model.safetensors": "x"})
    (plain_spec,) = _backend_module("nemotron").prefetch_specs(str(plain))
    _load_checked(plain_spec, "nemotron")


@pytest.mark.parametrize(
    ("installed", "loadable"),
    [(None, True), ("0.4.4", False), ("0.5.8", False), ("0.5.9", True), ("0.6.10", True)],
)
def test_streaming_loadable_follows_the_installed_mlx_audio(installed, loadable, monkeypatch):
    from stt_server.backends import _mlx_audio

    monkeypatch.setattr(_mlx_audio, "installed_version", lambda: installed)
    assert _mlx_audio.nemotron_streaming_loadable() is loadable


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
def test_load_checked_refuses_architectures_the_spec_does_not_check(backend, tmp_path, fake_load):
    """The cache check and the load serve one list of ``model_type`` values."""
    from stt_server.backends._mlx_loader import load_checked

    snap = tmp_path / "snap"
    _write(snap, _hub_files(backend))
    (spec,) = _backend_module(backend).prefetch_specs(str(snap))
    with pytest.raises(ValueError, match="ConfigIn"):
        load_checked(spec, backend=backend, architectures={"another_type": "another_type"})
    assert fake_load.loads == []


@pytest.mark.parametrize("backend", sorted(_MLX_AUDIO_BACKENDS))
def test_a_strict_load_failure_is_a_model_invalid_error(backend, tmp_path, fake_load):
    """``load_weights(strict=True)`` raises ``ValueError`` for a parameter the
    checkpoint lacks: a fault of the snapshot, so ``ModelInvalidError``."""

    def strict_failure(path, **kw):
        raise ValueError("Missing 1 parameters: encoder.weight")

    sys.modules["mlx_audio.stt"].load = strict_failure  # type: ignore[attr-defined]
    snap = tmp_path / "snap"
    _write(snap, _hub_files(backend))
    (spec,) = _backend_module(backend).prefetch_specs(str(snap))
    with pytest.raises(ValueError, match="Missing 1 parameters") as exc:
        _load_checked(spec, backend)
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"


# --- one Hub seam -------------------------------------------------------------------


def test_one_hub_seam_and_one_empty_pattern_rule(monkeypatch, tmp_path):
    """Serving and prefetch both reach ``huggingface_hub`` through
    ``_hub.snapshot_download``: ``None`` patterns fetch the whole repo, a list
    is passed through, and an empty tuple is refused before any call."""
    from stt_server import _hub
    from stt_server.snapshot import SnapshotSpec

    calls: list = []

    def hub_download(repo_id, **kw):
        calls.append((repo_id, kw))
        return "relative/snap"

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=hub_download)
    )
    monkeypatch.chdir(tmp_path)
    got = _hub.snapshot_download(SnapshotSpec("o/r", revision="abc"))
    assert got == str(tmp_path / "relative" / "snap")
    _hub.snapshot_download(SnapshotSpec("o/r", allow_patterns=("*.json",)), local_files_only=True)
    assert calls == [
        ("o/r", {"revision": "abc", "allow_patterns": None, "local_files_only": False}),
        ("o/r", {"revision": None, "allow_patterns": ["*.json"], "local_files_only": True}),
    ]
    with pytest.raises(ValueError, match="empty"):
        _hub.snapshot_download(SnapshotSpec("o/r", allow_patterns=()))
    assert len(calls) == 2
    from stt_server import prefetch
    from stt_server.backends import _mlx_loader

    assert not hasattr(prefetch, "_snapshot_download")
    assert not hasattr(_mlx_loader, "_snapshot_download")
