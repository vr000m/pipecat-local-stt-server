"""The snapshot completeness predicate over its whole state space.

Invariant: a snapshot is complete iff the set of files the loader reads is
present and mutually consistent. The expected verdict of every cell comes from
``_loader_verdict``, a small model of the ``mlx-audio`` loaders written
independently of ``stt_server.snapshot``: it globs the way the loaders glob,
merges each file's tensor keys the way ``dict.update`` does, and checks the
merged result, never calling the predicate under test.

Loader facts modelled (mlx-audio 0.6.10):

- Cohere ``cohere_asr_v2.load_source_weights``: ``sorted(Path.glob("model*.safetensors"))``,
  ``weights.update(mx.load(f))`` for each; the index is never read.
- generic ``utils.load_weights`` (Nemotron): ``glob.glob("*.safetensors")``, else
  ``glob.glob("*.npz")``, merged the same way; the index is never read.
- Nemotron ``ModelConfig.from_dict``: for ``model_type == "nemotron_asr_streaming"``,
  ``_from_hf`` opens ``tokenizer.json`` and ``processor_config.json``.
- ``mlx_audio.stt.load`` parses ``config.json`` (``load_config``), uses it as a
  mapping, and picks the model class from its ``model_type``.
- A file is read only if it is a regular file (``Path.is_file`` follows a
  symlink, as ``open`` does) and readable; anything else at a weight, index or
  config path fails the load (or, for a FIFO, blocks it).

Each fixture weight file holds a JSON list of the tensor names it carries, so
the model can tell a stale file (overlapping names) from an auxiliary one.
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import threading
from pathlib import Path

import pytest

from stt_server.snapshot import RequiredIfConfig, SafetensorsWeights, missing_required

INDEX = "model.safetensors.index.json"
S1, S2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
N1, N2 = "model-00001-of-00002.npz", "model-00002-of-00002.npz"
NEEDED = frozenset({"a", "b"})
#: A config every real backend's loader takes (Cohere's architecture).
COHERE_CONFIG = json.dumps({"model_type": "cohere_asr_v2"})

CUR_SINGLE = {"model.safetensors": ["a", "b"]}
CUR_SHARDED = {S1: ["a"], S2: ["b"]}


def _record(files: dict) -> dict[str, str]:
    """The ``weight_map`` an exporter writes for ``files``: tensor -> file."""
    return {k: name for name, keys in files.items() for k in keys}


# Weight state -> (files on disk, the checkpoint the index records). A value of
# ``None`` for a file makes a directory of that name.
WEIGHT_STATES = {
    "W matches index": (CUR_SINGLE, _record(CUR_SINGLE)),
    "complete shard set": (CUR_SHARDED, _record(CUR_SHARDED)),
    "W has an unlisted file": (
        {**CUR_SHARDED, "model-extra.safetensors": ["c"]},
        _record(CUR_SHARDED),
    ),
    "index names a missing file": ({S1: ["a"]}, _record(CUR_SHARDED)),
    "lone shard": ({S1: ["a"]}, _record({S1: ["a"]})),
    "two totals for one stem": (
        {**CUR_SHARDED, "model-00001-of-00003.safetensors": ["a"]},
        _record(CUR_SHARDED),
    ),
    "stale stem set": (
        {**CUR_SHARDED, "model-z-00001-of-00002.safetensors": ["a"]},
        _record(CUR_SHARDED),
    ),
    "npz only": ({"model.npz": ["a", "b"]}, _record(CUR_SHARDED)),
    "complete npz shard set": ({N1: ["a"], N2: ["b"]}, _record(CUR_SHARDED)),
    "lone npz shard": ({N1: ["a"]}, _record(CUR_SHARDED)),
    "directory named like a weight file": (
        {**CUR_SINGLE, "model-dir.safetensors": None},
        _record(CUR_SINGLE),
    ),
    "hidden stale weight file": (
        {**CUR_SINGLE, ".model-old.safetensors": ["a"]},
        _record(CUR_SINGLE),
    ),
}

INDEX_STATES = ("absent", "valid", "corrupt", "names non-weight", "names path")
PATTERNS = ("model*.safetensors", "*.safetensors")


def _write_cell(root: Path, index_state: str, weight_state: str, fp8: bool) -> None:
    files, record = WEIGHT_STATES[weight_state]
    root.mkdir(parents=True)
    (root / "config.json").write_text(COHERE_CONFIG)
    (root / "tokenizer.json").write_text("{}")
    for name, keys in files.items():
        if keys is None:
            (root / name).mkdir()
        else:
            (root / name).write_text(json.dumps(keys))
    if fp8:
        (root / "fp8_scales.safetensors").write_text(json.dumps(["scale"]))
    if index_state == "absent":
        return
    if index_state == "corrupt":
        (root / INDEX).write_text("{not json")
        return
    if index_state == "names non-weight":
        record = dict.fromkeys(record, "config.json")
    elif index_state == "names path":
        (root / "sub").mkdir()
        for name, keys in files.items():
            if keys is not None:
                (root / "sub" / name).write_text(json.dumps(keys))
        record = {k: f"sub/{v}" for k, v in record.items()}
    (root / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": record}))


def _loader_files(root: Path, pattern: str, npz: bool) -> list[Path]:
    """What the loader globs: Cohere's ``Path.glob`` for its ``model*`` pattern,
    the generic loader's ``glob.glob`` (no hidden files) otherwise."""
    if pattern.startswith("model"):
        files = sorted(root.glob(pattern))
    else:
        files = [Path(f) for f in sorted(glob.glob(str(Path(glob.escape(str(root))) / pattern)))]
    if not files and npz:
        files = [Path(f) for f in sorted(glob.glob(str(Path(glob.escape(str(root))) / "*.npz")))]
    return files


def _loader_verdict(root: Path, pattern: str, npz: bool) -> bool:
    """Whether the loader would load a whole, consistent checkpoint from ``root``.

    The merged tensors must cover ``NEEDED``, no tensor may come from two files
    (``update`` order would decide which one wins), and when an index is present
    the merged tensor -> file map must be exactly the one it records (an
    unreadable index means the export itself is damaged)."""
    files = _loader_files(root, pattern, npz)
    if not files:
        return False  # the loader raises FileNotFoundError
    sources: dict[str, list[str]] = {}
    for f in files:
        if not f.is_file():
            return False  # mx.load raises on a directory or a dangling link
        try:
            keys = json.loads(f.read_text())
        except OSError:
            return False  # unreadable
        for key in keys:
            sources.setdefault(key, []).append(f.name)
    if not NEEDED <= set(sources) or any(len(v) > 1 for v in sources.values()):
        return False
    index = root / INDEX
    if not os.path.lexists(index):
        return True
    if not index.is_file():
        return False  # present in some form, but no index can be read from it
    try:
        record = json.loads(index.read_text())["weight_map"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return {k: v[0] for k, v in sources.items()} == record


CELLS = list(itertools.product(INDEX_STATES, WEIGHT_STATES, PATTERNS, (False, True), (False, True)))


def _cell_id(cell) -> str:
    index_state, weight_state, pattern, fp8, npz = cell
    return f"{index_state}|{weight_state}|{pattern}|fp8={fp8}|npz={npz}"


# The documented limit of a name-only predicate (``SafetensorsWeights``): with no
# index, what a plain file holds cannot be read off its name. Here the generic
# loader takes ``fp8_scales.safetensors`` as the weights and skips the ``*.npz``.
# Pinned so the limit cannot grow silently.
KNOWN_LIMIT = {
    f"absent|{state}|*.safetensors|fp8=True|npz={npz}"
    for state in ("npz only", "complete npz shard set", "lone npz shard")
    for npz in (False, True)
}


def test_predicate_matches_the_loader_model_in_every_cell(tmp_path):
    """index {absent, valid, corrupt, names non-weight, names path} x every weight
    state x pattern {model*, *} x fp8_scales {absent, present} x npz fallback
    {off, on}: the predicate's verdict equals the loader model's, outside the
    pinned ``KNOWN_LIMIT`` cells (where the predicate accepts)."""
    disagreements = []
    limit = set()
    for n, cell in enumerate(CELLS):
        index_state, weight_state, pattern, fp8, npz = cell
        root = tmp_path / f"c{n}"
        _write_cell(root, index_state, weight_state, fp8)
        expected = _loader_verdict(root, pattern, npz)
        entry = SafetensorsWeights(pattern=pattern, npz_fallback=npz)
        got = missing_required(root, (entry,)) == []
        if _cell_id(cell) in KNOWN_LIMIT and got and not expected:
            limit.add(_cell_id(cell))
        elif got is not expected:
            disagreements.append(f"{_cell_id(cell)}: predicate {got}, loader {expected}")
    assert not disagreements, "\n".join(disagreements)
    assert limit == KNOWN_LIMIT
    # The space is not degenerate: both verdicts occur.
    verdicts = {_loader_verdict(tmp_path / f"c{n}", c[2], c[4]) for n, c in enumerate(CELLS)}
    assert verdicts == {True, False}


# The real backends' specs, through both callers of the predicate: the cache check
# (``prefetch --check``) and serve-time resolution (``resolve_checked``). Both must
# agree with the loader model, so they never disagree with each other.
_REAL = {"cohere": ("model*.safetensors", False), "nemotron": ("*.safetensors", True)}


@pytest.mark.parametrize("backend", sorted(_REAL))
def test_prefetch_check_and_serve_agree_with_the_loader_in_every_cell(backend, tmp_path):
    from stt_server.backends import import_backend
    from stt_server.backends._mlx_loader import resolve_checked
    from stt_server.prefetch import check_spec, local_specs_for

    pattern, npz = _REAL[backend]
    module = import_backend(backend).module
    disagreements = []
    for n, cell in enumerate(c for c in CELLS if c[2] == pattern and c[4] is npz):
        index_state, weight_state, _p, fp8, _n = cell
        root = tmp_path / f"c{n}"
        _write_cell(root, index_state, weight_state, fp8)
        expected = _loader_verdict(root, pattern, npz)
        (local,) = local_specs_for(backend, str(root))
        cached = check_spec(local)["cached"]
        (serve_spec,) = module.prefetch_specs(str(root))
        try:
            resolve_checked(serve_spec, backend=backend)
            served = True
        except FileNotFoundError:
            served = False
        if _cell_id(cell) in KNOWN_LIMIT:
            expected = True  # the documented limit: both callers accept, and agree
        if not (cached is served is expected):
            disagreements.append(
                f"{_cell_id(cell)}: check {cached}, serve {served}, loader {expected}"
            )
    assert not disagreements, "\n".join(disagreements)


# --- what kind of filesystem object each file the predicate reads is -------------
#
# Every file the predicate reads or requires (the index, ``config.json``, a weight
# file, an ``*.npz``) x every kind of object at that path, through the bare
# predicate, ``prefetch --check`` and serve-time resolution. A symlink to a regular
# file must be accepted: a Hugging Face cache snapshot is a directory of symlinks
# into ``blobs/``. Each cell runs under a hard timeout, so a predicate that opens a
# FIFO fails fast instead of hanging the suite.

KINDS = ("regular", "symlink to file", "dangling symlink", "directory", "fifo", "unreadable")
# target -> (index state, weight state, the file whose kind varies)
TARGETS = {
    "index": ("valid", "complete shard set", INDEX),
    "config.json": ("absent", "W matches index", "config.json"),
    "weight file": ("absent", "complete shard set", S2),
    "npz file": ("absent", "complete npz shard set", N2),
}
_CELL_TIMEOUT_S = 10.0


def _make_kind(path: Path, kind: str) -> None:
    """Replace the regular file at ``path`` by ``kind``, keeping its content
    wherever a regular file still holds it."""
    content = path.read_bytes()
    path.unlink()
    if kind == "regular":
        path.write_bytes(content)
    elif kind == "symlink to file":
        blob = path.parent.parent / f"{path.parent.name}-blobs" / path.name
        blob.parent.mkdir(exist_ok=True)
        blob.write_bytes(content)
        path.symlink_to(blob)
    elif kind == "dangling symlink":
        path.symlink_to(path.parent / "no-such-blob")
    elif kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.write_bytes(content)
        path.chmod(0)


def _release_fifos(root: Path) -> None:
    """Give any reader blocked on a FIFO under ``root`` its EOF."""
    for p in root.iterdir():
        if p.is_fifo():
            try:
                os.close(os.open(p, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass


def _bounded(root: Path, fn):
    result: list = []
    errors: list = []

    def run():
        try:
            result.append(fn())
        except BaseException as exc:  # noqa: BLE001 - re-raised in the test thread
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(_CELL_TIMEOUT_S)
    if t.is_alive():
        _release_fifos(root)
        pytest.fail(f"blocked past {_CELL_TIMEOUT_S}s (a non-regular file was opened)")
    if errors:
        raise errors[0]
    return result[0]


def _config_loads(root: Path, backend: str) -> bool:
    """Whether the backend's loader gets a usable config: a regular, readable
    JSON object, and for Cohere one of its own architecture."""
    path = root / "config.json"
    if not path.is_file():
        return False
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    return backend != "cohere" or config.get("model_type") == "cohere_asr_v2"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("backend", sorted(_REAL))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("target", sorted(TARGETS))
def test_every_file_kind_agrees_with_the_loader(backend, kind, target, tmp_path):
    from stt_server.backends import import_backend
    from stt_server.backends._mlx_loader import resolve_checked
    from stt_server.prefetch import check_spec, local_specs_for

    pattern, npz = _REAL[backend]
    index_state, weight_state, name = TARGETS[target]
    root = tmp_path / "snap"
    _write_cell(root, index_state, weight_state, fp8=False)
    _make_kind(root / name, kind)
    try:
        expected = _loader_verdict(root, pattern, npz) and _config_loads(root, backend)
        if kind in ("regular", "symlink to file") and not (target == "npz file" and not npz):
            assert expected, "the cell must be loadable when the file is usable"
        (serve_spec,) = import_backend(backend).module.prefetch_specs(str(root))

        def verdicts():
            bare = missing_required(root, serve_spec.required) == []
            (local,) = local_specs_for(backend, str(root))
            cached = check_spec(local)["cached"]
            try:
                resolve_checked(serve_spec, backend=backend)
                served = True
            except FileNotFoundError:
                served = False
            return bare, cached, served

        bare, cached, served = _bounded(root, verdicts)
        assert (bare, cached, served) == (expected, expected, expected)
    finally:
        _release_fifos(root)
        for p in root.iterdir():
            if not p.is_symlink():
                p.chmod(0o700)


def test_known_limit_plain_stale_file_without_an_index(tmp_path):
    """Documented limit (``SafetensorsWeights``): with no index, a plain extra
    file is not distinguishable by name from an auxiliary one, so a stale one
    is accepted although the loader would merge it over current tensors."""
    root = tmp_path / "snap"
    _write_cell(root, "absent", "W matches index", fp8=False)
    (root / "model-old.safetensors").write_text(json.dumps(["a"]))
    assert _loader_verdict(root, "model*.safetensors", False) is False
    assert missing_required(root, (SafetensorsWeights(pattern="model*.safetensors"),)) == []


def test_the_predicate_is_total(tmp_path):
    """No directory or index content makes it raise."""
    entry = SafetensorsWeights(npz_fallback=True)
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / INDEX).mkdir()  # an index that is a directory
    (odd / "model.safetensors").symlink_to(odd / "nowhere")  # a dangling link
    (odd / "x.npz").mkdir()
    assert missing_required(odd, (entry,)) != []
    huge = tmp_path / "huge"
    huge.mkdir()
    (huge / INDEX).write_text("[" * 100_000)
    (huge / "model.safetensors").write_text("[]")
    assert missing_required(huge, (entry,)) != []
    weird = tmp_path / "weird"
    weird.mkdir()
    (weird / INDEX).write_text(json.dumps({"weight_map": {"a": ["model.safetensors"]}}))
    (weird / "model.safetensors").write_text("[]")
    assert missing_required(weird, (entry,)) != []
    assert missing_required(tmp_path / "absent", (entry,)) != []


# --- the conditional requirement (Nemotron streaming format) ----------------------

STREAMING = "nemotron_asr_streaming"
CONFIG_STATES = {
    "absent": None,
    "corrupt": "{not json",
    "not an object": "[]",
    "other model_type": json.dumps({"model_type": "nemotron_asr"}),
    "model_type not a string": json.dumps({"model_type": ["nemotron_asr_streaming"]}),
    "streaming": json.dumps({"model_type": STREAMING}),
}
EXTRA_FILES = ("tokenizer.json", "processor_config.json")


def _config_reads(root: Path) -> tuple[str, ...] | None:
    """The extra files mlx-audio's ``ModelConfig.from_dict`` opens for this
    ``config.json``; ``None`` when loading fails at the config itself
    (``load_config`` parses it and ``load_model`` calls ``config.get``)."""
    try:
        config = json.loads((root / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    if config.get("model_type") == STREAMING:
        return EXTRA_FILES
    return ()


@pytest.mark.parametrize("config", sorted(CONFIG_STATES))
@pytest.mark.parametrize(
    "present", [(), ("tokenizer.json",), ("processor_config.json",), EXTRA_FILES]
)
def test_streaming_files_are_required_exactly_when_the_loader_reads_them(config, present, tmp_path):
    from stt_server.backends.nemotron import NEMOTRON_REQUIRED, STREAMING_FILES

    assert STREAMING_FILES == RequiredIfConfig("model_type", STREAMING, EXTRA_FILES)
    root = tmp_path / "snap"
    root.mkdir()
    (root / "model.safetensors").write_text("[]")
    if CONFIG_STATES[config] is not None:
        (root / "config.json").write_text(CONFIG_STATES[config])
    for name in present:
        (root / name).write_text("{}")
    reads = _config_reads(root)
    conditional_unmet = reads is not None and not set(reads) <= set(present)
    missing = missing_required(root, NEMOTRON_REQUIRED)
    streaming_missing = any("processor_config.json" in m for m in missing)
    assert streaming_missing is conditional_unmet, missing
    # config.json has its own entry, reported exactly when the loader fails on it.
    assert any(m.startswith("config.json") for m in missing) is (reads is None)


def test_streaming_files_are_fetched_by_the_allow_patterns():
    import fnmatch

    from stt_server.backends import nemotron

    (spec,) = nemotron.prefetch_specs(None)
    for name in EXTRA_FILES:
        assert any(fnmatch.fnmatch(name, p) for p in spec.allow_patterns), name
