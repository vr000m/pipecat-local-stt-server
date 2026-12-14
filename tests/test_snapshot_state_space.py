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
  mapping, and picks the model class from its ``model_type`` (``load_checked``
  passes that ``model_type``, so it must be one the backend serves). It loads
  Phonon instead when ``packed_manifest.json`` is a readable file whose
  ``format`` starts with ``sttg1a-``.
- Optional files, opened only when present: Cohere's ``post_load_hook`` reads
  ``processor_config.json`` when ``Path.exists``; ``prepare_modelopt_weights``
  reads ``hf_quant_config.json`` when ``Path.is_file``.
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

from stt_server.snapshot import (
    ConfigIn,
    ConfigObject,
    FirstExisting,
    NotPhonon,
    RequiredIfConfig,
    SafetensorsWeights,
    UsableIfPresent,
    describe_required,
    missing_required,
    read_json_object,
)

INDEX = "model.safetensors.index.json"
S1, S2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
N1, N2 = "model-00001-of-00002.npz", "model-00002-of-00002.npz"
NEEDED = frozenset({"a", "b"})
#: Each real backend's own architecture, which its loader takes.
BACKEND_CONFIGS = {
    "cohere": json.dumps({"model_type": "cohere_asr_v2"}),
    "nemotron": json.dumps({"model_type": "nemotron_asr"}),
}
COHERE_CONFIG = BACKEND_CONFIGS["cohere"]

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


def _write_cell(
    root: Path, index_state: str, weight_state: str, fp8: bool, config: str = COHERE_CONFIG
) -> None:
    files, record = WEIGHT_STATES[weight_state]
    root.mkdir(parents=True)
    (root / "config.json").write_text(config)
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
    the generic loader's ``glob.glob`` of the unescaped path (no hidden files)
    otherwise."""
    if pattern.startswith("model"):
        files = sorted(root.glob(pattern))
    else:
        # ``glob.glob(str(model_path / pattern))``: the directory's own path is
        # part of the pattern, so ``run[1]`` is searched as ``run1``.
        files = [Path(f) for f in sorted(glob.glob(str(root / pattern)))]
    if not files and npz:
        files = [Path(f) for f in sorted(glob.glob(str(root / "*.npz")))]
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
        _write_cell(root, index_state, weight_state, fp8, BACKEND_CONFIGS[backend])
        expected = _loader_verdict(root, pattern, npz)
        (local,) = local_specs_for(backend, str(root))
        cached = check_spec(local, backend)["cached"]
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
    "processor_config.json": ("absent", "W matches index", "processor_config.json"),
    "hf_quant_config.json": ("absent", "W matches index", "hf_quant_config.json"),
    "packed_manifest.json": ("absent", "W matches index", "packed_manifest.json"),
}
#: Optional files the targets above create before their kind is varied: a
#: Phonon manifest, so a readable one redirects the load.
OPTIONAL_CONTENT = {
    "processor_config.json": "{}",
    "hf_quant_config.json": "{}",
    "packed_manifest.json": json.dumps({"format": "sttg1a-byteplane-tar-zstd-v1"}),
}
#: Cells where the check refuses what the loader would load: one rule for every
#: file the check reads (present but unusable is unmet), and any manifest is
#: refused rather than modelling which ones redirect the load. Pinned so the
#: set cannot grow silently.
STRICTER = {
    *(
        (b, "hf_quant_config.json", k)
        for b in ("cohere", "nemotron")
        for k in ("dangling symlink", "directory", "fifo")
    ),
    ("cohere", "processor_config.json", "dangling symlink"),
    *(
        (b, "packed_manifest.json", k)
        for b in ("cohere", "nemotron")
        for k in ("dangling symlink", "directory", "fifo", "unreadable")
    ),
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


#: The ``model_type`` values each backend's decode path serves.
SERVED_TYPES = {"cohere": {"cohere_asr_v2"}, "nemotron": {"nemotron_asr", "nemotron_asr_streaming"}}


def _config_loads(root: Path, backend: str) -> bool:
    """Whether the backend's loader gets a usable config: a regular, readable
    JSON object of an architecture the backend serves."""
    path = root / "config.json"
    if not path.is_file():
        return False
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    return _served(config, backend)


def _served(config: dict, backend: str) -> bool:
    model_type = config.get("model_type")
    return isinstance(model_type, str) and model_type in SERVED_TYPES[backend]


def _readable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.R_OK)


def _optional_files_load(root: Path, backend: str) -> bool:
    """Whether the optional files the load opens let it through as this
    backend's class (see the module docstring for when each is opened)."""
    processor = root / "processor_config.json"
    if backend == "cohere" and processor.exists() and not _readable_file(processor):
        return False
    quant = root / "hf_quant_config.json"
    if quant.is_file() and not os.access(quant, os.R_OK):
        return False
    manifest = root / "packed_manifest.json"
    if _readable_file(manifest):
        fmt = json.loads(manifest.read_text()).get("format", "")
        if str(fmt).startswith("sttg1a-"):
            return False
    return True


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
    _write_cell(root, index_state, weight_state, False, BACKEND_CONFIGS[backend])
    if name in OPTIONAL_CONTENT:
        (root / name).write_text(OPTIONAL_CONTENT[name])
    _make_kind(root / name, kind)
    try:
        expected = (
            _loader_verdict(root, pattern, npz)
            and _config_loads(root, backend)
            and _optional_files_load(root, backend)
        )
        if (backend, target, kind) in STRICTER:
            assert expected, "a STRICTER cell must be one the loader takes"
            expected = False
        usable = kind in ("regular", "symlink to file")
        if (
            usable
            and target not in ("packed_manifest.json",)
            and not (target == "npz file" and not npz)
        ):
            assert expected, "the cell must be loadable when the file is usable"
        (serve_spec,) = import_backend(backend).module.prefetch_specs(str(root))

        def verdicts():
            bare = missing_required(root, serve_spec.required) == []
            (local,) = local_specs_for(backend, str(root))
            cached = check_spec(local, backend)["cached"]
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
    (``load_config`` parses it, ``load_model`` calls ``config.get``, and the
    backend serves only its own ``model_type`` values)."""
    try:
        config = json.loads((root / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict) or not _served(config, "nemotron"):
        return None  # ``load_checked`` would load another architecture's class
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


# --- whisper's weights: the first name that exists, then that one must load -------
#
# ``mlx_whisper.load_models.load_model`` (0.4.3): ``wf = weights.safetensors``;
# ``if not wf.exists(): wf = weights.npz``; ``mx.load(wf)``. ``Path.exists``
# follows a symlink, so a dangling one does not exist and the npz is used.

WHISPER_KINDS = ("absent", *KINDS)
WHISPER_SF, WHISPER_NPZ = "weights.safetensors", "weights.npz"


def _whisper_loader_verdict(root: Path) -> bool:
    """Independent model of the loader: ``os.path.exists`` picks the file, then
    the load needs a regular, readable file (a FIFO would block, never opened)."""
    wf = root / WHISPER_SF
    if not os.path.exists(wf):
        wf = root / WHISPER_NPZ
    return os.path.isfile(wf) and os.access(wf, os.R_OK)


def _place(path: Path, kind: str) -> None:
    if kind == "absent":
        return
    path.write_bytes(b"weights")
    _make_kind(path, kind)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("npz", WHISPER_KINDS)
@pytest.mark.parametrize("safetensors", WHISPER_KINDS)
def test_whisper_weights_follow_the_loaders_precedence(safetensors, npz, tmp_path):
    """{weights.safetensors} x {weights.npz} over every file kind, through the bare
    predicate, ``prefetch --check`` and serve-time resolution: each equals the
    loader model, so a snapshot whose loader would open an unusable
    ``weights.safetensors`` is never called ready because of a usable npz."""
    from stt_server.backends import mlx_whisper
    from stt_server.backends._mlx_loader import resolve_checked
    from stt_server.prefetch import check_spec, local_specs_for

    root = tmp_path / "snap"
    root.mkdir()
    (root / "config.json").write_text("{}")
    _place(root / WHISPER_SF, safetensors)
    _place(root / WHISPER_NPZ, npz)
    try:
        expected = _whisper_loader_verdict(root)
        (spec,) = mlx_whisper.prefetch_specs(str(root))
        assert FirstExisting((WHISPER_SF, WHISPER_NPZ)) in spec.required

        def verdicts():
            bare = missing_required(root, spec.required) == []
            (local,) = local_specs_for("mlx", str(root))
            cached = check_spec(local, "mlx")["cached"]
            try:
                resolve_checked(spec, backend="mlx")
                served = True
            except FileNotFoundError:
                served = False
            return bare, cached, served

        assert _bounded(root, verdicts) == (expected, expected, expected)
    finally:
        _release_fifos(root)
        for p in root.iterdir():
            if not p.is_symlink():
                p.chmod(0o700)


def test_whisper_precedence_table_is_not_degenerate():
    """The cells the finding named: a directory, FIFO or unreadable
    ``weights.safetensors`` beside a usable npz is unmet; a dangling one falls
    through to the npz (``exists`` is False)."""
    import tempfile

    for sf, ok in [
        ("directory", False),
        ("fifo", False),
        ("unreadable", False),
        ("dangling symlink", True),
        ("absent", True),
    ]:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _place(root / WHISPER_SF, sf)
            _place(root / WHISPER_NPZ, "regular")
            entry = FirstExisting((WHISPER_SF, WHISPER_NPZ))
            got = _bounded(root, lambda r=root, e=entry: missing_required(r, (e,)) == [])
            assert got is ok is _whisper_loader_verdict(root), sf
            _release_fifos(root)
            for p in root.iterdir():
                if not p.is_symlink():
                    p.chmod(0o700)


# --- reading a JSON file never opens a non-regular file by name -------------------


@pytest.mark.parametrize("name", ["config.json", INDEX])
def test_a_json_file_swapped_for_a_fifo_after_the_check_is_never_read(name, tmp_path, monkeypatch):
    """``file_state`` says usable, then the file is replaced by a FIFO before it
    is opened: the read returns "unusable" at once instead of blocking on the
    FIFO (it is opened non-blocking and checked on the descriptor)."""
    from stt_server import snapshot

    root = tmp_path / "snap"
    root.mkdir()
    target = root / name
    target.write_text(json.dumps({"weight_map": {"a": "model.safetensors"}}))
    real = snapshot._usable

    def usable_then_swap(path):
        verdict = real(path)
        if Path(path) == target and verdict:
            target.unlink()
            os.mkfifo(target)
        return verdict

    monkeypatch.setattr(snapshot, "_usable", usable_then_swap)
    try:
        if name == "config.json":
            got = _bounded(root, lambda: read_json_object(target))
            assert got is None
        else:
            (root / "model.safetensors").write_text("[]")
            got = _bounded(root, lambda: missing_required(root, (SafetensorsWeights(),)))
            assert got != []
        assert target.is_fifo()
    finally:
        _release_fifos(root)


# --- what a SnapshotSpec may say --------------------------------------------------


@pytest.mark.parametrize(
    "required",
    [
        ("*.json",),
        ("sub/config.json",),
        (("weights.safetensors", "weights.npz"),),
        (RequiredIfConfig("model_type", "x", ("tokenizer.json",)),),
        (RequiredIfConfig("model_type", "x", ("*.json",)), "config.json"),
        (FirstExisting(()),),
    ],
)
def test_a_spec_refuses_entries_the_check_cannot_honour(required):
    """A string entry is one literal top-level name (no glob, no path, no tuple
    of alternatives), and an entry that calls a bad ``config.json`` met needs a
    config entry beside it, which reports that fault."""
    from stt_server.snapshot import SnapshotSpec

    with pytest.raises(ValueError):
        SnapshotSpec("org/x", required=required)


def test_string_entries_match_one_top_level_name_only(tmp_path):
    """One rule for every entry: top level only. A string matches exactly its
    name (a hidden name only when named); a file of that name in a
    subdirectory does not count."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "tokenizer.json").write_text("{}")
    (tmp_path / ".hidden.json").write_text("{}")
    assert missing_required(tmp_path, ("tokenizer.json",)) != []
    assert missing_required(tmp_path, (".hidden.json",)) == []


# --- each required entry owns validate / describe / met ------------------------------

#: One of each entry class, built so its words are the interesting ones.
_ENTRY_DESCRIPTIONS = [
    ("plain.json", "plain.json"),
    (
        SafetensorsWeights(),
        "*.safetensors weights (every shard of a sharded set, exactly the files "
        "model.safetensors.index.json names)",
    ),
    (
        SafetensorsWeights(pattern="model*.safetensors", npz_fallback=True, globbed_path=True),
        "model*.safetensors weights (every shard of a sharded set, exactly the files "
        "model.safetensors.index.json names, or *.npz; the directory path must not "
        "contain *, ? or [)",
    ),
    (
        RequiredIfConfig("model_type", "x", ("a.json", "b.json")),
        "a.json and b.json (config.json model_type is 'x')",
    ),
    (FirstExisting(("a.json",)), "a.json"),
    (
        FirstExisting(("a.json", "b.json", "c.json")),
        "a.json (or, when it does not exist, b.json (or, when it does not exist, c.json))",
    ),
    (UsableIfPresent(("a.json", "b.json")), "a.json and b.json (usable when present)"),
    (
        UsableIfPresent(("a.json", "b.json"), json_objects=("a.json", "b.json")),
        "a.json and b.json (usable when present; a.json and b.json a JSON object)",
    ),
    (NotPhonon(), "a checkpoint mlx-audio does not load as Phonon (no packed_manifest.json)"),
    (ConfigObject(), "config.json (a JSON object)"),
    (
        ConfigIn("model_type", ("a", "b")),
        "config.json (a JSON object whose model_type is one of ['a', 'b'])",
    ),
]

_ENTRY_CLASSES = [
    SafetensorsWeights,
    RequiredIfConfig,
    FirstExisting,
    UsableIfPresent,
    NotPhonon,
    ConfigObject,
    ConfigIn,
]


def _entry_gaps(cls) -> list[str]:
    """What ``cls`` fails to provide. ``describe`` and ``met`` must be its own: the
    ``_Entry`` base raises ``NotImplementedError`` for both, so an inherited one is
    a gap (``validate`` defaults to accepting everything, which is a valid choice)."""
    from stt_server import snapshot

    gaps = [name for name in ("validate", "describe", "met") if not callable(getattr(cls, name))]
    gaps += [
        name for name in ("describe", "met") if getattr(cls, name) is getattr(snapshot._Entry, name)
    ]
    return gaps


@pytest.mark.parametrize("cls", _ENTRY_CLASSES, ids=lambda c: c.__name__)
def test_every_entry_class_has_validate_describe_and_met(cls):
    """The three callers dispatch through these methods, not through isinstance."""
    assert _entry_gaps(cls) == []


def test_an_entry_class_that_inherits_describe_and_met_fails_the_interface_check():
    from stt_server import snapshot

    class _Empty(snapshot._Entry):
        pass

    assert _entry_gaps(_Empty) == ["describe", "met"]


def test_required_entry_is_derived_from_the_entry_base_so_a_new_class_cannot_drift():
    import typing

    from stt_server import snapshot

    assert typing.get_args(snapshot.RequiredEntry) == (str, snapshot._Entry)

    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    # ``__subclasses__`` lists only classes whose module is loaded, so load every
    # module of the package first (the result must not depend on test order). A
    # module whose optional third-party extra is missing is skipped; an import
    # failure inside stt_server itself, or any other error, is real.
    import importlib
    import pkgutil

    import stt_server

    for info in pkgutil.walk_packages(stt_server.__path__, "stt_server."):
        try:
            importlib.import_module(info.name)
        except ImportError as exc:
            # Only a missing third-party package is an absent optional extra; a
            # failed import inside stt_server itself is a real defect.
            if (exc.name or "").split(".")[0] == "stt_server" or not exc.name:
                raise

    # Shipped code is any module of the stt_server package (a backend may define an
    # entry class too). A throwaway subclass defined in a test lingers until
    # collected; its module is the test's, so it is not counted.
    public = {
        c
        for c in subclasses(snapshot._Entry)
        if c is not snapshot._PlainFile
        and (c.__module__ == "stt_server" or c.__module__.startswith("stt_server."))
    }
    assert public == set(_ENTRY_CLASSES), "list the new entry class in _ENTRY_CLASSES"


@pytest.mark.parametrize(("entry", "words"), _ENTRY_DESCRIPTIONS, ids=lambda v: str(v)[:40])
def test_describe_required_words_are_unchanged_for_every_entry(entry, words):
    """The words in an error message are the user-visible half of the verdict."""
    assert describe_required(entry) == words
    if not isinstance(entry, str):
        assert entry.describe() == words


@pytest.mark.parametrize(
    ("entry", "needs", "provides"),
    [
        (SafetensorsWeights(), False, False),
        (FirstExisting(("a.json",)), False, False),
        (UsableIfPresent(("a.json",)), False, False),
        (RequiredIfConfig("k", "v", ("a.json",)), True, False),
        (NotPhonon(), True, False),
        (ConfigObject(), False, True),
        (ConfigIn("k", ("v",)), False, True),
    ],
    ids=lambda v: type(v).__name__ if not isinstance(v, bool) else str(v),
)
def test_config_flags_say_which_entries_need_and_provide_a_config(entry, needs, provides):
    assert (entry.needs_config, entry.provides_config) == (needs, provides)


@pytest.mark.parametrize(
    "needing",
    [RequiredIfConfig("k", "v", ("a.json",)), NotPhonon()],
    ids=lambda e: type(e).__name__,
)
@pytest.mark.parametrize(
    "providing", [ConfigObject(), ConfigIn("k", ("v",))], ids=lambda e: type(e).__name__
)
def test_the_needs_config_rule_is_over_the_whole_required_tuple(needing, providing):
    """An entry that defers to the config entry is refused alone, accepted with
    either config entry anywhere in the tuple, and a config entry alone is fine."""
    from stt_server.snapshot import SnapshotSpec

    with pytest.raises(ValueError, match="ConfigObject or ConfigIn"):
        SnapshotSpec("org/x", required=(needing, "tokenizer.json"))
    SnapshotSpec("org/x", required=(needing, providing))
    SnapshotSpec("org/x", required=(providing, "tokenizer.json", needing))
    SnapshotSpec("org/x", required=(providing,))


def test_a_string_entry_is_validated_and_met_like_a_plain_file(tmp_path):
    """The one place a bare string is handled: the plain-file rules hold for it
    in validation, in the verdict and in the words."""
    from stt_server.snapshot import SnapshotSpec

    SnapshotSpec("org/x", required=("tokenizer.json",))
    for bad in ("*.json", "sub/x.json", "..", ""):
        with pytest.raises(ValueError):
            SnapshotSpec("org/x", required=(bad,))
    assert missing_required(tmp_path, ("tokenizer.json",)) == ["tokenizer.json"]
    (tmp_path / "tokenizer.json").write_text("{}")
    assert missing_required(tmp_path, ("tokenizer.json",)) == []
    assert describe_required("tokenizer.json") == "tokenizer.json"


@pytest.mark.parametrize("entry", [3, None, ("a.json", "b.json"), b"a.json", object()])
def test_an_unknown_entry_type_is_a_value_error_in_a_spec(entry):
    from stt_server.snapshot import SnapshotSpec

    with pytest.raises(ValueError, match="unknown required entry"):
        SnapshotSpec("org/x", required=(entry,))


def test_not_phonon_owns_the_phonon_constants():
    assert NotPhonon.PHONON_CONFIG_SCHEMA == "fermion.phonon/1"
    assert NotPhonon.PACKED_MANIFEST == "packed_manifest.json"
    import stt_server.snapshot as snapshot

    assert not hasattr(snapshot, "PHONON_CONFIG_SCHEMA")
    assert not hasattr(snapshot, "PACKED_MANIFEST")


def test_not_phonon_met_follows_its_own_constants(tmp_path):
    entry = NotPhonon()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x"}))
    assert entry.met(tmp_path, []) is True
    (tmp_path / "packed_manifest.json").write_text("{}")
    assert entry.met(tmp_path, []) is False
    (tmp_path / "packed_manifest.json").unlink()
    (tmp_path / "config.json").write_text(
        json.dumps({"config_schema": NotPhonon.PHONON_CONFIG_SCHEMA})
    )
    assert entry.met(tmp_path, []) is False


def test_met_through_the_entry_equals_the_verdict_of_missing_required(tmp_path):
    """``missing_required`` is the entry's ``met`` plus its ``describe``, nothing else."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x"}))
    (tmp_path / "model.safetensors").write_text("[]")
    entries = [p for p in tmp_path.iterdir()]
    for entry in (
        SafetensorsWeights(),
        ConfigObject(),
        ConfigIn("model_type", ("x",)),
        NotPhonon(),
    ):
        assert entry.met(tmp_path, entries) is True
        assert missing_required(tmp_path, (entry,)) == []
    for entry in (ConfigIn("model_type", ("y",)), FirstExisting(("absent.json",))):
        assert entry.met(tmp_path, entries) is False
        assert missing_required(tmp_path, (entry,)) == [entry.describe()]


# --- a glob character in the directory's own path ------------------------------------

# The generic loader (Nemotron) globs ``str(model_path / "*.safetensors")``, so a
# directory named ``run[1]`` is searched as ``run1``; Cohere's ``Path.glob`` lists
# the directory itself and is unaffected. The predicate refuses every such path
# for the generic loader, including ``a*b`` where the glob does find the files but
# could as well match another directory's: it is never safe to guess.


@pytest.mark.parametrize("dirname", ["plain", "run[1]", "a*b", "x?y", "[v2]", "run]1["])
@pytest.mark.parametrize("backend", sorted(_REAL))
def test_a_glob_character_in_the_directory_path_is_refused_for_the_generic_loader(
    backend, dirname, tmp_path
):
    from stt_server.backends import import_backend
    from stt_server.backends._mlx_loader import resolve_checked
    from stt_server.prefetch import check_spec, local_specs_for

    pattern, npz = _REAL[backend]
    root = tmp_path / dirname
    _write_cell(root, "absent", "W matches index", False, BACKEND_CONFIGS[backend])
    loader_finds_files = _loader_verdict(root, pattern, npz)
    expected = backend == "cohere" or not glob.has_magic(dirname)
    if not expected:
        # Refusing a path the loader happens to read is allowed; accepting one
        # it does not read is the defect.
        assert glob.has_magic(dirname)
    else:
        assert loader_finds_files
    (local,) = local_specs_for(backend, str(root))
    (serve_spec,) = import_backend(backend).module.prefetch_specs(str(root))
    try:
        resolve_checked(serve_spec, backend=backend)
        served = True
    except FileNotFoundError:
        served = False
    assert check_spec(local, backend)["cached"] is served is expected
    if backend == "nemotron" and dirname in ("run[1]", "[v2]"):
        assert not loader_finds_files and not expected  # the case the entry exists for


# --- what an optional JSON file holds ----------------------------------------------

# The loaders open these files only when present, parse them and index the result:
# Cohere ``post_load_hook`` does ``json.loads(text).get("feature_extractor", {})``
# then ``.get("dither", ...)`` on that; ``prepare_modelopt_weights`` does
# ``json.loads(text)`` then ``.get("producer")``. A readable file of the wrong JSON
# shape therefore passes the open and fails the ``.get``.

OPTIONAL_JSON = {
    "empty object": "{}",
    "object": '{"feature_extractor": {"dither": 0.0}}',
    "list": "[]",
    "string": '"x"',
    "number": "1",
    "null": "null",
    "not json": "{broken",
    "feature_extractor a list": '{"feature_extractor": []}',
    "feature_extractor null": '{"feature_extractor": null}',
    "feature_extractor an object": '{"feature_extractor": {}}',
}


def _processor_config_loads(text: str) -> bool:
    try:
        settings = json.loads(text).get("feature_extractor", {})
        settings.get("dither", 1e-5)
    except (ValueError, AttributeError):
        return False
    return True


def _hf_quant_config_loads(text: str) -> bool:
    try:
        (json.loads(text).get("producer") or {}).get("name", "")
    except (ValueError, AttributeError):
        return False
    return True


@pytest.mark.parametrize("content", sorted(OPTIONAL_JSON))
@pytest.mark.parametrize(
    ("backend", "name"),
    [
        ("cohere", "processor_config.json"),
        ("cohere", "hf_quant_config.json"),
        ("nemotron", "hf_quant_config.json"),
    ],
)
def test_an_optional_json_file_must_be_the_shape_the_loader_indexes(
    backend, name, content, tmp_path
):
    from stt_server.backends import import_backend
    from stt_server.backends._mlx_loader import resolve_checked
    from stt_server.prefetch import check_spec, local_specs_for

    pattern, npz = _REAL[backend]
    root = tmp_path / "snap"
    _write_cell(root, "absent", "W matches index", False, BACKEND_CONFIGS[backend])
    text = OPTIONAL_JSON[content]
    (root / name).write_text(text)
    loads = _processor_config_loads if name == "processor_config.json" else _hf_quant_config_loads
    expected = loads(text) and _loader_verdict(root, pattern, npz)
    (serve_spec,) = import_backend(backend).module.prefetch_specs(str(root))
    (local,) = local_specs_for(backend, str(root))
    try:
        resolve_checked(serve_spec, backend=backend)
        served = True
    except FileNotFoundError:
        served = False
    assert (missing_required(root, serve_spec.required) == []) is expected
    assert check_spec(local, backend)["cached"] is served is expected
