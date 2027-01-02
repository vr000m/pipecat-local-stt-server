from __future__ import annotations

import asyncio
import gzip
import json
import os
import sys
import threading
from types import ModuleType

import pytest

from stt_server import _hub, prefetch
from stt_server.backends import DEFAULT_TINYASR_PACK, TINYASR_LIBRARY_ENV, TINYASR_PACK_ENV
from stt_server.backends import tinyasr as T
from stt_server.backends._language import UnsupportedLanguageError
from stt_server.snapshot import SnapshotSpec
from stt_server.supervise import classify_startup_error


def write_assets(path, spec):
    path.mkdir(parents=True, exist_ok=True)
    for name, data in zip(spec.required, (b"recognizer", b"vad"), strict=True):
        (path / name).write_bytes(gzip.compress(data))


def test_nested_snapshot_keeps_dynamic_resolution_at_the_hub_root():
    def weight_files(config):
        return (config["weights"],)

    args = ("org/repo", None, ("config.json",), ("config.json",), "model", weight_files)
    assert SnapshotSpec(*args).resolve is weight_files
    with pytest.raises(ValueError, match="fixed file names"):
        SnapshotSpec(*args, hub_subdirectory="models")


class FakeLibrary:
    codes = (b"ru", b"en", b"uz-Latn")
    word_json = b'[{"text":"Hello"},{"text":"," ,"join":true},{"text":"world!"}]'

    def __init__(self):
        self.calls = []
        self.results = []
        self.samples = []
        self.lang = None

    def tinyasr_load(self, recognizer, recognizer_len, vad, vad_len, error, error_len):
        assert (recognizer, vad) == (b"recognizer", b"vad")
        assert (recognizer_len, vad_len) == (len(recognizer), len(vad))
        self.calls.append("load")
        return 1

    def tinyasr_lang_count(self, model):
        return len(self.codes)

    def tinyasr_lang(self, model, i):
        return self.codes[i]

    def tinyasr_file_new(self, model, lang, beam, error, error_len):
        self.lang = lang
        self.results = [self.word_json, None]
        return 2

    def tinyasr_file_push(self, file, samples, size):
        self.samples = list(samples[:size])

    def tinyasr_file_finish(self, file):
        self.calls.append("finish")

    def tinyasr_file_next(self, file):
        return self.results.pop(0)

    def tinyasr_file_free(self, file):
        self.calls.append("file free")

    def tinyasr_free(self, model):
        self.calls.append("model free")


@pytest.fixture
def library(monkeypatch):
    lib = FakeLibrary()
    monkeypatch.setattr(T, "_load_library", lambda: lib)
    return lib


@pytest.mark.asyncio
async def test_hub_and_local_artifact_roots(monkeypatch, tmp_path, library):
    monkeypatch.setenv(TINYASR_PACK_ENV, "fr-de")
    (spec,) = T.prefetch_specs(None)
    assert spec.revision == "444b8ff30da9237f4b0e9532bf483d158dde40cb"
    assert spec.allow_patterns == ("models/fr-de.tzf.gz", "models/silero_vad.onnx.gz")
    snapshot = tmp_path / "snapshot"
    model_dir = snapshot / "models"
    write_assets(snapshot, spec)  # A pack in the repository root is misplaced.
    calls = []

    def download(received, *, local_files_only=False):
        assert received == spec
        calls.append(local_files_only)
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", ModuleType("huggingface_hub"))
    monkeypatch.setattr(_hub, "snapshot_download", download)
    assert not prefetch.check_spec(spec, "tinyasr")["cached"]
    backend = T.TinyASRBackend()
    with pytest.raises(FileNotFoundError) as error:
        await backend.start()
    assert classify_startup_error(error.value)[0] == "ModelInvalidError"

    write_assets(model_dir, spec)
    selected_pack = model_dir / spec.required[0]
    blob = snapshot / "pack-blob"
    selected_pack.rename(blob)
    selected_pack.symlink_to(blob)
    (model_dir / "en-ru-uk.tzf.gz").write_bytes(b"another cached pack")
    size = sum((model_dir / name).stat().st_size for name in spec.required)
    for row in (prefetch.fetch_spec(spec, None, "tinyasr"), prefetch.check_spec(spec, "tinyasr")):
        assert row["path"] == str(model_dir)
        assert row["size_bytes"] == size
    await backend.start()
    await backend.close()
    assert calls == [True, False, False, True, False]

    local = T.TinyASRBackend(model=str(model_dir))
    (local_spec,) = prefetch.local_specs_for("tinyasr", str(model_dir))
    for row in (
        prefetch.fetch_spec(local_spec, None, "tinyasr"),
        prefetch.check_spec(local_spec, "tinyasr"),
    ):
        assert row["path"] == str(model_dir)
        assert row["size_bytes"] == size
    await local.start()
    await local.close()
    assert calls == [True, False, False, True, False]


@pytest.mark.parametrize(
    ("codes", "requested", "expected"),
    [
        ((b"ru", b"en"), None, b"en"),
        ((b"ru", b"en"), "auto", b"en"),
        ((b"ru", b"uk"), "auto", b"ru"),
        ((b"en", b"uz-Latn", b"uz-Cyrl"), "UZ-cyrl", b"uz-Cyrl"),
        ((b"en", b"ru"), "en-US", b"en"),
    ],
)
def test_native_words_and_language(library, codes, requested, expected):
    library.codes = codes
    model = T._NativeModel(library, b"recognizer", b"vad", pack=DEFAULT_TINYASR_PACK)
    assert model.decode(b"\x00\x80\x00\x40", requested, lambda: False) == "Hello, world!"
    assert library.lang == expected
    assert library.samples == [-1.0, 0.5]
    with pytest.raises(UnsupportedLanguageError):
        model.decode(b"\0\0", "xx-Latn", lambda: False)
    assert library.calls == ["load", "finish", "file free"]


@pytest.mark.asyncio
async def test_cancelled_decode_retains_model_until_the_file_is_closed(
    monkeypatch, tmp_path, library
):
    (spec,) = T.prefetch_specs(str(tmp_path))
    write_assets(tmp_path, spec)
    backend = T.TinyASRBackend(model=str(tmp_path))
    entered = threading.Event()
    release = threading.Event()
    freeing = threading.Event()
    finish_free = threading.Event()
    next_calls = []

    def blocked_decode(file):
        next_calls.append(file)
        entered.set()
        assert release.wait(5)
        return FakeLibrary.tinyasr_file_next(library, file)

    def blocked_free(model):
        freeing.set()
        assert finish_free.wait(5)
        FakeLibrary.tinyasr_free(library, model)

    monkeypatch.setattr(library, "tinyasr_file_next", blocked_decode)
    monkeypatch.setattr(library, "tinyasr_free", blocked_free)
    await backend.start()
    monkeypatch.setattr(
        backend, "_drain_inflight", lambda *args: asyncio.sleep(0)
    )  # simulate a bounded drain that already timed out
    stream = await backend.open_stream(language="en")
    await stream.feed(b"\0\0" * 1600)
    pending = asyncio.create_task(stream.end())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await stream.cancel()
        await backend.close()
        assert not backend.idle().done()
        assert library.calls == ["load", "finish"]
        release.set()
        assert await asyncio.to_thread(freeing.wait, 3)
        idle = backend.idle()
        assert not idle.done()
        assert next_calls == [2]
        assert library.calls == ["load", "finish", "file free"]
    finally:
        release.set()
        finish_free.set()
    await asyncio.wait_for(idle, 3)
    assert library.calls == ["load", "finish", "file free", "model free"]
    await backend.close()
    assert library.calls.count("model free") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["cancel", "cancel-ready", "abort", "publish"])
async def test_start_handoff_owns_model_through_cleanup(monkeypatch, library, stop):
    backend = T.TinyASRBackend()
    entered = threading.Event()
    release = threading.Event()
    freeing = threading.Event()
    release_free = threading.Event()
    loop_thread = threading.get_ident()
    free_threads = []

    def blocked_load():
        model = T._NativeModel(library, b"recognizer", b"vad", pack=DEFAULT_TINYASR_PACK)
        entered.set()
        assert release.wait(5)
        return model

    def free(handle):
        free_threads.append(threading.get_ident())
        freeing.set()
        assert release_free.wait(5)
        library.calls.append("model free")

    monkeypatch.setattr(backend, "_load_model", blocked_load)
    monkeypatch.setattr(library, "tinyasr_free", free)
    task = asyncio.create_task(backend.start())
    if stop == "cancel-ready":
        loop = asyncio.get_running_loop()
        schedule = loop.call_soon_threadsafe

        def schedule_handoff(callback, *args, **kwargs):
            if args and isinstance(args[-1], T._NativeModel):

                def cancel_ready():
                    callback(*args)
                    task.cancel()

                return schedule(cancel_ready, **kwargs)
            return schedule(callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_soon_threadsafe", schedule_handoff)
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        if stop == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif stop == "abort":
            backend.abort()
        assert not backend.idle().done()
        release.set()
        if stop == "cancel-ready":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
        if stop == "publish":
            await asyncio.wait_for(task, 3)
            await asyncio.wait_for(backend.idle(), 3)
            assert backend._native is not None
            assert not freeing.is_set()
            closing = asyncio.create_task(backend.close())
        else:
            if stop == "abort":
                with pytest.raises(RuntimeError, match="startup was aborted"):
                    await asyncio.wait_for(task, 3)
        assert await asyncio.to_thread(freeing.wait, 3)
        idle = backend.idle()
        assert not idle.done()
        assert free_threads[0] != loop_thread
    finally:
        release.set()
        release_free.set()
    await asyncio.wait_for(idle, 3)
    if stop == "publish":
        await closing
    assert backend._native is None
    assert library.calls == ["load", "model free"]


def test_start_cancelled_before_loop_close_releases_model_on_worker(monkeypatch, library):
    backend = T.TinyASRBackend()
    entered = threading.Event()
    release = threading.Event()
    failures = []
    threads = []

    def load():
        threads.append(threading.current_thread())
        model = T._NativeModel(library, b"recognizer", b"vad", pack=DEFAULT_TINYASR_PACK)
        entered.set()
        assert release.wait(5)
        return model

    monkeypatch.setattr(backend, "_load_model", load)
    monkeypatch.setattr(threading, "excepthook", failures.append)

    async def cancel_start():
        task = asyncio.create_task(backend.start())
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(cancel_start())
        assert backend._inflight_count == 1
    finally:
        release.set()
        if threads:
            threads[0].join(timeout=3)
    assert not threads[0].is_alive()
    assert failures == []
    assert backend._inflight_count == 0
    assert library.calls == ["load", "model free"]


def test_bad_native_output_still_releases_file(library):
    library.word_json = b"bad JSON"
    model = T._NativeModel(library, b"recognizer", b"vad", pack=DEFAULT_TINYASR_PACK)
    with pytest.raises(ValueError):
        model.decode(b"\0\0", None, lambda: False)
    assert library.calls == ["load", "finish", "file free"]


def test_abi_mismatch_stops_before_binding_model_functions(monkeypatch):
    class WrongVersion:
        @staticmethod
        def tinyasr_version():
            return 9

    monkeypatch.setenv(TINYASR_LIBRARY_ENV, "/tmp/library")
    monkeypatch.setattr(T.ctypes, "CDLL", lambda _: WrongVersion())
    with pytest.raises(T.ConfigError, match="ABI 9"):
        T._load_library()


@pytest.mark.parametrize("use_override", [False, True])
def test_dlopen_prefers_override_over_the_installed_library(monkeypatch, tmp_path, use_override):
    bundled = tmp_path / "bundled.dylib"
    bundled.touch()
    override = tmp_path / "custom.dylib"
    monkeypatch.setattr(T, "_BUNDLED_LIBRARY", bundled)
    monkeypatch.delenv(TINYASR_LIBRARY_ENV, raising=False)
    if use_override:
        monkeypatch.setenv(TINYASR_LIBRARY_ENV, str(override))

    requested = []

    def dlopen(path):
        requested.append(path)
        raise OSError("simulated loader error")

    monkeypatch.setattr(T.ctypes, "CDLL", dlopen)
    with pytest.raises(T.ConfigError, match="simulated loader error"):
        T._load_library()
    assert requested == [str(override if use_override else bundled)]


@pytest.mark.asyncio
@pytest.mark.parametrize("loaded", ["en-ru-uk", "en-es"])
async def test_wire_identity_uses_loaded_pack_for_hello_and_status(
    monkeypatch, tmp_path, library, loaded
):
    from stt_server import protocol as P
    from stt_server.client import TranscriptionClient
    from stt_server.server import ServerConfig, TranscriptionServer

    monkeypatch.setenv(TINYASR_PACK_ENV, loaded)
    model = str(tmp_path / "model")
    (spec,) = T.prefetch_specs(model)
    write_assets(tmp_path / "model", spec)
    server = TranscriptionServer(
        T.TinyASRBackend(model=model), ServerConfig(host="127.0.0.1", port=0)
    )
    await server.start()
    client = TranscriptionClient(host="127.0.0.1", port=server.listening_port())
    try:
        monkeypatch.setenv(TINYASR_PACK_ENV, "changed-after-start")
        identity = {"name": "tinyasr", "model": model, "pack": loaded}
        assert (await client.connect())["backend"] == identity
        await client.status()
        async for message in client.events():
            if message["type"] == P.EVT_SERVER_STATUS:
                assert message["backend"] == identity
                break
        else:
            pytest.fail("server did not send status")
    finally:
        await client.close()
        await server.shutdown()


@pytest.mark.parametrize("asset", [0, 1])
@pytest.mark.parametrize("form", ["exact", "oversize", "concatenated", "truncated", "bad-gzip"])
def test_native_start_caps_and_validates_both_decompressed_assets(
    tmp_path, monkeypatch, library, asset, form
):
    (spec,) = T.prefetch_specs(str(tmp_path))
    write_assets(tmp_path, spec)
    original = (b"recognizer", b"vad")[asset]
    content = {
        "exact": gzip.compress(original),
        "oversize": gzip.compress(original + b"x"),
        "concatenated": gzip.compress(original) + gzip.compress(b"x"),
        "truncated": gzip.compress(original)[:-4],
        "bad-gzip": b"not gzip",
    }[form]
    (tmp_path / spec.required[asset]).write_bytes(content)
    monkeypatch.setattr(T, "_MAX_RECOGNIZER_BYTES", len(b"recognizer"), raising=False)
    monkeypatch.setattr(T, "_MAX_VAD_BYTES", len(b"vad"), raising=False)
    backend = T.TinyASRBackend(model=str(tmp_path))
    if form == "exact":
        backend._load_model().close()
        assert library.calls == ["load", "model free"]
    else:
        with pytest.raises((ValueError, OSError, EOFError)) as error:
            backend._load_model()
        assert classify_startup_error(error.value)[0] == "ModelInvalidError"
        assert not library.calls


@pytest.mark.parametrize("asset", [0, 1])
@pytest.mark.parametrize("replacement", ["fifo", "directory", "missing", "regular"])
def test_asset_replaced_after_the_snapshot_check_cannot_block_startup(
    tmp_path, monkeypatch, library, asset, replacement
):
    (spec,) = T.prefetch_specs(str(tmp_path))
    write_assets(tmp_path, spec)
    path = tmp_path / spec.required[asset]
    content = path.read_bytes()
    target = tmp_path / "replacement"
    resolve = T.resolve_checked

    def resolve_then_replace(*args, **kwargs):
        resolved = resolve(*args, **kwargs)
        path.unlink()
        path.symlink_to(target)
        if replacement == "fifo":
            os.mkfifo(target)
        elif replacement == "directory":
            target.mkdir()
        elif replacement == "regular":
            target.write_bytes(content)
        return resolved

    monkeypatch.setattr(T, "resolve_checked", resolve_then_replace)
    outcome = []

    def load():
        try:
            T.TinyASRBackend(model=str(tmp_path))._load_model().close()
            outcome.append(None)
        except (OSError, RuntimeError, ValueError) as exc:
            outcome.append(exc)

    worker = threading.Thread(target=load, daemon=True)
    worker.start()
    worker.join(5)
    if worker.is_alive():
        os.close(os.open(target, os.O_RDWR | os.O_NONBLOCK))  # release the blocked open
        worker.join(5)
        pytest.fail("the asset open blocked")
    (error,) = outcome
    if replacement == "regular":
        assert error is None
        assert library.calls == ["load", "model free"]
    else:
        assert classify_startup_error(error)[0] == "ModelInvalidError"
        assert not library.calls


@pytest.mark.parametrize("model", ["/local/pack", "org/pack", T.DEFAULT_TINYASR_MODEL])
@pytest.mark.parametrize("missing", [None, "numpy", "huggingface_hub"])
def test_tinyasr_dependencies_follow_the_shared_model_resolution(monkeypatch, model, missing):
    import builtins

    imports = []
    existing_import = builtins.__import__

    def controlled_import(name, *args, **kwargs):
        if name in {"numpy", "huggingface_hub"}:
            imports.append(name)
            if name == missing:
                raise ModuleNotFoundError(name)
        return existing_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", controlled_import)
    for name in ("numpy", "huggingface_hub"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    local = model.startswith("/")
    if missing == "numpy" or (missing == "huggingface_hub" and not local):
        with pytest.raises(ModuleNotFoundError, match="tinyasr.*extra"):
            T._check_dependencies(model)
    else:
        T._check_dependencies(model)
    assert imports == (["numpy"] if local or missing == "numpy" else ["numpy", "huggingface_hub"])


# Invariant: the preflight the checkout's scripts call and startup make the same
# checks. State space: entry {check_runtime, _load_model} x fault {none, packages,
# pack, library}, and the model {default, given}. Packages are checked last: the
# repair for them can replace a wheel, so any other fault must be refused first.
@pytest.mark.parametrize("entry", ["check_runtime", "startup"])
@pytest.mark.parametrize("model", ["", "given"])
@pytest.mark.parametrize(
    "fault", [None, "packages", "pack", "library", "packages pack", "packages library"]
)
def test_runtime_preflight_makes_the_checks_startup_makes(
    monkeypatch, tmp_path, library, entry, model, fault
):
    if model:
        model = str(tmp_path)
        write_assets(tmp_path, T.prefetch_specs(model)[0])
    faults = (fault or "").split()
    checked = []

    def dependencies(name):
        checked.append(name)
        if "packages" in faults:
            raise ModuleNotFoundError("packages")

    def load_library():
        if "library" in faults:
            raise T.ConfigError("library")
        return library

    monkeypatch.setattr(T, "_check_dependencies", dependencies)
    monkeypatch.setattr(T, "_load_library", load_library)
    monkeypatch.setattr(T, "resolve_checked", lambda spec, backend: tmp_path)
    if not model:
        write_assets(tmp_path, T.prefetch_specs(None)[0])
    if "pack" in faults:
        monkeypatch.setenv(TINYASR_PACK_ENV, "../pack")

    def run():
        if entry == "check_runtime":
            assert T.check_runtime(model) is library
        else:
            T.TinyASRBackend(model=model)._load_model().close()

    if fault is None:
        run()
    else:
        with pytest.raises(ModuleNotFoundError if fault == "packages" else T.ConfigError):
            run()
        assert not library.calls
    reached = fault in (None, "packages")
    assert checked == ([model or T.DEFAULT_TINYASR_MODEL] if reached else [])


@pytest.mark.parametrize("pack", ["undeclared", None, "fr-de", object(), 3, {"a": 1}])
def test_server_identity_has_an_optional_pack(pack):
    from stt_server.backend import EchoBackend
    from stt_server.server import ServerConfig, TranscriptionServer

    backend = EchoBackend()
    if pack != "undeclared":
        backend.pack = pack
    server = TranscriptionServer(backend, ServerConfig(host="127.0.0.1", port=0))
    identity = {"name": "echo", "model": None}
    if pack == "fr-de":
        identity = {"pack": pack, **identity}
    # The order is part of the JSON a client reads.
    assert json.dumps(server._backend_identity()) == json.dumps(identity)


# Invariant: every output that names the backend names the pack that was loaded
# (serving) or selected (prefetch), and no other backend's output has the field.
@pytest.mark.asyncio
@pytest.mark.parametrize("pack", ["en-ru-uk", "fr-de"])
async def test_ready_and_status_text_report_the_loaded_pack(
    monkeypatch, tmp_path, library, capsys, pack
):
    from stt_server import __main__ as cli
    from stt_server.server import ServerConfig, TranscriptionServer

    monkeypatch.setenv(TINYASR_PACK_ENV, pack)
    model = str(tmp_path / "model")
    write_assets(tmp_path / "model", T.prefetch_specs(model)[0])
    server = TranscriptionServer(
        T.TinyASRBackend(model=model), ServerConfig(host="127.0.0.1", port=0)
    )
    await server.start()
    try:
        monkeypatch.setenv(TINYASR_PACK_ENV, "changed-after-start")
        cli._emit_ready(server)
        line = capsys.readouterr().out
        assert line.startswith(f'{{"pack":"{pack}","event":"ready","backend":"tinyasr",')
        ready = json.loads(line)
        identity = {"name": "tinyasr", "model": model, "pack": pack}
        assert server._backend_identity() == identity
        assert (ready["backend"], ready["model"], ready["pack"]) == ("tinyasr", model, pack)
        endpoint = ["status", "--host", "127.0.0.1", "--port", str(server.listening_port())]
        args = cli._build_parser().parse_args(endpoint)
        await asyncio.to_thread(cli._cmd_status, args)
        assert f"  backend: tinyasr (model: {model}, pack: {pack})\n" in capsys.readouterr().out
    finally:
        await server.shutdown()


@pytest.mark.parametrize("pack", ["en-ru-uk", "fr-de"])
@pytest.mark.parametrize("cached", [False, True])
def test_prefetch_events_report_the_selected_pack(monkeypatch, tmp_path, capfd, pack, cached):
    monkeypatch.setenv(TINYASR_PACK_ENV, pack)
    if cached:
        write_assets(tmp_path, T.prefetch_specs(str(tmp_path))[0])

    def run(check):
        code = prefetch.run_prefetch("tinyasr", str(tmp_path), check=check, json_mode=True)
        return code, [json.loads(line) for line in capfd.readouterr().out.splitlines()]

    code, (check, summary) = run(True)
    assert code == 0
    assert (check["event"], check["cached"], check["pack"]) == ("check", cached, pack)
    assert (summary["event"], summary["cached"], summary["pack"]) == ("summary", cached, pack)
    code, events = run(False)
    assert code == (0 if cached else 1)
    if cached:
        assert (events[-1]["event"], events[-1]["pack"]) == ("complete", pack)


@pytest.mark.asyncio
async def test_identity_outputs_are_unchanged_for_a_backend_without_metadata(capsys):
    from stt_server import __main__ as cli
    from stt_server.backend import EchoBackend
    from stt_server.server import ServerConfig, TranscriptionServer

    server = TranscriptionServer(EchoBackend(), ServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        port = server.listening_port()
        cli._emit_ready(server)
        assert capsys.readouterr().out == (
            '{"event":"ready","backend":"echo","model":null,"host":"127.0.0.1",'
            f'"port":{port},"socket_path":null,"rate":16000,"pid":{os.getpid()}}}\n'
        )
        args = cli._build_parser().parse_args(
            ["status", "--host", "127.0.0.1", "--port", str(port)]
        )
        await asyncio.to_thread(cli._cmd_status, args)
        assert "  backend: echo (model: None)\n" in capsys.readouterr().out
    finally:
        await server.shutdown()


def test_prefetch_events_are_unchanged_for_a_spec_without_a_pack(monkeypatch, tmp_path, capfd):
    (tmp_path / "weights").write_bytes(b"data")
    spec = SnapshotSpec(str(tmp_path), required=("weights",))
    monkeypatch.setattr(prefetch, "local_specs_for", lambda backend, model: [spec])
    row = f'"path":"{tmp_path}","size_bytes":4}}\n'
    result = f'"backend":"mlx","model":"{tmp_path}","cached":true,"size_bytes":4}}\n'
    checked = (
        f'{{"event":"check","repo":"{tmp_path}","revision":null,"kind":"model",'
        f'"required":true,"cached":true,{row}{{"event":"summary",{result}'
    )
    for check, expected in ((True, checked), (False, f'{{"event":"complete",{result}')):
        assert prefetch.run_prefetch("mlx", str(tmp_path), check=check, json_mode=True) == 0
        assert capfd.readouterr().out.endswith(expected)
