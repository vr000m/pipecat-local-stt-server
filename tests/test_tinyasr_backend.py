from __future__ import annotations

import asyncio
import gzip
import sys
import threading
from types import ModuleType

import pytest

from stt_server import _hub, prefetch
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
    monkeypatch.setenv(T.PACK_ENV, "fr-de")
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
    assert prefetch.fetch_spec(spec, None, "tinyasr")["path"] == str(model_dir)
    assert prefetch.check_spec(spec, "tinyasr")["path"] == str(model_dir)
    await backend.start()
    await backend.close()
    assert calls == [True, False, False, True, False]

    local = T.TinyASRBackend(model=str(model_dir))
    (local_spec,) = prefetch.local_specs_for("tinyasr", str(model_dir))
    assert prefetch.check_spec(local_spec, "tinyasr")["path"] == str(model_dir)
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
    model = T._NativeModel(library, b"recognizer", b"vad")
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
async def test_cancelled_start_discards_model(monkeypatch, library):
    backend = T.TinyASRBackend()
    entered = threading.Event()
    release = threading.Event()
    freed = threading.Event()

    def blocked_load():
        model = T._NativeModel(library, b"recognizer", b"vad")
        entered.set()
        assert release.wait(5)
        return model

    def free(handle):
        library.calls.append("model free")
        freed.set()

    monkeypatch.setattr(backend, "_load_model", blocked_load)
    monkeypatch.setattr(library, "tinyasr_free", free)
    task = asyncio.create_task(backend.start())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not backend.idle().done()
    finally:
        release.set()
    await asyncio.wait_for(backend.idle(), 3)
    assert await asyncio.to_thread(freed.wait, 3)
    assert backend._native is None
    assert library.calls == ["load", "model free"]


def test_bad_native_output_still_releases_file(library):
    library.word_json = b"bad JSON"
    model = T._NativeModel(library, b"recognizer", b"vad")
    with pytest.raises(ValueError):
        model.decode(b"\0\0", None, lambda: False)
    assert library.calls == ["load", "finish", "file free"]


def test_abi_mismatch_stops_before_binding_model_functions(monkeypatch):
    class WrongVersion:
        @staticmethod
        def tinyasr_version():
            return 9

    monkeypatch.setenv(T.LIBRARY_ENV, "/tmp/library")
    monkeypatch.setattr(T.ctypes, "CDLL", lambda _: WrongVersion())
    with pytest.raises(T.ConfigError, match="ABI 9"):
        T._load_library()


@pytest.mark.parametrize("use_override", [False, True])
def test_dlopen_prefers_override_over_the_installed_library(monkeypatch, tmp_path, use_override):
    bundled = tmp_path / "bundled.dylib"
    bundled.touch()
    override = tmp_path / "custom.dylib"
    monkeypatch.setattr(T, "_BUNDLED_LIBRARY", bundled)
    monkeypatch.delenv(T.LIBRARY_ENV, raising=False)
    if use_override:
        monkeypatch.setenv(T.LIBRARY_ENV, str(override))

    requested = []

    def dlopen(path):
        requested.append(path)
        raise OSError("simulated loader error")

    monkeypatch.setattr(T.ctypes, "CDLL", dlopen)
    with pytest.raises(T.ConfigError, match="simulated loader error"):
        T._load_library()
    assert requested == [str(override if use_override else bundled)]
