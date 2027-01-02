"""The decode lifecycle every model backend shares: ``DecodeGuardMixin`` (decode-lock
pair, in-flight counter, close() drain) and ``BufferedDecodeStream`` (buffer, one
cancellation flag, the decode skeleton). Lean: nothing is loaded.

The backend list is derived from the registry (``stt_server.backends.BACKENDS``),
so a new backend runs every invariant here without being added by hand."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stt_server.backends import BACKENDS as REGISTRY
from stt_server.backends import DEFAULT_MLX_MODEL, import_backend
from stt_server.backends._thread_util import BufferedDecodeStream, DecodeGuardMixin
from stt_server.backends.mlx_whisper import MLXWhisperBackend

# Every registered backend with a decode stream (echo has neither module nor class).
BACKENDS = [import_backend(name).cls for name, entry in REGISTRY.items() if entry.module]


def test_every_model_backend_is_covered():
    assert {cls.backend_name for cls in BACKENDS} == {n for n, e in REGISTRY.items() if e.module}


@pytest.mark.parametrize("cls", BACKENDS)
def test_backends_share_the_mixin_and_have_no_private_copies(cls):
    assert issubclass(cls, DecodeGuardMixin)
    for name in ("_mark_inflight_start", "_mark_inflight_end", "_wait_inflight_drained"):
        assert name not in vars(cls), f"{cls.__name__} re-defines {name}"


@pytest.mark.parametrize("cls", BACKENDS)
def test_inflight_counter_and_drain(cls):
    async def run():
        backend = cls()
        try:
            assert backend._wait_inflight_drained(0.01) is True
            backend._mark_inflight_start()
            backend._mark_inflight_start()
            assert backend._wait_inflight_drained(0.01) is False
            backend._mark_inflight_end()
            assert backend._wait_inflight_drained(0.01) is False
            backend._mark_inflight_end()
            assert backend._wait_inflight_drained(0.01) is True
            assert isinstance(backend._decode_lock, asyncio.Lock)
        finally:
            await backend.close()

    asyncio.run(run())


@pytest.mark.parametrize("cls", BACKENDS)
def test_close_times_out_and_warns_when_a_decode_never_finishes(cls, caplog, monkeypatch):
    async def run():
        backend = cls()
        monkeypatch.setattr(
            cls,
            "_drain_inflight",
            lambda self, label, log, timeout_s=3.0: DecodeGuardMixin._drain_inflight(
                self, label, log, 0.05
            ),
        )
        backend._mark_inflight_start()  # a decode that never completes
        try:
            await backend.close()
        finally:
            backend._mark_inflight_end()

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())
    assert any("in-flight decode did not finish" in r.message for r in caplog.records)


def test_cli_and_backend_share_one_default_mlx_model():
    from stt_server import __main__ as cli

    assert cli._DEFAULT_MLX_MODEL is DEFAULT_MLX_MODEL
    assert MLXWhisperBackend().model == DEFAULT_MLX_MODEL


@pytest.mark.parametrize("cls", BACKENDS)
def test_thread_start_failure_does_not_leak_the_inflight_count(cls, monkeypatch):
    """The count is taken before the daemon thread starts; if ``Thread.start``
    raises, the decode function (which owns the decrement) never runs."""
    import threading

    backend = cls()

    def boom(self):
        raise RuntimeError("can't start new thread")

    async def run():
        monkeypatch.setattr(threading.Thread, "start", boom)
        with pytest.raises(RuntimeError):
            await backend._run_guarded_decode(lambda: "x", thread_name="t")
        monkeypatch.undo()
        assert backend._inflight_count == 0
        assert backend._wait_inflight_drained(0) is True

        def decode():
            try:
                return "ok"
            finally:
                backend._mark_inflight_end()

        assert await backend._run_guarded_decode(decode, thread_name="t") == "ok"
        assert backend._inflight_count == 0

    try:
        asyncio.run(run())
    finally:
        getattr(backend, "abort", lambda: None)()


# --- decode_slot: the one cancellation-aware wait every backend's decode uses ---


class _Flag:
    """``cancelled()`` that turns true on its ``at``-th call (None: never)."""

    def __init__(self, at: int | None) -> None:
        self.at, self.calls = at, 0

    def __call__(self) -> bool:
        self.calls += 1
        return self.at is not None and self.calls >= self.at


# When the stream is cancelled x whether another decode holds the lock ->
# granted, and the lock is never left held by a slot that was not granted.
@pytest.mark.parametrize(
    ("cancel_at", "contended", "granted"),
    [
        (None, False, True),  # never cancelled, lock free
        (None, True, True),  # never cancelled, lock freed later
        (1, False, False),  # cancelled before the wait
        (1, True, False),
        (2, False, False),  # cancelled as the lock is acquired
        (3, True, False),  # cancelled during the wait
    ],
)
def test_decode_slot_grants_only_uncancelled_streams(cancel_at, contended, granted):
    import threading

    from stt_server.backends._thread_util import decode_slot

    lock = threading.Lock()
    flag = _Flag(cancel_at)
    holder = None
    if contended:
        lock.acquire()
        # A granted slot needs the other decode to finish soon. A slot that is
        # not granted must give up while the lock is still held, so the holder
        # keeps it until the test releases it; the long timer only stops a
        # regression from hanging the run, and no runner stall can beat it.
        holder = threading.Timer(0.2 if granted else 30.0, lock.release)
        holder.start()
    try:
        with decode_slot(lock, flag, poll_s=0.05) as got:
            assert got is granted
            if got:
                assert lock.locked()
        # A slot that was not granted gave up while the other decode still held
        # the lock (it never waited it out) and never took the lock itself.
        assert lock.locked() is (contended and not granted)
    finally:
        if holder is not None:
            holder.cancel()
            holder.join()
        if lock.locked():
            lock.release()


def test_decode_slot_releases_on_exception():
    import threading

    from stt_server.backends._thread_util import decode_slot

    lock = threading.Lock()
    with pytest.raises(RuntimeError), decode_slot(lock, lambda: False):
        raise RuntimeError("decode failed")
    assert not lock.locked()


class _AudioSpy(bytearray):
    """Stream buffer counting reads of its bytes (each copy of the audio)."""

    exports = 0

    def __buffer__(self, flags):
        self.exports += 1
        return super().__buffer__(flags)


# Every backend's stream: a stream cancelled while its decode thread is queued
# behind another decode copies no audio, drops its buffer, and its thread leaves
# the queue at once instead of waiting out the running decode.
@pytest.mark.parametrize("cls", BACKENDS)
def test_cancelled_queued_decode_never_touches_audio(cls, monkeypatch):
    async def run():
        backend = cls()
        try:
            stream = await backend.open_stream(language=None)
            spy = _AudioSpy()
            stream._buf = spy
            await stream.feed(b"\x01\x00" * 16000)
            backend._thread_lock.acquire()  # another decode is running
            try:
                end = asyncio.create_task(stream.end())
                await asyncio.sleep(0.2)
                end.cancel()
                await stream.cancel()
                await asyncio.gather(end, return_exceptions=True)
                assert await asyncio.to_thread(backend._wait_inflight_drained, 1.0), (
                    "the cancelled decode thread is still queued on the slot"
                )
            finally:
                backend._thread_lock.release()
            assert spy.exports == 0, "a cancelled queued decode copied the audio"
            assert len(stream._buf) == 0, "cancel() left the audio buffered"
            assert [ev async for ev in stream.events()] == []
        finally:
            getattr(backend, "abort", lambda: None)()

    asyncio.run(run())


# --- BufferedDecodeStream: one stream lifecycle for every backend -------------


async def _open(cls):
    backend = cls()
    return backend, await backend.open_stream(language=None)


@pytest.mark.parametrize("cls", BACKENDS)
def test_every_stream_is_the_shared_lifecycle(cls):
    """No backend re-implements the lifecycle: its stream subclasses the base and
    overrides only the decode hooks."""

    async def run():
        backend, stream = await _open(cls)
        getattr(backend, "abort", lambda: None)()
        return type(stream)

    stream_cls = asyncio.run(run())
    assert issubclass(stream_cls, BufferedDecodeStream)
    lifecycle = {"feed", "end", "cancel", "events", "_decode_sync", "_is_cancelled", "__init__"}
    assert not lifecycle & set(vars(stream_cls)), f"{stream_cls.__name__} overrides the lifecycle"
    assert "_decode" in vars(stream_cls)
    # Every backend's model load runs in the ``_load`` hook, before the audio is
    # copied: a load inside ``_decode`` would copy (and process) audio a cancel
    # during the load had already dropped.
    assert "_load" in vars(stream_cls), f"{stream_cls.__name__} loads its model inside _decode"
    assert stream_cls.thread_name.endswith("-decode") and stream_cls.thread_name != "decode"


class _Recorder:
    """Records which stages of the decode skeleton ran (patched onto a stream)."""

    def __init__(self, stream, *, cancel_at=None) -> None:
        self.stages: list[str] = []
        self._stream = stream
        self._cancel_at = cancel_at
        stream._load = self.load
        stream._decode = self.decode
        stream._release = self.release

    def _maybe_cancel(self, stage):
        self.stages.append(stage)
        if stage == self._cancel_at:
            self._stream._cancel_event.set()
            self._stream._buf = bytearray()

    def load(self):
        self._maybe_cancel("load")
        return "loaded"

    def decode(self, loaded, pcm):
        assert loaded == "loaded"
        self._maybe_cancel("decode")
        return "text"

    def release(self, loaded):
        assert loaded == "loaded"
        self.stages.append("release")


# Stream invariants x every backend's stream. Where cancel lands -> which
# skeleton stages ran and what events come out.
_CANCEL_POINTS = {
    "never": (["load", "decode", "release"], [("delta", "text"), ("completed", "text")]),
    "before end": ([], []),
    "queued for the slot": ([], []),
    "during the load": (["load", "release"], []),
    "during the decode": (["load", "decode", "release"], []),
}


@pytest.mark.parametrize("cls", BACKENDS)
@pytest.mark.parametrize("point", list(_CANCEL_POINTS))
def test_stream_cancel_contract(cls, point):
    async def run():
        backend, stream = await _open(cls)
        cancel_at = {"during the load": "load", "during the decode": "decode"}.get(point)
        rec = _Recorder(stream, cancel_at=cancel_at)
        try:
            await stream.feed(b"\x01\x00" * 1600)
            if point == "before end":
                await stream.cancel()
            if point == "queued for the slot":
                backend._thread_lock.acquire()
                end = asyncio.create_task(stream.end())
                await asyncio.sleep(0.15)
                await stream.cancel()
                await asyncio.wait_for(end, 2)
                backend._thread_lock.release()
            else:
                await stream.end()
            events = [(e.kind, e.text) async for e in stream.events()]
            assert await asyncio.to_thread(backend._wait_inflight_drained, 1.0)
            # One source of truth: the predicate, the event and the buffer agree.
            cancelled = point != "never"
            assert stream._is_cancelled() is cancelled is stream._cancel_event.is_set()
            if cancelled:
                assert len(stream._buf) == 0, "cancel() left the audio buffered"
            return rec.stages, events
        finally:
            getattr(backend, "abort", lambda: None)()

    stages, events = asyncio.run(run())
    assert (stages, events) == _CANCEL_POINTS[point]


@pytest.mark.parametrize("cls", BACKENDS)
@pytest.mark.parametrize(("text", "kinds"), [("hi", ["delta", "completed"]), ("", ["completed"])])
def test_stream_events_contract(cls, text, kinds):
    """``delta`` only on non-empty text, ``completed`` always; nothing buffered
    means no load and no decode, but still ``completed``."""

    async def run():
        backend, stream = await _open(cls)
        rec = _Recorder(stream)
        rec.decode = lambda loaded, pcm: rec.stages.append("decode") or text
        stream._decode = rec.decode
        try:
            if text:
                await stream.feed(b"\x01\x00" * 160)
            await stream.end()
            return rec.stages, [e.kind async for e in stream.events()]
        finally:
            getattr(backend, "abort", lambda: None)()

    stages, got = asyncio.run(run())
    if text:
        assert got == kinds and stages == ["load", "decode", "release"]
    else:
        assert got == ["completed"] and stages == []


# --- backend_options: declared per backend, copied per stream ------------------

# Backend -> its ``option_schema``; every other backend declares none.
_OPTION_SCHEMAS = {"moonshine": {"language_fallback": bool}}


@pytest.mark.parametrize("cls", BACKENDS)
def test_option_schema_per_backend(cls):
    from stt_server.backend import OptionsBackend, option_schema_of

    backend = cls()
    try:
        declared = cls.backend_name in _OPTION_SCHEMAS
        assert isinstance(backend, OptionsBackend) is declared
        assert dict(option_schema_of(backend)) == _OPTION_SCHEMAS.get(cls.backend_name, {})
    finally:
        getattr(backend, "abort", lambda: None)()


def test_stream_copies_its_options():
    """A later ``session.update`` (a new or mutated object) cannot change the
    options of a decode that is already open."""
    backend = MLXWhisperBackend()
    options = {"language_fallback": True}
    stream = BufferedDecodeStream(None, backend, options)
    options["language_fallback"] = False
    options["other"] = 1
    assert stream._options == {"language_fallback": True}
    assert BufferedDecodeStream(None, backend)._options == {}


@pytest.mark.parametrize("name", sorted(_OPTION_SCHEMAS))
def test_options_backend_stream_copies_its_options(name):
    cls = import_backend(name).cls

    async def run():
        backend = cls()
        options = {"language_fallback": True}
        stream = await backend.open_stream(language=None, options=options)
        options["language_fallback"] = False
        getattr(backend, "abort", lambda: None)()
        return stream

    assert asyncio.run(run())._options == {"language_fallback": True}


# --- MLX thread affinity: every MLX backend materialises its loaded model ------

# Backend -> how its loaded parameters are evaluated on the loading thread.
# ``materialize_parameters``: this package calls the shared helper after load.
# ``library``: the backend never holds the model object (``mlx_whisper.transcribe``
# loads and caches it), and the library's own loader evaluates the parameters.
# ``not mlx``: CPU decode, no MLX arrays.
_MATERIALISED_BY = {
    "mlx": "library",
    "parakeet": "materialize_parameters",
    "nemotron": "materialize_parameters",
    "cohere": "materialize_parameters",
    "kyutai": "materialize_parameters",
    "moonshine": "not mlx",
    "tinyasr": "not mlx",
}


def test_every_backend_states_how_it_materialises_weights():
    assert set(_MATERIALISED_BY) == {n for n, e in REGISTRY.items() if e.module}


@pytest.mark.parametrize("name", sorted(_MATERIALISED_BY))
def test_loaded_weights_are_materialised(name):
    import inspect

    how = _MATERIALISED_BY[name]
    module = import_backend(name).module
    if how == "materialize_parameters":
        # The loader (directly or via ``_mlx_loader.load_checked``) calls the helper.
        from stt_server.backends import _mlx_loader

        src = inspect.getsource(module)
        assert "materialize_parameters(" in src or (
            "load_checked(" in src and "materialize_parameters(" in inspect.getsource(_mlx_loader)
        )
    elif how == "library":
        load_models = pytest.importorskip("mlx_whisper.load_models")
        assert "mx.eval(model.parameters())" in inspect.getsource(load_models.load_model)
    else:
        src = inspect.getsource(module).replace("_mlx_loader", "")
        assert "mlx" not in src
