"""``DecodeGuardMixin``: the decode-lock pair, in-flight counter and close() drain
shared by the four MLX/Metal-backed backends (lean: nothing is loaded)."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stt_server.backends import DEFAULT_MLX_MODEL
from stt_server.backends._thread_util import DecodeGuardMixin
from stt_server.backends.cohere import CohereBackend
from stt_server.backends.kyutai import KyutaiBackend
from stt_server.backends.mlx_whisper import MLXWhisperBackend
from stt_server.backends.moonshine import MoonshineBackend
from stt_server.backends.nemotron import NemotronBackend
from stt_server.backends.parakeet import ParakeetBackend

BACKENDS = [MLXWhisperBackend, ParakeetBackend, NemotronBackend, KyutaiBackend, MoonshineBackend]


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
    if contended:
        lock.acquire()
        threading.Timer(0.2, lock.release).start()
    with decode_slot(lock, flag, poll_s=0.05) as got:
        assert got is granted
        if got:
            assert lock.locked()
    # A slot that was not granted gave up while the other decode still held the
    # lock (it never waited it out) and never took the lock itself.
    assert lock.locked() is (contended and not granted)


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
@pytest.mark.parametrize("cls", [*BACKENDS, CohereBackend])
def test_cancelled_queued_decode_never_touches_audio(cls, monkeypatch):
    import sys
    import types

    # mlx_whisper's decode imports its package before taking the slot.
    monkeypatch.setitem(sys.modules, "mlx_whisper", types.ModuleType("mlx_whisper"))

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
