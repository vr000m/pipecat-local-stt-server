"""Decode lifecycle shared by every model backend.

- :func:`run_in_daemon_thread`: the daemon-thread -> asyncio.Future bridge.
- :class:`DecodeGuardMixin`: the backend half (decode-lock pair, in-flight
  counter, ``close()`` drain).
- :class:`BufferedDecodeStream`: the stream half (buffer, one cancellation
  flag, ``feed``/``end``/``cancel``/``events`` and the decode skeleton). A
  backend's stream supplies only its decode body.
- :func:`materialize_parameters`: the MLX thread-affinity rule. Every decode
  runs on a fresh thread (``run_in_daemon_thread``), so a model must hold no
  lazy array bound to the thread that loaded it.

Each invariant lives here once, so a fix cannot drift between backends.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping
from typing import Any, TypeVar

from ..backend import TranscriptEvent

_T = TypeVar("_T")

# How long a queued decode thread waits on the lock between cancellation checks:
# the bound on how long a cancelled stream's thread outlives its cancel.
_CANCEL_POLL_S = 0.05


@contextlib.contextmanager
def decode_slot(
    lock: threading.Lock, cancelled: Callable[[], bool], *, poll_s: float = _CANCEL_POLL_S
) -> Iterator[bool]:
    """Hold ``lock`` for one decode, unless the stream is cancelled first.

    Yields True with ``lock`` held, or False (lock not held) once ``cancelled()``
    is true, whether before the wait, during it or on acquiring. A decode thread
    outlives a cancelled awaiter, so cancelling releases the asyncio lock and the
    next stream starts its own thread: a thread that waited unconditionally here
    would queue behind the running decode and keep its stream's audio alive the
    whole time. Callers read their audio only inside a granted slot.
    """
    granted = False
    while not cancelled():
        if lock.acquire(timeout=poll_s):
            if cancelled():
                lock.release()
            else:
                granted = True
            break
    try:
        yield granted
    finally:
        if granted:
            lock.release()


def run_in_daemon_thread(func: Callable[[], _T], *, thread_name: str) -> asyncio.Future[_T]:
    """Run ``func`` on a fresh daemon thread and return an asyncio Future.

    Unlike ``loop.run_in_executor`` with ``ThreadPoolExecutor``, the thread is
    a daemon and is NOT registered with the ``concurrent.futures`` atexit
    handler — so a stuck blocking decode cannot block process exit when
    ``session.cancel`` / ``shutdown()`` fires while a decode is running.
    MLX/Metal has no cooperative cancellation hook; the only honest way to
    bound shutdown is to let the OS reap the thread.

    ``thread_name`` names the OS thread (e.g. ``mlx-decode`` /
    ``parakeet-decode``) so a hung decode is identifiable in a stack dump.
    """
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[_T] = loop.create_future()

    def _runner() -> None:
        try:
            result = func()
        except BaseException as exc:  # noqa: BLE001 — marshal across threads
            callback, value = _set_exception_safe, exc
        else:
            callback, value = _set_result_safe, result
        try:
            loop.call_soon_threadsafe(callback, fut, value)
        except RuntimeError:
            pass  # A daemon may finish after its loop closes.

    threading.Thread(target=_runner, daemon=True, name=thread_name).start()
    return fut


def _set_result_safe(fut: asyncio.Future, value) -> None:
    if not fut.done():
        fut.set_result(value)


def _set_exception_safe(fut: asyncio.Future, exc: BaseException) -> None:
    if not fut.done():
        fut.set_exception(exc)


class DecodeGuardMixin:
    """Decode-lock pair, in-flight counter and ``close()`` drain, shared by the
    decode backends (mlx_whisper, parakeet, nemotron, cohere, kyutai on MLX/Metal;
    moonshine on ONNX Runtime/CPU).

    ``_decode_lock`` (asyncio) serialises decodes across sessions on the event
    loop; ``_thread_lock`` (threading) serialises the actual MLX/Metal work on
    the daemon thread. The in-flight counter is incremented by
    ``_run_guarded_decode`` before the daemon thread starts and decremented in a
    ``finally`` by the stream's decode function (or by ``_run_guarded_decode``
    itself when the thread fails to start), so ``close()`` cannot observe
    "nothing in flight" between ``Thread.start()`` and the thread's first
    statement.

    Call ``_init_decode_guards()`` from ``__init__``.
    """

    def _init_decode_guards(self) -> None:
        self._decode_lock = asyncio.Lock()
        self._thread_lock = threading.Lock()
        self._inflight_count = 0
        self._inflight_cond = threading.Condition()

    def _mark_inflight_start(self) -> None:
        with self._inflight_cond:
            self._inflight_count += 1

    def _mark_inflight_end(self) -> None:
        with self._inflight_cond:
            self._inflight_count -= 1
            if self._inflight_count == 0:
                self._inflight_cond.notify_all()

    def _run_guarded_decode(
        self, func: Callable[[], _T], *, thread_name: str
    ) -> asyncio.Future[_T]:
        """Mark a decode in flight, then run ``func`` on a daemon thread.

        ``func`` must call ``_mark_inflight_end()`` in a ``finally``. If the
        thread cannot be started (``Thread.start`` raising, e.g. the OS thread
        limit), ``func`` never runs, so the mark is undone here -- otherwise the
        count would never return to zero and every later ``close()`` would wait
        out its full drain window and report a stuck decode.
        """
        self._mark_inflight_start()
        try:
            return run_in_daemon_thread(func, thread_name=thread_name)
        except BaseException:
            self._mark_inflight_end()
            raise

    def _wait_inflight_drained(self, timeout_s: float | None) -> bool:
        with self._inflight_cond:
            return self._inflight_cond.wait_for(
                lambda: self._inflight_count == 0,
                timeout=timeout_s,
            )

    def idle(self) -> asyncio.Future[None]:
        """A future that completes once no decode daemon thread is in flight.

        The optional ``idle()`` hook (``stt_server.backend.IdleAwareBackend``):
        a decode thread outlives a cancelled decode task, so the server cannot
        tell from its own tasks whether the backend is still running work. It
        keeps the single-server lock until this future completes. Never blocks
        the loop: the wait runs on a daemon thread, which exits when the count
        reaches zero (and is reaped with the process otherwise).
        """
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        with self._inflight_cond:
            if self._inflight_count == 0:
                fut.set_result(None)
                return fut

        def _wait() -> None:
            self._wait_inflight_drained(None)
            try:
                loop.call_soon_threadsafe(_set_result_safe, fut, None)
            except RuntimeError:
                pass  # loop already closed: nobody is waiting any more

        threading.Thread(target=_wait, daemon=True, name="decode-idle-wait").start()
        return fut

    async def _drain_inflight(
        self, label: str, log: logging.Logger, timeout_s: float = 3.0
    ) -> None:
        """Give an in-flight decode a bounded window to finish flushing Metal
        work before the process exits (SIGTERM mid-decode can otherwise trip
        ``-[IOGPUMetalCommandBuffer validate]`` at exit). Logs and returns if
        the window expires."""
        drained = await asyncio.get_running_loop().run_in_executor(
            None, lambda: self._wait_inflight_drained(timeout_s)
        )
        if not drained:
            log.warning(
                "%s: in-flight decode did not finish within %.1fs; "
                "exiting now may abort it (a Metal assertion on the MLX backends)",
                label,
                timeout_s,
            )


def materialize_parameters(model: Any) -> None:
    """Evaluate every parameter of a freshly loaded MLX model, on the loading thread.

    MLX loaders may leave weights lazy, bound to the loading thread's stream.
    Supervised startup loads the model in the warm-up decode and every later
    decode runs on a new thread (``run_in_daemon_thread``), which then fails
    with "There is no Stream(...) in current thread" on the first lazy array it
    touches. Evaluating here leaves nothing bound to a thread. Call it right
    after the load, before the model is published to other threads.
    """
    import mlx.core as mx  # type: ignore

    mx.eval(model.parameters())


class BufferedDecodeStream:
    """The commit-oriented stream every model backend uses: buffer PCM16LE until
    ``end()``, run one decode on a daemon thread, emit one ``delta`` (non-empty
    text only) and one ``completed``.

    Cancellation has one source of truth, ``_cancel_event``: ``cancel()`` sets
    it and drops the buffer (the decode thread references this stream until it
    exits, so the audio would otherwise live as long as the thread), and every
    check (``_is_cancelled()``, ``decode_slot``, a per-frame check inside a
    decode) reads it.

    ``_decode_sync`` is the skeleton: wait for the backend's slot
    (``decode_slot``; a stream cancelled while queued leaves without touching
    its audio), run ``_load()`` (lazy model load), copy the audio (only inside
    the slot), re-check cancellation, then ``_decode(loaded, pcm)``.
    The in-flight count is released on every exit path. Load and decode
    failures raise and are turned into ``transcript.failed`` by the server.

    Subclasses set ``thread_name`` and implement ``_decode``. They can override
    ``min_audio_bytes`` or use ``_load`` and ``_release`` to borrow decode resources
    for the duration of the slot. A ``_decode`` with several
    expensive stages checks ``self._is_cancelled()`` between them.
    """

    #: Names the decode daemon thread, so a hung decode shows in a stack dump.
    thread_name: str = "decode"
    #: Buffered bytes below which there is nothing to decode (``completed`` with
    #: empty text, no model load).
    min_audio_bytes: int = 1

    def __init__(
        self,
        language: str | None,
        backend: DecodeGuardMixin,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self._language = language
        self._backend = backend
        # The session's validated ``backend_options`` (``OptionsBackend``), copied
        # so a later ``session.update`` cannot change this decode's values.
        self._options: dict[str, Any] = dict(options or {})
        self._buf = bytearray()
        self._ended = False
        self._cancel_event = threading.Event()
        self._result: str | None = None

    def _is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    async def feed(self, chunk: bytes) -> None:
        if self._is_cancelled():
            return
        self._buf.extend(chunk)

    async def end(self) -> None:
        if self._ended or self._is_cancelled():
            return
        self._ended = True
        # The asyncio lock orders decodes on the loop; cancelling this awaiter
        # releases it while the daemon thread keeps running, so the thread also
        # holds the backend's threading lock (``decode_slot``) for the decode.
        async with self._backend._decode_lock:
            if self._is_cancelled():
                return
            self._result = await self._backend._run_guarded_decode(
                self._decode_sync, thread_name=self.thread_name
            )

    async def cancel(self) -> None:
        self._cancel_event.set()
        self._ended = True
        self._buf = bytearray()

    def _decode_sync(self) -> str:
        try:
            with decode_slot(self._backend._thread_lock, self._is_cancelled) as granted:
                if not granted or len(self._buf) < self.min_audio_bytes:
                    return ""
                loaded = self._load()
                try:
                    # ``cancel()`` empties the buffer, so a cancel during the load
                    # leaves nothing to copy; one check after the copy covers both.
                    pcm = bytes(self._buf)
                    if self._is_cancelled():
                        return ""
                    return self._decode(loaded, pcm)
                finally:
                    self._release(loaded)
        finally:
            self._backend._mark_inflight_end()

    def _load(self) -> Any:
        """Load what ``_decode`` needs (runs in the slot, before the audio is
        copied). Returns ``None`` by default."""
        return None

    def _release(self, loaded: Any) -> None:
        """Return resources from ``_load`` before releasing the slot and in-flight mark."""

    def _decode(self, loaded: Any, pcm: bytes) -> str:
        """Decode ``pcm`` (PCM16LE mono 16 kHz) to text. Runs in the slot."""
        raise NotImplementedError

    async def events(self) -> AsyncGenerator[TranscriptEvent, None]:
        if self._is_cancelled() or self._result is None:
            return
        text = self._result
        # Empty-decode contract: ``delta`` only on non-empty text, ``completed``
        # always.
        if text:
            yield TranscriptEvent(kind="delta", text=text)
        yield TranscriptEvent(kind="completed", text=text)
