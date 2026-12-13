"""Opt-in smoke test: drive ``serve --supervised`` the way a menubar app does.

Spawns real server processes (stdout JSON events, stdin EOF / SIGTERM stops,
parent death, second instance, stale socket, real client session) and prints
PASS/FAIL per scenario. Not part of CI or pytest: it needs the backend's extra
installed and, for a real model, the weights in the Hugging Face cache.

    .venv/bin/python scripts/smoke_supervised.py --backend echo
    .venv/bin/python scripts/smoke_supervised.py --backend mlx \
        --model mlx-community/whisper-large-v3-turbo-q4

Use the interpreter whose environment has the backend's extra (``--python``
defaults to the one running this script). Exit status is 0 only if every
scenario passed; 2 if the model is not cached (nothing was run).
Scenarios that need a warm-up window (S9, S13) are not meaningful for the
echo backend, which warms instantly and ignores ``--model``; they are skipped.
Speech for the transcription check is generated with macOS ``say`` unless
``--wav`` (16 kHz mono PCM16) is given.
"""

import argparse
import asyncio
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_ap.add_argument("--backend", default="echo")
_ap.add_argument("--model")
_ap.add_argument("--python", default=sys.executable)
_ap.add_argument("--wav")
_ap.add_argument("--cwd", default=str(REPO), help="checkout to run `-m stt_server` from")
_args = _ap.parse_args()
PY, BACKEND, MODEL, CWD = _args.python, _args.backend, _args.model, _args.cwd
sys.path.insert(0, CWD)


def _speech_wav():
    if _args.wav:
        return _args.wav
    out = Path(tempfile.mkdtemp(prefix="stt-smoke.")) / "speech.wav"
    say = out.with_suffix(".aiff")
    try:
        subprocess.run(
            ["say", "-o", str(say), "Hello, this is a smoke test of the speech to text server."],
            check=True,
        )
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(say), str(out)],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        sys.exit("smoke: need --wav (macOS `say`/`afconvert` unavailable)")
    return str(out)


WAV = _speech_wav()
# The socket must sit under $HOME (UDS trust boundary), in an owner-only dir.
DIR = Path.home() / "Library/Caches/pipecat-stt-smoke"
DIR.mkdir(parents=True, exist_ok=True)
os.chmod(DIR, 0o700)
SOCK = str(DIR / f"{BACKEND}.sock")
RESULTS = []


# Seconds S1 measured from the warm-up marker to the ``ready`` event: the warm-up
# alone, not interpreter start-up and imports. None until S1 has measured it.
WARMUP_S = None
# S9 stops the server as soon as its warm-up has begun. A backend whose warm-up
# is shorter than this leaves too little time for the stop to land in, so S9 runs
# it with its warm-up delayed by S9_DELAY_S.
MIN_WARMUP_FOR_S9_S = 0.9
# S1 is the run's first server, so its warm-up includes cold page-cache reads of
# the weights; S9's later warm-ups run warm and can take half as long. S9 runs
# undelayed only when S1's warm-up is at least this multiple of the minimum.
S9_WARMUP_MARGIN = 2.0
S9_DELAY_S = 3.0
# How long S9 waits for its stopped server to exit before killing it.
S9_EXIT_TIMEOUT_S = 60
# How long a scenario's server gets to exit on stdin EOF before it is killed.
STOP_TIMEOUT_S = 15
# The longest a reaped child's stdout is drained for: a descendant that inherited
# the pipe can keep writing, and must not hold the scenario.
DRAIN_GRACE_S = 1.0
# The longest stdout line the reader holds. The server's events are short JSON
# lines; a child writing more without a newline is broken, and an unbounded
# buffer would grow (and be rescanned) until the timeout.
MAX_LINE_BYTES = 1 << 20
# The most a drain collects from a reaped child: a descendant holding the pipe
# could otherwise fill memory with short lines for the whole grace period.
MAX_DRAIN_BYTES = 8 << 20
# Every S9 run announces its warm-up on stderr; S9 sends the stop only after this
# line appears. A stop on a timer can land while the interpreter is still
# starting, and a child killed then (rc -15, no events, no socket) looks like a
# clean stop.
WARMUP_MARKER = "smoke: warm-up begun"
WARMUP_MARKER_TIMEOUT_S = 60


def rec(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def serve_args(extra=()):
    """The ``stt_server`` arguments every scenario's server runs with; both
    launchers (``cmd`` and ``slow_warmup_cmd``) append them."""
    a = ["serve", "--supervised", "--socket-path", SOCK, "--backend", BACKEND]
    if MODEL:
        a += ["--model", MODEL]
    return a + list(extra)


def cmd(extra=()):
    return [PY, "-m", "stt_server", *serve_args(extra)]


# The ``stt_server.__main__`` function the wrapper below replaces: the warm-up
# ``_prepare_ready`` awaits before the ready event. A unit test pins that it
# exists and is the one the supervised path calls.
WARMUP_ATTR = "_warm"
# Runs the server with its warm-up announced on stderr and preceded by a sleep
# (none for a backend with a real warm-up to interrupt), so S1 can time the
# warm-up and S9 can tell that it has begun. It patches ``stt_server.__main__``
# in the child only; no server code changes. The sleep is awaited inside the
# same task the real warm-up runs in. Without a delay nothing yields between the
# marker and the real warm-up's start: the server handles a stop only when the
# event loop runs, so a stop sent on the marker lands after the real load or
# decode has begun.
_SLOW_WARMUP = f"""
import asyncio, sys
import stt_server.__main__ as m
_delay = float(sys.argv.pop(1))
_orig = getattr(m, {WARMUP_ATTR!r})
async def _slow(backend):
    print({WARMUP_MARKER!r}, file=sys.stderr, flush=True)
    if _delay > 0:
        await asyncio.sleep(_delay)
    await _orig(backend)
setattr(m, {WARMUP_ATTR!r}, _slow)
sys.argv[0] = "stt_server"
m.main()
"""


def slow_warmup_cmd(delay_s, extra=()):
    """The server with its warm-up announced on stderr and delayed by ``delay_s``."""
    return [PY, "-c", _SLOW_WARMUP, str(delay_s), *serve_args(extra)]


def warmup_length(marker_t, ready_t):
    """Seconds from the warm-up marker to ``ready`` (None if either is missing)."""
    if marker_t is None or ready_t is None:
        return None
    return max(0.0, ready_t - marker_t)


def s9_needs_delay(warmup_s):
    """Whether S9 must delay the warm-up for its stop to land inside it: unless
    S1's measured warm-up is at least S9_WARMUP_MARGIN x MIN_WARMUP_FOR_S9_S (a
    cold first warm-up can be twice as long as S9's warm ones), or when it was
    not measured. Start-up and import time are not warm-up and play no part."""
    return warmup_s is None or warmup_s < S9_WARMUP_MARGIN * MIN_WARMUP_FOR_S9_S


class LineTooLong(RuntimeError):
    """A child wrote a stdout line longer than ``MAX_LINE_BYTES``, or more than
    ``MAX_DRAIN_BYTES`` while it was being drained."""


class LineReader:
    """Whole lines from a child's stdout pipe, every wait and the buffer bounded.

    ``readline`` never blocks past its timeout: it reads with ``select`` and
    ``os.read`` into a buffer that keeps a partial line across calls, so a child
    that wrote half a line and stalled cannot hold the reader (``file.readline``
    waits for a newline or EOF). ``drain`` takes what is already readable
    without waiting for EOF, which a descendant holding the pipe may never send.
    A line whose content (newline excluded) is longer than ``max_line`` raises
    :class:`LineTooLong`, whether or not its newline has arrived, rather than
    growing the buffer or being cut silently; so does a drain past ``max_drain``.
    """

    def __init__(self, fd, max_line=None, max_drain=None):
        self._fd = fd
        self._buf = bytearray()
        self._eof = False
        self._max_line = MAX_LINE_BYTES if max_line is None else max_line
        self._max_drain = MAX_DRAIN_BYTES if max_drain is None else max_drain
        # Where the newline search resumes: the bytes before it hold none.
        self._scanned = 0

    def _take_raw(self):
        i = self._buf.find(b"\n", self._scanned)
        if (len(self._buf) if i < 0 else i) > self._max_line:
            raise LineTooLong(f"child wrote a stdout line over {self._max_line} bytes")
        if i < 0:
            self._scanned = len(self._buf)
            if not (self._eof and self._buf):
                return None
        end = len(self._buf) if i < 0 else i + 1
        line = bytes(self._buf[:end])
        del self._buf[:end]
        self._scanned = 0
        return line

    def _take_line(self):
        line = self._take_raw()
        return None if line is None else line.decode(errors="replace")

    def _fill(self, timeout):
        """Read once if the pipe becomes readable within ``timeout``; True when
        something was read or EOF was reached."""
        try:
            r, _, _ = select.select([self._fd], [], [], max(0.0, timeout))
            chunk = os.read(self._fd, 65536) if r else None
        except (OSError, ValueError):
            chunk = b""
        if chunk is None:
            return False
        if chunk:
            self._buf += chunk
        else:
            self._eof = True
        return True

    def readline(self, timeout):
        """The next whole line; ``""`` at EOF (a trailing partial line first);
        ``None`` when no whole line arrives within ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        while True:
            line = self._take_line()
            if line is not None:
                return line
            if self._eof:
                return ""
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            self._fill(left)

    def drain(self, grace=DRAIN_GRACE_S):
        """Every line readable now (a trailing partial line included), reading
        for at most ``grace`` seconds and never waiting for EOF. The reader is
        finished afterwards. Lines are taken after every read, so the buffer
        holds at most one partial line."""
        deadline = time.monotonic() + grace
        lines = []
        total = 0
        while True:
            if self._eof or time.monotonic() >= deadline or not self._fill(0):
                self._eof = True
            while (line := self._take_raw()) is not None:
                total += len(line)
                if total > self._max_drain:
                    raise LineTooLong(f"child wrote over {self._max_drain} bytes while drained")
                lines.append(line.decode(errors="replace"))
            if self._eof:
                return lines


def stdout_lines(p):
    """P's one ``LineReader`` (made on first use), so buffered partial lines are
    never split between readers."""
    reader = getattr(p, "lines", None)
    if reader is None:
        reader = p.lines = LineReader(p.stdout.fileno())
    return reader


def finish_stdout(p):
    """What a reaped P left on stdout, read without waiting for EOF; then the
    pipe is closed."""
    if p.stdout is None or p.stdout.closed:
        return ""
    out = "".join(stdout_lines(p).drain())
    p.stdout.close()
    return out


def poll_lines(p, timeout, tick):
    """Yield P's stdout lines for at most ``timeout`` seconds, and ``None`` every
    ``tick`` seconds with no line. Ends at EOF, or once P has exited and what it
    left readable is yielded (a descendant may hold the pipe open)."""
    reader = stdout_lines(p)
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0:
        line = reader.readline(min(tick, left))
        if line == "":
            return
        yield line
        if line is None and p.poll() is not None:
            yield from reader.drain()
            return


def server_popen(argv):
    """Start a server: stdin and stdout are pipes the scenarios drive and read.
    Its stderr goes to an anonymous temp file (``p.errlog``), never a pipe
    nobody drains: a server that logs more than a pipe buffer would block on
    write (and never reach its ready or error event). ``err_tail`` reads it."""
    errlog = tempfile.TemporaryFile()
    p = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=errlog,
        text=True,
        cwd=CWD,
    )
    p.errlog = errlog
    return p


def err_tail(p, n=200):
    """The last N characters of P's stderr (``server_popen``'s temp file).

    ``os.pread`` leaves the file offset alone: the child writes through the same
    open file description, so a ``seek`` here would move its write position and
    its next line would overwrite the start of the log. Only the last ``4 * n``
    bytes are read (a UTF-8 character is at most 4), so a poll costs the same
    however long the log has grown."""
    try:
        fd = p.errlog.fileno()
        size = os.fstat(fd).st_size
        window = 4 * n
        return os.pread(fd, min(size, window), max(0, size - window)).decode(errors="replace")[-n:]
    except (AttributeError, OSError, ValueError):
        return ""


def wait_for_stderr(p, text, timeout):
    """True once ``text`` is in P's stderr; False on timeout or when P exits first."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if text in err_tail(p, 100_000):
            return True
        if p.poll() is not None:
            return text in err_tail(p, 100_000)
        time.sleep(0.05)
    return False


def spawn(extra=()):
    return server_popen(cmd(extra))


def stop_server(p, timeout=None):
    """Stop P the supervised way (stdin EOF), killing it if it outlives
    ``timeout``. Idempotent; every scenario runs it in a ``finally`` so a failed
    check never leaves a server running into the next scenario's socket/lock."""
    if p.poll() is None:
        try:
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(STOP_TIMEOUT_S if timeout is None else timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    elif p.stdin and not p.stdin.closed:
        try:
            p.stdin.close()
        except OSError:
            pass
    if p.stdout and not p.stdout.closed:
        p.stdout.close()


def await_ready_timed(p, timeout):
    """Read P's events until ready/error, noting when its stderr warm-up marker
    appeared. Returns (events, nonjson_lines, marker_t, ready_t)."""
    evs, bad = [], []
    marker_t = ready_t = None
    for line in poll_lines(p, timeout, 0.02):
        if marker_t is None and WARMUP_MARKER in err_tail(p, 100_000):
            marker_t = time.time()
        if line is None:
            continue
        try:
            e = json.loads(line)
        except Exception:
            bad.append(line)
            continue
        evs.append(e)
        if e.get("event") in ("ready", "error"):
            if e.get("event") == "ready":
                ready_t = time.time()
                if marker_t is None and WARMUP_MARKER in err_tail(p, 100_000):
                    # Seen only now: bound the warm-up from below by zero.
                    marker_t = ready_t
            break
    return evs, bad, marker_t, ready_t


def read_events(p, until, timeout):
    """Read JSON stdout lines until predicate; returns (events, nonjson_lines)."""
    evs, bad = [], []
    for line in poll_lines(p, timeout, 0.2):
        if line is None:
            continue
        try:
            e = json.loads(line)
            evs.append(e)
        except Exception:
            bad.append(line)
            continue
        if until(e):
            break
    return evs, bad


def wait_exit(p, timeout):
    t0 = time.time()
    try:
        p.wait(timeout)
        return time.time() - t0
    except subprocess.TimeoutExpired:
        return None


def pcm():
    with wave.open(WAV) as w:
        return w.readframes(w.getnframes())


async def transcribe(label="c", language=None):
    from stt_server.client import TranscriptionClient

    async with TranscriptionClient(socket_path=SOCK) as c:
        await c.update_session(turn_detection=None, language=language)
        data = pcm()
        for i in range(0, len(data), 3200):
            await c.send_audio(data[i : i + 3200])
        await c.commit()
        await c.status()
        out = ""
        saw_status = False

        async def go():
            nonlocal out, saw_status
            async for e in c.events():
                t = e.get("type")
                if t == "conversation.item.input_audio_transcription.completed":
                    out = e.get("transcript", "")
                if t == "server.status":
                    saw_status = True
                if out and saw_status:
                    return

        await asyncio.wait_for(go(), 60)
        return out, saw_status


def cleanup():
    for f in DIR.glob(f"{BACKEND}.sock*"):
        try:
            f.unlink()
        except OSError:
            pass


def s_happy_and_stdin_eof():
    cleanup()
    # Through the warm-up wrapper with no delay: it marks the start of warm-up on
    # stderr, so the warm-up S9 sizes its delay by is measured on its own.
    p = server_popen(slow_warmup_cmd(0))
    try:
        t0 = time.time()
        evs, bad, marker_t, ready_t = await_ready_timed(p, 180)
        ready = [e for e in evs if e.get("event") == "ready"]
        global WARMUP_S
        WARMUP_S = warmup_length(marker_t, ready_t)
        rec(
            "S1 ready event, stdout is JSON-only",
            bool(ready) and not bad,
            f"time_to_ready={time.time() - t0:.1f}s warmup="
            f"{'?' if WARMUP_S is None else f'{WARMUP_S:.2f}s'} bad={bad[:1]} ready={ready[:1]}",
        )
        if not ready:
            print(f"  server stderr: {err_tail(p)!r}", flush=True)
            return None
        text, st = asyncio.run(transcribe())
        # The default clip says "smoke test": require those words, not just any
        # text, so a backend that returns garbage cannot pass. A caller-supplied
        # --wav has unknown content, and echo returns "echo:<n>" whatever it
        # hears, so those only need non-empty text.
        words = text.lower()
        heard = BACKEND == "echo" or _args.wav is not None or ("smoke" in words and "test" in words)
        rec(
            "S2 client transcribes real speech + server.status",
            bool(text.strip()) and heard and st,
            f"text={text!r}",
        )
        # "auto" is the one language value every backend must accept (blank and
        # "auto" both mean detect). Backends differ on other codes, so only
        # "auto" is checked here.
        text_auto, _ = asyncio.run(transcribe(language="auto"))
        words = text_auto.lower()
        rec(
            'S2b language "auto" transcribes the same clip',
            bool(text_auto.strip())
            and (
                BACKEND == "echo" or _args.wav is not None or ("smoke" in words and "test" in words)
            ),
            f"text={text_auto!r}",
        )
        rec(
            "S3 socket 0600 in 0700 dir",
            oct(os.stat(SOCK).st_mode & 0o777) == "0o600",
            oct(os.stat(SOCK).st_mode & 0o777),
        )
        p.stdin.close()
        dt = wait_exit(p, 15)
        rec(
            "S4 stdin EOF -> clean exit 0 <15s",
            dt is not None and p.returncode == 0,
            f"dt={dt} rc={p.returncode}",
        )
        rec("S5 socket removed after exit", not os.path.exists(SOCK))
        return p
    finally:
        stop_server(p)


def s_second_instance_refused():
    cleanup()
    a = spawn()
    try:
        _second_instance_checks(a)
    finally:
        stop_server(a)


def _second_instance_checks(a):
    evs, _ = read_events(a, lambda e: e.get("event") in ("ready", "error"), 180)
    if not any(e.get("event") == "ready" for e in evs):
        rec("S6 setup", False, str(evs))
        return
    ino = os.stat(SOCK).st_ino
    t0 = time.time()
    b = spawn()
    try:
        evs2, bad = read_events(b, lambda e: e.get("event") == "error", 30)
        dt = wait_exit(b, 10)
    finally:
        stop_server(b)
    err = [e for e in evs2 if e.get("event") == "error"]
    rec(
        "S6 second instance: EADDRINUSE error event, fast, nonzero exit",
        bool(err)
        and err[0].get("code") == "EADDRINUSE"
        and (dt or 99) < 10
        and b.returncode not in (0, None),
        f"code={err[0].get('code') if err else None} rc={b.returncode} t={time.time() - t0:.1f}s",
    )
    rec(
        "S7 live socket not stolen (same inode, still serves)",
        os.stat(SOCK).st_ino == ino and bool(asyncio.run(transcribe())[0].strip()),
    )
    rec("S8 3 concurrent clients on one server", all(t.strip() for t, _ in asyncio.run(_multi())))


async def _multi():
    return await asyncio.gather(*[transcribe(str(i)) for i in range(3)])


def s_stop_during_warmup(kind):
    delayed = s9_needs_delay(WARMUP_S)
    name = f"S9-{kind} stop during warm-up: exits promptly, no ready event, no leftovers" + (
        " (delayed warm-up)" if delayed else ""
    )
    cleanup()
    p = server_popen(slow_warmup_cmd(S9_DELAY_S if delayed else 0))
    try:
        _stop_during_warmup_checks(p, kind, name)
    finally:
        stop_server(p, timeout=0)


def _stop_during_warmup_checks(p, kind, name):
    if not wait_for_stderr(p, WARMUP_MARKER, WARMUP_MARKER_TIMEOUT_S):
        p.kill()
        p.wait()
        rec(
            name,
            False,
            f"child never reached warm-up (rc={p.returncode}); stderr tail: {err_tail(p)!r}",
        )
        return
    if p.poll() is not None:
        rec(name, False, f"child exited before the stop (rc={p.returncode})")
        return
    if kind == "eof":
        p.stdin.close()
    elif kind == "both":
        p.send_signal(signal.SIGTERM)
        p.stdin.close()
    else:
        p.send_signal(signal.SIGTERM)
    dt = wait_exit(p, S9_EXIT_TIMEOUT_S)
    if dt is None:
        p.kill()
        p.wait()
    out = finish_stdout(p)
    evs = [json.loads(ln) for ln in out.splitlines() if ln.startswith("{")]
    ready = any(e.get("event") == "ready" for e in evs)
    # A stop during warm-up exits 0 (``serve``'s hard exit). A negative rc means
    # the signal's default action killed the child: the server never handled it.
    rec(
        name,
        dt is not None and p.returncode == 0 and not ready and not os.path.exists(SOCK),
        f"dt={dt and round(dt, 1)} rc={p.returncode} events={[e.get('event') for e in evs]}"
        + (" (warm-up finished before the stop landed)" if ready else ""),
    )


def s_prefetch():
    base = [PY, "-m", "stt_server", "prefetch", "--backend", BACKEND] + (
        ["--model", MODEL] if MODEL else []
    )
    r = subprocess.run(
        base + ["--check", "--json"], capture_output=True, text=True, timeout=60, cwd=CWD
    )
    lines = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
    rec(
        "S0a prefetch --check --json: JSON-only, cached true for a cached model",
        r.returncode == 0
        and bool(lines)
        and all(ev.get("cached") for ev in lines if "cached" in ev),
        f"rc={r.returncode} last={lines[-1] if lines else r.stdout[:100]}",
    )
    r = subprocess.run(base + ["--json"], capture_output=True, text=True, timeout=120, cwd=CWD)
    lines = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
    rec(
        "S0b prefetch --json on cached model: completes, rc 0, final complete event",
        r.returncode == 0 and bool(lines) and lines[-1].get("event") == "complete",
        f"rc={r.returncode} n={len(lines)} last={lines[-1] if lines else r.stdout[:100]}",
    )
    from stt_server.backends import BACKENDS

    entry = BACKENDS.get(BACKEND)
    if BACKEND == "echo" or (entry is not None and not entry.local_model_paths):
        # echo takes no model; a backend whose registry entry has
        # ``local_model_paths=False`` refuses a local path with a ConfigError,
        # not a missing path
        return
    r = subprocess.run(
        [
            PY,
            "-m",
            "stt_server",
            "prefetch",
            "--backend",
            BACKEND,
            "--model",
            "/nonexistent/dir",
            "--check",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=CWD,
    )
    rec(
        "S0c prefetch --check on a nonexistent local path: not cached (not a backend failure)",
        '"cached": false' in r.stdout.replace('":false', '": false')
        or '"cached":false' in r.stdout,
        f"rc={r.returncode} out={r.stdout[:140]!r}",
    )


def s_parent_sigkill():
    cleanup()
    parent = subprocess.Popen(
        [
            PY,
            "-c",
            f"""
import subprocess,sys,time
p=subprocess.Popen({cmd()!r},stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd='{CWD}')
print(p.pid,flush=True); time.sleep(600)""",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    cpid = None
    try:
        line = stdout_lines(parent).readline(30)
        if line and line.strip().isdigit():
            cpid = int(line)
    finally:
        if cpid is None:
            stop_server(parent, timeout=0)
    if cpid is None:
        rec("S10 parent SIGKILLed -> server exits via stdin EOF <20s", False, "no server pid")
        return
    t0 = time.time()
    while not os.path.exists(SOCK) and time.time() - t0 < 180:
        time.sleep(0.5)
    time.sleep(1)
    parent.kill()
    parent.wait()
    parent.stdout.close()
    t0 = time.time()
    while time.time() - t0 < 20:
        try:
            os.kill(cpid, 0)
            time.sleep(0.3)
        except ProcessLookupError:
            break
    gone = False
    try:
        os.kill(cpid, 0)
    except ProcessLookupError:
        gone = True
    rec(
        "S10 parent SIGKILLed -> server exits via stdin EOF <20s",
        gone,
        f"dt={time.time() - t0:.1f}s",
    )
    if not gone:
        os.kill(cpid, 9)


def s_kill9_then_restart():
    cleanup()
    a = spawn()
    try:
        read_events(a, lambda e: e.get("event") in ("ready", "error"), 180)
    finally:
        a.kill()
        a.wait()
    stale = os.path.exists(SOCK)
    b = spawn()
    try:
        evs2, _ = read_events(b, lambda e: e.get("event") in ("ready", "error"), 180)
        rec(
            "S11 kill -9 then restart recovers stale socket/lock",
            any(e.get("event") == "ready" for e in evs2),
            f"stale_left={stale} ev={[e.get('event') for e in evs2]}",
        )
    finally:
        stop_server(b)


def s_sigterm_midsession():
    cleanup()
    p = spawn()
    try:
        _sigterm_midsession_checks(p)
    finally:
        stop_server(p)


def _sigterm_midsession_checks(p):
    read_events(p, lambda e: e.get("event") in ("ready", "error"), 180)

    async def go():
        from stt_server.client import TranscriptionClient

        c = TranscriptionClient(socket_path=SOCK)
        await c.connect()
        await c.update_session(turn_detection=None)
        await c.send_audio(pcm()[:32000])
        await asyncio.sleep(0.3)
        t0 = time.time()
        p.send_signal(signal.SIGTERM)
        await asyncio.get_running_loop().run_in_executor(None, lambda: wait_exit(p, 20))
        await c.close()
        return time.time() - t0

    dt = asyncio.run(go())
    rec(
        "S12 SIGTERM with live client session: exits <15s rc 0",
        p.returncode == 0 and dt < 15,
        f"dt={dt:.1f}s rc={p.returncode}",
    )


def s_bad_model_then_sigterm():
    cleanup()
    c = [
        PY,
        "-m",
        "stt_server",
        "serve",
        "--supervised",
        "--socket-path",
        SOCK,
        "--backend",
        BACKEND,
        "--model",
        "/nonexistent/model",
    ]
    p = server_popen(c)
    try:
        evs, bad = read_events(p, lambda e: e.get("event") == "error", 60)
        dt = wait_exit(p, 20)
    finally:
        stop_server(p)
    rec(
        "S13 bad model: one error event, process exits nonzero, no leftovers",
        bool(evs) and dt is not None and p.returncode != 0 and not os.path.exists(SOCK),
        f"ev={evs[:1]} rc={p.returncode} stderr={err_tail(p)!r}",
    )


if __name__ == "__main__":
    if BACKEND != "echo":
        try:
            chk = subprocess.run(
                [PY, "-m", "stt_server", "prefetch", "--backend", BACKEND]
                + (["--model", MODEL] if MODEL else [])
                + ["--check", "--json"],
                capture_output=True,
                text=True,
                cwd=CWD,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            print("smoke: prefetch --check did not finish in 120s. Nothing was run.")
            sys.exit(2)
        if '"cached":true' not in chk.stdout.replace('": true', '":true'):
            print("smoke: model is not cached; run `prefetch` first. Nothing was run.")
            sys.exit(2)
    steps = (
        [
            s_prefetch,
            s_happy_and_stdin_eof,
            s_second_instance_refused,
        ]
        + (
            []
            if BACKEND == "echo"
            else [
                lambda: s_stop_during_warmup("eof"),
                lambda: s_stop_during_warmup("sigterm"),
                lambda: s_stop_during_warmup("both"),
            ]
        )
        + [s_parent_sigkill, s_kill9_then_restart, s_sigterm_midsession]
        + ([] if BACKEND == "echo" else [s_bad_model_then_sigterm])
    )
    for s in steps:
        try:
            s()
        except Exception as e:
            rec(getattr(s, "__name__", "step") + " CRASHED", False, repr(e)[:200])
    cleanup()
    print("SUMMARY", sum(ok for _, ok, _ in RESULTS), "/", len(RESULTS))
    sys.exit(0 if all(ok for _, ok, _ in RESULTS) else 1)
