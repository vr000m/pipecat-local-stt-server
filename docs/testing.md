<a id="testing-and-benchmarks"></a>

# Testing

Run commands from the repository root after [development setup](contributing.md#development-setup).

| Goal | Command | Prerequisites | What a pass covers |
|---|---|---|---|
| Check a code or docs change | [Ruff and pytest](#automated-checks) | Dev dependencies | Formatting, lint, and automated regressions |
| Check the local server | `just smoke` | `just`, `.venv`, local sockets, `lsof`, macOS `say` and `afconvert` | Supervised echo lifecycle, peer credentials, and token-file handshake |
| Check an installed ASR agent | `just smoke --agents` | Smoke prerequisites and loaded macOS LaunchAgents | Agent identity and a real decode |
| Exercise LaunchAgent installation | `just smoke --launchd` | Smoke prerequisites, macOS outside CI, and an available spare port | Install, collision handling, rollback, and teardown on a spare agent |
| Check supervised mode with a real model | [Run supervised smoke](#supervised-smoke-test) | Backend extra, cached model, and speech WAV or macOS speech tools | Process lifecycle and a real transcription |
| Measure transcription quality or latency | [Run a benchmark](benchmarks.md) | The script's endpoints and audio inputs | Word error rate or latency, depending on the recipe |

## Automated checks

From a checkout with `uv sync --inexact` completed:

```bash
uv run --no-sync ruff format
uv run --no-sync ruff check
uv run --no-sync python -m pytest -q
```

The base suite uses fake backend modules and needs no model downloads. Some
checks need local sockets or platform-specific tools. Inspect skips and
failures before treating a run as complete.

The [live Nemotron test](../tests/test_nemotron_oneshot.py) compares one-shot and
`generate()` text and decode time on one clip. CI skips it. After an mlx-audio
lockfile bump, run it on macOS with the Nemotron extra, `say` and `afconvert`,
and the pinned weights already cached:

```bash
uv run --no-sync python -m pytest -q -rs \
    tests/test_nemotron_oneshot.py::test_live_one_shot_matches_generate_and_is_not_slower
```

## Smoke tests (`just smoke`)

`just smoke [--agents] [--launchd]` runs `.venv/bin/python scripts/smoke.py`
and prints one PASS, FAIL, or SKIPPED row per step with a reason. Any failed
step makes the command exit 1. Check the skipped rows before relying on the
result.

| Step | Pass condition or skip reason |
|---|---|
| `supervised` | The [supervised smoke scenarios](#supervised-smoke-test) pass with the echo backend. |
| `peercred` | Same-UID access succeeds and a second UID is refused. Without passwordless `sudo` access to a second UID, that leg is skipped and the row is SKIPPED even if the same-UID check passed. |
| `token-file` | A spare echo server rejects absent or wrong tokens with `401` and accepts the correct token with `101`. The runner verifies the server process for each connection. |
| `agents` | With `--agents`, installed agents decode the generated clip. See [Agent decode checks](#agent-decode-checks). |
| `launchd` | With `--launchd`, the harness tests a spare job named `pipecat.stt-server.smoke` on port 9998. This step is skipped outside macOS or when `CI` is set. |

`--launchd` installs and removes the spare job. The harness checks the real
agents before and after its work. When calling `scripts/smoke_launchd.py`
directly, set both `PIPECAT_STT_LABEL` and `KODA_STT_LABEL` to the spare label.
See [spare resources and teardown](smoke-harness.md#teardown-and-spare-resources)
if the port is busy or the harness reports leftover state.

### Agent decode checks

`just smoke --agents` is read-only. It checks loaded jobs from installed
`pipecat.stt-server*` plists, verifies the process before sending credentials
or audio, then checks that a generated 16 kHz mono clip produces the spoken
keyword. An unreadable job, rejected token file, unexpected process, restart,
or missing keyword fails the agent. Services managed by another app are outside
this check.

The step is FAIL if any agent fails, PASS if at least one passes and none
fails, and SKIPPED if no installed jobs are loaded or `say` is unavailable.
See [connection verification](smoke-harness.md#agent-connection-verification)
for the identity and authentication checks.

### Coverage boundary

The harness, collision, rollback, token-file, and teardown paths have live
coverage. The `--agents` child has stubbed coverage with a fake agent and still
needs a live run against a loaded LaunchAgent. See the
[0.5.1 development plan](dev_plans/20261027-feature-stt-squat-detection-unified-smoke.md)
for historical run evidence.

## Supervised smoke test

`scripts/smoke_supervised.py` drives `serve --supervised` the way a menubar or
other supervising app does: it spawns real server processes and checks the JSON
`ready`/`error` events, stdin-EOF and SIGTERM stops (including during warm-up),
a parent that dies, a second instance on a live socket, a stale socket after
`kill -9`, concurrent clients, and a real transcription. It is opt-in (not in CI
or pytest) and needs the backend's extra installed; run it with that
environment's interpreter:

```bash
.venv/bin/python scripts/smoke_supervised.py --backend echo
.venv/bin/python scripts/smoke_supervised.py --backend mlx \
    --model mlx-community/whisper-large-v3-turbo
```

The script needs audio for both echo and real-model checks. Use macOS `say`
and `afconvert` or pass `--wav` with a 16 kHz mono PCM16 clip. A failed scenario
returns exit 1. If the script cannot confirm the model is cached, it exits 2.
Check the scenario summary for coverage. The transcription checks (S2, and S2b
with `language` set to `auto`) require the words "smoke" and "test" from the
default clip; echo and a `--wav` clip only need non-empty text. The
stop-during-warm-up scenarios (S9) run the server through a wrapper in the smoke
script that reports on stderr when warm-up begins, and stop the server only after
that line appears. Without a delay, nothing runs on the server's event loop
between that line and the start of the real warm-up, so the stop is handled only
once the model load or decode has begun. S1 runs through the same wrapper with no
delay and times the warm-up alone, from that line to the ready event (interpreter
start-up and imports excluded). A short warm-up leaves too little time for the
stop to land in, and S1's warm-up is the run's first, read from a cold page cache,
so S9's later warm-ups can take half as long. S9 therefore interrupts the real
warm-up only when S1's took at least 1.8 s (twice the 0.9 s minimum); otherwise it
delays the warm-up by 3 s and marks the result `(delayed warm-up)`. Every scenario
stops its server in a `finally` (stdin EOF, then a kill after 15 s), so a failed
check never leaves a server holding the socket and lock for the next one. S9 fails
if the server never reports warm-up, exits before the stop, becomes ready before
the stop lands, or exits with anything but 0 (a server killed by the signal itself
has not handled it). A server still running 60 s after the stop is killed and S9
fails. Every read of a server's stdout is bounded by its scenario's deadline: lines
are read with `select` into a buffer, so a partial line cannot block a scenario,
and a reaped server's output is drained for at most 1 s without waiting for EOF,
which a descendant holding the pipe may never send. The server code is
unchanged. [Prefetch the model](backends.md#prefetching-and-cache-checks)
first, using the same backend and repository ID.

### Run it on every backend

The scenarios cross a thread boundary that the unit tests' stub backends do not,
so run the script against each backend after changing a backend or bumping MLX.
It caught Parakeet failing every decode under `--supervised` (the warm-up loads
the model on one thread and later decodes run on others) while the unit tests and
non-supervised agents were fine. Every MLX backend now evaluates its weights on
the loading thread through one helper (`materialize_parameters` in
`stt_server/backends/_thread_util.py`; mlx-whisper's loader does it itself), and
`tests/test_decode_guard.py` requires each registered backend to state how.

```bash
PY=.venv/bin/python   # an environment with the mlx, parakeet, nemotron, cohere and moonshine extras
failed=0
smoke() {  # prints failures, the summary and "smoke:" lines (a skipped, uncached model); keeps the exit status
  local out rc
  out=$("$@"); rc=$?
  printf '%s\n' "$out" | grep -E '^(FAIL|SUMMARY|smoke:)'
  if [ "$rc" -ne 0 ]; then echo "exit $rc: $*"; failed=1; fi
}
for backend in echo mlx parakeet nemotron cohere moonshine; do
  smoke "$PY" scripts/smoke_supervised.py --backend "$backend"
done
smoke "$PY" scripts/smoke_supervised.py --backend cohere --model CohereLabs/cohere-transcribe-2.0-nano
smoke .venv-kyutai/bin/python scripts/smoke_supervised.py --backend kyutai
[ "$failed" -eq 0 ]   # the block's own status is the result of the whole run
```

The block runs in bash and zsh. A backend whose model is not cached prints a
`smoke:` line saying nothing was run, followed by `exit 2` and the command, so a
skipped backend is never mistaken for a pass. The block's own status is nonzero
if any run failed or was skipped.

Kyutai runs from its own `.venv-kyutai`. Result with every default model cached (mlx 0.32.5,
mlx-audio 0.6.10, parakeet-mlx 0.8.0; Kyutai on its own pins), 2026-12-11:

| Backend | Scenarios passed | S9 |
|---|---|---|
| `echo` | 14 of 14 | not run (no warm-up) |
| `mlx` | 19 of 19 | real warm-up |
| `parakeet` | 19 of 19 | delayed warm-up |
| `nemotron` | 19 of 19 | delayed warm-up |
| `cohere` (2B) | 19 of 19 | delayed warm-up |
| `cohere` (Nano) | 19 of 19 | delayed warm-up |
| `moonshine` | 18 of 18 | delayed warm-up |
| `kyutai` | 18 of 18 | real warm-up |

The table, including its S9 column, came from a run under the earlier rule, which
ran S9 undelayed whenever S1's warm-up was at least 0.9 s. It has not been
re-measured. The script now runs S9 undelayed only when S1's warm-up is at least
1.8 s (`S9_WARMUP_MARGIN = 2.0` times `MIN_WARMUP_FOR_S9_S = 0.9` in
`scripts/smoke_supervised.py`), so the two `real warm-up` rows can now show
`delayed warm-up`. Moonshine and Kyutai have one scenario fewer: S0c, a
prefetch check on a nonexistent local path, is skipped for backends that do not
accept local model paths.

## References

<a id="timeouts-and-interruption"></a>
<a id="launchd-harness-isolation"></a>
<a id="checking-real-agents-remain-unchanged"></a>
<a id="teardown-and-spare-resources"></a>

The [smoke harness reference](smoke-harness.md) covers
[timeouts](smoke-harness.md#timeouts-and-interruption),
[process isolation](smoke-harness.md#launchd-harness-isolation),
[real-agent snapshots](smoke-harness.md#checking-real-agents-remain-unchanged),
and [cleanup](smoke-harness.md#teardown-and-spare-resources).

<a id="ab-benchmark-whisper-vs-parakeet"></a>
<a id="cohere-decode-timings"></a>
<a id="nemotron-decode-timings"></a>

See [Benchmarks](benchmarks.md) for the
[Whisper–Parakeet comparison](benchmarks.md#ab-benchmark-whisper-vs-parakeet),
[Cohere decode timings](benchmarks.md#cohere-decode-timings), and
[Nemotron decode timings](benchmarks.md#nemotron-decode-timings).
