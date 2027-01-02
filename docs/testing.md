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
uv run --no-sync python3 -m pytest -q
```

Use `python3` for the full suite. The installer tests exercise an interpreter
override, and the `python` path in `.venv` is also the installer's default.

The base suite uses fake backend modules and needs no model downloads. Some
checks need local sockets or platform-specific tools. Inspect skips and
failures before treating a run as complete.

The test that compares the Nemotron language matcher with mlx-audio's own prompt
resolver skips when mlx-audio is missing or older than 0.6.10. The macOS CI job
installs the `nemotron` extra and sets `REQUIRE_MLX_AUDIO=1`, which turns that
skip into a failure. Set the same variable locally to check that the test runs.

The [live Nemotron test](../tests/test_nemotron_backend.py) checks for known
words in a short clip and a 61 s clip on the default model. After an mlx-audio
lockfile bump, run it on macOS with the Nemotron extra, `say` and `afconvert`,
and the pinned weights already cached. Check for one pass. Missing weights
cause a skip, as on CI.

```bash
uv run --no-sync python3 -m pytest -q -rs \
    tests/test_nemotron_backend.py::test_live_nemotron_generate_transcribes_short_and_long_audio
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
Check the scenario summary for coverage. S2 uses the session default, and S2b
sets `language` to `auto`. With a real model and the generated clip, both check
that the transcript contains `smoke` and `test`. With echo or a custom `--wav`,
the transcript check accepts any non-empty text. S2 also checks `server.status`.
[Prefetch the model](backends.md#prefetching-and-cache-checks) first, using
the same backend and repository ID.

The stop-during-warm-up scenarios (S9) wait for the server to enter warm-up and
require a clean stop before readiness. For fast-warming models, the runner
adds a delay and marks the result `(delayed warm-up)`. See
[Supervised warm-up and output handling](smoke-harness.md#supervised-warm-up-and-output-handling)
for the timing rule, deadlines, and cleanup.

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
smoke() {
  local out rc
  if out=$("$@"); then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$out" | awk '/^(FAIL|SUMMARY|smoke:)/'
  if [ "$rc" -ne 0 ]; then
    printf 'exit %s: %s\n' "$rc" "$*"
    failed=1
  fi
}
for backend in echo mlx parakeet nemotron cohere moonshine; do
  smoke "$PY" scripts/smoke_supervised.py --backend "$backend"
done
smoke "$PY" scripts/smoke_supervised.py --backend cohere --model CohereLabs/cohere-transcribe-2.0-nano
smoke .venv-kyutai/bin/python scripts/smoke_supervised.py --backend kyutai
[ "$failed" -eq 0 ]   # the block's own status is the result of the whole run
```

The block runs in Bash and Zsh, including with `errexit` enabled. A backend
whose model is not cached prints a `smoke:` line saying nothing was run,
followed by `exit 2` and the command. The block's own status is nonzero if any
run failed or was skipped.

### Recorded 0.7.0 smoke run

This run used the generated macOS `say` clip and cached models on 2026-12-14
at commit `50d7748`, with the same code as `7343a7b`. The main environment used
mlx 0.32.5, mlx-audio 0.6.10, and parakeet-mlx 0.8.0. Kyutai used its own
`.venv-kyutai`. The table records supervised lifecycle and transcription smoke
coverage. The [recorded-speech check](dev_plans/20261213-refactor-snapshot-followups.md#findings)
remains open for Cohere's transcript modes and short non-English clips.

| Backend | Scenarios passed |
|---|---|
| `echo` | 14 of 14 |
| `mlx` | 19 of 19 |
| `parakeet` | 19 of 19 |
| `nemotron` | 19 of 19 |
| `cohere` (2B) | 19 of 19 |
| `cohere` (Nano) | 19 of 19 |
| `moonshine` | 18 of 18 |
| `kyutai` | 18 of 18 |

Moonshine and Kyutai have one scenario fewer because S0c checks a nonexistent
local model path and those backends require other model selectors.

### Recorded 0.7.1 smoke run

The same loop ran on 2026-12-15 at commit `b8059a7` (the lock bump to mlx-audio
0.6.11; the later commits change floors, the installer probe and docs, not the
backends) with the generated `say` clip. Every backend passed the same number
of scenarios as in the 0.7.0 table. Kyutai ran in `.venv-kyutai`, which does
not use mlx-audio, so that row does not exercise 0.6.11.

### Recorded 0.7.2 smoke run

The same loop ran on 2026-12-15 at commit `4894b2f` with the generated `say`
clip and cached models, in a scratch environment with the mlx, parakeet,
nemotron, cohere and moonshine extras: mlx 0.32.5, mlx-audio 0.6.12,
huggingface-hub 2.7.0, transformers 5.27.1, and parakeet-mlx 0.8.2. Every
backend passed the same number of scenarios as in the 0.7.0 table, including
`cohere` with the Nano model. Kyutai was not run: it uses its own environment,
which this release changes only by transitive patch releases, and CI imports it.

Warm decode times for synthetic clips of 2.2 s, 8.4 s and 36 s on the same
stack agree with the 0.6.10 figures in [Benchmarks](benchmarks.md#recorded-decode-timings)
within the noise of a single run, apart from the 2B Cohere 2.2 s clip (0.13 s,
against 0.07 s recorded; the clip text differs, so the two are not comparable):

| Backend | 2.2 s | 8.4 s | 36 s |
|---|---|---|---|
| `cohere` 2B | 0.13 s | 0.13 s | 0.45 s |
| `cohere` Nano | 0.03 s | 0.06 s | 0.20 s |
| `nemotron` (one-shot) | 0.07 s | 0.12 s | 0.42 s |

## TinyASR live check

[Install the extra and prefetch the English pack](backends.md#tinyasr),
then start the server offline on port 10165. Use an English WAV at 16 kHz in
mono PCM16 format.

Run this command from the checkout. Replace `path/to/english.wav` with your
clip.

```bash
LANGUAGE=en .venv-tinyasr/bin/python -E -P - path/to/english.wav <<'PYTHON'
import asyncio
import os
import sys
import wave

from stt_server import protocol as P
from stt_server.client import TranscriptionClient

async def check():
    async with TranscriptionClient(host="127.0.0.1", port=10165) as client:
        await client.update_session(language=os.environ["LANGUAGE"])
        with wave.open(sys.argv[1], "rb") as wav:
            while pcm := wav.readframes(16000):
                await client.send_audio(pcm)
        await client.commit()
        async for event in client.events():
            if event["type"] == P.EVT_TRANSCRIPT_COMPLETED and event["transcript"].strip():
                print("Completed with a nonempty transcript")
                return
            if event["type"] in (P.EVT_TRANSCRIPT_FAILED, P.EVT_ERROR):
                raise SystemExit(f'{event["type"]}: {event["error"]["code"]}')
        raise SystemExit("Server disconnected before a nonempty transcript")

try:
    asyncio.run(asyncio.wait_for(check(), timeout=30))
except TimeoutError:
    raise SystemExit("TinyASR live check timed out after 30 seconds") from None
PYTHON
```

English should print `Completed with a nonempty transcript` and exit zero.
With the default `en-es-it-pt` pack, repeat the command with `LANGUAGE=de`.
Expect `conversation.item.input_audio_transcription.failed: backend_error`
and a nonzero exit. A stalled server produces the timeout message and a
nonzero exit.

### Release wheel smoke

The PR and release workflows run the same smoke on Apple Silicon. It installs
the version-pinned extra with hashes in a fresh Python 3.12 environment,
with both wheel variants available. It then runs JSON prefetch in an empty
cache, starts `serve --supervised --backend tinyasr` with `HF_HUB_OFFLINE=1`,
and checks for “smoke test” in the completed WebSocket transcript.

To reproduce on Apple Silicon with the Rust 1.101.0 toolchain installed
through rustup and `uv` installed:

```bash
RUSTUP_TOOLCHAIN=1.101.0 bash scripts/build_tinyasr_wheel.sh /tmp/tinyasr-wheel
python3 -I scripts/smoke_tinyasr_wheel.py /tmp/tinyasr-wheel/*.whl
```

The release workflow publishes to PyPI only after this smoke passes.

The build script stages the runtime in a temporary directory and passes its
path to `hatch_build.py` in `PIPECAT_TINYASR_WHEEL_RUNTIME`. The directory must
hold `libtinyasr.dylib`, `runtime.json`, `LICENSE`, and `NOTICE`. The build
copies them to `stt_server/_native/tinyasr/` and tags the wheel
`py3-none-macosx_15_0_arm64`. A missing file fails the build. When the variable
is unset, `uv build` makes the portable wheel without a runtime.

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
