# Smoke harness reference

Use the [testing guide](testing.md#smoke-tests-just-smoke) for commands,
prerequisites, and outcomes. This reference explains how the runner checks
installed agents, isolates the spare LaunchAgent, handles teardown, and
exercises server supervision.

- [Agent connection verification](#agent-connection-verification)
- [Timeouts and interruption](#timeouts-and-interruption)
- [Launchd harness isolation](#launchd-harness-isolation)
- [Checking real agents remain unchanged](#checking-real-agents-remain-unchanged)
- [Teardown and spare resources](#teardown-and-spare-resources)
- [Supervised warm-up and output handling](#supervised-warm-up-and-output-handling)

## Agent connection verification

For each agent, the runner:

1. Reads launchd's pid and `runs` counter. A job that is not loaded is SKIPPED
   without reading its plist or token; a loaded job that is not running fails.
2. Reads the installed plist once for its endpoint and authentication. Token
   precedence is `--auth-token-file`, then `PIPECAT_STT_AUTH_TOKEN`, then
   `KODA_STT_AUTH_TOKEN` in the plist environment. Token files must pass the
   server's own policy; a refused file makes the agent FAIL without sending it.
   The token reaches the decode process on stdin, never on its command line.
3. Opens a connection and verifies its server-side owner before sending
   anything: `LOCAL_PEERPID` for a socket or `lsof` for TCP. The owner must be
   the launchd pid, and a fresh launchd read must show the same pid and `runs`.
4. Uses the production client's `connect`, headers, and
   `server.hello` / `session.created` handshake over that verified connection.
   A clip generated with `say` and `afconvert` (16 kHz mono) must produce a
   transcript containing the spoken key word.
5. Reads launchd again after decoding. A changed pid or `runs` makes the
   result FAIL, even if transcription succeeded.

The connection swap fails closed if `connect` runs outside the client module's
namespace, uses names outside the allowlist checked against `client.py`
(including `ws_unix_connect` and `_socket_path`), or stops looking up the
global `ws_connect`. At runtime, the replacement `ws_connect` must be called
exactly once for the client's own URI.

An unreadable launchd state, an invisible or different server-side owner, or a
restart during verification fails the agent. A rejected identity check sends
no token. The checks do not cover root-owned processes. Loaded jobs without a
plist are covered by the launchd harness's snapshot, not by agent decoding.

The step is FAIL if any agent fails, otherwise PASS if any passes, otherwise
SKIPPED. No installed agents, no loaded installed jobs, or missing `say` also
produce SKIPPED. Services run by another app are outside this check.

## Timeouts and interruption

Every step has a timeout (`scripts/smoke.py`): `supervised` 600 s, `peercred`
180 s, `token-file` 90 s; in `agents`, 60 s for each `say` / `afconvert` call
and 180 s for each decode. The `launchd` step's timeout is the harness's own
worst case, teardown included (`smoke_launchd.run_budget`, summed from the
bounds it waits on, for every real agent its snapshot reads: installed plists
plus loaded jobs with no plist, from `launchctl list`; about 31 minutes with
none, plus about 100 s per agent). A
timed-out step gets SIGTERM, and Ctrl-C (or a SIGINT or SIGTERM sent to the
runner) sends the running step SIGINT; the step then has 180 s to clean up (the
`launchd` step: the harness's whole teardown, `smoke_launchd.teardown_budget`,
about 3 minutes plus 20 s per agent). Once the step has exited, or that grace ran out, its
whole process group is killed, before the step's own process is reaped, so the
kill can only reach that step's group. A further signal to the runner during
that grace is held until the step has stopped and then stops the run: no later
step starts, the interrupted step is FAIL, the rest are SKIPPED, and the table
still prints. A step that crashes is a FAIL row and the run goes on to the next
step.

## Launchd harness isolation

Inside the launchd harness each installer call runs in its own process group,
with a 120 s timeout: a SIGINT or SIGTERM during an install kills the
installer's whole group before teardown starts, so teardown never runs beside a
half-finished install. An installer group that cannot be shown stopped (its
kill failed, or its leader was not reaped) is a failure that stops the
remaining checks, never a result, also when a signal arrived during it. That
installer may still bootstrap the spare or rewrite its plist, so the teardown
then changes nothing (no uninstall, nothing removed): its row FAILs with the
spare's launchd state, what is left behind and the cleanup commands
(shell-quoted) to run once no installer process is left. The same holds when
the teardown's own uninstall cannot be shown stopped. The teardown's uninstall
is not interrupted.
The harness runs everything (the installer included) with a scrubbed
environment: `HOME`, `USER`, `TMPDIR`, the spare label and log-dir variables
and the fixed `PATH=/usr/bin:/bin:/usr/sbin:/sbin`; `BASH_ENV`, `ENV`,
exported shell functions, `PYTHON*`, `DYLD_*` and `LD_*` never reach it, and
bash is `/bin/bash`. An agent
gets 60 s to answer after each install, and the collision check polls its log
for 30 s. The stubbed failure-injection runs, which reach those waits, shorten
the 60 s to 5 s through the `--up-timeout` option of
`tests/_with_agents_home.py`; every other run, and a real run, keeps 60 s. The
wrapper exits 97 on a bad option, a missing script or an override it cannot
apply, a code the harness itself never uses.

## Checking real agents remain unchanged

The harness's proof that it left the real agents alone is a snapshot of each
one (every installed `pipecat.stt-server*` plist and every loaded such job):
from one `launchctl print` of the job, its loaded state, pid, `runs` counter
(which moves on a restart even when the pid is reused) and the endpoint the job
is serving; a digest of its plist (the plist is only the intended endpoint and
can change without a reload) and the port recorded in those same bytes (parsed
as the server parses `--port`, so `+9998` or `09998` is 9998; a value the
server would refuse is unreadable and refuses the run); and the
pid holding the job's endpoint (a socket job's `<socket>.lock`). A job with no
pid serves nothing; anything it cannot read on a running job refuses the run
before the first install, a running job whose `launchctl print` has no `runs =`
line included (the live run is what confirms launchctl prints one). The
baseline is taken before the guard (which refuses every port a real job serves
or a real plist recorded, both taken from the baseline) and compared before every check and after teardown; a difference stops
the remaining checks. A real agent that was not loaded, then loaded and unloaded
again between two of those comparisons with its plist untouched, leaves nothing
to compare. A real agent that restarts on its own during the run (a crash loop)
fails the comparison too: fix it before the run.

Every `launchctl print` answer here, in `smoke.py --agents` and in the
recipes' squat check is read by one parser, in `scripts/squat_check.py`
(`read_print` / `parse_print`): only "could not find service" is "not
loaded", any other failure is "cannot tell", and a running job whose answer
has no `runs =` line is unreadable everywhere (never "no restart counter").

The token check sends its throwaway token (and a wrong one) only over
connections whose server end `lsof` shows is the spare job's pid, with the same
pid and `runs` before and after; it waits for the agent with requests that carry
no token. The collision check's "agent up" and every rollback transport are
proved the same way: their no-token request goes over a connection whose server
end is the spare job, so a listener that is not the spare cannot pass them.

## Teardown and spare resources

Teardown removes the spare socket and its `.lock` only while it holds that
`.lock`'s `flock` itself, so no live server can own them; anything it cannot prove
is its own and unheld is left and reported. A removal that fails, or anything
still there afterwards, makes the `teardown` row FAIL. On a FAIL the harness
prints one `FAIL: launchd check failed: <check>: <detail>` line per failed row,
and `just smoke` shows those in its `launchd` row.

Only one `smoke_launchd.py` run at a time: it takes an exclusive lock on
`~/Library/Caches/pipecat-stt-smoke-launchd.lock` (in the account home, not
`$HOME`) before touching anything, and a second run is refused. The lock is
released when the run exits; the file stays.

The launchd harness uses spare port 9998 by default. If that port is busy, run
the harness from the repository root with another free port, such as 19998.

```bash
PIPECAT_STT_LABEL=pipecat.stt-server.smoke \
KODA_STT_LABEL=pipecat.stt-server.smoke \
  .venv/bin/python scripts/smoke_launchd.py --port 19998
```

The harness refuses canonical ports, ports recorded by installed or loaded
agents, and ports that already have a listener. Its socket-rollback check uses
the fixed spare socket `$HOME/Library/Caches/pipecat-stt-smoke-launchd/spare.sock`
(`PIPECAT_STT_SOCKET` is not read), so it can never be a real agent's socket.

Before it installs anything the harness refuses leftover spare state, and
prints the cleanup commands (shell-quoted, safe to paste): a loaded spare job, a
spare plist under `$HOME` or under the account home's `~/Library/LaunchAgents`
(the label is one launchd job per user, whatever `HOME` says), the spare socket
or its `.lock`, and spare logs. An installer `warning:` line fails the install
or the teardown unless it is one of three known harmless ones (socket mode
ignoring TCP settings, a dropped token for a socket agent, a retried bootstrap).

## Supervised warm-up and output handling

[`scripts/smoke_supervised.py`](../scripts/smoke_supervised.py) wraps the server's
warm-up and writes a marker to stderr just before warm-up begins. S1 measures
from that marker to `ready`, which excludes interpreter startup and imports.
S9 uses the measurement to choose how to exercise stop during warm-up. If S1
took at least 1.8 s, S9 uses the real warm-up. The threshold allows for later
loads taking half as long with a warm page cache. Otherwise, S9 inserts a
3 s delay in the warm-up task and labels the result `(delayed warm-up)`.

S9 waits for the marker before sending stdin EOF, SIGTERM, or both. In the
undelayed case the wrapper enters real warm-up before yielding to the event
loop. The scenario fails if the marker never appears, the server exits before
the stop, it becomes ready, or it exits with a nonzero status. S9 kills a
server that is still running 60 s after the stop. Scenario cleanup closes
stdin and gives a running server up to 15 s to exit before killing it.

The stdout reader uses `select` and a bounded buffer so a partial line cannot
hold a scenario past its deadline. A line exceeding 1 MiB fails the read. A
reaped child's stdout is drained for at most 1 s or 8 MiB, so a descendant
holding the pipe open cannot prolong the drain indefinitely.
