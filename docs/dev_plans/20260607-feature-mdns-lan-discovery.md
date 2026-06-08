# Task: LAN bind + mDNS discovery for cross-host STT clients

**Status**: Not Started
**Component**: Networking & Discovery
**Assigned to**: Claude
**Priority**: Medium
**Branch**: feat/mdns-lan-discovery
**Created**: 2026-06-07

## Objective

Let heterogeneous LAN clients (a robot, an ESP32 mic) find and connect to an STT
server running on a dedicated host (e.g. a Mac mini) without a hardcoded IP. Two
capabilities, gated and opt-in so the local-only default is preserved:

1. **LAN bind** — relax the loopback-only guard so the server can bind an
   explicit LAN address (e.g. `172.16.0.15`), with auth required on non-loopback.
2. **mDNS advertisement** — advertise each running server as an `_stt._tcp`
   Bonjour/zeroconf service with TXT records carrying `backend` / `model` /
   `protocol_version` and the audio contract (`rate` / `format` / `channels`),
   registered in-process and deregistered on shutdown. Per-backend = per-port =
   one advertised service instance.

A TCP install path (the LaunchAgent installer is UDS-only today) and a TCP
variant of the per-ASR convention make this deployable as always-on agents. The
operator view (`just stt-list`, plus a new `stt-discover`) is extended so the new
IP:port / mDNS endpoints are discoverable, not just UDS sockets. Auth stays a
single pre-shared bearer over cleartext `ws://` on the trusted LAN — **no change
to the auth mechanism**, only to *when it is required*.

## Context

The same-host default is a Unix domain socket; discovery there is just a known
filesystem path. This plan is about the **cross-host** case, where mDNS earns its
keep: an ESP32 cannot track a DHCP-assigned IP, but ESP-IDF ships an `mdns`
component, so browsing `_stt._tcp.local` → resolving `<host>.local` → host+port
is the idiomatic path. The robot (full OS) can browse the same way.

**The load-bearing constraint:** the server *structurally forbids* non-loopback
binds today. `ServerConfig.__post_init__` (`server.py:113-114`) raises
`ValueError("V1 only permits loopback binds (127.0.0.1/::1/localhost)")`. README
"V1 scope" (lines 19-22) documents this as the trust boundary: "optional loopback
TCP (`127.0.0.1`) … browser `Origin` headers rejected". So Phase 1 is a
*deliberate, documented trust-model expansion*, not a mere implementation tweak —
it must be opt-in, auth-gated, and the docs updated in lockstep.

**Why mDNS specifically, and its limits.** Discovery hands a client only the
endpoint; the ESP32/robot must still implement the websocket + PCM16 wire
protocol themselves (out of this repo's scope). mDNS also needs working
multicast — segmented VLANs, guest-WiFi client isolation, or routers that filter
multicast will break it. Both are caveats to document, not solve.

**Koda-safety.** Koda imports the *client* surface (`TranscriptionClient`,
`resolve_endpoint_from_env`, `is_cleartext_remote`) and depends on the frozen
wire protocol. This work is server-side (bind, advertiser, installer); the
`server.hello` payload is unchanged (TXT records *mirror* existing hello fields,
they do not add wire fields), and `PROTOCOL_VERSION` stays `"0.1"`. An optional
client browse helper, if added, is a *new* function (additive, no signature
change to pinned symbols). So **no Koda pin bump** is expected — a Review Focus
item verifies this.

## Requirements

- **Opt-in LAN bind.** A non-loopback `--host` is rejected unless explicitly
  enabled (a `--allow-lan` flag / `PIPECAT_STT_ALLOW_LAN=1` env). Loopback
  (`127.0.0.1`/`::1`/`localhost`) and UDS continue to work with no opt-in. Prefer
  documenting a specific-IP bind (`--host 172.16.0.15`) over `0.0.0.0`; `0.0.0.0`
  is permitted under the opt-in but warns that it exposes every interface.
- **Auth required on non-loopback.** When bound to a non-loopback host, the
  server **refuses to start without an auth token**, with an explicit
  `--insecure-lan` escape hatch (which downgrades to the current warning). This
  upgrades today's warn-only behaviour (`server.py:183-192`) for the LAN case
  only. Auth *mechanism* is unchanged (pre-shared bearer, `hmac.compare_digest`).
- **mDNS advertiser**, in-process, optional (off unless requested via
  `--advertise` / env). Registers after the listener is bound (real port known),
  deregisters in the shutdown path. Never fails the server: if `zeroconf` is
  absent or registration errors, log and continue serving.
- **Service + TXT schema.** Service type `_stt._tcp.local.`; instance name
  per backend (e.g. `STT nemotron`); TXT keys: `backend`, `model`,
  `protocol_version`, `format`, `rate`, `channels`, `auth` (`required`/`none`).
  Values sourced from `protocol.py` constants + `ServerConfig` so they cannot
  drift from `server.hello`.
- **TCP install path.** Extend `render_stt_plist.py` + `install_stt_agent.sh` to
  render a `--host`/`--port` (+ `--allow-lan`/`--advertise`/auth) ProgramArguments
  variant, keeping UDS the default. Per-backend = per-port, mirroring the per-ASR
  socket convention.
- **Operator view (`justfile`) keeps up with the new transports.** `just
  stt-list` currently shows UDS sockets only (derived from a hardcoded canonical
  map). It must surface a TCP agent's **`host:port`** and whether it is
  mDNS-advertised, so the endpoints a remote client needs are discoverable from
  the operator view. Derive each agent's endpoint from its **plist
  ProgramArguments** (UDS `--socket-path` *or* `--host`/`--port`) rather than the
  hardcoded socket map, and run the live probe against the matching endpoint
  (`--socket-path` vs `--host`/`--port`). Add a `just stt-discover` recipe that
  **browses mDNS** (`_stt._tcp`) to list services advertised on the LAN —
  including ones on *other* hosts — so an operator sees what a robot/ESP32 would
  find. (Depends on the justfile from PR #9 being merged — see Sequencing.)
- **Optional client browse helper** in `client.py` — additive only; the
  ESP32/robot use their own clients, so this is a convenience for Python
  consumers and must not change any pinned signature. (`stt-discover` may reuse
  it, or shell `dns-sd`/`zeroconf` directly.)
- **Docs:** update README V1-scope/trust-model section to describe the gated LAN
  bind + mDNS, and the new install variant. Document the multicast and
  wire-protocol-still-required caveats.
- `zeroconf` is a **new optional dependency** (an extra, e.g. `[advertise]`), not
  a base runtime dep — base install stays `websockets`-only.

## Implementation Checklist

### Phase 1 — gated LAN bind + auth-on-non-loopback

**Impl files:** `stt_server/server.py`, `stt_server/__main__.py`
**Test files:** `tests/test_stt_server.py`
**Test command:** `uv run pytest tests/test_stt_server.py -q`

- Replace the hard loopback-only `ValueError` (`server.py:114`) with a gate:
  loopback always allowed; non-loopback allowed only when `allow_lan` is set on
  `ServerConfig`. Keep the "socket_path or host+port" invariant (`:112`).
- Add `--allow-lan` / `PIPECAT_STT_ALLOW_LAN` and `--insecure-lan` to the serve
  CLI (`__main__.py` `_add_endpoint_flags` / `_cmd_serve`), threaded into
  `ServerConfig`.
- In `start()`, when bound non-loopback: refuse (raise/exit) without an auth
  token unless `insecure_lan`; otherwise emit the existing warning. Keep the
  loopback/UDS paths byte-for-byte unchanged.
- Tests: non-loopback rejected without opt-in; accepted with opt-in + token;
  refused with opt-in but no token; `--insecure-lan` downgrades to warn;
  `0.0.0.0` warns; loopback + UDS paths unchanged (existing tests stay green).

### Phase 2 — mDNS advertiser (in-process, deregister on shutdown)

**Impl files:** `stt_server/advertise.py` (new), `stt_server/server.py`, `stt_server/__main__.py`, `pyproject.toml`
**Test files:** `tests/test_advertise.py` (new)
**Test command:** `uv run pytest tests/test_advertise.py -q`

- New `stt_server/advertise.py`: build the `ServiceInfo` (type `_stt._tcp.local.`,
  per-backend instance name, TXT from `protocol.py` + `ServerConfig`), register
  via `zeroconf`, expose `register()` / `unregister()`. Lazy-import `zeroconf` so
  a base install without the extra still imports the module.
- Wire into `serve()`: register after bind using the real bound port
  (`server.listening_port()` / the `ready` callback, `server.py:893,916`),
  deregister in the `finally: await server.shutdown()` block (`:921`). Best-effort
  — registration failure logs and continues.
- Add `--advertise` / `PIPECAT_STT_ADVERTISE`; add `zeroconf` as an
  `[project.optional-dependencies] advertise` extra.
- Tests: TXT schema matches `server.hello` audio/backend/protocol values
  (assert against `protocol.py` constants so drift fails CI); `register`/
  `unregister` lifecycle (mock/fake the `zeroconf` registrar — no real multicast
  in CI); advertiser absent (`zeroconf` not installed) degrades cleanly.

### Phase 3 — TCP install path

**Impl files:** `scripts/render_stt_plist.py`, `scripts/install_stt_agent.sh`
**Test files:** `tests/test_render_stt_plist.py`, `tests/test_install_migration.py`
**Test command:** `uv run pytest tests/test_render_stt_plist.py tests/test_install_migration.py -q`

- `render_stt_plist.py`: add a host/port ProgramArguments branch (currently
  `--socket-path`-only, lines 117-129), passing `--allow-lan` / `--advertise` /
  auth-file through. Keep the allowlist-validation / plistlib-escaping posture
  (no `sed` substitution) — validate host/port like the existing args.
- `install_stt_agent.sh`: read `PIPECAT_STT_HOST` / `PIPECAT_STT_PORT` (+
  advertise/allow-lan) env; when set, render the TCP variant; default stays UDS.
- Tests: a TCP-mode render snapshot (host/port/allow-lan/advertise in
  ProgramArguments, no `--socket-path`); UDS snapshot unchanged; hostile
  host/port values rejected by the validator.

### Phase 4 — optional client browse helper

**Impl files:** `stt_server/client.py`
**Test files:** `tests/test_client_browse.py` (new)
**Test command:** `uv run pytest tests/test_client_browse.py -q`

- Add an **additive** `browse_stt_services()` helper (lazy `zeroconf` import) that
  returns discovered services + parsed TXT. Do NOT change `resolve_endpoint_from_env`
  or any pinned signature. Skip/guard if `zeroconf` is absent.
- Tests: parses a synthetic `ServiceInfo` into the expected dict; absent
  `zeroconf` → clear, non-fatal behaviour. (Phase is optional — may be deferred
  if scope tightens; mark explicitly if dropped.)

### Phase 5 — justfile: endpoint-aware `stt-list` + `stt-discover`

**Impl files:** `justfile`
**Test files:** `tests/test_justfile_recipes.py`
**Test command:** `uv run pytest tests/test_justfile_recipes.py -q`
**Validation cmd:** `just stt-list`

- **Depends on PR #9 (the justfile) being merged into `main`** — see Sequencing.
  Rebase this branch on it before starting this phase.
- `stt-list`: derive each agent's endpoint from its **plist ProgramArguments**
  (parse `--socket-path` vs `--host`/`--port`) instead of the hardcoded socket
  map. Print `socket: <path>` for UDS agents and `endpoint: <host>:<port>` for
  TCP agents, and an `advertised: yes/no` line when `--advertise` is present in
  the args. Run the live `status` probe with the matching endpoint flags
  (`--socket-path` for UDS, `--host`/`--port` for TCP) — never assume UDS.
- Add `just stt-discover`: browse `_stt._tcp` on the LAN (via the Phase 4 helper,
  or `dns-sd -B`/`zeroconf` directly) and print each service's instance name,
  resolved `host:port`, and TXT (`backend`/`model`/`protocol_version`/audio). This
  is LAN-scoped (shows *remote* hosts too), complementing `stt-list`'s
  local-LaunchAgent scope. Tolerate no-results / no-`zeroconf` cleanly.
- Tests (stub-`launchctl`/plist-fixture harness): a TCP-args plist renders
  `endpoint: host:port` + `advertised: yes`; a UDS plist still renders
  `socket: …`; the probe is invoked with `--host`/`--port` for a TCP agent (argv
  shim) and `--socket-path` for a UDS agent. `stt-discover` parses a synthetic
  browse result; empty/absent-`zeroconf` degrades cleanly.

### Phase 6 — docs + trust-model update + plan completion

**Impl files:** `README.md`, `docs/dev_plans/20260607-feature-mdns-lan-discovery.md`
**Test files:** (docs)
**Test command:** `rg -n "mDNS|allow-lan|_stt._tcp|stt-discover" README.md`
**Validation cmd:** `uv run pytest -q`

- Update README "V1 scope" trust-model bullets: loopback default preserved;
  document the **opt-in, auth-gated** LAN bind and the `_stt._tcp` advertisement
  + TXT schema; add a TCP install recipe + a per-ASR-**port** table mirroring the
  socket one.
- Document caveats: LAN must pass mDNS multicast; clients implement the wire
  protocol themselves; `0.0.0.0` vs specific-IP exposure; token rotation is
  manual (change server + every client, restart).
- Mark plan Complete, fill Final Results.

## Technical Specifications

### Verified integration facts (from codebase exploration)

- **Bind branch** (`server.py:147-174`): `if socket_path:` → `ws_unix_serve(..., path=...)`
  (`:154-159`); `else:` → `ws_serve(..., host, port, ...)` (`:168-174`). TCP bind
  already works once the guard is relaxed.
- **Loopback guard** (`server.py:113-114`): `ServerConfig.__post_init__` raises on
  any host ∉ {`127.0.0.1`,`::1`,`localhost`}. This is the single point to gate.
- **Auth check** (`server.py:261-275`): `_process_request` constant-time compares
  `Authorization` against `f"Bearer {auth_token}"` via `hmac.compare_digest`;
  401 on mismatch. **Unchanged** by this work.
- **TCP-without-token warning** (`server.py:183-192`): `if socket_path is None and
  not auth_token: logger.warning(...)`. Phase 1 upgrades this to *refuse* for
  non-loopback (unless `--insecure-lan`).
- **Lifecycle hooks**: `start()` (`server.py:143`) binds the listener — register
  point; `shutdown()` (`:213`) closes + drains — deregister point. `serve()`'s
  `ready` callback (`:893,916`) receives the live server post-bind (real port);
  `finally: await server.shutdown()` (`:921`) is the sole shutdown path for
  signal exits (SIGINT/SIGTERM handlers `:911-914`).
- **Audio/protocol constants** (`protocol.py`): `PROTOCOL_VERSION="0.1"` (`:43`),
  `AUDIO_FORMAT="pcm16"` (`:49`), `AUDIO_SAMPLE_RATE_HZ=16000` (`:46`),
  `AUDIO_CHANNELS=1` (`:47`). `server.hello` mirrors these (`server.py:284-307`).
  TXT records source these constants directly — single source of truth.
- **Installer** (`render_stt_plist.py:117-129`): ProgramArguments are
  `--socket-path`-only; `install_stt_agent.sh` reads `PIPECAT_STT_SOCKET` and has
  no host/port path. Snapshot test `tests/test_render_stt_plist.py:96` +
  `tests/snapshots/pipecat-stt.plist` assert the UDS shape.
- **Client resolve** (`client.py:66`): `resolve_endpoint_from_env` reads
  `STT_WS_URI > STT_WS_SOCKET > STT_WS_HOST+PORT`. Browse helper is additive
  alongside it.

### Dependency / version facts

- `pyproject.toml`: version `0.3.1`, `requires-python>=3.12`; only hard runtime
  dep `websockets>=13.0`; extras `client`/`mlx`/`parakeet`; dev group pytest/
  pytest-asyncio/ruff/numpy; `nemotron` dev group git-pinned `mlx-audio`.
- `zeroconf` is **not** present anywhere today — this PR adds it as a new optional
  `advertise` extra (and the browse helper guards on its presence).

### Open design decisions (resolve in review)

- **Service type:** `_stt._tcp` has no IANA registration; a vendor-prefixed
  `_pipecat-stt._tcp` is more correct for public networks but more verbose for
  ESP-IDF browse config. Default to `_stt._tcp` for the private LAN; note the
  tradeoff.
- **`--allow-lan` granularity:** boolean opt-in vs an explicit allowed-host value.
  Boolean is simpler; explicit-IP is tighter. Default boolean opt-in + bind a
  specific `--host`.

## Testing Notes

- CI must not depend on real multicast or a real LAN. The advertiser tests mock
  the `zeroconf` registrar and assert the `ServiceInfo`/TXT *content*; the bind
  tests use loopback + the `allow_lan` flag (no real LAN IP needed — the guard
  logic is unit-testable). Installer tests reuse the snapshot + stub-`launchctl`
  patterns already in the repo.
- The genuinely manual checks (document, don't automate): a real ESP32/robot
  browsing `_stt._tcp` on the actual LAN and streaming audio; `0.0.0.0` exposure
  behaviour; multicast traversal on the target network.

## Issues & Solutions

_(to be filled during implementation)_

## Acceptance Criteria

- [ ] Loopback + UDS binds behave exactly as before (existing tests green, no
      opt-in needed).
- [ ] Non-loopback `--host` is rejected without `--allow-lan`; accepted with it.
- [ ] Non-loopback bind refuses to start without an auth token unless
      `--insecure-lan`; `0.0.0.0` warns about all-interface exposure.
- [ ] Auth *mechanism* unchanged (`hmac.compare_digest` bearer); only the
      *requirement* on non-loopback is new.
- [ ] `--advertise` registers one `_stt._tcp` service per server with TXT
      `backend`/`model`/`protocol_version`/`format`/`rate`/`channels`/`auth`,
      sourced from `protocol.py` so a test fails CI on drift from `server.hello`.
- [ ] Advertiser deregisters on SIGINT/SIGTERM shutdown; missing `zeroconf`
      degrades cleanly (server still serves).
- [ ] Installer renders a TCP variant (host/port/allow-lan/advertise/auth) with
      the existing validation posture; UDS snapshot unchanged.
- [ ] `just stt-list` shows `endpoint: host:port` + `advertised: yes/no` for TCP
      agents and `socket: …` for UDS agents, deriving the endpoint from each
      plist's ProgramArguments (not the hardcoded map), and probes each via the
      matching endpoint flags.
- [ ] `just stt-discover` lists `_stt._tcp` services on the LAN (instance name,
      host:port, TXT), including remote hosts; tolerates no-results / no-`zeroconf`.
- [ ] `server.hello` payload + `PROTOCOL_VERSION` unchanged; no Koda-pinned
      signature changed (no pin bump) — verified.
- [ ] README trust-model/V1-scope updated; multicast + wire-protocol + exposure
      caveats documented.
- [ ] `zeroconf` is an optional extra, not a base dep; `uv run pytest` green;
      `ruff format` + `ruff check` clean.

## Review Focus

- **Trust-model expansion is the highest-risk change.** Verify the loopback
  default is preserved and LAN bind is genuinely opt-in + auth-gated; a bare
  `--host 0.0.0.0` must not silently expose the server. Confirm the README V1
  trust-model section is updated in the same PR (`server.py:113-114` guard ↔ docs).
- **Auth-on-non-loopback:** confirm a non-loopback bind without a token refuses to
  start (not just warns), and `--insecure-lan` is the only downgrade.
- **Koda no-pin-bump:** confirm `server.hello`/`PROTOCOL_VERSION` and the pinned
  client symbols (`TranscriptionClient`, `resolve_endpoint_from_env`,
  `is_cleartext_remote`) are unchanged; the browse helper must be purely additive.
- **TXT ↔ hello drift:** TXT values must come from the same `protocol.py`
  constants `server.hello` uses; a test should fail on drift.
- **Advertiser robustness:** registration failure / missing `zeroconf` must never
  take down a serving instance; deregistration must run on the signal-shutdown
  path (`server.py:921`), not just clean exit.
- **Installer safety:** the host/port render must keep the allowlist-validation /
  plistlib posture — no `sed` substitution, hostile host/port rejected.
- **Cross-PR sequencing (Phase 5):** the justfile updates depend on PR #9 (which
  introduces the justfile) being merged into `main` first; this branch must be
  rebased on it before Phase 5. If PR #9 is not yet merged when the rest of this
  plan lands, Phase 5 splits into a follow-up. Reviewer: confirm Phase 5's
  `stt-list` change derives the endpoint from the plist (so a future fourth
  transport doesn't silently fall back to UDS) and does not reintroduce the
  hardcoded-map-as-source-of-truth that PR #9's review flagged.

## Final Results

_(to be filled on completion)_
