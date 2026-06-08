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

> **Branch state:** this branch has been **rebased onto `origin/main`** (PR #9 /
> the justfile is now present), so Phase 5 has a real `justfile` to modify and
> Phases 1-3 edit a current `server.py`/installer. No outstanding rebase.

### Phase 0 — pin `zeroconf` + API smoke test (de-risk the external dep)

**Impl files:** `pyproject.toml`
**Test files:** `tests/test_advertise_smoke.py` (new)
**Test command:** `uv run --extra advertise pytest tests/test_advertise_smoke.py -q`

- Add `zeroconf` to a new `[project.optional-dependencies] advertise` extra with a
  **pinned lower bound** (e.g. `zeroconf>=0.131`); base install stays
  `websockets`-only. Resolve the **sync vs async** question here: the server runs
  inside an asyncio loop, so the advertiser MUST NOT call blocking `zeroconf`
  registrar methods directly on the loop — decide between `AsyncZeroconf` and
  wrapping the sync `Zeroconf` calls in `asyncio.to_thread(...)` (default:
  sync + `to_thread` with a bounded timeout, simpler to reason about).
- Smoke test: construct a `ServiceInfo` with the *exact* kwargs Phase 2 will use
  (type `_stt._tcp.local.`, a sample instance name, a sample TXT dict) so the
  assumed API shape is verified before any other phase builds on it.

### Phase 1 — gated LAN bind + auth-on-non-loopback

**Impl files:** `stt_server/server.py`, `stt_server/__main__.py`
**Test files:** `tests/test_stt_server.py`
**Test command:** `uv run pytest tests/test_stt_server.py -q`

- Replace the hard loopback-only `ValueError` (`server.py:114`) with a gate:
  loopback always allowed; non-loopback allowed only when `allow_lan` is set on
  `ServerConfig`. Keep the "socket_path or host+port" invariant (`:112`).
- **Widen `serve()`'s signature** (`server.py:885-900`) with `allow_lan` /
  `insecure_lan` (and, in Phase 2, `advertise`) and pass them into the
  `ServerConfig(...)` construction at `server.py:900`. `serve()` — not just
  `_cmd_serve`/`ServerConfig` — is the integration seam; the new config cannot
  reach `ServerConfig` otherwise.
- Add `--allow-lan` / `PIPECAT_STT_ALLOW_LAN` and `--insecure-lan` **directly on
  the `p_serve` subparser** (alongside `--backend`/`--model`/`--log-level`), NOT
  in the shared `_add_endpoint_flags` — that helper is also used by `p_status`
  (`__main__.py:378`), and these are serve-only flags.
- In `start()`, when bound non-loopback without a token: **raise a catchable
  exception** (`ValueError`/`RuntimeError`) — NOT `sys.exit` (which would kill the
  test process and is only acceptable at the `__main__` CLI seam). `insecure_lan`
  downgrades to the existing warning. Keep loopback/UDS paths byte-for-byte
  unchanged.
- A non-loopback bind to `0.0.0.0`/`::` emits a **distinct** "exposes every
  interface" warning (separate from the missing-token message).
- Tests: non-loopback rejected without opt-in; accepted with opt-in + token;
  **`start()` raises (assert via `pytest.raises`)** with opt-in but no token;
  `--insecure-lan` downgrades to a `caplog`-asserted warning and starts; `0.0.0.0`
  emits its own distinct warning substring; loopback + UDS paths unchanged
  (existing tests stay green).

### Phase 2 — mDNS advertiser (in-process, deregister on shutdown)

**Impl files:** `stt_server/advertise.py` (new), `stt_server/server.py`, `stt_server/__main__.py`, `pyproject.toml`
**Test files:** `tests/test_advertise.py` (new)
**Test command:** `uv run pytest tests/test_advertise.py -q`

- New `stt_server/advertise.py`: build the `ServiceInfo` (type `_stt._tcp.local.`,
  per-backend instance name, TXT from `protocol.py` + `ServerConfig`), register
  via `zeroconf`, expose `register()` / `unregister()`. Lazy-import `zeroconf` so
  a base install without the extra still imports the module.
- **Run zeroconf off the event loop.** Per Phase 0, the sync registrar calls
  (`register_service`/`unregister_service`/`close`) run via
  `asyncio.to_thread(...)` with a **bounded timeout**, so a blocking/hanging
  registrar never stalls the serve loop or the shutdown drain.
- **Instance name must be collision-safe across hosts.** Use
  `<backend>-<hostname>` (e.g. `nemotron-macmini`), or rely on the zeroconf
  library's conflict-rename and log the final registered name — two Mac minis
  each running `nemotron` must not collide on one instance name.
- **Advertised address (multi-NIC).** `listening_port()` returns only the port,
  not the bound address. Refuse `--advertise` when the bind host is `0.0.0.0`/`::`
  *unless* an explicit advertised address is supplied (e.g.
  `--advertise-address 172.16.0.15`); otherwise advertise the specific `--host`.
  Log which address was advertised.
- **TXT size guard.** Validate the encoded TXT against DNS-SD limits (≤255 B per
  key/value string, ~1300 B total) before registering; an over-long `model`/
  `backend` string must fail *advertisement only* (log naming the over-long key)
  and **never** fail the server bind.
- Wire into `serve()`: register after bind using the real bound port
  (`server.listening_port()` / the `ready` callback, `server.py:893,916`),
  deregister in the `finally: await server.shutdown()` block (`:921`). Best-effort
  — registration failure logs and continues serving.
- Add `--advertise` / `PIPECAT_STT_ADVERTISE` (+ `--advertise-address`); plumb
  through the widened `serve()` signature (Phase 1). The `advertise` extra is
  added in Phase 0.
- Tests (fake/mock the `zeroconf` registrar — no real multicast in CI):
  - **Drift test:** build the *actual* `server.hello` payload AND the TXT dict
    from the *same* server+backend instance, assert field-by-field equality for
    `{backend, model, protocol_version, format, rate, channels}` — this catches
    `backend`/`model` drift (runtime-sourced), which a bare compare-to-`protocol.py`
    test would miss. `auth` (`required`/`none`) has no `hello` counterpart — assert
    it separately from `ServerConfig.auth_token` presence.
  - **Deregister-on-shutdown:** call `serve(..., install_signal_handlers=False,
    ready=…)` with a fake advertiser injected, set the stop future from `ready`,
    assert `unregister()` ran exactly once in the `finally`.
  - **Registration-error path:** fake `register_service` *raises*; assert the
    server still reaches serving state (a client can connect) — distinct from the
    missing-`zeroconf` case.
  - **Missing `zeroconf`:** advertiser absent degrades cleanly.
  - **TXT overflow:** an over-long `model` fails advertisement (logged) but the
    server still binds + serves.

### Phase 3 — TCP install path

**Impl files:** `scripts/render_stt_plist.py`, `scripts/install_stt_agent.sh`
**Test files:** `tests/test_render_stt_plist.py`, `tests/test_install_migration.py`
**Test command:** `uv run pytest tests/test_render_stt_plist.py tests/test_install_migration.py -q`

- `render_stt_plist.py`: add a host/port ProgramArguments branch (currently
  `--socket-path`-only, lines 117-129), passing `--allow-lan` / `--advertise` /
  `--advertise-address` / auth-file through. **Make `SOCKET_PATH` conditional:**
  today `_require("SOCKET_PATH", ...)` (`:99-101`) `sys.exit(2)`s before any
  host/port branch — change to require **exactly one of** UDS (`SOCKET_PATH`) xor
  TCP (`HOST`+`PORT`). Add `_HOST_RE` / `_PORT_RE` allowlist patterns (only
  `_ABSPATH_RE`/`_MODEL_RE`/`_BACKEND_RE`/`_LABEL_RE` exist today, `:42-45`),
  keeping the no-`sed` / plistlib-escaping posture.
- `install_stt_agent.sh`: read `PIPECAT_STT_HOST` / `PIPECAT_STT_PORT` (+
  advertise/allow-lan/advertise-address) env; when set, render the TCP variant;
  default stays UDS. Validate exactly-one-of UDS/TCP is configured.
- Tests: a TCP-mode render snapshot (host/port/allow-lan/advertise in
  ProgramArguments, no `--socket-path`); UDS snapshot unchanged; hostile
  host/port values rejected by the validator.

### Phase 4 — optional client browse helper

**Impl files:** `stt_server/client.py`
**Test files:** `tests/test_client_browse.py` (new)
**Test command:** `uv run pytest tests/test_client_browse.py -q`

- **Keep/drop decision is a gate at the end of Phase 3** (before Phase 5 starts),
  so Phase 5 knows whether to import this helper or take the direct-`zeroconf`/
  `dns-sd` path — not discovered mid-Phase-5.
- Add an **additive** `browse_stt_services()` helper (lazy `zeroconf` import) that
  returns discovered services + parsed TXT. Do NOT change `resolve_endpoint_from_env`
  or any pinned signature. Skip/guard if `zeroconf` is absent.
- **Pin the parsed-dict contract** (shared by Phase 5's `stt-discover` tests):
  zeroconf TXT values arrive as `bytes` and must be decoded to `str`; keys are
  `str`; `auth` is the literal string `"required"`/`"none"` (not a bool). State
  the exact dict shape so Phase 4 and Phase 5 fixtures assert the same thing.
- Tests: parses a synthetic `ServiceInfo` into the expected (decoded) dict; absent
  `zeroconf` → clear, non-fatal behaviour. (Phase is optional — may be deferred
  if scope tightens; if dropped, Phase 5 takes the direct path — see the gate.)

### Phase 5 — justfile: endpoint-aware `stt-list` + `stt-discover`

**Impl files:** `justfile`
**Test files:** `tests/test_justfile_recipes.py`
**Test command:** `uv run pytest tests/test_justfile_recipes.py -q`
**Validation cmd:** `just stt-list`

- **PR #9 (the justfile) is merged into `main` and this branch is rebased on it**
  (done at review time), so the `justfile` is present to modify. Requires the
  `[advertise]` extra / `zeroconf` lazy-import contract from Phase 0/2 if
  `stt-discover` uses the Python helper.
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
- **Threat model (explicit).** Document what a same-LAN / on-path attacker gains
  under the cleartext-bearer-over-`ws://` model: can sniff + replay the bearer,
  stream audio, read transcripts/status, and mDNS-spoof clients toward a rogue
  server. State the acceptance condition: only run this on a trusted LAN (or use
  `wss://`). Reconcile the two guards in prose so they don't read as
  contradictory — the client-side `is_cleartext_remote` warning
  (`client.py:44-63`) is informational; the server-side require-token-on-LAN is
  the enforced control.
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

### Design decisions (resolved at review)

- **Service type:** `_stt._tcp` has no IANA registration; a vendor-prefixed
  `_pipecat-stt._tcp` is more correct for public networks but more verbose for
  ESP-IDF browse config. **Decision:** `_stt._tcp` for the private LAN; note the
  tradeoff in docs.
- **`--allow-lan` granularity:** **Decision:** boolean opt-in + a specific
  `--host`; binding `0.0.0.0`/`::` is permitted under the opt-in but warns, and
  `--advertise` with a wildcard host requires an explicit `--advertise-address`.
- **zeroconf sync vs async:** **Decision:** sync `Zeroconf` calls wrapped in
  `asyncio.to_thread(...)` with a bounded timeout (Phase 0 pins the version and
  smoke-tests the `ServiceInfo` API first).
- **Instance naming:** **Decision:** `<backend>-<hostname>` to avoid collisions
  across hosts; fall back to zeroconf conflict-rename and log the final name.

## Testing Notes

- CI must not depend on real multicast or a real LAN. The advertiser tests mock
  the `zeroconf` registrar and assert the `ServiceInfo`/TXT *content*; the bind
  tests use loopback + the `allow_lan` flag (no real LAN IP needed — the guard
  logic is unit-testable). Installer tests reuse the snapshot + stub-`launchctl`
  patterns already in the repo.
- The genuinely manual checks (document, don't automate): a real ESP32/robot
  browsing `_stt._tcp` on the actual LAN and streaming audio; **a real
  non-loopback bind (e.g. `--host 172.16.0.15`) actually succeeds** (no path has
  ever bound a LAN IP — the unit tests only exercise loopback + `allow_lan`, so
  "TCP bind works once the guard is relaxed" is otherwise an inference); the
  advertiser emitting real goodbye packets on shutdown; `0.0.0.0` exposure
  behaviour; multicast traversal on the target network.
- **Koda no-pin-bump is a review-time invariant, not a new test:** verified by
  the unchanged pinned-client imports + `PROTOCOL_VERSION` assertions in the
  existing suite staying green (optionally a one-line `assert
  P.PROTOCOL_VERSION == "0.1"` guard). Don't add a bespoke test for it.

## Issues & Solutions

_(to be filled during implementation)_

## Acceptance Criteria

- [ ] Loopback + UDS binds behave exactly as before (existing tests green, no
      opt-in needed).
- [ ] Non-loopback `--host` is rejected without `--allow-lan`; accepted with it.
- [ ] Non-loopback bind without a token makes `start()` **raise a catchable
      exception** (asserted via `pytest.raises`, not `sys.exit`); `--insecure-lan`
      downgrades to a `caplog`-asserted warning and starts; `0.0.0.0` emits its own
      distinct all-interface-exposure warning.
- [ ] New serve-only flags live on `p_serve`, not the shared `_add_endpoint_flags`
      (do not appear on `stt_server status`); `serve()`'s signature is widened to
      thread them into `ServerConfig`.
- [ ] Auth *mechanism* unchanged (`hmac.compare_digest` bearer); only the
      *requirement* on non-loopback is new.
- [ ] `--advertise` registers one `_stt._tcp` service per server, instance name
      `<backend>-<hostname>`, with TXT
      `backend`/`model`/`protocol_version`/`format`/`rate`/`channels`/`auth`; a
      drift test builds `server.hello` + TXT from the *same* instance and asserts
      field-by-field equality (incl. `backend`/`model`); `auth` tested separately.
- [ ] zeroconf registrar calls run via `asyncio.to_thread` with a bounded timeout
      (never block the serve loop / shutdown drain).
- [ ] `--advertise` with a wildcard host (`0.0.0.0`/`::`) requires an explicit
      `--advertise-address`; the advertised address is logged.
- [ ] TXT exceeding DNS-SD size limits fails *advertisement only* (logged, names
      the over-long key) and never the server bind.
- [ ] Advertiser deregisters on SIGINT/SIGTERM shutdown (asserted via an in-process
      `serve(install_signal_handlers=False, ready=…)` test with a fake advertiser);
      a registration *error* and a missing `zeroconf` both degrade cleanly (server
      still serves) — both paths tested.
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
      caveats documented; an explicit **threat-model** note (same-LAN sniff/replay,
      audio/transcript exposure, mDNS-spoofing) with the trusted-LAN acceptance
      condition, reconciling the client cleartext-warning vs server require-token.
- [ ] `zeroconf` pinned in the `advertise` extra; a Phase 0 smoke test constructs
      `ServiceInfo` with the exact Phase 2 kwargs.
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
  plistlib posture — no `sed` substitution, hostile host/port rejected; the
  `SOCKET_PATH`-required check becomes UDS-xor-TCP (don't break the UDS default).
- **Event-loop safety (Codex):** zeroconf is sync — confirm registrar calls run
  via `asyncio.to_thread` with a bounded timeout so a blocked registrar can't
  stall serve/shutdown.
- **Network correctness (Codex):** multi-NIC advertised-address policy (no
  wildcard advertise without `--advertise-address`); instance-name collisions
  across hosts (`<backend>-<hostname>`); TXT DNS-SD size limits fail advertisement
  only, not the bind.
- **Integration seam:** `serve()`'s signature (not just `_cmd_serve`) must carry
  the new config; serve-only flags must not leak onto `_add_endpoint_flags`/
  `status`.
- **Testability:** the non-loopback-no-token refusal raises a catchable exception
  (not `sys.exit`); deregister-on-shutdown and registration-error paths have
  concrete in-process tests.
- **Cross-PR sequencing (Phase 5):** PR #9 is merged and **this branch is rebased
  on it** (done at review time), so the `justfile` is present. Reviewer: confirm
  Phase 5's `stt-list` derives the endpoint from the plist (so a future fourth
  transport doesn't silently fall back to UDS) and does not reintroduce the
  hardcoded-map-as-source-of-truth that PR #9's review flagged; the Phase 4
  keep/drop gate is decided before Phase 5 starts.

## Final Results

_(to be filled on completion)_

<!-- reviewed: 2026-06-07 @ 5c75e4de4f67a20c24306e12b6199bbdbc899918 -->
