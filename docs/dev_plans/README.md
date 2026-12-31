# Dev Plans

Status index for the development plans in this directory. One row per plan;
update the row in the same change that updates the plan's `**Status**` line.

| Plan | Component | Status |
|---|---|---|
| [De-brand the runtime surface (0.2.0)](20260530-refactor-debrand-runtime-surface.md) | Install & Packaging | ✅ Complete (2026-05-30) |
| [Nemotron 3.5 ASR backend (0.3.0)](20260605-nemotron-asr-backend.md) | ASR Backends | ✅ Shipped — PR #7 merged 2026-06-06; packaged as `nemotron` extra in 0.3.2; one-shot decode on mlx-audio 0.6.x in 0.6.1 (PR #26) |
| [justfile operator layer for STT LaunchAgents](20260607-feature-stt-agents-justfile.md) | Install & Packaging | ✅ Complete |
| [STT vocabulary/prompt biasing on the wire protocol](20260607-feature-stt-prompt-biasing.md) | Wire Protocol / ASR Backends | ⬜ Not started — analysis/handoff only |
| [UDS server-side trust-boundary hardening](20260626-feature-uds-trust-boundary-hardening.md) | Server Transport | ✅ Shipped — PR #13 merged 2026-06-28 |
| [PR #14 review findings](20261024-bug-pr14-review-findings.md) | Server Runtime | ✅ Complete (PR #15) |
| [STT LaunchAgents on loopback TCP ports (0.5.0)](20261025-feature-stt-agents-loopback-tcp.md) | Install & Packaging | ✅ Shipped in 0.5.0 (PR #16); token-file auth was checked live on a spare port, the port-collision loop, socket rollback and login persistence were not (follow-up: 0.5.1 plan below) |
| [Port-squat detection, one smoke entry point and launchd verification (0.5.1)](20261027-feature-stt-squat-detection-unified-smoke.md) | Install & Packaging | ✅ Shipped in 0.5.1 (PR #18); harness ran live, `--agents` decode stub-tested only |
| [Shorten the README and make focused guides canonical](20261104-docs-readme-restructure.md) | Documentation | ✅ Complete (2026-11-04) |
| [Moonshine Voice STT backend (multilingual, commit-oriented)](20261114-feature-moonshine-backend.md) | ASR Backends | ✅ Shipped in 0.6.0 (PR #21); ja/zh output unverified, streaming mode deferred |
| [Moonshine streaming mode](20261114-feature-moonshine-streaming-mode.md) | ASR Backends | ⏸️ Deferred, unimplemented — go/no-go rule not met: it needs a 5 s one-shot p50 above 300 ms AND a flush below half of it; the one-shot measured 245 ms, so the flush condition is moot |
| [Documentation readability and focused operator guides](20261116-docs-readability.md) | Documentation | Complete (2026-11-16) |
| [Clarify testing, benchmarks, and backend selection](20261211-docs-testing-backends.md) | Documentation | Complete (2026-12-11) |
| [Cohere Transcribe 2 backend and the shared snapshot check (0.7.0)](20261212-feature-cohere-backend-snapshot-check.md) | ASR Backends | ✅ Shipped in `v0.7.0`. PR #28 merged on 2026-12-12. |
| [Snapshot follow-ups, a shared language contract and real-speech checks (0.7.0)](20261213-refactor-snapshot-followups.md) | ASR Backends | 🔄 In progress for recorded-speech validation: the English `clean` check passed on 2026-12-14, non-English clips are still open. PR #29 merged on 2026-12-14 and shipped in `v0.7.0`. |
| [Clarify the 0.7.0 validation guides](20261214-docs-070-validation-guides.md) | Documentation | Complete (2026-12-14) |
| [Resolve the dependency backlog and check ASR performance](20261227-dependency-refresh-39.md) | Install & Packaging | In progress (#39) |
| [Serve TinyASR and benchmark local STT backends](20261230-feature-tinyasr-year-end-benchmark.md) | ASR Backends | In Progress |

## Conventions

- Plans are named `YYYYMMDD-<slug>.md` (creation date).
- Each plan carries a `**Status**` line near the top — that line is the source of
  truth; this table summarizes it.
- When adding a new plan, add a row here. When a plan's status changes, update both.

> For a richer, auto-generated view (git-derived timeline, cross-references,
> per-plan drill-downs), run the `skein:plan-view` skill.
