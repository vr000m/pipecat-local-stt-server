# Task: Serve TinyASR and benchmark local STT backends

**Status**: In Review
**Component**: ASR Backends
**Plan format**: 2
**Assigned to**: Codex
**Priority**: Medium
**Branch**: feature/tinyasr-year-end-benchmark
**Created**: 2026-12-30
**Completed**: YYYY-MM-DD (fill when done)

## Objective

Add Telegram's TinyASR as an optional CPU backend and record a reproducible 2026 comparison of the local STT models on matched English audio.

## Context

The registry in `stt_server/backends/__init__.py` supplies both serve and prefetch. The common loader in `stt_server/backends/_mlx_loader.py` checks the backend's snapshot before use. On base `32420c0`, the A/B runner compares Whisper and Parakeet for WER and commit-to-completion. The dependency and Moonshine scripts also time complete results. The server opens a decode stream on commit, and buffered backends emit a whole-text delta.

The official [TinyASR runtime](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) builds a shared C ABI library with `cargo rustc --release --features c-api --lib --crate-type cdylib`. The library reports ABI 10. The [pinned model snapshot](https://huggingface.co/TelegramMessenger/TinyASR/tree/444b8ff30da9237f4b0e9532bf483d158dde40cb/models) keeps its compressed runtime artifacts under `models/`. The package targets Python 3.12 or later and pins WebSockets below 17.

## Requirements

- Serve TinyASR via the existing commit flow. Use the official quantized runtime artifacts and pin the official default snapshot and documented runtime revision.
- Accept a selected language supported by the loaded pack. Unset or auto uses English when present, then the first advertised language. Use the shared matcher, including script codes. Keep TinyASR's native per-utterance context and model lifetime safe across cancellation and shutdown.
- Fetch just the requested recognizer pack and Silero VAD. Keep prefetch, offline check, and serve aligned. Support the same two artifacts in a local model directory.
- Compare TinyASR with the shipped ASR defaults and Cohere Nano on the same English LibriSpeech subset. Record model and runtime versions, clip identities and PCM hashes, warm-up and measured sample counts, required model artifact sizes, errors, and hardware. Include one configuration per run and combine only matching successful reports.

## Review Focus

- Resolve nested Hub artifacts through the existing shared prefetch/serve path, preserving literal top-level checks relative to the resolved artifact directory.
- Keep a native model alive while any worker holds it and free each native decode handle on success, failure, or cancellation.
- TTFT ends at the first nonempty wire text and starts at client commit. The server currently emits that text after buffering and decoding. Empty completions are WER deletions with no TTFT. Failed runs cannot produce a comparative result.

## Implementation Checklist

### Phase 1: TinyASR

**Impl files:** `stt_server/backends/__init__.py, stt_server/backends/tinyasr.py, stt_server/backends/_mlx_loader.py, stt_server/snapshot.py, pyproject.toml, uv.lock, docs/backends.md, docs/contributing.md, docs/testing.md, README.md, CHANGELOG.md`
**Test files:** `tests/test_tinyasr_backend.py, tests/test_decode_guard.py, tests/test_mlx_loader.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_tinyasr_backend.py tests/test_backend_registry.py tests/test_decode_guard.py tests/test_mlx_loader.py tests/test_prefetch_cli.py`

- Build the pinned shared C ABI library and verify ABI 10. Install the locked TinyASR extra before live verification.
- Register the backend, define the optional Hugging Face extra, and load the independently built library through its versioned C ABI.
- Keep repository-relative allow patterns for Hub fetch and progress. The shared resolver checks literal basenames within the resolved artifact directory. Decompress both gzip files for the in-memory native loader. Use `PIPECAT_STT_TINYASR_PACK` to select a single pack by filename stem and `PIPECAT_STT_TINYASR_LIBRARY` to locate the built library.
- Reuse the buffered stream and decode guard. Load the model in the normal startup path off the event loop. Track asynchronous startup work in the existing backend idle guard. Give the native model an owner until the startup result is published or discarded. Each active decode holds its own reference through file cleanup, even if the waiter was cancelled or the close drain timed out.
- Verify exact nondefault-pack fetch and missing/misplaced files across Hub and local resolution. Test automatic and script selection, startup cancellation, and cancellation racing teardown with exactly-once cleanup. Exercise live offline English serving and unsupported-language behavior.

### Phase 2: Measure year-end STT

**Impl files:** `scripts/benchmark_asr_year_end.py, scripts/benchmark_asr_ab.py, docs/benchmarks.md`
**Test files:** `tests/test_benchmark_asr_year_end.py`
**Test command:** `uv run --no-sync python -m pytest -q tests/test_benchmark_asr_year_end.py tests/test_benchmark_asr_ab.py`

- Verify the official test-clean archive, select the two clips with lowest SHA-256 of `stt-2026:<clip-id>` per speaker, and convert nested FLAC and chapter references to flat PCM16 WAV/TXT pairs. Freeze ordered PCM and reference hashes before comparisons.
- Prepare locked server environments, including separate Python 3.12 for Kyutai. Record the controlled launch, exact requested backend/model, package versions, model revisions, and local file inventory. Require handshake identity before warm-up.
- Reuse the A/B corpus reader and word-edit normalization. Score corpus WER as total edits divided by total reference words. Report model artifact bytes as stored by the distributor, including required auxiliary models and excluding runtime binaries and documentation.
- Time one warm request per clip over local WebSocket after independent warm-ups. Use a deterministic, speaker-balanced subset and acknowledge session settings, correlate each commit to one server item, and fail on wire errors, disconnects, or timeouts. Empty completions contribute deletions and no first-text time. The comparison command validates successful versioned reports, matching ordered PCM and reference hashes, hardware, code, and measurement settings.
- Keep transcripts and audio outside Git. Document verified commands, exact results, scope, and any unsuccessful or skipped configurations.

## Technical Specifications

### Integration Seams

| Seam | Writer | Caller | Contract |
| --- | --- | --- | --- |
| Model snapshot | TinyASR spec | Serve and prefetch | Same two usable gzip artifacts under the resolved directory and same Hub pin |
| Native C ABI | Official TinyASR library | Backend | ABI check before other calls, one model handle per start, one file handle per decode |
| Wire output | Local STT server | Benchmark | Explicit English, one commit in flight, first nonempty delta or completion, final transcript or failure |
| Model size | Local model artifact inventory | Benchmark | Explicit required files, byte counts follow symlinks, no directory totals |

## Architecture & Call Flow

```mermaid
graph LR
    C[Benchmark runner] -->|PCM and commit| S[Local STT server]
    S -->|decode| B[Selected backend]
    B -->|TinyASR file API for TinyASR| A[Official native runtime]
    S -->|first text and completion| C
```

```mermaid
sequenceDiagram
    participant C as Benchmark runner
    participant S as STT server
    participant A as Backend
    C->>S: Verify backend and model, select English
    C->>S: Send matched audio, timestamp and commit
    S->>A: Decode utterance
    A-->>S: Final text
    S-->>C: Text delta and completed transcript
    C->>C: Record elapsed time and word edits
```

| Step | Trigger | Enters context | Cleared/persisted | Turn boundary |
| --- | --- | --- | --- | --- |
| 1 | Start server | Runtime and model artifacts | Model lives until backend shutdown | Before samples |
| 2 | Open benchmark connection | Verified backend, model, and language | Connection remains through the run | Before first warm-up |
| 3 | Commit one clip | PCM, request clock, decode handle | PCM and handle clear after decode | Terminal event |
| 4 | Write report | Clip hash, word counts, timings, artifact inventory | Numeric results persist | End of run |

## Testing Notes

Unit-check ABI failure, bad assets, word joining, language selection, cache parity, cancellation, and idempotent teardown. Check exact corpus WER and artifact bytes including symlink targets. Test wire event correlation, empty deltas and completions, first text in completion, timeout/error handling, and matching and mismatched reports. Verify the matched corpus and all reported configurations on Apple silicon. Run the full local suite and Ruff at the PR gate.

## Acceptance Criteria

- `serve --backend tinyasr` and `prefetch --backend tinyasr` work with the pinned assets. Offline serving transcribes recorded English.
- The comparative report includes reproducible WER, first text latency, and bytes for the configurations that ran successfully, with explicit denominators and provenance.

<!-- reviewed: 2026-12-31 @ 1752216ef7720d1e500b01437e6c631fa8d830f8 -->

## Progress

- [x] Phase 1: TinyASR
- [x] Phase 2: Measure year-end STT

## Findings

- The official ABI 10 library built with Rust 1.101.0 on arm64 macOS. The offline cache check verified both pinned artifacts. A supervised loopback server transcribed English LibriSpeech and rejected German on the default pack.
- The focused backend and benchmark suite passed 564 tests with loopback and Metal access.

## Issues & Solutions

- The full suite exposed an installer contract shared by every registered backend. Added the TinyASR agent on port 10165 and verified that its plist captures the same pack and native library used by serving. The focused installer, renderer, and operator tests passed.
- 2026-12-31 review follow-up. Install and enable now check the native ABI using the agent's interpreter and library setting. A cancelled decode stops before the next native piece. After shutdown detaches a borrowed model, the worker frees the file and model before it releases the in-flight guard. The first benchmark fix removed old output before measuring, a step superseded by the reservation below. The benchmark guide shows how to extract the cached artifact path.
- 2026-12-31 corpus privacy follow-up. Both runners resolve allowed symlinks, then open each directory relative to its checked parent without following replacement links. The reader checks protected roots by filesystem identity and repeats the guard when it reopens audio after preflight. The year-end runner also supersedes the earlier report removal step with an atomic output reservation. See [Benchmarks](../benchmarks.md#2026-year-end-asr-comparison).
- 2026-12-31 benchmark and cache follow-up. Inaccessible inputs invalidate owned output, and the reservation cannot create a corpus clip. Failed reports remain valid JSON, WAV preflight checks the declared RIFF size, and size and word limits bound scoring work. TinyASR prefetch totals use only the selected pack and VAD. See [Benchmarks](../benchmarks.md#2026-year-end-asr-comparison) and [Prefetching and cache checks](../backends.md#prefetching-and-cache-checks).
- 2026-12-31 review follow-up. Corpus traversal uses search-only descriptors, and the runner rejects aliases of missing inputs before reserving a report. TinyASR plists record the bundled library selection explicitly, and enable requires that record. See [Benchmarks](../benchmarks.md#2026-year-end-asr-comparison) and [Installing agents](../operations.md#installing-agents).
- 2027-01-01 CI follow-up. Python.org 3.12.10 on macOS omits `os.O_SEARCH` and `os.O_EXEC`. Corpus traversal uses Darwin's search-only open flags in that build. The 220 benchmark tests passed on the Python.org interpreter after reproducing the permission failure against the previous revision.
- 2027-01-01 code review follow-up. The A/B reader uses the remaining file size when a piped WAV has no data length. The year-end runner validates `STT_WS_TOKEN` before connecting. `TranscriptionClient` had the same token disclosure in websockets' error log, so it now refuses unusable tokens in its constructor. That client change is outside the original plan scope, and the pinned-surface guard approves only that version of `client.py`. See [Client token validation](../migration.md#client-token-validation).
- 2027-01-01 review gauntlet follow-up. Every server and prefetch output that names the model also names the TinyASR pack. The recipes and installer use `.venv-tinyasr`, and enable checks an installed agent with the settings its plist records. The runtime check loads the library before it looks for Python packages, because repairing packages can replace a release wheel. `compare` and `--out` accept only reports that `measure` can write, and a TinyASR report must list the artifacts of the pack it measured. Both runners share `scripts/_benchmark_lib.py`. See [Installing agents](../operations.md#installing-agents) and [Benchmarks](../benchmarks.md#2026-year-end-asr-comparison).

## Final Results

- TinyASR serves the pinned INT4 pack on CPU. A fresh prefetch fetched two artifacts, and an offline cache check confirmed 35,337,796 bytes.
- Two passes completed all 80 clips for all eight configurations. WER and stored model bytes matched across passes. On the repeat, TinyASR measured 4.13% WER, 107.6 ms p50 TTFT, and 375.6 ms p95 TTFT.
- The [benchmark guide](../benchmarks.md#2026-year-end-asr-comparison) records the complete comparison, input provenance, and host-load variation.
- The final locked local suite passed 4,861 tests with 23 skips. Ruff reported the same 210 diagnostics as the base.

### Toolbar distribution follow-up

PR #43 publishes an arm64 macOS 15 wheel under the same distribution and
release version as the portable STT-server wheel. This fits the Toolbar's
existing `pipecat-local-stt-server[tinyasr]==<version>` and wheel-hash pins.
The wheel bundles the official ABI 10 runtime, its source revision, minimum
OS, SHA-256, and license notices. Source checkouts and custom builds can
select an explicit library with `PIPECAT_STT_TINYASR_LIBRARY`.

The release and PR checks install the extra with hashes in a fresh Python
3.12 environment. They fetch the pinned artifacts into an empty cache and
decode an English clip over a supervised server with Hub offline mode set.
PyPI publication uses the existing approved release workflow.

Local verification built the macOS 15 arm64 wheel and the portable
wheel/sdist. The native wheel took precedence in the hash-pinned install.
The clean test environment fetched 35,337,796 bytes, started the supervised
server with the bundled ABI 10 library, and decoded the expected English
phrase offline.
