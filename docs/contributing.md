# Contributing

<a id="contributing-a-backend"></a>

Start here to change code, fix documentation, or add a backend. For server
usage, see the [README](../README.md); for model configuration, see
[Backends and models](backends.md).

- [Set up a checkout](#development-setup)
- [Find the relevant code](#source-map)
- [Add a backend](#implementation-checklist)
- [Update or review docs](#documentation-changes)
- [Review dependency updates](#dependency-updates)
- [Check your changes](#verification)

## Development setup

Use Python 3.12 or newer and `uv`. Run commands from the repository root:

```bash
git clone https://github.com/vr000m/pipecat-local-stt-server.git
cd pipecat-local-stt-server
git switch -c docs/my-change
uv sync --inexact
uv run --no-sync python -m pytest -q
```

The development dependencies include pytest, Ruff, and NumPy. The base suite
uses fake backend modules and needs no downloaded model. Install an optional
extra only for live testing, for example `uv sync --extra parakeet --inexact`.
Kyutai needs its own Python 3.12 environment; see
[backend setup](backends.md#choosing-a-backend). Use `uv run --no-sync` to avoid
removing installed extras when running commands.

## Source map

| Area | Start here |
|---|---|
| CLI, startup, status, and prefetch dispatch | [`stt_server/__main__.py`](../stt_server/__main__.py) |
| Sessions and shutdown | [`stt_server/server.py`](../stt_server/server.py), [architecture guide](architecture.md) |
| Python client and wire events | [`stt_server/client.py`](../stt_server/client.py), [protocol guide](protocol.md) |
| Backend interfaces and registry | [`stt_server/backend.py`](../stt_server/backend.py), [`stt_server/backends/`](../stt_server/backends/) |
| Model downloads and cache checks | [`stt_server/prefetch.py`](../stt_server/prefetch.py), [`stt_server/snapshot.py`](../stt_server/snapshot.py) |
| LaunchAgents and operator commands | [`scripts/`](../scripts/), [`justfile`](../justfile), [operations guide](operations.md) |
| Regression tests and live checks | [`tests/`](../tests/), [testing guide](testing.md) |

## Implementation checklist

A backend is registered once and becomes available to `serve`, model-default
selection, and `prefetch`. Read the [lifecycle constraints](architecture.md#backends)
before implementing one.

### Implement the backend and stream

Add `stt_server/backends/<name>.py` with a class implementing
`TranscriptionBackend`: `backend_name`, `model`, `start()`, `open_stream()`,
and `close()`. Its stream implements `feed()`, `end()`, `events()`, and
`cancel()` as specified in `stt_server/backend.py`.

Import optional dependencies inside `start()` or lazy model loading. Re-raise
a missing extra as `ModuleNotFoundError` with the remedy
`uv sync --extra <name> --inexact`.

The stream must subclass `BufferedDecodeStream` from
`stt_server/backends/_thread_util.py`, set a `thread_name` ending in `-decode`,
and implement its backend hooks. Load the model in `_load`, which runs before
the audio is copied, so a cancel during the load drops the audio. Decode in
`_decode` and override `_release` when `_load` acquires resources that must
be returned before the decode slot and in-flight mark are released.
TinyASR is the one exception. It loads in `start()`, so a missing library,
wrong ABI, or bad pack fails before the server listens, and `server.hello` can
name the loaded pack. Its `_load` borrows that model and `_release` returns it.
Do not copy this pattern unless a backend needs the same guarantee, because the
load must then handle cancellation and shutdown itself.
`tests/test_decode_guard.py` checks this for every registered backend.

An MLX backend must evaluate its loaded weights on the loading thread with
`materialize_parameters` (`load_checked` does it for mlx-audio). Add the
backend to `_MATERIALISED_BY` in `tests/test_decode_guard.py`; the test fails
for a registered backend with no entry.

A backend that loads a Hugging Face snapshot resolves it with
`_mlx_loader.resolve_checked(spec, backend=...)`, or `load_checked` for
mlx-audio, passing its own `prefetch_specs(model)` entry. Verify that serving
loads the same directory that `prefetch --check` reports. Use the
`_HUB_BACKENDS` table in `tests/test_mlx_loader.py` for MLX loaders. TinyASR
checks this contract in `tests/test_tinyasr_backend.py` with a native runtime
stub.

For backend decode threads, reuse `DecodeGuardMixin` from
`stt_server/backends/_thread_util.py`. Add synchronous, idempotent `abort()`
when cleanup must survive a failed start or hard exit. It must remain safe
while a decode thread runs; the next `start()` must recreate what it removed.
Add `idle()` through `IdleAwareBackend` when the server must retain its lock
until worker threads finish. The full contracts are in `stt_server/backend.py`.

### Define prefetch and errors

Add module-level `prefetch_specs(model) -> list[SnapshotSpec]`.
Each `SnapshotSpec.required` entry is checked against the top level of the
resolved artifact directory. A plain string is one literal file name, never a
glob or a path. For fixed Hub filenames under one subdirectory, declare
`hub_subdirectory` and use repository-relative `allow_patterns`. Local
model paths point directly at their artifact directory.
Use `SafetensorsWeights` for weights a loader globs, `FirstExisting` when the
loader opens the first of several names that exists, `UsableIfPresent` for
files the loader opens only when they are there, and `RequiredIfConfig` for
files only one `config.json` format reads. If the loader parses `config.json`,
require `ConfigObject()`; if it picks the model class from the config, require
`ConfigIn("model_type", ...)` so another architecture is refused, and pass the
same `model_type` values to `load_checked`. A backend that loads through
`mlx_audio.stt.load` also requires `NotPhonon()`. `SnapshotSpec` refuses a
`RequiredIfConfig` or `NotPhonon` entry without a config entry beside it.

Every path the check reads goes through `snapshot.file_state`. A regular file,
or a symlink to one, is usable. Anything else that exists counts as present but
unusable, so it fails the check and is never opened. Do not add a check
that reads a snapshot file another way.

For weights outside the Hugging Face Hub, as in Moonshine, set both `check`
and `fetch` callables. Setting only one raises `ValueError`. Prefetch invokes
these callables without touching `huggingface_hub`; see `stt_server/snapshot.py`
for the field contract. If a callable rejects a particular language, tag its
exception with `tag_prefetch_repo` so the error event names the correct repo.
Prefetch preserves a tag that is already set.

Wrap only fetch-and-load work in `snapshot.download_phase()`, never decoding.
Mark an unusable fetched snapshot with `snapshot.mark_model_invalid()`.

### Register, package, and test

1. Add a `BackendEntry` to `BACKENDS` in `stt_server/backends/__init__.py`,
   including the module, class name, default model, and `local_model_paths`.
2. Add an extra in `pyproject.toml`. Declare `[tool.uv] conflicts` when its
   pins conflict with another extra, and use a separate CI environment when
   required.
3. Add `tests/test_<name>_backend.py` with fake modules covering stream,
   lifecycle, prefetch, and failure contracts. Keep
   `tests/test_backend_registry.py` passing.
4. Update [Backends and models](backends.md), the
   [operations port table](operations.md#per-backend-port-convention) if the
   backend gets a LaunchAgent, and `CHANGELOG.md`.

## Documentation changes

### Where to put an update

Update the existing section that owns the topic. Keep the README focused on
first-run setup and navigation. Summarize changes in related guides and link to
the owning section for the complete procedure or contract.

| Topic | Owning guide |
|---|---|
| Choose a backend, set model or language options, check model files | [Backends and models](backends.md) |
| Install, configure, or inspect a LaunchAgent | [Operations](operations.md) |
| Authentication, endpoint access, and transport restrictions | [Transport security](security.md) |
| Run checks and interpret pass, fail, and skip outcomes | [Testing](testing.md) |
| Smoke runner internals, timeouts, process identity, and cleanup | [Smoke harness reference](smoke-harness.md) |
| Benchmark procedures and recorded latency or quality measurements | [Benchmarks](benchmarks.md) |
| Server lifecycle, wire events, and client usage | [Architecture](architecture.md), [Protocol](protocol.md), and [Integration](integration.md), respectively |
| Version-specific upgrade actions | [Migration](migration.md) |

Keep backend selection rows short. Put shared model-cache rules under
[Prefetching and cache checks](backends.md#prefetching-and-cache-checks), and
describe backend-specific requirements under that backend. Keep a smoke
command, its prerequisites, and its outcomes together in Testing. Put
implementation details in the harness reference and dated test evidence in the
relevant [development plan](dev_plans/).

### How much detail to include

Put the reader's first action near the top of a procedure. Use the shortest
example that works as written, with the prerequisites and expected result
needed to run it. Add an example for a variation when it changes the steps or
the result. Keep defaults, limits, and recovery steps next to the command they
affect. Explain the reason for a setting when it helps the reader choose it or
diagnose a failure.

### Evidence for commands and results

- Verify an example using the stated working directory, interpreter, and
  flags. State which output confirms success when exit zero can also mean a
  skip, a cache miss, or a report with failed decodes. For a command you
  verified through CLI help, a syntax check, or stubs, record that scope.
- For benchmarks, record the code and model revisions, hardware, runtime
  versions, inputs, timing boundary, and run count. Explain warm-up, the
  aggregate, and which failures it excludes. Use the same successful clips
  when comparing WER across backends. Distinguish process RSS from allocator
  figures. Report observed values from single runs or medians alone. Claims
  about regressions or run-to-run variation need repeated samples and their
  spread.
- For smoke results, identify the scenario, backend and model, and audio
  input. Distinguish generated or recorded speech, live or stubbed execution,
  and checking for a non-empty response or for expected words. Report skipped
  cases separately from passes.

### How to review an update

1. Check the worktree, exact HEAD, and branch diff against its merge base.
   Trace changed defaults, limits, commands, and errors to code or tests.
   Check the registry and dependency metadata for models and extras, the
   installer and justfile for agent settings, and the CLI or smoke scripts for
   flags and exit statuses.
2. Compare the owning section with its summaries and examples in the README,
   neighbouring guides, changelog, and migration guide. For commands, verify
   the environment, inputs, side effects, and what success establishes. For
   recorded results, verify which revision ran and which cases passed or
   skipped.
3. When moving a section, preserve its public anchor with a forwarding link
   and point in-repo links to the new destination. Compare the moved text with
   the original for lost defaults, caveats, and limits. Keep completed plans as
   dated records and append a correction only when a decision is superseded.
4. Run the [focused documentation checks](#verification). Report each finding
   with a file and line, the reader-visible consequence, and the source that
   establishes the correction. State which examples or live paths you exercised.

Keep `CHANGELOG.md` bullets to about 40 words: say what changed and what a user
must do. Put mechanisms, rationale, and error cases in the relevant guide or
dev plan, and link to them.

Cut GitHub releases with `/skein:release`, which builds the title and body from
the changelog section. `.release-template.json` sets the shape: it adds the
What's New summary and drops the Internal and Documentation sections. Keep the
notes direct by keeping the changelog bullets short. `CHANGELOG.md` is wrapped
at about 80 columns, but GitHub shows each line break in release notes, so join
every wrapped bullet onto one line in the release body. Compare the published
body with the previous release before announcing it.

## Dependency updates

Dependabot (`.github/dependabot.yml`) runs on Friday mornings, so a bump can be
tried over the weekend. It opens:

- one pull request refreshing `uv.lock` for the MLX packages (`mlx-audio`,
  `mlx-whisper`, `parakeet-mlx`) and one for the Hugging Face tokenizer stack
  (`transformers`, `tokenizers`). `websockets` and `ruff` arrive on their own.
  It uses `lockfile-only`, so it stays inside the ranges in `pyproject.toml`
  and never edits them.
- one pull request for all outdated GitHub Actions in the workflows.

`uv.lock` has two forks, because the kyutai extra conflicts with the others.
Kyutai holds `mlx` at 0.26.5, `huggingface-hub` at 0.28.1, `sentencepiece` at
0.2.0, and `numpy` below 2.3 until moshi_mlx moves. Dependabot's one-version
update fails on a package locked at two versions (`dependency_file_not_resolvable`),
so those four are not on its list. Dependabot also cannot move an exact pin.

The `pinned-deps` workflow covers both gaps every Friday. It runs
`scripts/check_pinned_deps.py` (the `==` pins `moshi_mlx==0.3.0` and
`moonshine-voice==0.1.6`, whose exact pin is the model pin) and
`scripts/check_lock_updates.py drift` (every package `uv lock --upgrade` would
move), and keeps one `pinned-deps` issue listing what is behind. It closes the
issue when nothing is. The resolving step runs in a job with no write token, with
sdist builds disabled (`UV_NO_BUILD`), in a scratch copy of the lock. Bump those
by hand: `uv lock --upgrade-package NAME` for a locked package, or edit the pin.
Run the workflow on demand from the Actions tab (`workflow_dispatch`).

The `mlx-audio` floor (0.6.13) is also by hand, because
`stt_server/backends/_mlx_audio.py` enforces it at runtime. At each release, add
a row to the [mlx-audio decision record](decisions/20270101-release-on-latest-mlx-audio.md).

To test a change to the Dependabot allow list before merging, run
`python3 scripts/check_lock_updates.py dependabot`. It tries the update each
allow-listed package would get in a scratch copy of the lock, and the
`dependabot-config` check runs it on pull requests that touch the config, the
lock or `pyproject.toml`. Dependabot only reads its config from `main`, so
nothing else exercises it.

Before merging a bump, check that `test.yml` is green. Its TinyASR wheel job
fetches the pinned assets and transcribes an English clip offline. For an MLX
bump, run the corresponding real-model smoke tests in [Testing](testing.md).
For changes to the inference or model-loading stack, compare baseline and
candidate with the [dependency benchmark](benchmarks.md#dependency-update-regression-check).

## Verification

Run [formatting, linting, and the full test suite](testing.md#automated-checks)
before opening a pull request.

For documentation changes, the suite checks relative links, heading anchors,
README size, and the port table against the installer. Check the rendered prose
and examples too. Describe the change and validation in the pull request.

To check links and documentation contracts while editing:

```bash
uv run --no-sync python -m pytest -q \
  tests/test_docs_navigation.py tests/test_docs_port_caveats.py
```

For port or label edits, also check the table against the installer and justfile:

```bash
uv run --no-sync python -m pytest -q tests/test_justfile_recipes.py -k port_table
```

For a production backend, run a live decode and `prefetch --check` against the
exact revision before changing `PINNED_REVISIONS`. See
[Testing](testing.md) for smoke-test commands and coverage limits.
