# One decode-stream lifecycle

**Status**: active
**Date**: 2026-12-12
**Applies to**: stt_server/backends/_thread_util.py, stt_server/backends/mlx_whisper.py, stt_server/backends/parakeet.py, stt_server/backends/nemotron.py, stt_server/backends/cohere.py, stt_server/backends/kyutai.py, stt_server/backends/moonshine.py, stt_server/backends/tinyasr.py
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

All seven decode streams subclass `BufferedDecodeStream`. It owns one cancellation event, reads audio only inside a granted decode slot, drops the buffer on cancel, and loads the model before the audio is copied. A decode cancelled before it gets its slot never reads audio, emits no events and keeps no buffer. TinyASR loads its model in `start()`, so a bad library or pack fails before the server listens; its stream only borrows the model.

## Why

Each backend cancelled in its own way. A cancelled decode could hold a copy of its audio while it waited, and Kyutai kept a second cancel flag.

## Alternatives rejected

Per-backend cancellation with a shared test only.

## Consequences

A new backend's stream subclasses `BufferedDecodeStream`. A cancel bug is fixed once.
