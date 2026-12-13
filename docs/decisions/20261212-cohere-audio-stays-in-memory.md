# Cohere audio stays in memory

**Status**: active
**Date**: 2026-12-12
**Applies to**: stt_server/backends/cohere.py
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

The Cohere backend passes the utterance to mlx-audio as a float32 array. It never writes the audio to a temporary file.

## Why

A client's speech must not reach the disk, and a temporary file adds cleanup and permission concerns for no gain.

## Alternatives rejected

Writing a temporary WAV and passing its path to mlx-audio.

## Consequences

A change that needs a file path for the audio needs its own record that supersedes this one.
