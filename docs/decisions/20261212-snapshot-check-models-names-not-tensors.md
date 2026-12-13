# The snapshot check models names and JSON shape, never tensors

**Status**: active
**Date**: 2026-12-12
**Applies to**: stt_server/snapshot.py, stt_server/prefetch.py
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

The check models the files a loader opens, at the level of file names and JSON shape. It never reads tensor contents.

## Why

A Hub snapshot holds one revision's files, and the strict load fails on a file that lacks a parameter. Reading tensors in the check would be slow and would duplicate the loader.

## Alternatives rejected

Reading safetensors headers or tensors in the check.

## Consequences

With no weight index, a stale plain file in a hand-made local directory passes the check. A future change must not read tensor contents here.
