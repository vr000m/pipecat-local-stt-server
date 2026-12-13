# Bounded reads in the smoke harness

**Status**: active
**Date**: 2026-12-12
**Applies to**: scripts/smoke_supervised.py
**Supersedes**: none
**Superseded by**: none
**Source plan**: docs/dev_plans/20261212-feature-cohere-backend-snapshot-check.md

## Decision

Every read of a child server's stdout in `scripts/smoke_supervised.py` goes through one line reader. The reader caps a line at 1 MiB and bounds the drain of a finished child's output. Every wait on it has a deadline.

## Why

A child that never prints a newline, or never exits, could block the harness past its deadline.

## Alternatives rejected

Plain `readline` on the child's pipe.

## Consequences

A new smoke scenario reads through the reader. A direct pipe read in the harness is a defect.
