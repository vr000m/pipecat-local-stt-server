"""Fixtures every test module shares."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _nemotron_streaming_is_loadable(monkeypatch):
    """Nemotron serves the streaming checkpoint format only on an ``mlx-audio``
    new enough to load it, which depends on the interpreter running the tests.
    Pin the answer to "loadable" so no test depends on the installed version; the
    tests of the gate itself override this."""
    monkeypatch.setattr("stt_server.backends.nemotron.nemotron_streaming_loadable", lambda: True)
