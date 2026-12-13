"""The installer's usage header must stay comments.

A header line that loses its leading ``#`` still passes ``bash -n`` but runs as a
command when the script starts, so check the block before ``set -euo pipefail``.
"""

from __future__ import annotations

from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "install_stt_agent.sh"


def test_header_before_set_is_only_comments_and_blanks():
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    end = next(i for i, ln in enumerate(lines) if ln.startswith("set -euo pipefail"))
    bad = [(i + 1, ln) for i, ln in enumerate(lines[:end]) if ln.strip() and not ln.startswith("#")]
    assert bad == []
