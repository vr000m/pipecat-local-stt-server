#!/usr/bin/env bash
set -euo pipefail

python=$1
library=$2
# Resolve the runtime in the agent's Python environment, ahead of the checkout.
if ! error=$(PIPECAT_STT_TINYASR_LIBRARY="$library" "$python" -E -P -c \
    'from stt_server.backends.tinyasr import _load_library; _load_library()' 2>&1); then
    printf '%s\n' "$error" >&2
    echo "TinyASR runtime check failed under $python. Install the macOS arm64 release wheel in that interpreter or configure PIPECAT_STT_TINYASR_LIBRARY. See docs/operations.md#installing-agents." >&2
    exit 1
fi
