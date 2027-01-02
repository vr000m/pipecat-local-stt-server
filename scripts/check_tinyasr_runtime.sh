#!/usr/bin/env bash
set -euo pipefail

python=$1
library=$2
model=$3
cwd=$4
if [[ "$python" != /* || "$cwd" != /* ]]; then
    echo "TinyASR runtime check failed: the interpreter and working directory must be absolute paths. See docs/operations.md#installing-agents." >&2
    exit 1
fi
scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! (
    cd "$cwd"
    "$python" -E -P "$scripts_dir/render_stt_plist.py" --check-tinyasr-settings "$library" "$model"
); then
    echo "TinyASR runtime check failed. See docs/operations.md#installing-agents." >&2
    exit 1
fi

# Keep dependency failures distinguishable so just can repair its own venv.
rc=0
error=$(
    cd "$cwd" || exit 1
    PIPECAT_STT_TINYASR_LIBRARY="$library" "$python" -E -P -c '
import sys

try:
    from stt_server.backends import DEFAULT_TINYASR_MODEL, selected_tinyasr_pack
    from stt_server.backends.tinyasr import _check_dependencies, _load_library
    _check_dependencies(sys.argv[1] or DEFAULT_TINYASR_MODEL)
except ModuleNotFoundError as exc:
    print(exc, file=sys.stderr)
    sys.exit(3)

selected_tinyasr_pack()
_load_library()
' "$model" 2>&1
) || rc=$?
if [[ "$rc" -ne 0 ]]; then
    printf '%s\n' "$error" >&2
    echo "TinyASR runtime check failed under $python. Install the TinyASR extra with the macOS arm64 release wheel, or configure an ABI 10 PIPECAT_STT_TINYASR_LIBRARY. See docs/operations.md#installing-agents." >&2
    exit "$rc"
fi
