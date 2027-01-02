#!/usr/bin/env bash
# Check that an agent can load the TinyASR runtime, as launchd will start it.
#   check_tinyasr_runtime.sh PYTHON LIBRARY MODEL CWD   the agent about to be installed
#   check_tinyasr_runtime.sh --plist PLIST              the installed agent
# Exits 127 when the interpreter is missing and 3 when only its Python packages
# are, so the justfile can tell a venv it may repair from a refusal.
set -euo pipefail

scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# render_stt_plist.py writes the same flags into ProgramArguments.
python_flags=(-E -P)

# Sets $value; the sentinel keeps a recorded value exact.
plist_field() {
    value=$(python3 -I "$scripts_dir/read_stt_plist.py" --strict --field "$1" "$plist" && printf x) || exit 1
    value=${value%x}
}

if [[ "$1" == "--plist" ]]; then
    plist=$2
    plist_field interpreter-arguments; launch=$value
    plist_field backend; backend=$value
    plist_field environment-names; names=$value
    # A plist that lacks the library name would inherit one from launchd.
    if [[ "$launch" != "${python_flags[*]} -m stt_server" || "$backend" != "tinyasr" ]] ||
        ! grep -qxF PIPECAT_STT_TINYASR_LIBRARY <<<"$names"; then
        echo "TinyASR runtime check failed: $plist does not record the TinyASR Python flags and library selection. Reinstall the agent ('just stt-install tinyasr'). See docs/operations.md#installing-agents." >&2
        exit 1
    fi
    plist_field interpreter; python=$value
    plist_field tinyasr-library; library=$value
    plist_field model; model=$value
    plist_field working-directory; cwd=$value
    plist_field tinyasr-pack; export PIPECAT_STT_TINYASR_PACK=$value
else
    python=$1
    library=$2
    model=$3
    cwd=$4
fi
if [[ "$python" != /* || "$cwd" != /* ]]; then
    echo "TinyASR runtime check failed: the interpreter and working directory must be absolute paths. See docs/operations.md#installing-agents." >&2
    exit 1
fi
if [[ ! -x "$python" ]]; then
    echo "TinyASR runtime check failed: $python is not an executable interpreter." >&2
    exit 127
fi
if ! (
    cd "$cwd"
    "$python" "${python_flags[@]}" "$scripts_dir/render_stt_plist.py" --check-tinyasr-settings "$library" "$model"
); then
    echo "TinyASR runtime check failed. See docs/operations.md#installing-agents." >&2
    exit 1
fi

rc=0
error=$(
    cd "$cwd" || exit 1
    PIPECAT_STT_TINYASR_LIBRARY="$library" "$python" "${python_flags[@]}" -c '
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
