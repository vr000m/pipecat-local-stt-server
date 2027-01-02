#!/usr/bin/env bash
# Check that an agent can load the TinyASR runtime, as launchd will start it.
#   check_tinyasr_runtime.sh PYTHON MODEL CWD   the agent about to be installed
#   check_tinyasr_runtime.sh --plist PLIST      the installed agent
# The library and pack come from the environment, where the server reads them. An
# install records the caller's values. An installed agent runs with its plist's.
# Exits 127 when the interpreter is missing and 3 when only its Python packages
# are, so the justfile can tell a venv it may repair from a refusal.
set -euo pipefail

settings=(PIPECAT_STT_TINYASR_LIBRARY PIPECAT_STT_TINYASR_PACK)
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
    missing=""
    if [[ "$launch" != "${python_flags[*]} -m stt_server" || "$backend" != "tinyasr" ]]; then
        missing=" the TinyASR Python flags and backend"
    fi
    for name in "${settings[@]}"; do
        # The agent would inherit launchd's value for a name its plist lacks.
        grep -qxF "$name" <<<"$names" || missing+=" $name"
    done
    if [[ -n "$missing" ]]; then
        echo "TinyASR runtime check failed: $plist does not record:$missing. Reinstall the agent ('just stt-install tinyasr'). See docs/operations.md#installing-agents." >&2
        exit 1
    fi
    for name in "${settings[@]}"; do
        plist_field "$name"; export "$name=$value"
    done
    plist_field interpreter; python=$value
    plist_field model; model=$value
    plist_field working-directory; cwd=$value
else
    python=$1
    model=$2
    cwd=$3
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
    "$python" "${python_flags[@]}" "$scripts_dir/render_stt_plist.py" --check-tinyasr-settings "$model"
); then
    echo "TinyASR runtime check failed. See docs/operations.md#installing-agents." >&2
    exit 1
fi

rc=0
error=$(
    cd "$cwd" || exit 1
    "$python" "${python_flags[@]}" -c '
import sys

try:
    from stt_server.backends.tinyasr import check_runtime

    check_runtime(sys.argv[1])
except ModuleNotFoundError as exc:
    print(exc, file=sys.stderr)
    sys.exit(3)
' "$model" 2>&1
) || rc=$?
if [[ "$rc" -ne 0 ]]; then
    printf '%s\n' "$error" >&2
    echo "TinyASR runtime check failed under $python. Install the TinyASR extra with the macOS arm64 release wheel, or configure an ABI 10 PIPECAT_STT_TINYASR_LIBRARY. See docs/operations.md#installing-agents." >&2
    exit "$rc"
fi
