#!/usr/bin/env bash
# Build the release wheel on Apple Silicon. Runtime compilation is a release step.
set -euo pipefail

cd "$(dirname "$0")/.."
out_dir=${1:?Usage: scripts/build_tinyasr_wheel.sh OUT_DIR}
source_rev=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
rust_version=1.101.0
target=aarch64-apple-darwin
minimum_macos=15.0

if [[ "$(uname -sm)" != "Darwin arm64" || "$(rustc --version | cut -d' ' -f2)" != "$rust_version" ]]; then
    echo "The TinyASR wheel requires Apple Silicon and Rust $rust_version." >&2
    exit 1
fi

stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git "$stage/source"
git -C "$stage/source" restore --source "$source_rev" -- Cargo.toml LICENSE README.md include src
MACOSX_DEPLOYMENT_TARGET="$minimum_macos" CARGO_TARGET_DIR="$stage/target" \
    cargo rustc --manifest-path "$stage/source/Cargo.toml" --target "$target" \
    --offline --release --features c-api --lib --crate-type cdylib

runtime="$stage/runtime"
mkdir "$runtime"
library="$runtime/libtinyasr.dylib"
cp "$stage/target/$target/release/libtinyasr.dylib" "$library"
cp "$stage/source/LICENSE" "$runtime/LICENSE"
cat > "$runtime/NOTICE" <<'NOTICE'
Includes the TinyASR inference runtime by the TinyASR contributors.
Upstream source and attribution: https://github.com/dkaraush/tinyasr
The unmodified source is licensed under Apache-2.0. See LICENSE.
The model pack and Silero VAD are fetched separately and are not in this wheel.
NOTICE

test "$(lipo -archs "$library")" = arm64
test "$(xcrun vtool -show-build "$library" | awk '$1 == "minos" {print $2}')" = "$minimum_macos"
codesign --verify "$library"
digest="$(shasum -a 256 "$library" | cut -d ' ' -f1)"
cat > "$runtime/runtime.json" <<EOF
{
  "source": "https://github.com/dkaraush/tinyasr",
  "source_revision": "$source_rev",
  "abi": 10,
  "rust_version": "$rust_version",
  "architecture": "arm64",
  "minimum_macos": "$minimum_macos",
  "license": "Apache-2.0",
  "sha256": "$digest"
}
EOF

PIPECAT_TINYASR_WHEEL_RUNTIME="$runtime" uv build --wheel --out-dir "$out_dir"
