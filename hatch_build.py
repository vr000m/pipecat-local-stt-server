"""Include the release-built TinyASR runtime in the Apple Silicon wheel."""

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        staging = os.environ.get("PIPECAT_TINYASR_WHEEL_RUNTIME")
        if not staging or version != "standard":
            return

        for name in ("libtinyasr.dylib", "runtime.json", "LICENSE", "NOTICE"):
            source = Path(staging).resolve() / name
            if not source.is_file():
                raise FileNotFoundError(source)
            build_data["force_include"][str(source)] = f"stt_server/_native/tinyasr/{name}"
        build_data["tag"] = "py3-none-macosx_15_0_arm64"
        build_data["pure_python"] = False
