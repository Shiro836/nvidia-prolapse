# SPDX-License-Identifier: MIT
"""Shared repository-root, NDK toolchain, and subprocess helpers for build and tool scripts."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
NDK_REL = Path("build/android-work/ndk/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64")
NDK = ROOT / NDK_REL


def ndk_toolchain(root=ROOT):
    """Return the pinned NDK r29 LLVM toolchain directory under `root`."""
    return Path(root) / NDK_REL


def run(command, **kwargs):
    """Run `command` with every argument stringified, raising on non-zero exit."""
    return subprocess.run([str(arg) for arg in command], check=True, **kwargs)


def ninja_load():
    """Return `['-l', N]` when NINJA_LOAD is set so concurrent ninja builds share CPU."""
    return ["-l", os.environ["NINJA_LOAD"]] if os.environ.get("NINJA_LOAD") else []
