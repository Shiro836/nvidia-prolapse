#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the Rust Android Vulkan HAL over source NVK into isolated outputs."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NDK = Path("/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin")
SONAME = "vulkan.nvidia.so"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", choices=("host", "android", "android32", "all"), default="all")
args = parser.parse_args()

target_dir = ROOT / "build/hal-nvk-rust"
specs = [
    ("host", None, None),
    ("android", "x86_64-linux-android", NDK / "x86_64-linux-android33-clang"),
    ("android32", "i686-linux-android", NDK / "i686-linux-android33-clang"),
]
for target, triple, linker in specs:
    if args.target not in (target, "all"):
        continue
    cmd = [
        "cargo", "build", "--offline", "--locked", "--release",
        "-p", "hal", "--features", "source-rm",
        "--manifest-path", str(ROOT / "Cargo.toml"),
        "--target-dir", str(target_dir),
    ]
    env = dict(os.environ)
    if triple is not None:
        cmd += ["--target", triple]
        env_key = "CARGO_TARGET_" + triple.upper().replace("-", "_") + "_LINKER"
        env[env_key] = str(linker)
        built = target_dir / triple / "release" / "libvulkan_nvidia.so"
    else:
        built = target_dir / "release" / "libvulkan_nvidia.so"
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    output = ROOT / "build/source-native-integration" / target / SONAME
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, output)
    print(output, flush=True)
