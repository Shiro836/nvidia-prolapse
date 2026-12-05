#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the Vulkan test programs that tests/vulkan/run.py runs, for the host and both Android ABIs.

  build/native-vulkan-probe/      probe-<target> (compute + copy), interop-<target> (dma-buf + sync_fd between
                                  two devices), copy-indirect-host (indirect memory copy on the
                                  compute-only queue consumed by a dispatch), generate.spv, transform.spv
  build/native-vulkan-offscreen/  probe-<target> (triangle -> tiled image -> readback), vertex.spv, fragment.spv
  hal/out/host/                   the HAL's host test programs (hal/Makefile); the Android ones come from
                                  hal/build-nvk-tests.py

target = host | android (x86_64) | android32 (i686), NDK API 33 (android/provision.sh). No GPU is used.
"""
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_NDK = ROOT / "build/android-work/ndk/android-ndk-r29"
NDK_ROOT = Path(os.environ.get("NDK", str(DEFAULT_NDK if DEFAULT_NDK.is_dir() else Path("/opt/android-ndk"))))
NDK_BIN = NDK_ROOT / "toolchains/llvm/prebuilt/linux-x86_64/bin"
CARGO = os.environ.get("CARGO", "cargo")

TARGETS = {
    "host": (None, None, None),
    "android": ("x86_64-linux-android", "CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER", NDK_BIN / "x86_64-linux-android33-clang"),
    "android32": ("i686-linux-android", "CARGO_TARGET_I686_LINUX_ANDROID_LINKER", NDK_BIN / "i686-linux-android33-clang"),
}


def run(*command, **kwargs):
    subprocess.run([str(c) for c in command], check=True, **kwargs)


def main():
    core, graphics = ROOT / "build/native-vulkan-probe", ROOT / "build/native-vulkan-offscreen"
    core.mkdir(parents=True, exist_ok=True)
    graphics.mkdir(parents=True, exist_ok=True)
    shaders = HERE / "shaders"
    for name in ("generate", "transform"):
        run("glslangValidator", "-V", "--target-env", "vulkan1.0", shaders / f"{name}.comp", "-o", core / f"{name}.spv")
        run("spirv-val", "--target-env", "vulkan1.0", core / f"{name}.spv")
    for stage, name in (("vert", "vertex"), ("frag", "fragment")):
        run("glslangValidator", "-V", shaders / f"offscreen.{stage}", "-o", graphics / f"{name}.spv")
        run("spirv-val", graphics / f"{name}.spv")

    target_dir = ROOT / "target"
    for label, (triple, linker_env, linker_path) in TARGETS.items():
        env = os.environ.copy()
        cmd = [CARGO, "build", "--offline", "--locked", "--release", "-p", "vk-probes",
               "--manifest-path", str(ROOT / "Cargo.toml")]
        if triple is not None:
            env[linker_env] = str(linker_path)
            cmd.extend(["--target", triple])
            bin_dir = target_dir / triple / "release"
        else:
            bin_dir = target_dir / "release"
        run(*cmd, env=env)
        shutil.copy2(bin_dir / "native-vulkan-probe", core / f"probe-{label}")
        shutil.copy2(bin_dir / "native-vulkan-interop", core / f"interop-{label}")
        shutil.copy2(bin_dir / "native-vulkan-submit-cost", core / f"submit-cost-{label}")
        if label == "host":
            shutil.copy2(bin_dir / "native-vulkan-copy-indirect", core / f"copy-indirect-{label}")
        shutil.copy2(bin_dir / "native-vulkan-offscreen", graphics / f"probe-{label}")

    run("make", "-C", ROOT / "hal", "out/host/anb-roundtrip", "out/host/astc-roundtrip", "out/host/etc2-roundtrip",
        "out/host/ahb-roundtrip", "out/host/ahb-yuv")
    print(f"Built the Vulkan test programs into {core}, {graphics} and {ROOT / 'hal/out/host'}")


if __name__ == "__main__":
    main()
