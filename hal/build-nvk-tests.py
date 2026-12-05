#!/usr/bin/env python3
"""Cross-build the independent public ANB/ASTC/ETC2 HAL tests for both Android ABIs."""
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NDK = Path(os.environ.get("NDK", "/opt/android-ndk"))
NDK_BIN = NDK / "toolchains/llvm/prebuilt/linux-x86_64/bin"
CARGO = os.environ.get("CARGO", "cargo")
TARGET_DIR = ROOT / "hal/out/rust-tests-target"
BINS = ("anb-roundtrip", "astc-roundtrip", "etc2-roundtrip")

for target, triple, linker_var in [
    ("android", "x86_64-linux-android", "CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER"),
    ("android32", "i686-linux-android", "CARGO_TARGET_I686_LINUX_ANDROID_LINKER"),
]:
    out = ROOT / "build/source-native-integration" / target
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MESA", str(ROOT / "build/mesa-git"))
    env["NDK"] = str(NDK)
    env[linker_var] = str(NDK_BIN / f"{triple}33-clang")
    cmd = [
        CARGO,
        "build",
        "--offline",
        "--locked",
        "--release",
        "-p",
        "hal-tests",
        "--manifest-path",
        str(ROOT / "Cargo.toml"),
        "--target",
        triple,
        "--target-dir",
        str(TARGET_DIR),
    ]
    for name in BINS:
        cmd.extend(["--bin", name])
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    for name in BINS:
        shutil.copy2(TARGET_DIR / triple / "release" / name, out / name)
    print(f"Built {target} ANB, ASTC and ETC2 probes", flush=True)
