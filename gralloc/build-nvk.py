#!/usr/bin/env python3
"""Build the gralloc wrapper over source NVK into isolated outputs."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "gralloc"
NDK = Path("/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin")
SONAME = "libgbm_mesa_wrapper.so"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", choices=("host", "android", "android32", "all"), default="all")
parser.add_argument("--backend", choices=("rust", "c"), default="rust")
args = parser.parse_args()

if args.backend == "c":
    common = ["-std=c11", "-O2", "-g", f"-ffile-prefix-map={SOURCE}=gralloc",
              "-fPIC", "-fvisibility=hidden", "-Wall", "-Wextra", "-Werror", "-Iinclude",
              "-DNVG_SOURCE_RM", '-DNVG_ICD_SONAME="libvulkan_nouveau.so"',
              "-shared", f"-Wl,-soname,{SONAME}", "-Wl,-z,defs", "-Wl,-z,nodelete"]
    for target, compiler, flags in [
        ("host", "cc", ["-I/usr/include/libdrm", "-ldl", "-lpthread"]),
        ("android", NDK / "x86_64-linux-android33-clang", ["-D_FILE_OFFSET_BITS=64", "-llog", "-ldl"]),
        ("android32", NDK / "i686-linux-android33-clang", ["-D_FILE_OFFSET_BITS=64", "-llog", "-ldl"]),
    ]:
        if args.target not in (target, "all"):
            continue
        output = ROOT / "build/source-native-integration" / target / SONAME
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(compiler), *common, "nvidia_gbm_wrapper.c", *flags, "-o", str(output)],
                       cwd=SOURCE, check=True)
        print(output, flush=True)
else:
    target_dir = ROOT / "build/gralloc-nvk-rust"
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
            "-p", "gralloc", "--features", "source-rm",
            "--manifest-path", str(ROOT / "Cargo.toml"),
            "--target-dir", str(target_dir),
        ]
        env = dict(os.environ)
        if triple is not None:
            cmd += ["--target", triple]
            env_key = "CARGO_TARGET_" + triple.upper().replace("-", "_") + "_LINKER"
            env[env_key] = str(linker)
            built = target_dir / triple / "release" / SONAME
        else:
            built = target_dir / "release" / SONAME
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        output = ROOT / "build/source-native-integration" / target / SONAME
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, output)
        print(output, flush=True)
