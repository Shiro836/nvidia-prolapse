#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build libnv_framegen.so (host, Android x86_64, Android i686) and host nvpresent-daemon."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NDK = Path("/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin")
SONAME = "libnv_framegen.so"
EXPECTED_EXPORTS = sorted([
    "nv_fg_abi_version",
    "nv_fg_create",
    "nv_fg_destroy",
    "nv_fg_set_config",
    "nv_fg_show_toast",
    "nv_fg_register_output_ring",
    "nv_fg_evict_input",
    "nv_fg_reset_history",
    "nv_fg_process_frame",
    "nv_fg_get_stats",
])


def check_exports(so_path: Path) -> None:
    out = subprocess.check_output(
        ["nm", "-D", "--defined-only", str(so_path)], text=True
    )
    defined = sorted(
        line.split()[-1]
        for line in out.splitlines()
        if len(line.split()) >= 3 and line.split()[1] in ("T", "D", "R", "B", "W")
    )
    if defined != EXPECTED_EXPORTS:
        raise RuntimeError(
            f"{so_path}: exported symbol mismatch\n  got:      {defined}\n  expected: {EXPECTED_EXPORTS}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=("host", "android", "android32", "daemon", "all"),
        default="all",
    )
    args = parser.parse_args()

    target_dir = ROOT / "build/framegen-rust"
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
            "-p", "framegen",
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
        check_exports(built)
        out = ROOT / "framegen/out" / target / SONAME
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, out)
        print(f"{out} (10/10 exports verified)", flush=True)

    if args.target in ("host", "daemon", "all"):
        cmd = [
            "cargo", "build", "--offline", "--locked", "--release",
            "-p", "nvpresent-daemon",
            "--manifest-path", str(ROOT / "Cargo.toml"),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        daemon_bin = ROOT / "target/release/nvpresent-daemon"
        print(daemon_bin, flush=True)


if __name__ == "__main__":
    main()
