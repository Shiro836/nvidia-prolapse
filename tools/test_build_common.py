#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for tools/build_common.py."""
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_common  # noqa: E402


def test_root_and_ndk_paths():
    assert (build_common.ROOT / "Cargo.toml").is_file()
    assert build_common.NDK == build_common.ndk_toolchain(build_common.ROOT)
    custom = Path("/tmp/example-root")
    assert build_common.ndk_toolchain(custom) == custom / build_common.NDK_REL


def test_run_stringifies_path_arguments():
    result = build_common.run(
        [sys.executable, "-c", "import sys; print(sys.argv[1])", Path("/tmp/sample")],
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "/tmp/sample"


def test_run_raises_on_nonzero_exit():
    with pytest.raises(subprocess.CalledProcessError):
        build_common.run([sys.executable, "-c", "raise SystemExit(3)"])


def test_ninja_load(monkeypatch):
    monkeypatch.delenv("NINJA_LOAD", raising=False)
    assert build_common.ninja_load() == []
    monkeypatch.setenv("NINJA_LOAD", "12")
    assert build_common.ninja_load() == ["-l", "12"]
