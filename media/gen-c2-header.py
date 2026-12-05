#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate media/core/nv_c2_core.h from codec2/ with cbindgen.

    media/gen-c2-header.py           write media/core/nv_c2_core.h
    media/gen-c2-header.py --check   exit 1 when the committed header differs

cbindgen is pinned to the same 0.29.2 build as mesa/gen-rm-header.py
(build/nak-tools/bin/cbindgen; CBINDGEN=<path> overrides it).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "codec2"
HEADER = ROOT / "media/core/nv_c2_core.h"
CBINDGEN_VERSION = "0.29.2"


def generate():
    tool = Path(os.environ.get("CBINDGEN", ROOT / "build/nak-tools/bin/cbindgen"))
    if not tool.exists():
        sys.exit(f"gen-c2-header: no {tool}; run mesa/compiler/build.py --tools-only --download-deps")
    version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if version != ["cbindgen", CBINDGEN_VERSION]:
        sys.exit(f"gen-c2-header: need cbindgen {CBINDGEN_VERSION}, found {' '.join(version)}")
    run = subprocess.run(
        [tool, "--quiet", "--config", str(CRATE / "cbindgen.toml"), str(CRATE)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if run.returncode != 0:
        sys.exit(f"gen-c2-header: cbindgen failed:\n{run.stderr}")
    return run.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    text = generate()
    if args.check:
        if not HEADER.exists() or HEADER.read_text() != text:
            sys.exit("gen-c2-header: media/core/nv_c2_core.h is stale; run media/gen-c2-header.py")
        return 0
    HEADER.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
