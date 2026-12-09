#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Probe, verify, diff, and apply exact-release NVIDIA RM ABI profiles.

Each driver release under rm/tools/profiles/<tag>/ stores:
  - probe.tsv: exact C-compiler measurements (m32 == m64) of every tracked
    RM/NVKMS/DRM wire structure and constant from public OGKM headers.
  - meta.json: pinned NVIDIA/open-gpu-kernel-modules tag, commit SHA, and
    probe.tsv SHA-256 digest.

Subcommands:
  probe           Measure an OGKM checkout at an exact tag (m32 + m64) and
                  write rm/tools/profiles/<tag>/{probe.tsv,meta.json}.
  apply (sync)    Rebuild rm/src/compat_data.rs and rm/tools/compat-provenance.json
                  from historical archive tags plus all rm/tools/profiles/* entries.
                  Pass --check to verify files are up to date without writing.
  verify          Re-compile m32/m64 C probes against an OGKM checkout and
                  assert every checked-in profile matches 100%.
  diff            Compare a tag's ABI profile against canonical or existing profiles.
  check-upstream  Check published NVIDIA/open-gpu-kernel-modules tags against
                  rm/src/compat_data.rs for any unprofiled releases.
  export-profiles Export compact binary NVRMPROF v1 profile table (<= 20 KB)
                  for runtime loading without rebuilding the driver.
  verify-profiles Validate a binary NVRMPROF v1 profile file (header, CRC32,
                  bounds, and optional equality against rm/src/compat_data.rs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from build_common import ROOT  # noqa: E402

RM_DIR = ROOT / "rm"
PROFILES_DIR = RM_DIR / "tools" / "profiles"
COMPAT_DATA_PATH = RM_DIR / "src" / "compat_data.rs"
PROVENANCE_PATH = RM_DIR / "tools" / "compat-provenance.json"
CANONICAL_TAG = "615.71.09"
MIN_SUPPORTED_MAJOR = 535
DEFAULT_UPSTREAM_REPO = "https://github.com/NVIDIA/open-gpu-kernel-modules.git"
EXTERNAL_MAGIC = b"NVRMPROF"
EXTERNAL_FORMAT_VERSION = 1
EXTERNAL_HEADER_FMT = "<8sHHIII"
EXTERNAL_HEADER_LEN = struct.calcsize(EXTERNAL_HEADER_FMT)
STANDALONE_BASE_PROFILE = 0xFFFF
MAX_EXTERNAL_PROFILE_BYTES = 20480

INCLUDE_DIRS = (
    "src/common/sdk/nvidia/inc",
    "src/common/inc",
    "src/nvidia/arch/nvalloc/unix/include",
    "kernel-open/common/inc",
    "src/nvidia-modeset/kapi/interface",
    "src/nvidia-modeset/interface",
    "kernel-open/nvidia-drm",
    "src/common/unix/common/inc",
)

BASE_HEADERS = (
    "stddef.h",
    "sys/ioctl.h",
    "linux/sync_file.h",
    "stdint.h",
    "nvmisc.h",
    "nvos.h",
    "alloc/alloc_channel.h",
    "class/cl0005.h",
    "class/cl003e.h",
    "class/cl0040.h",
    "class/cl0070.h",
    "class/cl0080.h",
    "class/cl00da.h",
    "class/cl2080.h",
    "class/cl2080_notification.h",
    "class/cl902d.h",
    "class/cl9067.h",
    "class/cl90f1.h",
    "class/cla06c.h",
    "class/cla06fsw.h",
    "class/cla140.h",
    "class/cla16fsw.h",
    "class/clb06fsw.h",
    "class/clb0b5sw.h",
    "class/clc06fsw.h",
    "class/clc0b5sw.h",
    "class/clc1b5sw.h",
    "class/clc361.h",
    "class/clc36fsw.h",
    "class/clc46fsw.h",
    "class/clc56fsw.h",
    "class/clc661.h",
    "class/clc761.h",
    "class/clc86fsw.h",
    "class/clc96f.h",
    "class/clc96fsw.h",
    "class/clc9b5.h",
    "class/clca6f.h",
    "class/clca6fsw.h",
    "class/clcab5.h",
    "class/clcd40.h",
    "class/clcd97.h",
    "class/clcdc0.h",
    "class/clce97.h",
    "class/clcec0.h",
    "ctrl/ctrl0000/ctrl0000client.h",
    "ctrl/ctrl0000/ctrl0000gpu.h",
    "ctrl/ctrl0000/ctrl0000unix.h",
    "ctrl/ctrl0080/ctrl0080fifo.h",
    "ctrl/ctrl0080/ctrl0080gpu.h",
    "ctrl/ctrl00da.h",
    "ctrl/ctrl2080/ctrl2080event.h",
    "ctrl/ctrl2080/ctrl2080fb.h",
    "ctrl/ctrl2080/ctrl2080gpu.h",
    "ctrl/ctrl2080/ctrl2080gr.h",
    "ctrl/ctrl2080/ctrl2080mc.h",
    "ctrl/ctrl2080/ctrl2080perf.h",
    "ctrl/ctrl2080/ctrl2080tmr.h",
    "ctrl/ctrla06c.h",
    "ctrl/ctrla06f/ctrla06fgpfifo.h",
    "ctrl/ctrlc36f.h",
    "nv-ioctl-numbers.h",
    "nv-ioctl.h",
    "nv-unix-nvos-params-wrappers.h",
    "nv_escape.h",
    "nvgputypes.h",
    "nvkms-api-types.h",
    "nvkms-kapi-private.h",
    "nvlimits.h",
)

# Headers whose filename or architecture path varies across driver branches.
HEADER_ALTERNATIVES = (
    (
        "ctrl/ctrl0080/ctrl0080nvdec.h",
        "ctrl/ctrl0080/ctrl0080bsp.h",
    ),
    (
        "nv_drm_common_ioctl.h",
        "nvidia-drm-ioctl.h",
    ),
    (
        "swref/published/blackwell/gb202/dev_mmu.h",
        "swref/published/rubin/gr100/dev_mmu.h",
        "swref/published/turing/tu102/dev_mmu.h",
        "swref/published/ampere/ga100/dev_mmu.h",
    ),
)

# Constants derived from DRF macros, aliases, or ioctl encoding macros.
CONSTANT_EXPRESSIONS: dict[str, str] = {
    "ADDR_SPACE_TYPE_SYSMEM": "NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE_SYSMEM",
    "ADDR_SPACE_TYPE_VIDMEM": "NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE_VIDMEM",
    "LAYOUT_CAPS_64BIT_SEMAPHORES_SUPPORTED": (
        "NV2080_CTRL_FB_GET_SEMAPHORE_SURFACE_LAYOUT_CAPS_64BIT_SEMAPHORES_SUPPORTED"
    ),
    "LAYOUT_CAPS_MONITORED_FENCE_SUPPORTED": (
        "NV2080_CTRL_FB_GET_SEMAPHORE_SURFACE_LAYOUT_CAPS_MONITORED_FENCE_SUPPORTED"
    ),
    "NVC96F_GP_ENTRY1_LENGTH_shift": "DRF_SHIFT(NVC96F_GP_ENTRY1_LENGTH)",
    "NVC96F_GP_ENTRY1_LEVEL_shift": "DRF_SHIFT(NVC96F_GP_ENTRY1_LEVEL)",
    "NVC96F_GP_ENTRY1_SYNC_shift": "DRF_SHIFT(NVC96F_GP_ENTRY1_SYNC)",
    "NVC96F_MEM_OP_D_OPERATION_shift": "DRF_SHIFT(NVC96F_MEM_OP_D_OPERATION)",
    "NVC96F_SEM_EXECUTE_PAYLOAD_SIZE_shift": "DRF_SHIFT(NVC96F_SEM_EXECUTE_PAYLOAD_SIZE)",
    "NVC96F_SEM_EXECUTE_RELEASE_WFI_shift": "DRF_SHIFT(NVC96F_SEM_EXECUTE_RELEASE_WFI)",
    "NVOS32_ATTR2_GPU_CACHEABLE_NO": (
        "(NVOS32_ATTR2_GPU_CACHEABLE_NO << DRF_SHIFT(NVOS32_ATTR2_GPU_CACHEABLE))"
    ),
    "NVOS32_ATTR2_GPU_CACHEABLE_YES": (
        "(NVOS32_ATTR2_GPU_CACHEABLE_YES << DRF_SHIFT(NVOS32_ATTR2_GPU_CACHEABLE))"
    ),
    "NVOS32_ATTR_COHERENCY_CACHED": (
        "(NVOS32_ATTR_COHERENCY_CACHED << DRF_SHIFT(NVOS32_ATTR_COHERENCY))"
    ),
    "NVOS32_ATTR_LOCATION_PCI": (
        "(NVOS32_ATTR_LOCATION_PCI << DRF_SHIFT(NVOS32_ATTR_LOCATION))"
    ),
    "NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS": (
        "(NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS << DRF_SHIFT(NVOS32_ATTR_PHYSICALITY))"
    ),
    "NVOS32_ATTR_PHYSICALITY_CONTIGUOUS": (
        "(NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << DRF_SHIFT(NVOS32_ATTR_PHYSICALITY))"
    ),
    "NVOS33_FLAGS_MAPPING_MASK": "DRF_SHIFTMASK(NVOS33_FLAGS_MAPPING)",
    "NVOS33_FLAGS_MAPPING_REFLECTED_ENCODED": "DRF_DEF(OS33,_FLAGS,_MAPPING,_REFLECTED)",
    "NVOS46_FLAGS_CACHE_SNOOP_ENABLE": (
        "(NVOS46_FLAGS_CACHE_SNOOP_ENABLE << DRF_SHIFT(NVOS46_FLAGS_CACHE_SNOOP))"
    ),
    "NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE": (
        "(NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << DRF_SHIFT(NVOS46_FLAGS_DMA_OFFSET_FIXED))"
    ),
    "NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES": (
        "(NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES << DRF_SHIFT(NVOS46_FLAGS_PAGE_KIND_OVERRIDE))"
    ),
    "NVOS46_FLAGS_PAGE_SIZE_4KB": (
        "(NVOS46_FLAGS_PAGE_SIZE_4KB << DRF_SHIFT(NVOS46_FLAGS_PAGE_SIZE))"
    ),
    "NV_CHANNELGPFIFO_NOTIFICATION_STATUS_IN_PROGRESS_bit": (
        "DRF_SHIFT(NV_CHANNELGPFIFO_NOTIFICATION_STATUS_IN_PROGRESS)"
    ),
    "NV_CTXSHARE_SUBCONTEXT_ASYNC": "NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC",
    "NV_CTXSHARE_SUBCONTEXT_SYNC": "NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_SYNC",
    "PERF_BOOST_ASYNC_FLAG": "DRF_DEF(2080,_CTRL_PERF_BOOST_FLAGS,_ASYNC,_YES)",
    "ioctl_card_info_64": "_IOWR('F', NV_ESC_CARD_INFO, nv_ioctl_card_info_t[64])",
    "ioctl_check_version": "_IOWR('F', NV_ESC_CHECK_VERSION_STR, nv_ioctl_rm_api_version_t)",
    "ioctl_register_fd": "_IOWR('F', NV_ESC_REGISTER_FD, nv_ioctl_register_fd_t)",
    "ioctl_rm_alloc": "_IOWR('F', NV_ESC_RM_ALLOC, NVOS21_PARAMETERS)",
    "ioctl_rm_control": "_IOWR('F', NV_ESC_RM_CONTROL, NVOS54_PARAMETERS)",
    "ioctl_rm_free": "_IOWR('F', NV_ESC_RM_FREE, NVOS00_PARAMETERS)",
    "ioctl_rm_map_memory": "_IOWR('F', NV_ESC_RM_MAP_MEMORY, nv_ioctl_nvos33_parameters_with_fd)",
    "ioctl_rm_map_memory_dma": "_IOWR('F', NV_ESC_RM_MAP_MEMORY_DMA, NVOS46_PARAMETERS)",
    "ioctl_rm_unmap_memory": "_IOWR('F', NV_ESC_RM_UNMAP_MEMORY, NVOS34_PARAMETERS)",
    "ioctl_rm_unmap_memory_dma": "_IOWR('F', NV_ESC_RM_UNMAP_MEMORY_DMA, NVOS47_PARAMETERS)",
}

# Struct members flattened into dotted paths, matching generate-compat.py.
FLATTEN_MEMBER_PATHS = {
    ("nv_ioctl_card_info_t", "pci_info"),
    ("nv_ioctl_nvos33_parameters_with_fd", "params"),
    ("NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS", "instanceMem"),
    ("NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS", "userdMem"),
    ("NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS", "ramfcMem"),
    ("NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS", "mthdbufMem"),
    ("NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS", "errorNotifierMem"),
    ("NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS", "eccErrorNotifierMem"),
    ("NvKmsKapiPrivSurfaceParams", "blockLinear"),
    ("NvKmsKapiPrivSurfaceParams", "blockLinear.log2GobsPerBlock"),
}

# Structs tracked only by total byte size (no named fields in the wire schema).
SIZE_ONLY_STRUCTS = {
    "NV_HOPPER_USERMODE_A_PARAMS": 2,
}

LayoutTuple = tuple[int, tuple[tuple[str, int, int], ...]]
ProfileData = tuple[dict[str, LayoutTuple], dict[str, int]]


def c_type_name(name: str) -> str:
    if name.startswith(("drm_", "NvKmsKapiPriv")):
        return f"struct {name}"
    return name


def header_block(ogkm: Path) -> str:
    resolved: list[str] = []
    for candidates in HEADER_ALTERNATIVES:
        found = None
        for candidate in candidates:
            if any((ogkm / inc / candidate).is_file() for inc in INCLUDE_DIRS):
                found = candidate
                break
        if found is None:
            raise SystemExit(
                f"none of {candidates} found under {ogkm}; check OGKM checkout"
            )
        resolved.append(found)
    includes = [*BASE_HEADERS, *resolved]
    return "\n".join(f"#include <{h}>" for h in includes) + "\n"


def compiler_cmd(bits: int, ogkm: Path) -> list[str]:
    cc = os.getenv("CC", "cc")
    cppflags = shlex.split(os.getenv("CPPFLAGS", ""))
    return [
        cc,
        f"-m{bits}",
        "-std=gnu11",
        *[f"-I{ogkm / inc}" for inc in INCLUDE_DIRS],
        *cppflags,
    ]


def parse_compat_data(
    path: Path = COMPAT_DATA_PATH,
) -> tuple[dict[str, ProfileData], dict[str, str], str]:
    """Parse rm/src/compat_data.rs into per-tag (shapes, constants) and profile IDs."""
    src = path.read_text()
    layouts: dict[str, tuple[str, int, tuple[tuple[str, int, int], ...]]] = {}
    for m in re.finditer(
        r'static (L\d+): Layout = Layout \{ name: "([^"]+)", size: (\d+), fields: &\[\n(.*?)\] \};',
        src,
        re.S,
    ):
        fields = tuple(
            (f, int(o), int(n))
            for f, o, n in re.findall(
                r'Field \{ name: "([^"]+)", offset: (\d+), len: (\d+) \}',
                m.group(4),
            )
        )
        layouts[m.group(1)] = (m.group(2), int(m.group(3)), fields)

    profiles: dict[str, ProfileData] = {}
    for m in re.finditer(
        r"static (P\d+): Profile = Profile \{ layouts: &\[\n(.*?)\], constants: &\[\n(.*?)\] \};",
        src,
        re.S,
    ):
        shapes: dict[str, LayoutTuple] = {}
        for name, lid in re.findall(r'\("([^"]+)", &(L\d+)\)', m.group(2)):
            lname, size, fields = layouts[lid]
            if lname != name:
                raise ValueError(f"{m.group(1)}: layout {lid} name {lname} != {name}")
            shapes[name] = (size, fields)
        consts = {
            name: int(val)
            for name, val in re.findall(r'\("([^"]+)", (\d+)\)', m.group(3))
        }
        profiles[m.group(1)] = (shapes, consts)

    vm = re.search(
        r"pub\(super\) static (?:MEASURED_)?VERSIONS: &\[\(&str, &Profile\)\] = &\[\n(.*?)\];",
        src,
        re.S,
    )
    if vm is None:
        raise ValueError(f"failed to locate MEASURED_VERSIONS/VERSIONS in {path}")
    versions: dict[str, ProfileData] = {}
    tag_to_pid: dict[str, str] = {}
    for tag, pid in re.findall(r'\("([^"]+)", &(P\d+)\)', vm.group(1)):
        versions[tag] = profiles[pid]
        tag_to_pid[tag] = pid

    cm = re.search(r"pub\(super\) static CANONICAL: &Profile = &(P\d+);", src)
    if cm is None:
        raise ValueError(f"failed to locate CANONICAL in {path}")
    return versions, tag_to_pid, cm.group(1)


def parse_probe_tsv(path: Path) -> ProfileData:
    """Parse a probe.tsv file using the same flattening rules as generate-compat.py."""
    sizes: dict[str, int] = {}
    fields: dict[str, list[tuple[str, int, int]]] = {}
    constants: dict[str, int] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        name, value = line.split("\t", 1)
        if value.startswith("MISSING"):
            continue
        if value.startswith("size="):
            sizes[name] = int(value.split()[0][5:])
            fields[name] = []
        elif value.startswith("off="):
            parent, field = name.split(".", 1)
            if parent in fields:
                parts = value.split()
                fields[parent].append((field, int(parts[0][4:]), int(parts[1][4:])))
        elif value.startswith("0x"):
            constants[name] = int(value, 16)
        else:
            raise ValueError(f"{path}: unexpected row {line!r}")

    nested: dict[str, str] = {
        "nv_ioctl_card_info_t.pci_info": "nv_pci_info_t",
        "nv_ioctl_nvos33_parameters_with_fd.params": "NVOS33_PARAMETERS",
    }
    for name, ff in fields.items():
        for field, _, _ in ff:
            if field == "grRouteInfo":
                nested[f"{name}.{field}"] = "NV2080_CTRL_GR_ROUTE_INFO"
            if name == "NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS" and field in (
                "instanceMem",
                "userdMem",
                "ramfcMem",
                "mthdbufMem",
                "errorNotifierMem",
                "eccErrorNotifierMem",
            ):
                nested[f"{name}.{field}"] = "NV_MEMORY_DESC_PARAMS"

    def flatten(struct_name: str) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        for fname, off, length in fields[struct_name]:
            child = nested.get(f"{struct_name}.{fname}")
            if child and child in fields:
                out.extend((f"{fname}.{cf}", off + co, cn) for cf, co, cn in flatten(child))
            else:
                out.append((fname, off, length))
        return out

    shapes = {name: (sizes[name], tuple(flatten(name))) for name in sizes}
    return shapes, constants


def discover_struct_fields_dwarf(ogkm: Path, struct_names: list[str]) -> dict[str, list[str]]:
    """Use DWARF4 info emitted by the C compiler to enumerate all real struct members."""
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        lines = [header_block(ogkm)]
        for i, name in enumerate(struct_names):
            lines.append(f"{c_type_name(name)} _probe_{i};")
        (work / "dwarf.c").write_text("\n".join(lines) + "\n")
        subprocess.run(
            [*compiler_cmd(64, ogkm), "-g", "-gdwarf-4", "-c", "dwarf.c", "-o", "dwarf.o"],
            cwd=work,
            check=True,
        )
        raw = subprocess.check_output(
            ["readelf", "--debug-dump=info", "--wide", str(work / "dwarf.o")],
            text=True,
        )

    dies: dict[int, dict[str, object]] = {}
    children: dict[int, list[int]] = {}
    stack: list[int] = []
    cur: dict[str, object] | None = None
    die_re = re.compile(r"^\s*<(\d+)><([0-9a-f]+)>:\s+Abbrev Number:\s+\d+\s+\((DW_TAG_\w+)\)")
    attr_re = re.compile(r"^\s*<[0-9a-f]+>\s+(DW_AT_\w+)\s*:\s*(.*)$")

    for line in raw.splitlines():
        m = die_re.match(line)
        if m:
            depth = int(m.group(1))
            off = int(m.group(2), 16)
            cur = {"tag": m.group(3), "attrs": {}}
            dies[off] = cur
            while len(stack) > depth:
                stack.pop()
            if stack:
                children.setdefault(stack[-1], []).append(off)
            stack.append(off)
            continue
        if cur is not None:
            m = attr_re.match(line)
            if m:
                attrs = cur["attrs"]
                assert isinstance(attrs, dict)
                attrs[m.group(1)] = m.group(2).strip()

    def die_name(d: dict[str, object]) -> str:
        attrs = d["attrs"]
        assert isinstance(attrs, dict)
        v = attrs.get("DW_AT_name", "")
        if not v:
            return ""
        if ":" in v:
            v = v.rsplit(":", 1)[-1].strip()
        if v.startswith("(string) "):
            v = v[len("(string) ") :].strip()
        return v

    def die_ref(d: dict[str, object]) -> int | None:
        attrs = d["attrs"]
        assert isinstance(attrs, dict)
        v = attrs.get("DW_AT_type", "")
        m = re.search(r"<0x([0-9a-f]+)>", v)
        return int(m.group(1), 16) if m else None

    def resolve_type(off: int | None) -> int | None:
        while off is not None and off in dies:
            tag = dies[off]["tag"]
            if tag in ("DW_TAG_typedef", "DW_TAG_const_type", "DW_TAG_volatile_type"):
                off = die_ref(dies[off])
            else:
                break
        return off

    var_types: dict[int, int] = {}
    for off, d in dies.items():
        if d["tag"] == "DW_TAG_variable":
            nm = die_name(d)
            if nm.startswith("_probe_"):
                resolved = resolve_type(die_ref(d))
                if resolved is not None:
                    var_types[int(nm.split("_")[-1])] = resolved

    def walk_struct(root_name: str, toff: int, prefix: str = "") -> list[str]:
        d = dies[toff]
        if d["tag"] != "DW_TAG_structure_type":
            raise SystemExit(f"{root_name}: expected struct type in DWARF, got {d['tag']}")
        out: list[str] = []
        for c in children.get(toff, []):
            cd = dies[c]
            if cd["tag"] != "DW_TAG_member":
                continue
            member_name = die_name(cd)
            if not member_name:
                raise SystemExit(
                    f"{root_name}: unnamed member (anonymous struct/union) encountered; "
                    "update driver-profile.py explicitly before trusting this layout"
                )
            if member_name.startswith("__pad"):
                continue
            full_path = f"{prefix}.{member_name}" if prefix else member_name
            member_type = resolve_type(die_ref(cd))
            should_flatten = (
                member_name == "grRouteInfo"
                or (root_name, full_path) in FLATTEN_MEMBER_PATHS
            )
            if should_flatten:
                if member_type is None:
                    raise SystemExit(f"{root_name}.{full_path}: unresolved nested struct type")
                out.extend(walk_struct(root_name, member_type, full_path))
            else:
                out.append(full_path)
        return out

    discovered: dict[str, list[str]] = {}
    for i, name in enumerate(struct_names):
        if i not in var_types:
            raise SystemExit(f"{name}: missing from compiled DWARF info")
        if name in SIZE_ONLY_STRUCTS:
            discovered[name] = []
        else:
            discovered[name] = walk_struct(name, var_types[i])
    return discovered


def measure_expressions(
    ogkm: Path, rows: list[tuple[str, str]]
) -> tuple[list[int], list[int]]:
    """Compile and dump .measure values for both -m32 and -m64."""
    headers = header_block(ogkm)
    program = (
        headers
        + 'const unsigned long long values[] __attribute__((section(".measure"))) = {\n'
        + ",\n".join(expr for _, expr in rows)
        + "\n};\n"
    )
    results: dict[int, list[int]] = {}
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        (work / "measure.c").write_text(program)
        for bits in (32, 64):
            obj = work / f"measure-m{bits}.o"
            val_file = work / f"values-m{bits}.bin"
            subprocess.run(
                [*compiler_cmd(bits, ogkm), "-c", "measure.c", "-o", str(obj)],
                cwd=work,
                check=True,
            )
            subprocess.run(
                ["objcopy", f"--dump-section=.measure={val_file}", str(obj)],
                cwd=work,
                check=True,
            )
            data = val_file.read_bytes()
            expected_bytes = len(rows) * 8
            if len(data) != expected_bytes:
                raise SystemExit(
                    f"m{bits}: .measure size {len(data)} != expected {expected_bytes}"
                )
            results[bits] = list(struct.unpack(f"<{len(rows)}Q", data))
    return results[32], results[64]


def probe_ogkm(
    ogkm: Path, struct_names: list[str], constant_names: list[str]
) -> tuple[ProfileData, str]:
    """Run DWARF discovery + m32/m64 compiler measurement and render probe.tsv."""
    discovered = discover_struct_fields_dwarf(ogkm, struct_names)

    rows: list[tuple[str, str]] = []
    struct_row_meta: list[tuple[str, list[str]]] = []
    for name in sorted(struct_names):
        typ = c_type_name(name)
        fields = discovered[name]
        struct_row_meta.append((name, fields))
        rows.append((name, f"sizeof({typ})"))
        for field in fields:
            rows.append((f"{name}.{field}.offset", f"offsetof({typ}, {field})"))
            rows.append((f"{name}.{field}.len", f"sizeof((({typ} *)0)->{field})"))

    sorted_consts = sorted(constant_names)
    for cname in sorted_consts:
        expr = CONSTANT_EXPRESSIONS.get(cname, cname)
        rows.append((cname, f"(unsigned long long)({expr})"))

    vals32, vals64 = measure_expressions(ogkm, rows)
    mismatches = [
        (rows[i][0], vals32[i], vals64[i])
        for i in range(len(rows))
        if vals32[i] != vals64[i]
    ]
    if mismatches:
        lines = [f"  {name}: m32={v32} ({v32:#x}) != m64={v64} ({v64:#x})" for name, v32, v64 in mismatches]
        raise SystemExit("m32/m64 ABI mismatch detected:\n" + "\n".join(lines))

    idx = 0
    shapes: dict[str, LayoutTuple] = {}
    tsv_lines: list[str] = []
    for name, fields in struct_row_meta:
        size = vals64[idx]
        idx += 1
        if name in SIZE_ONLY_STRUCTS and size != SIZE_ONLY_STRUCTS[name]:
            raise SystemExit(
                f"{name}: size changed from {SIZE_ONLY_STRUCTS[name]} to {size}; "
                "inspect fields before adding this profile"
            )
        tsv_lines.append(f"{name}\tsize={size}")
        field_tuples: list[tuple[str, int, int]] = []
        prev_end = 0
        for field in fields:
            off = vals64[idx]
            length = vals64[idx + 1]
            idx += 2
            if off + length > size:
                raise SystemExit(
                    f"{name}.{field}: off={off} + len={length} exceeds sizeof={size}"
                )
            if off < prev_end:
                raise SystemExit(
                    f"{name}.{field}: off={off} overlaps previous field end {prev_end}"
                )
            prev_end = off + length
            field_tuples.append((field, off, length))
            tsv_lines.append(f"{name}.{field}\toff={off} len={length}")
        shapes[name] = (size, tuple(field_tuples))

    consts: dict[str, int] = {}
    for cname in sorted_consts:
        val = vals64[idx]
        idx += 1
        consts[cname] = val
        tsv_lines.append(f"{cname}\t0x{val:x}")

    assert idx == len(rows)
    return (shapes, consts), "\n".join(tsv_lines) + "\n"


def check_ogkm_clean_at(ogkm: Path, tag: str | None, expected_commit: str | None, checkout: bool) -> str:
    """Verify OGKM repo cleanliness and tag/commit identity; return commit SHA."""
    if not (ogkm / ".git").exists():
        raise SystemExit(f"{ogkm}: not a git repository")
    status = subprocess.check_output(
        ["git", "-C", str(ogkm), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if status:
        raise SystemExit(f"{ogkm}: working tree is dirty:\n{status}")

    if checkout:
        target = expected_commit if expected_commit else tag
        if not target:
            raise SystemExit("--checkout requires a tag or commit")
        subprocess.run(
            ["git", "-C", str(ogkm), "checkout", "--quiet", "--detach", target],
            check=True,
        )

    head = subprocess.check_output(
        ["git", "-C", str(ogkm), "rev-parse", "HEAD"], text=True
    ).strip()

    if expected_commit is not None and head != expected_commit:
        raise SystemExit(
            f"{ogkm}: HEAD is {head}, expected pinned commit {expected_commit} "
            "(pass --checkout to switch automatically)"
        )
    if tag is not None:
        tag_commit = subprocess.check_output(
            ["git", "-C", str(ogkm), "rev-parse", f"refs/tags/{tag}^{{commit}}"],
            text=True,
        ).strip()
        if head != tag_commit:
            raise SystemExit(
                f"{ogkm}: HEAD is {head}, but tag {tag} resolves to {tag_commit} "
                "(check out the exact tag or pass --checkout)"
            )
    return head


def format_profile_diff(
    label: str,
    target: ProfileData,
    reference_label: str,
    reference: ProfileData,
    existing_versions: dict[str, ProfileData],
    tag_to_pid: dict[str, str],
) -> list[str]:
    """Return human-readable lines describing how target compares to existing profiles."""
    lines: list[str] = []
    matching_pids: dict[str, list[str]] = {}
    for tag, data in existing_versions.items():
        if data == target:
            pid = tag_to_pid.get(tag, "?")
            matching_pids.setdefault(pid, []).append(tag)

    if matching_pids:
        for pid, tags in sorted(matching_pids.items()):
            tags_sorted = sorted(tags)
            sample = ", ".join(tags_sorted[:4])
            if len(tags_sorted) > 4:
                sample += f", ... ({len(tags_sorted)} total)"
            lines.append(f"{label}: matches existing profile {pid} (shared by {sample})")
    else:
        lines.append(f"{label}: NEW profile (does not match any existing P0..P{len(set(tag_to_pid.values())) - 1})")

    t_shapes, t_consts = target
    r_shapes, r_consts = reference

    shape_diffs: list[str] = []
    for name in sorted(set(t_shapes) | set(r_shapes)):
        if name not in r_shapes:
            size, ff = t_shapes[name]
            shape_diffs.append(f"  + struct {name}: size={size}, {len(ff)} fields")
            continue
        if name not in t_shapes:
            shape_diffs.append(f"  - struct {name}: removed")
            continue
        tsize, tff = t_shapes[name]
        rsize, rff = r_shapes[name]
        if (tsize, tff) == (rsize, rff):
            continue
        shape_diffs.append(f"  ~ struct {name}: size {rsize} -> {tsize}")
        rmap = {f: (o, n) for f, o, n in rff}
        tmap = {f: (o, n) for f, o, n in tff}
        for f, o, n in tff:
            if f not in rmap:
                shape_diffs.append(f"      + {f} @ off={o} len={n}")
            elif rmap[f] != (o, n):
                ro, rn = rmap[f]
                shape_diffs.append(f"      ~ {f}: off={ro} len={rn} -> off={o} len={n}")
        for f, ro, rn in rff:
            if f not in tmap:
                shape_diffs.append(f"      - {f} (was off={ro} len={rn})")

    const_diffs: list[str] = []
    for name in sorted(set(t_consts) | set(r_consts)):
        if name not in r_consts:
            const_diffs.append(f"  + const {name} = {t_consts[name]:#x}")
        elif name not in t_consts:
            const_diffs.append(f"  - const {name} (was {r_consts[name]:#x})")
        elif t_consts[name] != r_consts[name]:
            const_diffs.append(
                f"  ~ const {name}: {r_consts[name]:#x} -> {t_consts[name]:#x}"
            )

    if not shape_diffs and not const_diffs:
        lines.append(f"  diff vs {reference_label}: identical (0 layout changes, 0 constant changes)")
    else:
        lines.append(
            f"  diff vs {reference_label}: "
            f"{len(shape_diffs)} layout line(s), {len(const_diffs)} constant line(s):"
        )
        lines.extend(shape_diffs)
        lines.extend(const_diffs)
    return lines


def load_checked_in_profiles() -> dict[str, tuple[ProfileData, Path, Path, dict[str, object]]]:
    """Load and hash-verify every rm/tools/profiles/<tag>/{probe.tsv,meta.json}."""
    out: dict[str, tuple[ProfileData, Path, Path, dict[str, object]]] = {}
    if not PROFILES_DIR.is_dir():
        return out
    for tsv_path in sorted(PROFILES_DIR.glob("*/probe.tsv")):
        tag = tsv_path.parent.name
        meta_path = tsv_path.parent / "meta.json"
        if not meta_path.is_file():
            raise SystemExit(f"{tsv_path}: missing companion {meta_path}")
        meta = json.loads(meta_path.read_text())
        if meta.get("tag") != tag:
            raise SystemExit(f"{meta_path}: tag {meta.get('tag')!r} != directory name {tag!r}")
        raw = tsv_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if meta.get("probe_tsv_sha256") != digest:
            raise SystemExit(
                f"{meta_path}: probe_tsv_sha256 mismatch "
                f"(recorded {meta.get('probe_tsv_sha256')}, actual {digest})"
            )
        parsed = parse_probe_tsv(tsv_path)
        out[tag] = (parsed, tsv_path, meta_path, meta)
    return out


def major_of(tag: str) -> int:
    return int(tag.split(".", 1)[0])


def build_branch_tables(
    tags: list[tuple[str, int]],
) -> tuple[list[tuple[int, int]], list[tuple[str, int]], int]:
    """Derive major-branch map, per-version exception overrides, and max major."""
    by_major: dict[int, list[tuple[str, int]]] = {}
    for tag, pid in tags:
        major = major_of(tag)
        if major < MIN_SUPPORTED_MAJOR:
            continue
        by_major.setdefault(major, []).append((tag, pid))
    major_branches: list[tuple[int, int]] = []
    overrides: list[tuple[str, int]] = []
    for major in sorted(by_major):
        entries = sorted(by_major[major], key=lambda kv: version_sort_key(kv[0]))
        counts: dict[int, int] = {}
        latest_key: dict[int, tuple[int, ...]] = {}
        for tag, pid in entries:
            counts[pid] = counts.get(pid, 0) + 1
            latest_key[pid] = version_sort_key(tag)
        branch_pid = max(counts, key=lambda pid: (counts[pid], latest_key[pid]))
        major_branches.append((major, branch_pid))
        for tag, pid in entries:
            if pid != branch_pid:
                overrides.append((tag, pid))
    if not major_branches:
        raise SystemExit(f"no driver profiles found with major >= {MIN_SUPPORTED_MAJOR}")
    max_major = major_branches[-1][0]
    return major_branches, overrides, max_major


def historical_tags_from_provenance(prov: dict[str, object]) -> tuple[set[str], list[dict[str, str]]]:
    """Return supported (>= MIN_SUPPORTED_MAJOR) historical archive tags and source rows."""
    sources = prov.get("sources", [])
    assert isinstance(sources, list)
    archive_sources: list[dict[str, str]] = []
    archive_tags: set[str] = set()
    tag_re = re.compile(
        r"^build/(?:nv-km-archive/analysis/probe|rm-abi-stability/ranges/probe|rm-abi-stability/[^/]+)/([^/]+)/"
    )
    for entry in sources:
        path = entry["path"]
        if path.startswith("rm/tools/profiles/"):
            continue
        m = tag_re.match(path)
        if m:
            tag = m.group(1)
            if major_of(tag) < MIN_SUPPORTED_MAJOR:
                continue
            archive_tags.add(tag)
        archive_sources.append(entry)
    return archive_tags, archive_sources


def render_compat_files(
    versions: dict[str, ProfileData],
    provenance_sources: list[dict[str, str]],
    authority: str,
) -> tuple[str, str, dict[str, str], int, int]:
    """Generate compat_data.rs and compat-provenance.json identically to generate-compat.py."""
    supported = {
        tag: data for tag, data in versions.items() if major_of(tag) >= MIN_SUPPORTED_MAJOR
    }
    all_shapes: list[tuple[str, int, tuple[tuple[str, int, int], ...]]] = []
    shape_ids: dict[tuple[str, int, tuple[tuple[str, int, int], ...]], int] = {}
    profiles: list[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]] = []
    profile_ids: dict[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]], int
    ] = {}
    tags: list[tuple[str, int]] = []

    for tag, (shapes, consts) in sorted(supported.items(), key=lambda kv: version_sort_key(kv[0])):
        entries: list[tuple[str, int]] = []
        for name, (size, ff) in sorted(shapes.items()):
            key = (name, size, ff)
            if key not in shape_ids:
                shape_ids[key] = len(all_shapes)
                all_shapes.append(key)
            entries.append((name, shape_ids[key]))
        profile = (tuple(entries), tuple(sorted(consts.items())))
        if profile not in profile_ids:
            profile_ids[profile] = len(profiles)
            profiles.append(profile)
        tags.append((tag, profile_ids[profile]))

    major_branches, overrides, max_major = build_branch_tables(tags)
    latest_pid = dict(major_branches)[max_major]

    def q(x: str) -> str:
        return json.dumps(x)

    lines = [
        "// SPDX-License-Identifier: MIT",
        "// Generated by rm/tools/driver-profile.py and rm/tools/generate-compat.py.",
        "// m32 and m64 sizes/field offsets/constants cross-checked for every input.",
        "use super::{Field, Layout, Profile};",
    ]
    for i, (name, size, ff) in enumerate(all_shapes):
        lines.append(f"static L{i}: Layout = Layout {{ name: {q(name)}, size: {size}, fields: &[")
        lines.extend(
            f"Field {{ name: {q(f)}, offset: {o}, len: {n} }}," for f, o, n in ff
        )
        lines.append("] };")
    for i, (entries, cc) in enumerate(profiles):
        lines.append(f"static P{i}: Profile = Profile {{ layouts: &[")
        lines.extend(f"({q(n)}, &L{s})," for n, s in entries)
        lines.append("], constants: &[")
        lines.extend(f"({q(n)}, {v})," for n, v in cc)
        lines.append("] };")
    lines.append(f"pub(super) const MIN_SUPPORTED_MAJOR: u32 = {MIN_SUPPORTED_MAJOR};")
    lines.append(f"pub(super) const MAX_KNOWN_MAJOR: u32 = {max_major};")
    lines.append("pub(super) static MAJOR_BRANCHES: &[(u32, &Profile)] = &[")
    lines.extend(f"({major}, &P{pid})," for major, pid in major_branches)
    lines.append("];")
    lines.append("pub(super) static OVERRIDES: &[(&str, &Profile)] = &[")
    lines.extend(f"({q(tag)}, &P{pid})," for tag, pid in overrides)
    lines.append("];")
    tag_map = dict(tags)
    lines.append(f"pub(super) static CANONICAL: &Profile = &P{tag_map[CANONICAL_TAG]};")
    lines.append(f"pub(super) static LATEST: &Profile = &P{latest_pid};")
    lines.append('#[cfg(any(test, feature = "diagnostics"))]')
    lines.append("pub(super) static MEASURED_VERSIONS: &[(&str, &Profile)] = &[")
    lines.extend(f"({q(t)}, &P{i})," for t, i in tags)
    lines.append("];")
    compat_rs = "\n".join(lines) + "\n"

    provenance_json = (
        json.dumps(
            {
                "sources": provenance_sources,
                "exact_tags": len(tags),
                "major_branches": len(major_branches),
                "overrides": len(overrides),
                "profiles": len(profiles),
                "layouts": len(all_shapes),
                "authority": authority,
            },
            indent=1,
        )
        + "\n"
    )
    tag_to_pid = {t: f"P{i}" for t, i in tags}
    return compat_rs, provenance_json, tag_to_pid, len(profiles), len(all_shapes)


def cmd_probe(args: argparse.Namespace) -> int:
    ogkm = args.ogkm.resolve()
    tag = args.tag
    commit = check_ogkm_clean_at(ogkm, tag=tag, expected_commit=None, checkout=args.checkout)

    existing_versions, tag_to_pid, _ = parse_compat_data()
    canonical = existing_versions[CANONICAL_TAG]
    struct_names = sorted(canonical[0].keys())
    constant_names = sorted(canonical[1].keys())

    measured, tsv_text = probe_ogkm(ogkm, struct_names, constant_names)
    digest = hashlib.sha256(tsv_text.encode()).hexdigest()

    out_dir = PROFILES_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "probe.tsv"
    meta_path = out_dir / "meta.json"
    tsv_path.write_text(tsv_text)
    meta = {
        "tag": tag,
        "ogkm_commit": commit,
        "probe_tsv_sha256": digest,
        "abicheck": "m32==m64",
        "structs": len(measured[0]),
        "constants": len(measured[1]),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"Wrote {tsv_path.relative_to(ROOT)} and {meta_path.relative_to(ROOT)} "
        f"(commit {commit[:12]}, {len(measured[0])} structs, {len(measured[1])} constants, m32==m64)"
    )
    for line in format_profile_diff(
        tag, measured, f"canonical ({CANONICAL_TAG})", canonical, existing_versions, tag_to_pid
    ):
        print(line)
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    existing_versions, old_tag_to_pid, _ = parse_compat_data()
    prov = json.loads(PROVENANCE_PATH.read_text())
    archive_tags, archive_sources = historical_tags_from_provenance(prov)

    versions: dict[str, ProfileData] = {}
    for tag in sorted(archive_tags):
        if tag not in existing_versions:
            raise SystemExit(
                f"provenance lists historical archive tag {tag}, missing from {COMPAT_DATA_PATH}"
            )
        versions[tag] = existing_versions[tag]

    checked_in = load_checked_in_profiles()
    profile_sources: list[dict[str, str]] = []
    for tag, (data, tsv_path, meta_path, _meta) in sorted(checked_in.items()):
        if tag in versions and versions[tag] != data:
            raise SystemExit(
                f"{tag}: checked-in profile conflicts with historical archive entry"
            )
        versions[tag] = data
        profile_sources.append(
            {
                "path": str(tsv_path.relative_to(ROOT)),
                "sha256": hashlib.sha256(tsv_path.read_bytes()).hexdigest(),
            }
        )
        profile_sources.append(
            {
                "path": str(meta_path.relative_to(ROOT)),
                "sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            }
        )

    authority = prov["authority"]
    assert isinstance(authority, str)
    compat_rs, provenance_json, new_tag_to_pid, num_profiles, num_layouts = render_compat_files(
        versions,
        archive_sources + profile_sources,
        authority,
    )

    if args.check:
        ok = True
        if COMPAT_DATA_PATH.read_text() != compat_rs:
            print(
                f"OUT OF SYNC: {COMPAT_DATA_PATH.relative_to(ROOT)} does not match "
                "rm/tools/profiles/*; run `rm/tools/driver-profile.py apply`",
                file=sys.stderr,
            )
            ok = False
        if PROVENANCE_PATH.read_text() != provenance_json:
            print(
                f"OUT OF SYNC: {PROVENANCE_PATH.relative_to(ROOT)} does not match "
                "rm/tools/profiles/*; run `rm/tools/driver-profile.py apply`",
                file=sys.stderr,
            )
            ok = False
        if not ok:
            return 1
        print(
            f"OK: {len(versions)} exact tags, {num_profiles} profiles, {num_layouts} layouts "
            f"({len(checked_in)} checked-in profile(s)) are in sync"
        )
        return 0

    COMPAT_DATA_PATH.write_text(compat_rs)
    PROVENANCE_PATH.write_text(provenance_json)
    print(
        f"Updated {COMPAT_DATA_PATH.relative_to(ROOT)} and {PROVENANCE_PATH.relative_to(ROOT)}: "
        f"{len(versions)} exact tags, {num_profiles} profiles, {num_layouts} layouts "
        f"({len(checked_in)} checked-in profile(s))"
    )
    canonical = versions[CANONICAL_TAG]
    historical_only = {t: versions[t] for t in archive_tags}
    historical_pids = {t: old_tag_to_pid[t] for t in archive_tags if t in old_tag_to_pid}
    for tag, (data, _, _, _) in sorted(checked_in.items()):
        pid = new_tag_to_pid[tag]
        print(f"\n[{tag} -> {pid}]")
        for line in format_profile_diff(
            tag, data, f"canonical ({CANONICAL_TAG})", canonical, historical_only, historical_pids
        ):
            print(line)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    ogkm = args.ogkm.resolve()
    checked_in = load_checked_in_profiles()
    if not checked_in:
        print("No checked-in profiles found under rm/tools/profiles/")
        return 0

    if args.all:
        selected = sorted(checked_in.keys())
    elif args.tag:
        if args.tag not in checked_in:
            raise SystemExit(
                f"no checked-in profile for {args.tag} under {PROFILES_DIR}"
            )
        selected = [args.tag]
    else:
        raise SystemExit("specify --tag <version> or --all")

    existing_versions, _, _ = parse_compat_data()
    canonical = existing_versions[CANONICAL_TAG]
    struct_names = sorted(canonical[0].keys())
    constant_names = sorted(canonical[1].keys())

    for tag in selected:
        recorded, tsv_path, _meta_path, meta = checked_in[tag]
        commit = str(meta["ogkm_commit"])
        check_ogkm_clean_at(ogkm, tag=tag, expected_commit=commit, checkout=args.checkout)

        measured, measured_tsv = probe_ogkm(ogkm, struct_names, constant_names)
        if measured != recorded or measured_tsv != tsv_path.read_text():
            raise SystemExit(
                f"VERIFY FAILED for {tag} (commit {commit}): "
                "re-measured m32/m64 probe differs from recorded probe.tsv"
            )
        print(
            f"PASS {tag} (commit {commit[:12]}): "
            f"{len(measured[0])} structs, {len(measured[1])} constants verified (m32 == m64)"
        )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    existing_versions, tag_to_pid, _ = parse_compat_data()
    ref_tag = args.against
    if ref_tag not in existing_versions:
        raise SystemExit(f"reference tag {ref_tag!r} not found in {COMPAT_DATA_PATH}")
    reference = existing_versions[ref_tag]

    checked_in = load_checked_in_profiles()
    tag = args.tag
    if tag in checked_in:
        target = checked_in[tag][0]
    elif tag in existing_versions:
        target = existing_versions[tag]
    else:
        raise SystemExit(
            f"tag {tag!r} not found in {PROFILES_DIR} or {COMPAT_DATA_PATH}"
        )

    other_versions = {k: v for k, v in existing_versions.items() if k != tag}
    for line in format_profile_diff(
        tag, target, f"{ref_tag} ({tag_to_pid[ref_tag]})", reference, other_versions, tag_to_pid
    ):
        print(line)
    return 0


def version_sort_key(tag: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in tag.split("."):
        if piece.isdigit():
            parts.append(int(piece))
        else:
            return (0,)
    return tuple(parts)


def encode_external_profiles(
    versions: dict[str, ProfileData],
    min_major: int = MIN_SUPPORTED_MAJOR,
    extra_branches: dict[int, ProfileData] | None = None,
    extra_overrides: dict[str, ProfileData] | None = None,
) -> bytes:
    """Serialize profiles, major branches, and overrides into compact NVRMPROF v1 bytes."""
    supported = {
        tag: data for tag, data in versions.items() if major_of(tag) >= min_major
    }
    raw_profiles: list[ProfileData] = []
    profile_ids: dict[tuple[tuple[tuple[str, LayoutTuple], ...], tuple[tuple[str, int], ...]], int] = {}
    tags: list[tuple[str, int]] = []

    def intern_profile(data: ProfileData) -> int:
        shapes, consts = data
        key = (tuple(sorted(shapes.items())), tuple(sorted(consts.items())))
        if key not in profile_ids:
            profile_ids[key] = len(raw_profiles)
            raw_profiles.append((dict(sorted(shapes.items())), dict(sorted(consts.items()))))
        return profile_ids[key]

    for tag, data in sorted(supported.items(), key=lambda kv: version_sort_key(kv[0])):
        tags.append((tag, intern_profile(data)))

    major_branches, overrides, _ = build_branch_tables(tags)
    branch_map = dict(major_branches)
    override_map = dict(overrides)
    if extra_branches:
        for major, data in sorted(extra_branches.items()):
            branch_map[major] = intern_profile(data)
    if extra_overrides:
        for ver, data in sorted(extra_overrides.items(), key=lambda kv: version_sort_key(kv[0])):
            override_map[ver] = intern_profile(data)

    # Keep only profiles referenced by at least one branch or override.
    used_old = sorted(set(branch_map.values()) | set(override_map.values()))
    remap = {old: new for new, old in enumerate(used_old)}
    profiles = [raw_profiles[old] for old in used_old]
    final_branches = [(m, remap[p]) for m, p in sorted(branch_map.items())]
    final_overrides = [
        (v, remap[p])
        for v, p in sorted(override_map.items(), key=lambda kv: version_sort_key(kv[0]))
    ]

    # Build deduplicated string table, layout table, and constant pool.
    strings: list[str] = []
    str_ids: dict[str, int] = {}

    def intern_str(s: str) -> int:
        if s not in str_ids:
            encoded = s.encode("utf-8")
            if not encoded or len(encoded) > 255 or b"\x00" in encoded:
                raise SystemExit(f"invalid string for NVRMPROF: {s!r}")
            str_ids[s] = len(strings)
            strings.append(s)
        return str_ids[s]

    layouts: list[tuple[str, int, tuple[tuple[str, int, int], ...]]] = []
    layout_ids: dict[tuple[str, int, tuple[tuple[str, int, int], ...]], int] = {}

    def intern_layout(name: str, shape: LayoutTuple) -> int:
        size, fields = shape
        key = (name, size, fields)
        if key not in layout_ids:
            intern_str(name)
            for fname, _, _ in fields:
                intern_str(fname)
            layout_ids[key] = len(layouts)
            layouts.append(key)
        return layout_ids[key]

    const_pool: list[tuple[str, int]] = []
    const_ids: dict[tuple[str, int], int] = {}

    def intern_const(name: str, val: int) -> int:
        key = (name, val)
        if key not in const_ids:
            intern_str(name)
            const_ids[key] = len(const_pool)
            const_pool.append(key)
        return const_ids[key]

    profile_layout_maps: list[dict[str, int]] = []
    profile_const_maps: list[dict[str, int]] = []
    for shapes, consts in profiles:
        lm = {name: intern_layout(name, shape) for name, shape in sorted(shapes.items())}
        cm = {name: intern_const(name, val) for name, val in sorted(consts.items())}
        profile_layout_maps.append(lm)
        profile_const_maps.append(cm)
    for ver, _ in final_overrides:
        intern_str(ver)

    buf = bytearray()
    # 1. String table.
    buf.extend(struct.pack("<H", len(strings)))
    for s in strings:
        raw = s.encode("utf-8")
        buf.append(len(raw))
        buf.extend(raw)

    # 2. Layouts table.
    buf.extend(struct.pack("<H", len(layouts)))
    for name, size, fields in layouts:
        buf.extend(struct.pack("<HIH", str_ids[name], size, len(fields)))
        for fname, off, flen in fields:
            buf.extend(struct.pack("<HHH", str_ids[fname], off, flen))

    # 3. Constants pool.
    buf.extend(struct.pack("<H", len(const_pool)))
    for cname, cval in const_pool:
        buf.extend(struct.pack("<HQ", str_ids[cname], cval))

    # 4. Profiles table with greedy best earlier base profile for compact deltas.
    buf.extend(struct.pack("<H", len(profiles)))
    for i in range(len(profiles)):
        lm = profile_layout_maps[i]
        cm = profile_const_maps[i]
        best_base = STANDALONE_BASE_PROFILE
        best_rem_l: list[int] = []
        best_add_l = [lm[k] for k in sorted(lm)]
        best_rem_c: list[int] = []
        best_add_c = [cm[k] for k in sorted(cm)]
        best_cost = len(best_add_l) + len(best_add_c)

        for prev in range(i):
            plm = profile_layout_maps[prev]
            pcm = profile_const_maps[prev]
            rem_l = [str_ids[k] for k in sorted(plm) if k not in lm]
            add_l = [lm[k] for k in sorted(lm) if plm.get(k) != lm[k]]
            rem_c = [str_ids[k] for k in sorted(pcm) if k not in cm]
            add_c = [cm[k] for k in sorted(cm) if pcm.get(k) != cm[k]]
            cost = len(rem_l) + len(add_l) + len(rem_c) + len(add_c)
            if cost < best_cost:
                best_cost = cost
                best_base = prev
                best_rem_l, best_add_l = rem_l, add_l
                best_rem_c, best_add_c = rem_c, add_c

        buf.extend(
            struct.pack(
                "<HHHHH",
                best_base,
                len(best_rem_l),
                len(best_add_l),
                len(best_rem_c),
                len(best_add_c),
            )
        )
        for item in (*best_rem_l, *best_add_l, *best_rem_c, *best_add_c):
            buf.extend(struct.pack("<H", item))

    # 5. Major branches table.
    buf.extend(struct.pack("<H", len(final_branches)))
    for major, pid in final_branches:
        buf.extend(struct.pack("<IH", major, pid))

    # 6. Overrides table.
    buf.extend(struct.pack("<H", len(final_overrides)))
    for ver, pid in final_overrides:
        buf.extend(struct.pack("<HH", str_ids[ver], pid))

    payload = bytes(buf)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        EXTERNAL_HEADER_FMT,
        EXTERNAL_MAGIC,
        EXTERNAL_FORMAT_VERSION,
        0,
        len(payload),
        crc,
        min_major,
    )
    return header + payload


def decode_external_profiles(
    blob: bytes,
) -> tuple[int, dict[int, ProfileData], dict[str, ProfileData], int, int]:
    """Parse and strictly validate a binary NVRMPROF v1 profile blob."""
    if len(blob) < EXTERNAL_HEADER_LEN:
        raise ValueError(f"file too small ({len(blob)} B < {EXTERNAL_HEADER_LEN} B header)")
    magic, version, flags, payload_len, expected_crc, min_major = struct.unpack(
        EXTERNAL_HEADER_FMT, blob[:EXTERNAL_HEADER_LEN]
    )
    if magic != EXTERNAL_MAGIC:
        raise ValueError(f"invalid magic {magic!r}")
    if version != EXTERNAL_FORMAT_VERSION:
        raise ValueError(f"unsupported format version {version}")
    if flags != 0:
        raise ValueError(f"unsupported non-zero flags {flags:#x}")
    if min_major < MIN_SUPPORTED_MAJOR:
        raise ValueError(f"min_supported_major {min_major} < {MIN_SUPPORTED_MAJOR}")
    payload = blob[EXTERNAL_HEADER_LEN:]
    if len(payload) != payload_len:
        raise ValueError(f"payload length {len(payload)} != header {payload_len}")
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"CRC32 mismatch: header {expected_crc:#010x} != computed {actual_crc:#010x}")

    pos = 0

    def take(fmt: str) -> tuple[int, ...]:
        nonlocal pos
        sz = struct.calcsize(fmt)
        if pos + sz > len(payload):
            raise ValueError(f"truncated payload at offset {pos}")
        vals = struct.unpack_from(fmt, payload, pos)
        pos += sz
        return vals

    (string_count,) = take("<H")
    strings: list[str] = []
    for _ in range(string_count):
        (slen,) = take("<B")
        if slen == 0 or pos + slen > len(payload):
            raise ValueError("invalid or truncated string entry")
        raw = payload[pos : pos + slen]
        pos += slen
        if b"\x00" in raw:
            raise ValueError("NUL byte in string table")
        strings.append(raw.decode("utf-8"))

    (layout_count,) = take("<H")
    layouts: list[tuple[str, LayoutTuple]] = []
    for _ in range(layout_count):
        name_id, size, field_count = take("<HIH")
        name = strings[name_id]
        ff: list[tuple[str, int, int]] = []
        for _ in range(field_count):
            fid, off, flen = take("<HHH")
            if off + flen > size:
                raise ValueError(f"layout {name}.{strings[fid]} exceeds size {size}")
            ff.append((strings[fid], off, flen))
        layouts.append((name, (size, tuple(ff))))

    (const_count,) = take("<H")
    const_pool: list[tuple[str, int]] = []
    for _ in range(const_count):
        cid, val = take("<HQ")
        const_pool.append((strings[cid], val))

    (profile_count,) = take("<H")
    if profile_count == 0:
        raise ValueError("profile_count must be >= 1")
    profiles: list[ProfileData] = []
    for i in range(profile_count):
        base, rem_l, add_l, rem_c, add_c = take("<HHHHH")
        if base == STANDALONE_BASE_PROFILE:
            if rem_l or rem_c:
                raise ValueError(f"standalone profile {i} has removals")
            shapes: dict[str, LayoutTuple] = {}
            consts: dict[str, int] = {}
        else:
            if base >= i:
                raise ValueError(f"profile {i} base {base} >= {i}")
            shapes = dict(profiles[base][0])
            consts = dict(profiles[base][1])
        for _ in range(rem_l):
            (sid,) = take("<H")
            shapes.pop(strings[sid], None)
        for _ in range(add_l):
            (lid,) = take("<H")
            lname, lshape = layouts[lid]
            shapes[lname] = lshape
        for _ in range(rem_c):
            (sid,) = take("<H")
            consts.pop(strings[sid], None)
        for _ in range(add_c):
            (cid,) = take("<H")
            cname, cval = const_pool[cid]
            consts[cname] = cval
        profiles.append((shapes, consts))

    (branch_count,) = take("<H")
    branches: dict[int, ProfileData] = {}
    prev_major = -1
    for _ in range(branch_count):
        major, pid = take("<IH")
        if major < min_major or major <= prev_major:
            raise ValueError(f"invalid or unsorted major branch {major}")
        prev_major = major
        branches[major] = profiles[pid]

    (override_count,) = take("<H")
    overrides: dict[str, ProfileData] = {}
    for _ in range(override_count):
        vid, pid = take("<HH")
        ver = strings[vid]
        if ver in overrides:
            raise ValueError(f"duplicate override {ver}")
        overrides[ver] = profiles[pid]

    if pos != len(payload):
        raise ValueError(f"{len(payload) - pos} trailing byte(s) after final table")
    return min_major, branches, overrides, profile_count, actual_crc


def cmd_export_profiles(args: argparse.Namespace) -> int:
    versions, _, _ = parse_compat_data()
    blob = encode_external_profiles(versions, min_major=args.min_major)
    if args.max_size is not None and len(blob) > args.max_size:
        raise SystemExit(
            f"exported profile blob is {len(blob)} B, exceeding --max-size {args.max_size} B"
        )
    min_major, branches, overrides, profile_count, crc = decode_external_profiles(blob)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(
        f"Wrote {args.out} ({len(blob)} B, CRC32 {crc:#010x}, min_major={min_major}, "
        f"{profile_count} profiles, {len(branches)} major branches, {len(overrides)} overrides)"
    )
    return 0


def cmd_verify_profiles(args: argparse.Namespace) -> int:
    blob = args.path.read_bytes()
    try:
        min_major, branches, overrides, profile_count, crc = decode_external_profiles(blob)
    except (ValueError, IndexError, UnicodeDecodeError) as err:
        raise SystemExit(f"INVALID {args.path}: {err}") from err

    if args.against_compat:
        versions, _, _ = parse_compat_data()
        expected_tags = [
            (t, i)
            for i, (t, _) in enumerate(
                sorted(
                    (
                        (t, v)
                        for t, v in versions.items()
                        if major_of(t) >= min_major
                    ),
                    key=lambda kv: version_sort_key(kv[0]),
                )
            )
        ]
        for tag, _ in expected_tags:
            expected = versions[tag]
            actual = overrides.get(tag) or branches.get(major_of(tag))
            if actual != expected:
                raise SystemExit(
                    f"MISMATCH in {args.path} for release {tag}: decoded profile differs from compat_data.rs"
                )

    print(
        f"OK: {args.path} ({len(blob)} B, CRC32 {crc:#010x}, min_major={min_major}, "
        f"{profile_count} profiles, {len(branches)} major branches, {len(overrides)} overrides)"
    )
    return 0


def cmd_check_upstream(args: argparse.Namespace) -> int:
    existing_versions, _, _ = parse_compat_data()
    raw = subprocess.check_output(
        ["git", "ls-remote", "--tags", "--refs", args.repo],
        text=True,
    )
    upstream_tags: list[str] = []
    tag_re = re.compile(r"^\d+\.\d+(?:\.\d+)*$")
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or not parts[1].startswith("refs/tags/"):
            continue
        tag = parts[1].removeprefix("refs/tags/")
        if not tag_re.match(tag):
            continue
        major = int(tag.split(".", 1)[0])
        if major < args.min_major:
            continue
        upstream_tags.append(tag)

    missing = sorted(set(upstream_tags) - set(existing_versions), key=version_sort_key)
    print(
        f"Checked {len(upstream_tags)} upstream OGKM tag(s) (>= {args.min_major}) "
        f"against {len(existing_versions)} profiled tag(s)"
    )
    if not missing:
        print("All published upstream OGKM releases are profiled.")
        return 0
    print(f"Unprofiled upstream OGKM release(s) ({len(missing)}):")
    for tag in missing:
        print(f"  - {tag}")
    return 1 if args.fail_on_missing else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="probe an OGKM tag with m32/m64 C compilation")
    p_probe.add_argument("--ogkm", type=Path, required=True, help="path to clean OGKM git checkout")
    p_probe.add_argument("--tag", "--version", dest="tag", required=True, help="exact OGKM release tag")
    p_probe.add_argument(
        "--checkout",
        action="store_true",
        help="detach-checkout the requested tag in --ogkm before probing",
    )
    p_probe.set_defaults(func=cmd_probe)

    p_apply = sub.add_parser(
        "apply",
        aliases=["sync"],
        help="update compat_data.rs and compat-provenance.json from rm/tools/profiles/*",
    )
    p_apply.add_argument(
        "--check",
        action="store_true",
        help="verify compat_data.rs and compat-provenance.json are up to date without writing",
    )
    p_apply.set_defaults(func=cmd_apply)

    p_verify = sub.add_parser("verify", help="re-verify checked-in profiles against OGKM headers")
    p_verify.add_argument("--ogkm", type=Path, required=True, help="path to clean OGKM git checkout")
    p_verify.add_argument("--tag", "--version", dest="tag", help="verify one checked-in tag")
    p_verify.add_argument("--all", action="store_true", help="verify every checked-in profile")
    p_verify.add_argument(
        "--checkout",
        action="store_true",
        help="detach-checkout each profile's pinned commit in --ogkm before verifying",
    )
    p_verify.set_defaults(func=cmd_verify)

    p_diff = sub.add_parser("diff", help="show layout/constant diffs for a tag")
    p_diff.add_argument("--tag", "--version", dest="tag", required=True, help="tag to inspect")
    p_diff.add_argument(
        "--against",
        default=CANONICAL_TAG,
        help=f"reference tag to diff against (default: {CANONICAL_TAG})",
    )
    p_diff.set_defaults(func=cmd_diff)

    p_up = sub.add_parser("check-upstream", help="list upstream OGKM tags missing from compat_data.rs")
    p_up.add_argument(
        "--repo",
        default=DEFAULT_UPSTREAM_REPO,
        help=f"OGKM git remote or local path (default: {DEFAULT_UPSTREAM_REPO})",
    )
    p_up.add_argument(
        "--min-major",
        type=int,
        default=MIN_SUPPORTED_MAJOR,
        help=f"minimum driver major branch to check (default: {MIN_SUPPORTED_MAJOR})",
    )
    p_up.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="exit non-zero when unprofiled upstream tags exist",
    )
    p_up.set_defaults(func=cmd_check_upstream)

    p_exp = sub.add_parser(
        "export-profiles",
        help="export compact binary NVRMPROF v1 profile table for runtime loading",
    )
    p_exp.add_argument("--out", type=Path, required=True, help="output .bin file path")
    p_exp.add_argument(
        "--min-major",
        type=int,
        default=MIN_SUPPORTED_MAJOR,
        help=f"minimum major branch to export (default: {MIN_SUPPORTED_MAJOR})",
    )
    p_exp.add_argument(
        "--max-size",
        type=int,
        default=MAX_EXTERNAL_PROFILE_BYTES,
        help=f"fail if output exceeds this byte budget (default: {MAX_EXTERNAL_PROFILE_BYTES})",
    )
    p_exp.set_defaults(func=cmd_export_profiles)

    p_ver = sub.add_parser(
        "verify-profiles",
        help="validate a binary NVRMPROF v1 profile file (magic, CRC32, bounds)",
    )
    p_ver.add_argument("path", type=Path, help="path to profiles.bin")
    p_ver.add_argument(
        "--against-compat",
        action="store_true",
        help="verify every release in compat_data.rs resolves identically",
    )
    p_ver.set_defaults(func=cmd_verify_profiles)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
