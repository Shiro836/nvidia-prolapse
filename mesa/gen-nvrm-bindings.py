#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate nvrm-sys/src/<target>.rs: bindings of the Mesa Gallium, NIR, NAK, NIL, MME and libdrm
headers that nvrm-gallium implements and calls.

    mesa/gen-nvrm-bindings.py           write the bindings of every target with a configured GL build
    mesa/gen-nvrm-bindings.py --check   exit 1 when a committed file differs from what the build generates

The input is nvrm-sys/wrapper.h, compiled with the exact include paths and defines of the nvrm
driver target in each target's GL build (build/nvrm-<target>/compile_commands.json). Android targets
add the NDK sysroot, as Mesa's own bindgen runs do. bindgen, libclang, clang and rustfmt are pinned
identically to mesa/gen-nvkmd-bindings.py so every checkout produces the same bytes.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "nvrm-sys"
WRAPPER = CRATE / "wrapper.h"
GLUE_DIR = ROOT / "mesa/gallium-nvrm"
BINDGEN_VERSION = "0.72.1"  # mesa/compiler/build.py
RUST_TARGET = "1.99.1"  # rust-toolchain.toml
NDK = ROOT / "build/android-work/ndk/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64"

# build dir -> (output module, clang target, Android triple or None)
TARGETS = {
    "host": ("x86_64_linux_gnu", "x86_64-unknown-linux-gnu", None),
    "android": ("x86_64_linux_android", "x86_64-linux-android", "x86_64-linux-android"),
    "android32": ("i686_linux_android", "i686-linux-android", "i686-linux-android"),
}

ALLOWLIST_TYPES = [
    "pipe_screen", "pipe_screen_config", "pipe_context", "pipe_resource", "pipe_surface",
    "pipe_framebuffer_state", "pipe_transfer", "pipe_box", "pipe_sampler_state",
    "pipe_sampler_view", "pipe_image_view", "pipe_shader_buffer", "pipe_constant_buffer",
    "pipe_vertex_buffer", "pipe_vertex_element", "pipe_blend_state", "pipe_rt_blend_state",
    "pipe_rasterizer_state", "pipe_depth_stencil_alpha_state", "pipe_stencil_state",
    "pipe_viewport_state", "pipe_scissor_state", "pipe_blend_color", "pipe_stencil_ref",
    "pipe_clip_state", "pipe_poly_stipple", "pipe_shader_state", "pipe_compute_state",
    "pipe_compute_state_object_info", "pipe_grid_info", "pipe_draw_info",
    "pipe_draw_indirect_info", "pipe_draw_start_count_bias", "pipe_blit_info",
    "pipe_query", "pipe_query_result", "pipe_stream_output_target", "pipe_fence_handle",
    "pipe_reference", "pipe_caps", "pipe_shader_caps", "pipe_compute_caps",
    "pipe_format", "pipe_texture_target", "pipe_resource_usage", "pipe_resource_param",
    "pipe_fd_type", "pipe_render_cond_flag", "pipe_color_union", "pipe_swizzle",
    "pipe_blendfactor", "pipe_blend_func", "pipe_stencil_op", "pipe_compare_func",
    "pipe_tex_wrap", "pipe_tex_filter", "pipe_tex_mipfilter", "pipe_tex_compare",
    "pipe_tex_reduction_mode", "pipe_query_type", "pipe_shader_ir", "pipe_map_flags",
    "pipe_flush_flags", "pipe_quirk_texture_border_color_swizzle",
    "winsys_handle", "blitter_context", "mesa_shader_stage", "mesa_prim", "mesa_log_level",
    "util_format_description", "util_format_channel_description", "util_format_layout",
    "util_format_type", "util_vma_heap", "util_queue", "util_queue_fence",
    "disk_cache", "blob", "u_upload_mgr", "glsl_sampler_dim", "gl_access_qualifier",
    "nir_shader", "nir_builder", "nir_instr", "nir_intrinsic_instr", "nir_tex_instr",
    "nir_variable", "nir_def", "nir_src", "nir_shader_compiler_options",
    "nir_block", "nir_cf_node", "nir_function", "nir_cursor", "gl_vert_attrib",
    "nir_lower_tex_options", "nir_lower_image_options",
    "nir_lower_compute_system_values_options", "nir_metadata", "nir_intrinsic_op",
    "nir_tex_src_type", "nir_image_intrinsic_type", "nir_atomic_op", "nir_instr_type",
    "nak_compiler", "nak_shader_bin", "nak_shader_info", "nak_fs_key", "nak_qmd_info",
    "nak_qmd_cbuf", "nak_qmd_dispatch_size_layout", "nak_constant_offset_info",
    "nak_xfb_info",
    "nil_image", "nil_image_init_info", "nil_image_level", "nil_image_dim",
    "nil_view", "nil_view_type", "nil_descriptor", "nil_format", "nil_tiling",
    "nil_gob_type", "nil_sample_layout", "nil_image_usage_flags",
    "nil_Extent4D_Pixels", "nil_Extent4D_Elements", "nil_Extent4D_Samples",
    "nil_Offset4D_Pixels", "nil_Offset4D_Elements",
    "nv_device_info", "nv_device_type",
    "mme_builder", "mme_value", "mme_value64", "mme_value_type", "mme_alu_op", "mme_cmp_op",
    "_drmDevice", "_drmVersion", "drmDevicePtr", "drmVersionPtr",
    "cache_key",
]

ALLOWLIST_FUNCTIONS = [
    "nvrm_mesa_.*",
    # libdrm
    "drmGetVersion", "drmFreeVersion", "drmGetDevice2", "drmFreeDevice",
    # Mesa util / log / debug / cache / queue / vma / blitter / upload / format
    "mesa_log", "debug_get_bool_option", "os_dupfd_cloexec", "util_cache_granularity",
    "util_vma_heap_init", "util_vma_heap_finish", "util_vma_heap_alloc", "util_vma_heap_free",
    "util_queue_init", "util_queue_destroy", "util_queue_add_job", "util_queue_drop_job",
    "util_queue_adjust_num_threads",
    "disk_cache_create", "disk_cache_create_with_path", "disk_cache_destroy",
    "disk_cache_compute_key", "disk_cache_get", "disk_cache_put_nocopy", "disk_cache_remove",
    "_mesa_blake3_compute", "_mesa_shader_stage_to_string",
    "blob_init", "blob_write_bytes", "blob_write_uint32", "blob_write_uint8",
    "blob_finish_get_buffer",
    "glsl_type_singleton_init_or_ref", "glsl_type_singleton_decref",
    "ralloc_free",
    "u_init_pipe_screen_caps", "u_default_get_timestamp", "u_default_get_sample_position",
    "u_default_transfer_flush_region", "u_default_buffer_subdata", "u_default_texture_subdata",
    "util_copy_framebuffer_state", "util_unreference_framebuffer_state",
    "u_upload_create_default", "u_upload_destroy", "u_upload_alloc_ref", "u_upload_data_ref",
    "util_blitter_create", "util_blitter_destroy", "util_blitter_blit",
    "util_blitter_is_blit_supported", "util_blitter_default_dst_texture",
    "util_blitter_clear_depth_stencil", "util_blitter_stencil_fallback",
    "util_format_description", "util_format_is_pure_integer",
    # NIR / TGSI
    "tgsi_to_nir", "nir_serialize", "nir_shader_clone",
    "nir_lower_compute_system_values", "nir_lower_fragcolor", "nir_lower_image",
    "nir_lower_tex", "nir_normalize_cubemap_coords",
    "nir_rewrite_image_intrinsic", "nir_tex_instr_add_src", "nir_tex_instr_need_sampler",
    "nir_tex_instr_remove_src", "nir_def_rewrite_uses", "nir_instr_remove_v",
    "nir_push_if", "nir_push_else", "nir_pop_if", "nir_if_phi",
    # NAK
    "nak_compiler_create", "nak_compiler_destroy", "nak_nir_options",
    "nak_compile_shader", "nak_compile_shader_panic_message", "nak_shader_bin_destroy",
    "nak_debug_flags", "nak_qmd_size_B", "nak_fill_qmd", "nak_get_qmd_dispatch_size_layout",
    # NIL
    "nil_format", "nil_format_supports_texturing", "nil_format_supports_color_targets",
    "nil_format_supports_blending", "nil_format_supports_depth_stencil",
    "nil_format_supports_storage", "nil_format_supports_buffer",
    "nil_format_to_color_target", "nil_format_to_depth_stencil",
    "nil_image_init", "nil_image_for_level", "nil_image_3d_level_as_2d_array",
    "nil_image_level_extent_px", "nil_image_level_extent_sa", "nil_image_level_z_offset_B",
    "nil_image_view_descriptor", "nil_null_descriptor",
    "nil_extent4d_px_to_el", "nil_offset4d_px_to_el",
    "nil_choose_sample_layout", "nil_sample_layout_samples",
    "nil_drm_format_mods_for_format", "nil_select_best_drm_format_mod",
    # MME
    "mme_tu104_builder_init", "mme_tu104_builder_finish", "mme_tu104_alu_to",
    "mme_tu104_alu64_to", "mme_tu104_merge_to", "mme_tu104_state_arr_to",
    "mme_tu104_load_barrier", "mme_tu104_load_to", "mme_tu104_mthd", "mme_tu104_emit",
    "mme_tu104_start_loop", "mme_tu104_end_loop", "mme_tu104_start_while", "mme_tu104_end_while",
    "mme_fermi_builder_init", "mme_fermi_builder_finish", "mme_fermi_alu_to",
    "mme_fermi_alu64_to", "mme_fermi_merge_to", "mme_fermi_state_arr_to",
    "mme_fermi_load", "mme_fermi_load_to", "mme_fermi_mthd_arr", "mme_fermi_emit",
    "mme_fermi_start_loop", "mme_fermi_end_loop", "mme_fermi_start_while", "mme_fermi_end_while",
]

ALLOWLIST_VARS = [
    "PIPE_.*", "MESA_SHADER_.*", "MESA_PRIM_.*", "MESA_LOG_.*",
    "VERT_ATTRIB_GENERIC0", "WINSYS_HANDLE_TYPE_.*",
    "DRM_FORMAT_MOD_INVALID", "DRM_FORMAT_MOD_LINEAR", "DRM_BUS_PCI",
    "NIL_MAX_DRM_FORMAT_MODS", "NIL_IMAGE_USAGE_.*", "NIL_IMAGE_DIM_.*",
    "NIL_VIEW_TYPE_.*", "NIL_GOB_TYPE_.*", "NIL_SAMPLE_LAYOUT_.*",
    "NAK_MAX_QMD_SIZE_B", "NAK_QMD_ALIGN_B",
    "UTIL_FORMAT_.*", "UTIL_QUEUE_INIT_.*",
    "OS_TIMEOUT_INFINITE", "BLAKE3_.*", "CACHE_KEY_SIZE",
    "ACCESS_.*", "GLSL_SAMPLER_DIM_.*",
    "MME_CLS_.*", "NV_DEVICE_TYPE_.*",
    # Hardware class IDs
    "MAXWELL_A", "MAXWELL_B", "PASCAL_A", "PASCAL_B", "VOLTA_A",
    "TURING_A", "AMPERE_B", "HOPPER_A", "BLACKWELL_A", "BLACKWELL_B",
    "MAXWELL_COMPUTE_A", "MAXWELL_COMPUTE_B", "VOLTA_COMPUTE_A",
    "TURING_COMPUTE_A", "HOPPER_COMPUTE_A", "BLACKWELL_COMPUTE_A",
    "PASCAL_DMA_COPY_B", "BLACKWELL_DMA_COPY_B",
]

OPAQUE_TYPES = [
    "disk_cache", "u_upload_mgr", "nak_compiler", "pipe_query",
    "pipe_fence_handle", "pipe_screen_config", "pipe_debug_callback",
    "pipe_memory_object", "pipe_vertex_state", "pipe_video_codec",
    "pipe_video_buffer", "pipe_device_reset_callback", "pipe_render_cond",
    "nir_function", "nir_cf_node", "nir_block", "nir_cursor",
    "glsl_type", "exec_list", "exec_node", "list_head",
    "simple_mtx_t", "mtx_t", "cnd_t", "thrd_t", "once_flag",
    "util_vma_heap", "util_queue",
]


def nvrm_flags(build):
    """Include paths and defines of the nvrm target in `build`, as absolute clang arguments."""
    database = build / "compile_commands.json"
    if not database.exists():
        return None
    for entry in json.loads(database.read_text()):
        if entry["file"].endswith((
            "src/gallium/drivers/nvrm/nvrm_mesa_glue.c",
            "src/gallium/drivers/nvrm/nvrm_screen.c",
        )):
            break
    else:
        sys.exit(f"gen-nvrm-bindings: nvrm source file is not in {database}")
    directory = Path(entry["directory"])
    args = entry["arguments"] if "arguments" in entry else shlex.split(entry["command"])
    flags = [f"-I{GLUE_DIR}"]
    for arg in args[1:]:
        if arg.startswith("-I"):
            flags.append("-I" + str((directory / arg[2:]).resolve()))
        elif arg.startswith(("-D", "-U", "-std=")):
            flags.append(arg)
    return flags


def pinned_env():
    """The environment for bindgen: every input that is not the headers comes from a pinned source."""
    libclang = NDK / "lib/libclang.so"
    clang = NDK / "bin/clang"
    for path in (libclang, clang):
        if not path.exists():
            sys.exit(f"gen-nvrm-bindings: no {path}; run mesa/build.py once to download the NDK")
    env = {name: value for name, value in os.environ.items() if not name.startswith("BINDGEN_EXTRA_CLANG_ARGS")}
    env["LIBCLANG_PATH"] = str(libclang.parent)
    env["CLANG_PATH"] = str(clang)
    env["RUSTUP_TOOLCHAIN"] = RUST_TARGET
    return env


def generate(tool, target, build):
    module, clang_target, triple = TARGETS[target]
    flags = nvrm_flags(build)
    if flags is None:
        return None
    command = [
        str(tool), str(WRAPPER), "--rust-target", RUST_TARGET, "--rust-edition", "2024",
        "--use-core", "--no-doc-comments", "--no-prepend-enum-name", "--default-enum-style", "consts",
        "--raw-line", "// SPDX-License-Identifier: MIT",
        "--raw-line", f"// Generated by mesa/gen-nvrm-bindings.py for {clang_target}; do not edit.",
    ]
    for name in ALLOWLIST_TYPES:
        command += ["--allowlist-type", name]
    for name in ALLOWLIST_FUNCTIONS:
        command += ["--allowlist-function", name]
    for name in ALLOWLIST_VARS:
        command += ["--allowlist-var", name]
    for name in OPAQUE_TYPES:
        command += ["--opaque-type", name]
    command += ["--", f"--target={clang_target}"] + flags
    if triple:
        command += [
            f"--sysroot={NDK}/sysroot", "-isystem", f"{NDK}/sysroot/usr/include/{triple}",
            "-D__ANDROID_API__=33",
        ]
    run = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=pinned_env())
    if run.returncode != 0:
        sys.exit(f"gen-nvrm-bindings: bindgen failed for {target}:\n{run.stderr}")
    return module, run.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    parser.add_argument("--target", choices=sorted(TARGETS), action="append",
                        help="only this build (repeatable; default: every configured build)")
    parser.add_argument("--build", type=Path,
                        help="the GL build dir of the single --target (default build/nvrm-<target>)")
    args = parser.parse_args()
    if args.build and len(args.target or []) != 1:
        parser.error("--build needs exactly one --target")
    tool = Path(os.environ.get("BINDGEN", ROOT / "build/nak-tools/bin/bindgen"))
    if not tool.exists():
        sys.exit(f"gen-nvrm-bindings: no {tool}; run mesa/compiler/build.py --tools-only --download-deps")
    version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if version != ["bindgen", BINDGEN_VERSION]:
        sys.exit(f"gen-nvrm-bindings: need bindgen {BINDGEN_VERSION}, found {' '.join(version)}")
    stale = []
    for target in args.target or sorted(TARGETS):
        build = args.build or ROOT / f"build/nvrm-{target}"
        result = generate(tool, target, build)
        if result is None:
            if args.target:
                sys.exit(f"gen-nvrm-bindings: {build} is not configured")
            continue
        module, text = result
        path = CRATE / f"src/{module}.rs"
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
    if stale:
        sys.exit("gen-nvrm-bindings: stale " + ", ".join(stale) + "; run mesa/gen-nvrm-bindings.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
