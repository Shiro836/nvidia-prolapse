// SPDX-License-Identifier: MIT
//! Native Gallium driver `staticlib` (`libnvrm_gallium.a`) implementing Mesa's
//! `pipe_screen` / `pipe_context` vtables over NVIDIA's kernel RM via `nv-rm-abi`.

use core::ffi::c_int;

use nvrm_sys::{nak_constant_offset_info, pipe_screen, pipe_screen_config};

mod bo;
mod compute;
mod context;
mod copy;
mod diag;
mod draw;
mod format;
mod handle;
mod image;
mod mme;
mod nir;
mod object;
mod query;
mod resource;
mod screen;
mod shader_cache;
mod texture;

use crate::diag::Diag;

/// Constant-buffer offset descriptors required by Mesa's NAK compiler (`nvk_shader.c` contract).
#[unsafe(no_mangle)]
pub static nak_const_offsets_base: nak_constant_offset_info = nak_constant_offset_info {
    sample_info_cb: 0,
    sample_locations_offset: 0,
    sample_masks_offset: 0,
    printf_cb: 0,
    printf_buffer_offset: 0,
};

/// Turing+ graphics constant-buffer offset descriptors required by Mesa's NAK compiler.
#[unsafe(no_mangle)]
pub static nak_const_offsets_turing_graphics: nak_constant_offset_info = nak_constant_offset_info {
    sample_info_cb: 0,
    sample_locations_offset: 0,
    sample_masks_offset: 0,
    printf_cb: 0,
    printf_buffer_offset: 0,
};

/// Creates a Gallium `pipe_screen` for an `nvidia-drm` render-node fd.
///
/// Exported to Mesa's DRI target (`src/gallium/targets/dri/target.c` / `nvrm_public.h`).
#[unsafe(no_mangle)]
pub extern "C" fn nvrm_screen_create(
    fd: c_int,
    config: *const pipe_screen_config,
) -> *mut pipe_screen {
    nv_ffi::guard::<Diag, _>("nvrm_screen_create", None, core::ptr::null_mut, || {
        screen::screen_create_impl(fd, config)
    })
}
