// SPDX-License-Identifier: MIT
//! dma-buf import/export, DRM format modifiers, and per-plane LINEAR YUV (NV12/P010) handling.

use core::ffi::{c_int, c_uint};
use core::mem::MaybeUninit;

use nv_rm_abi::{
    NvRmAllocation, NvRmMappingId, nv_rm_bind, nv_rm_export, nv_rm_free, nv_rm_import,
};
use nv_rm_core::conv::usize_from_u32;
use nv_rm_core::units::{ByteSize, PAGE_SIZE};
use nvrm_sys::{
    NIL_IMAGE_DIM_2D, NIL_IMAGE_USAGE_UNCOMPRESSED_BIT, NIL_MAX_DRM_FORMAT_MODS,
    PIPE_BIND_DISPLAY_TARGET, PIPE_BIND_RENDER_TARGET, PIPE_BIND_SCANOUT, PIPE_BIND_SHARED,
    PIPE_BUFFER, PIPE_FORMAT_NONE, PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R8G8_UNORM,
    PIPE_FORMAT_R16_UNORM, PIPE_FORMAT_R16G16_UNORM, PIPE_FORMAT_X6Y10_X6U10X6V10_420_UNORM,
    PIPE_FORMAT_Y8_U8V8_420_UNORM, PIPE_RESOURCE_PARAM_HANDLE_TYPE_FD,
    PIPE_RESOURCE_PARAM_LAYER_STRIDE, PIPE_RESOURCE_PARAM_MODIFIER, PIPE_RESOURCE_PARAM_NPLANES,
    PIPE_RESOURCE_PARAM_OFFSET, PIPE_RESOURCE_PARAM_STRIDE, PIPE_TEXTURE_2D, PIPE_TEXTURE_RECT,
    WINSYS_HANDLE_TYPE_FD, nil_Extent4D_Pixels, nil_drm_format_mods_for_format, nil_format,
    nil_format_supports_color_targets, nil_format_supports_texturing, nil_image, nil_image_init,
    nil_image_init_info, nil_select_best_drm_format_mod, pipe_context, pipe_format, pipe_resource,
    pipe_resource_param, pipe_screen, winsys_handle,
};

use crate::bo::Bo;
use crate::diag::{Diag, log_err};
use crate::format::{is_depth_or_stencil, is_yuv, num_planes, short_name, stride as format_stride};
use crate::object::into_base_ptr;
use crate::resource::{NvrmResource, resource_create_modifier};
use crate::screen::NvrmScreen;

/// Linux DRM UAPI linear modifier (`fourcc_mod_code(NONE, 0)`).
pub(crate) const DRM_FORMAT_MOD_LINEAR: u64 = 0;

/// Linux DRM UAPI invalid/implicit modifier (`fourcc_mod_code(NONE, DRM_FORMAT_MOD_INVALID)`).
pub(crate) const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

fn yuv_plane_format(yuv: pipe_format, plane: u32) -> pipe_format {
    match (yuv, plane) {
        (PIPE_FORMAT_Y8_U8V8_420_UNORM, 0) => PIPE_FORMAT_R8_UNORM,
        (PIPE_FORMAT_Y8_U8V8_420_UNORM, 1) => PIPE_FORMAT_R8G8_UNORM,
        (PIPE_FORMAT_X6Y10_X6U10X6V10_420_UNORM, 0) => PIPE_FORMAT_R16_UNORM,
        (PIPE_FORMAT_X6Y10_X6U10X6V10_420_UNORM, 1) => PIPE_FORMAT_R16G16_UNORM,
        _ => PIPE_FORMAT_NONE,
    }
}

fn yuv_supported(screen: &NvrmScreen, yuv: pipe_format) -> bool {
    let planes = num_planes(yuv);
    for p in 0..planes {
        let pf = yuv_plane_format(yuv, p);
        if pf == PIPE_FORMAT_NONE {
            return false;
        }
        // SAFETY: `screen.info` is valid.
        if !unsafe { nil_format_supports_texturing(&raw const screen.info, pf) } {
            return false;
        }
    }
    true
}

fn modifier_supported(screen: &NvrmScreen, fmt: pipe_format, modifier: u64) -> bool {
    if modifier == DRM_FORMAT_MOD_INVALID {
        return false;
    }
    if is_yuv(fmt) {
        return modifier == DRM_FORMAT_MOD_LINEAR && yuv_supported(screen, fmt);
    }
    let mut count: usize = usize_from_u32(NIL_MAX_DRM_FORMAT_MODS);
    let mut mods = [0u64; usize_from_u32(NIL_MAX_DRM_FORMAT_MODS)];
    // SAFETY: `screen.info` is valid; `mods` has capacity `NIL_MAX_DRM_FORMAT_MODS`.
    unsafe {
        nil_drm_format_mods_for_format(
            &raw const screen.info,
            nil_format { p_format: fmt },
            &raw mut count,
            &raw mut mods,
        );
    }
    mods[..count.min(mods.len())].contains(&modifier)
}

extern "C" fn query_dmabuf_modifiers_cb(
    pscreen: *mut pipe_screen,
    format: pipe_format,
    max: c_int,
    modifiers: *mut u64,
    external_only: *mut c_uint,
    count: *mut c_int,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_query_dmabuf_modifiers", || {
        if count.is_null() {
            return;
        }
        // SAFETY: `pscreen` is a live `NvrmScreen`.
        let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
        if is_yuv(format) {
            if !yuv_supported(screen, format) {
                // SAFETY: `count` is a valid out-pointer.
                unsafe { *count = 0 };
                return;
            }
            if max > 0 && !modifiers.is_null() {
                // SAFETY: caller provides space for at least `max >= 1` entries.
                unsafe { *modifiers = DRM_FORMAT_MOD_LINEAR };
                if !external_only.is_null() {
                    // SAFETY: caller provides space for at least `max >= 1` entries.
                    unsafe { *external_only = 1 };
                }
            }
            // SAFETY: `count` is a valid out-pointer.
            unsafe { *count = 1 };
            return;
        }
        // SAFETY: `screen.info` is valid.
        let rt_ok = unsafe { nil_format_supports_color_targets(&raw const screen.info, format) };
        if !rt_ok || is_depth_or_stencil(format) {
            // SAFETY: `count` is a valid out-pointer.
            unsafe { *count = 0 };
            return;
        }
        let mut n: usize = usize_from_u32(NIL_MAX_DRM_FORMAT_MODS);
        let mut mods = [0u64; usize_from_u32(NIL_MAX_DRM_FORMAT_MODS)];
        // SAFETY: `screen.info` is valid; `mods` has capacity `NIL_MAX_DRM_FORMAT_MODS`.
        unsafe {
            nil_drm_format_mods_for_format(
                &raw const screen.info,
                nil_format { p_format: format },
                &raw mut n,
                &raw mut mods,
            );
        }
        let n_clamped = n.min(mods.len());
        if max <= 0 {
            // SAFETY: `count` is a valid out-pointer.
            unsafe { *count = c_int::try_from(n_clamped).unwrap_or(0) };
            return;
        }
        let max_u = usize::try_from(max).unwrap_or(0);
        let out_n = n_clamped.min(max_u);
        if !modifiers.is_null() {
            // SAFETY: caller provides `max >= out_n` modifier slots.
            let dst = unsafe { core::slice::from_raw_parts_mut(modifiers, out_n) };
            dst.copy_from_slice(&mods[..out_n]);
        }
        if !external_only.is_null() {
            // SAFETY: caller provides `max >= out_n` flag slots.
            let dst = unsafe { core::slice::from_raw_parts_mut(external_only, out_n) };
            dst.fill(0);
        }
        // SAFETY: `count` is a valid out-pointer.
        unsafe { *count = c_int::try_from(out_n).unwrap_or(0) };
    });
}

extern "C" fn is_dmabuf_modifier_supported_cb(
    pscreen: *mut pipe_screen,
    modifier: u64,
    format: pipe_format,
    external_only: *mut bool,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_is_dmabuf_modifier_supported",
        None,
        || false,
        || {
            if !external_only.is_null() {
                // SAFETY: `external_only` is a valid out-pointer.
                unsafe { *external_only = is_yuv(format) };
            }
            // SAFETY: `pscreen` is a live `NvrmScreen`.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            modifier_supported(screen, format, modifier)
        },
    )
}

extern "C" fn get_dmabuf_modifier_planes_cb(
    _pscreen: *mut pipe_screen,
    _modifier: u64,
    format: pipe_format,
) -> c_uint {
    nv_ffi::guard::<Diag, _>(
        "nvrm_get_dmabuf_modifier_planes",
        None,
        || 0,
        || num_planes(format),
    )
}

extern "C" fn resource_create_with_modifiers_cb(
    pscreen: *mut pipe_screen,
    templ: *const pipe_resource,
    modifiers: *const u64,
    count: c_int,
) -> *mut pipe_resource {
    nv_ffi::guard::<Diag, _>(
        "nvrm_resource_create_with_modifiers",
        None,
        core::ptr::null_mut,
        || {
            if templ.is_null() {
                return core::ptr::null_mut();
            }
            // SAFETY: `pscreen` is a live `NvrmScreen`.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            // SAFETY: `templ` is a valid resource template.
            let t = unsafe { &*templ };
            let cnt = usize::try_from(count).unwrap_or(0);
            // SAFETY: `screen.info` is valid; `modifiers` points to `cnt` entries.
            let modifier = unsafe {
                nil_select_best_drm_format_mod(
                    &raw const screen.info,
                    nil_format {
                        p_format: t.format(),
                    },
                    cnt,
                    modifiers,
                )
            };
            if modifier == DRM_FORMAT_MOD_INVALID {
                log_err(format_args!(
                    "resource_create_with_modifiers: none of {count} modifiers is supported for {}",
                    short_name(t.format())
                ));
                return core::ptr::null_mut();
            }
            resource_create_modifier(pscreen, t, modifier)
        },
    )
}

fn resource_modifier(screen: &NvrmScreen, res: &NvrmResource) -> u64 {
    if res.has_modifier {
        return res.modifier;
    }
    let p = &res.base;
    let target = p.target();
    let fmt = p.format();
    if target == PIPE_BUFFER
        || (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_RECT)
        || p.last_level != 0
        || p.array_size != 1
        || p.nr_samples > 1
        || is_depth_or_stencil(fmt)
    {
        log_err(format_args!(
            "export: only single-level 2D colour resources have a DRM modifier (target {target}, {} levels, {} layers, {} samples, {})",
            u32::from(p.last_level) + 1,
            p.array_size,
            p.nr_samples,
            short_name(fmt)
        ));
        return DRM_FORMAT_MOD_INVALID;
    }
    if !res.tiled {
        return DRM_FORMAT_MOD_LINEAR;
    }
    let mut n: usize = usize_from_u32(NIL_MAX_DRM_FORMAT_MODS);
    let mut mods = [0u64; usize_from_u32(NIL_MAX_DRM_FORMAT_MODS)];
    // SAFETY: `screen.info` is valid; `mods` has capacity `NIL_MAX_DRM_FORMAT_MODS`.
    unsafe {
        nil_drm_format_mods_for_format(
            &raw const screen.info,
            nil_format { p_format: fmt },
            &raw mut n,
            &raw mut mods,
        );
    }
    for &m in &mods[..n.min(mods.len())] {
        if m == DRM_FORMAT_MOD_LINEAR {
            continue;
        }
        let info = nil_image_init_info {
            dim: NIL_IMAGE_DIM_2D,
            format: nil_format { p_format: fmt },
            extent_px: nil_Extent4D_Pixels {
                width: p.width0,
                height: p.height0,
                depth: 1,
                array_len: 1,
            },
            levels: 1,
            samples: 1,
            usage: u8::try_from(NIL_IMAGE_USAGE_UNCOMPRESSED_BIT).unwrap_or(0),
            modifier: m,
            explicit_row_stride_B: 0,
            max_alignment_B: 0,
        };
        let mut img = MaybeUninit::<nil_image>::zeroed();
        // SAFETY: `screen.info` and `info` are valid; `img` is writable output.
        if !unsafe { nil_image_init(&raw const screen.info, img.as_mut_ptr(), &raw const info) } {
            continue;
        }
        // SAFETY: `nil_image_init` returned true and initialized `img`.
        let img = unsafe { img.assume_init() };
        let t0 = img.levels[0].tiling;
        let rt0 = res.image.levels[0].tiling;
        let same_tiling = t0.gob_type == rt0.gob_type
            && t0.x_log2 == rt0.x_log2
            && t0.y_log2 == rt0.y_log2
            && t0.z_log2 == rt0.z_log2;
        if img.pte_kind == res.image.pte_kind
            && img.levels[0].row_stride_B == res.image.levels[0].row_stride_B
            && same_tiling
            && img.size_B <= res.bo.size
        {
            return m;
        }
    }
    log_err(format_args!(
        "export: {} {}x{} has no modifier with an identical layout (tiling y_log2 {}, pitch {}, kind 0x{:x})",
        short_name(fmt),
        p.width0,
        p.height0,
        res.image.levels[0].tiling.y_log2,
        res.image.levels[0].row_stride_B,
        res.image.pte_kind
    ));
    DRM_FORMAT_MOD_INVALID
}

fn resource_pitch(res: &NvrmResource) -> u32 {
    if res.tiled {
        res.image.levels[0].row_stride_B
    } else {
        res.stride
    }
}

fn resource_get_handle_inner(
    screen: &NvrmScreen,
    res: &mut NvrmResource,
    whandle: &mut winsys_handle,
) -> bool {
    if whandle.type_ != WINSYS_HANDLE_TYPE_FD {
        log_err(format_args!(
            "resource_get_handle: handle type {} is not supported (dma-buf FD only; nvidia-drm has no GEM names for RM memory)",
            whandle.type_
        ));
        return false;
    }
    if res.plane_offset_b != 0 {
        log_err(format_args!(
            "resource_get_handle: a YUV plane import (offset {} B) is not exported",
            res.plane_offset_b
        ));
        return false;
    }
    if whandle.plane != 0 || res.separate_zs {
        log_err(format_args!(
            "resource_get_handle: plane {} / separate Z/S export",
            whandle.plane
        ));
        return false;
    }
    let modifier = resource_modifier(screen, res);
    if modifier == DRM_FORMAT_MOD_INVALID {
        return false;
    }
    let mut fd: c_int = -1;
    // SAFETY: `screen.rm`, `res.bo.mem`, and `screen.fd` are live.
    let status = unsafe { nv_rm_export(screen.rm, res.bo.mem, screen.fd, &raw mut fd) };
    if status != 0 || fd < 0 {
        log_err(format_args!(
            "resource_get_handle: nv_rm_export failed: {status}"
        ));
        return false;
    }
    res.recycle = false;
    whandle.handle = u32::try_from(fd).unwrap_or(0);
    whandle.stride = resource_pitch(res);
    whandle.offset = 0;
    whandle.modifier = modifier;
    whandle.format = u64::from(res.base.format());
    whandle.size = res.bo.size;
    true
}

extern "C" fn resource_get_handle_cb(
    pscreen: *mut pipe_screen,
    _pctx: *mut pipe_context,
    pres: *mut pipe_resource,
    whandle: *mut winsys_handle,
    _usage: c_uint,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_resource_get_handle",
        None,
        || false,
        || {
            if pres.is_null() || whandle.is_null() {
                return false;
            }
            // SAFETY: `pscreen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            // SAFETY: `pres` is a live `NvrmResource`.
            let res = unsafe { NvrmResource::from_pipe_mut(pres) };
            // SAFETY: `whandle` is a valid winsys handle.
            let wh = unsafe { &mut *whandle };
            resource_get_handle_inner(screen, res, wh)
        },
    )
}

extern "C" fn resource_get_param_cb(
    pscreen: *mut pipe_screen,
    _pctx: *mut pipe_context,
    pres: *mut pipe_resource,
    plane: c_uint,
    _layer: c_uint,
    _level: c_uint,
    param: pipe_resource_param,
    _handle_usage: c_uint,
    value: *mut u64,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_resource_get_param",
        None,
        || false,
        || {
            if pres.is_null() || value.is_null() {
                return false;
            }
            // SAFETY: `pscreen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            // SAFETY: `pres` is a live `NvrmResource`.
            let res = unsafe { NvrmResource::from_pipe_mut(pres) };
            let val = match param {
                PIPE_RESOURCE_PARAM_NPLANES => 1,
                PIPE_RESOURCE_PARAM_STRIDE => u64::from(resource_pitch(res)),
                PIPE_RESOURCE_PARAM_OFFSET => u64::from(res.plane_offset_b),
                PIPE_RESOURCE_PARAM_LAYER_STRIDE => {
                    if res.tiled {
                        res.image.array_stride_B
                    } else {
                        u64::from(res.stride) * u64::from(res.base.height0)
                    }
                }
                PIPE_RESOURCE_PARAM_MODIFIER => {
                    let m = resource_modifier(screen, res);
                    if m == DRM_FORMAT_MOD_INVALID {
                        return false;
                    }
                    m
                }
                PIPE_RESOURCE_PARAM_HANDLE_TYPE_FD => {
                    // SAFETY: zeroed `winsys_handle` with type FD and requested plane.
                    let mut wh = unsafe { MaybeUninit::<winsys_handle>::zeroed().assume_init() };
                    wh.type_ = WINSYS_HANDLE_TYPE_FD;
                    wh.plane = plane;
                    if !resource_get_handle_inner(screen, res, &mut wh) {
                        return false;
                    }
                    u64::from(wh.handle)
                }
                _ => return false,
            };
            // SAFETY: `value` is a valid out-pointer.
            unsafe { *value = val };
            true
        },
    )
}

fn validate_import_handle(screen: &NvrmScreen, t: &pipe_resource, wh: &winsys_handle) -> bool {
    let modifier = wh.modifier;
    let target = t.target();
    let fmt = t.format();

    if wh.type_ != WINSYS_HANDLE_TYPE_FD {
        log_err(format_args!(
            "resource_from_handle: handle type {} is not supported (dma-buf FD only)",
            wh.type_
        ));
        return false;
    }
    if (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_RECT)
        || t.last_level != 0
        || t.array_size != 1
        || t.depth0 != 1
        || t.nr_samples > 1
        || is_depth_or_stencil(fmt)
        || num_planes(fmt) != 1
    {
        log_err(format_args!(
            "resource_from_handle: only single-plane single-level 2D colour images (target {target}, {}, {} levels)",
            short_name(fmt),
            u32::from(t.last_level) + 1
        ));
        return false;
    }
    if modifier == DRM_FORMAT_MOD_INVALID {
        log_err(format_args!(
            "resource_from_handle: no DRM modifier given; NVIDIA memory has no implicit layout (pass EGL_DMA_BUF_PLANE0_MODIFIER_*_EXT)"
        ));
        return false;
    }

    let wh_fmt = pipe_format::try_from(wh.format).unwrap_or(PIPE_FORMAT_NONE);
    if is_yuv(wh_fmt) {
        let pf = yuv_plane_format(wh_fmt, wh.plane);
        if pf == PIPE_FORMAT_NONE || !yuv_supported(screen, wh_fmt) {
            log_err(format_args!(
                "resource_from_handle: YUV format {} is not supported (NV12 and P010 only, imported per plane)",
                short_name(wh_fmt)
            ));
            return false;
        }
        if fmt != pf {
            log_err(format_args!(
                "resource_from_handle: {} plane {} imported as {}, expected {}",
                short_name(wh_fmt),
                wh.plane,
                short_name(fmt),
                short_name(pf)
            ));
            return false;
        }
        if modifier != DRM_FORMAT_MOD_LINEAR {
            log_err(format_args!(
                "resource_from_handle: {} modifier 0x{modifier:016x}: YUV dma-bufs are imported LINEAR only",
                short_name(wh_fmt)
            ));
            return false;
        }
        if (t.bind
            & (PIPE_BIND_RENDER_TARGET
                | PIPE_BIND_DISPLAY_TARGET
                | PIPE_BIND_SCANOUT
                | PIPE_BIND_SHARED))
            != 0
        {
            log_err(format_args!(
                "resource_from_handle: {} plane {} with bind 0x{:x} (YUV planes are sampled only)",
                short_name(wh_fmt),
                wh.plane,
                t.bind
            ));
            return false;
        }
    } else if wh.plane != 0 || wh.offset != 0 {
        log_err(format_args!(
            "resource_from_handle: {} plane {} offset {} (non-YUV dma-bufs: only plane 0 at offset 0)",
            short_name(fmt),
            wh.plane,
            wh.offset
        ));
        return false;
    }

    if !modifier_supported(screen, fmt, modifier) {
        log_err(format_args!(
            "resource_from_handle: modifier 0x{modifier:016x} is not supported for {} on this GPU",
            short_name(fmt)
        ));
        return false;
    }

    let linear = modifier == DRM_FORMAT_MOD_LINEAR;
    let min_row = format_stride(fmt, t.width0);
    if linear && (!wh.stride.is_multiple_of(32) || wh.stride < min_row) {
        log_err(format_args!(
            "resource_from_handle: LINEAR pitch {} B (needs a 32 B multiple >= {min_row})",
            wh.stride
        ));
        return false;
    }
    true
}

fn import_and_bind_dmabuf(
    screen: &NvrmScreen,
    res: &mut NvrmResource,
    fmt: pipe_format,
    wh: &winsys_handle,
) -> bool {
    let dmabuf_fd = c_int::try_from(wh.handle).unwrap_or(-1);
    let mut alloc = NvRmAllocation::default();
    // SAFETY: `screen.rm`, `screen.fd`, and `dmabuf_fd` are live.
    let status = unsafe { nv_rm_import(screen.rm, screen.fd, dmabuf_fd, &raw mut alloc) };
    if status != 0 {
        log_err(format_args!(
            "resource_from_handle: nv_rm_import failed: {status}"
        ));
        return false;
    }
    let needed = u64::from(wh.offset) + res.image.size_B;
    if alloc.size < needed {
        log_err(format_args!(
            "resource_from_handle: dma-buf has {} B, {} plane {} at offset {} needs {needed} B",
            alloc.size,
            short_name(fmt),
            wh.plane,
            wh.offset
        ));
        // SAFETY: freeing freshly imported allocation on validation error.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    }

    let align = u64::from(res.image.align_B).max(PAGE_SIZE.get());
    let Some(size) = ByteSize::new(alloc.size)
        .checked_align_up(PAGE_SIZE)
        .map(ByteSize::get)
    else {
        log_err(format_args!(
            "resource_from_handle: dma-buf size {} B overflows page alignment",
            alloc.size
        ));
        // SAFETY: freeing freshly imported allocation on validation error.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    };
    let va = screen
        .va_heap
        .lock()
        .map_or(0, |mut h| h.alloc(size, align));
    if va == 0 {
        log_err(format_args!(
            "resource_from_handle: VA heap exhausted for {size} B"
        ));
        // SAFETY: freeing imported allocation.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    }

    let mut mapping = NvRmMappingId::default();
    // SAFETY: `alloc.id` is live; `va..va+size` is exclusively reserved with `align`.
    let status = unsafe {
        nv_rm_bind(
            screen.rm,
            alloc.id,
            0,
            size,
            va,
            u32::from(res.image.pte_kind),
            &raw mut mapping,
        )
    };
    if status != 0 {
        log_err(format_args!(
            "resource_from_handle: nv_rm_bind(kind 0x{:x}) failed: {status}",
            res.image.pte_kind
        ));
        if let Ok(mut h) = screen.va_heap.lock() {
            h.free(va, size);
        }
        // SAFETY: freeing unbound imported allocation.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    }

    res.bo = Bo {
        mem: alloc.id,
        mapping,
        va,
        size,
        map: core::ptr::null_mut(),
        vram: false,
    };
    true
}

extern "C" fn resource_from_handle_cb(
    pscreen: *mut pipe_screen,
    templ: *const pipe_resource,
    whandle: *mut winsys_handle,
    _usage: c_uint,
) -> *mut pipe_resource {
    nv_ffi::guard::<Diag, _>(
        "nvrm_resource_from_handle",
        None,
        core::ptr::null_mut,
        || {
            if templ.is_null() || whandle.is_null() {
                return core::ptr::null_mut();
            }
            // SAFETY: `pscreen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            // SAFETY: `templ` is a valid resource template.
            let t = unsafe { &*templ };
            // SAFETY: `whandle` is a valid winsys handle.
            let wh = unsafe { &*whandle };
            if !validate_import_handle(screen, t, wh) {
                return core::ptr::null_mut();
            }

            let modifier = wh.modifier;
            let fmt = t.format();
            let linear = modifier == DRM_FORMAT_MOD_LINEAR;
            let mut res = NvrmResource::new_from_template(pscreen, t);
            let info = nil_image_init_info {
                dim: NIL_IMAGE_DIM_2D,
                format: nil_format { p_format: fmt },
                extent_px: nil_Extent4D_Pixels {
                    width: t.width0,
                    height: t.height0,
                    depth: 1,
                    array_len: 1,
                },
                levels: 1,
                samples: 1,
                usage: u8::try_from(NIL_IMAGE_USAGE_UNCOMPRESSED_BIT).unwrap_or(0),
                modifier,
                explicit_row_stride_B: if linear { wh.stride } else { 0 },
                max_alignment_B: 0,
            };
            // SAFETY: `screen.info`, `res.image`, and `info` are valid.
            if !unsafe {
                nil_image_init(&raw const screen.info, &raw mut res.image, &raw const info)
            } {
                log_err(format_args!(
                    "resource_from_handle: nil_image_init refused {} {}x{} modifier 0x{modifier:x}",
                    short_name(fmt),
                    t.width0,
                    t.height0
                ));
                return core::ptr::null_mut();
            }
            if !linear && wh.stride != res.image.levels[0].row_stride_B {
                log_err(format_args!(
                    "resource_from_handle: block-linear pitch {} B differs from modifier layout's {} B ({} {}x{})",
                    wh.stride,
                    res.image.levels[0].row_stride_B,
                    short_name(fmt),
                    t.width0,
                    t.height0
                ));
                return core::ptr::null_mut();
            }
            if res.image.align_B != 0 && wh.offset % res.image.align_B != 0 {
                log_err(format_args!(
                    "resource_from_handle: {} plane {} offset {} B is not a multiple of the plane's {} B alignment",
                    short_name(fmt),
                    wh.plane,
                    wh.offset,
                    res.image.align_B
                ));
                return core::ptr::null_mut();
            }
            if !import_and_bind_dmabuf(screen, &mut res, fmt, wh) {
                return core::ptr::null_mut();
            }

            res.imported = true;
            res.has_modifier = true;
            res.modifier = modifier;
            res.plane_offset_b = wh.offset;
            if linear {
                res.stride = wh.stride;
                res.linear_image = true;
            } else {
                res.tiled = true;
            }
            into_base_ptr(res)
        },
    )
}

/// Wires dma-buf handle and modifier callbacks onto `pipe_screen`.
pub(crate) fn init_handle_functions(pscreen: &mut pipe_screen) {
    pscreen.resource_from_handle = Some(resource_from_handle_cb);
    pscreen.resource_get_handle = Some(resource_get_handle_cb);
    pscreen.resource_get_param = Some(resource_get_param_cb);
    pscreen.resource_create_with_modifiers = Some(resource_create_with_modifiers_cb);
    pscreen.query_dmabuf_modifiers = Some(query_dmabuf_modifiers_cb);
    pscreen.is_dmabuf_modifier_supported = Some(is_dmabuf_modifier_supported_cb);
    pscreen.get_dmabuf_modifier_planes = Some(get_dmabuf_modifier_planes_cb);
}
