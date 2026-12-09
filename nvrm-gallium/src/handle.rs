// SPDX-License-Identifier: MIT
//! dma-buf import/export, DRM format modifiers, and per-plane LINEAR YUV (NV12/P010) handling.

use core::ffi::{c_int, c_uint};
use core::mem::MaybeUninit;
use core::sync::atomic::Ordering;

use nv_rm_abi::{
    NV_RM_PLACEMENT_VRAM, NvRmAllocation, NvRmMappingId, nv_rm_alloc, nv_rm_bind, nv_rm_export,
    nv_rm_free, nv_rm_import, nv_rm_unbind,
};
use nv_rm_core::conv::usize_from_u32;
use nv_rm_core::units::{ByteSize, PAGE_SIZE};
use nvrm_logic::emit::{CopyRectLayer, CopySide, emit_copy_rect_layer};
use nvrm_logic::push::SlicePush;
use nvrm_logic::state::{Domain, image_dim_for_target};
use nvrm_sys::{
    NIL_IMAGE_DIM_2D, NIL_IMAGE_DIM_3D, NIL_IMAGE_USAGE_2D_VIEW_BIT,
    NIL_IMAGE_USAGE_UNCOMPRESSED_BIT, NIL_MAX_DRM_FORMAT_MODS, PIPE_BIND_DISPLAY_TARGET,
    PIPE_BIND_RENDER_TARGET, PIPE_BIND_SCANOUT, PIPE_BIND_SHARED, PIPE_BUFFER, PIPE_FORMAT_NONE,
    PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R8G8_UNORM, PIPE_FORMAT_R16_UNORM, PIPE_FORMAT_R16G16_UNORM,
    PIPE_FORMAT_X6Y10_X6U10X6V10_420_UNORM, PIPE_FORMAT_Y8_U8V8_420_UNORM,
    PIPE_RESOURCE_PARAM_HANDLE_TYPE_FD, PIPE_RESOURCE_PARAM_LAYER_STRIDE,
    PIPE_RESOURCE_PARAM_MODIFIER, PIPE_RESOURCE_PARAM_NPLANES, PIPE_RESOURCE_PARAM_OFFSET,
    PIPE_RESOURCE_PARAM_STRIDE, PIPE_TEXTURE_2D, PIPE_TEXTURE_3D, PIPE_TEXTURE_RECT,
    WINSYS_HANDLE_TYPE_FD, nil_Extent4D_Pixels, nil_drm_format_mods_for_format, nil_format,
    nil_format_supports_color_targets, nil_format_supports_texturing, nil_image, nil_image_init,
    nil_image_init_info, nil_image_level_extent_px, nil_select_best_drm_format_mod, pipe_context,
    pipe_format, pipe_resource, pipe_resource_param, pipe_screen, winsys_handle,
};

use crate::bo::{Bo, bo_alloc, bo_free, submit_wait, wait_token};
use crate::context::NvrmContext;
use crate::diag::{Diag, log_err};
use crate::format::{
    blocksize, is_depth_or_stencil, is_yuv, nblocksx, nblocksy, num_planes, short_name,
    stride as format_stride,
};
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
        let kind_ok = img.pte_kind == res.image.pte_kind || res.compressed;
        if kind_ok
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

fn copy_tiled_image_levels_sync(
    screen: &NvrmScreen,
    res: &NvrmResource,
    uncomp_img: &nil_image,
    dst_va: u64,
) -> bool {
    let p = &res.base;
    let fmt = res.image.format.p_format;
    let bpp = blocksize(fmt);
    let is_3d = res.image.dim == NIL_IMAGE_DIM_3D;
    let total_slices: u32 = (0..res.image.num_levels)
        .map(|lvl| {
            if is_3d {
                // SAFETY: `res.image` is valid and `lvl < num_levels`.
                unsafe { nil_image_level_extent_px(&raw const res.image, lvl) }.depth
            } else {
                u32::from(p.array_size).max(1)
            }
        })
        .sum();
    let push_bytes = u64::from(total_slices.max(1)) * 40 * 4;
    let push_size = push_bytes.next_multiple_of(PAGE_SIZE.get());
    let Some(mut push_bo) = bo_alloc(screen, push_size, Domain::Gart) else {
        return false;
    };
    let push_dw = usize::try_from(push_size / 4).unwrap_or(0);
    // SAFETY: `push_bo.map` is page-aligned and holds `push_size` bytes.
    let buf = unsafe { core::slice::from_raw_parts_mut(push_bo.map.cast::<u32>(), push_dw) };
    let mut push = SlicePush::new(buf);
    for lvl in 0..res.image.num_levels {
        // SAFETY: `res.image` is valid and `lvl < num_levels`.
        let lext = unsafe { nil_image_level_extent_px(&raw const res.image, lvl) };
        let w_el = nblocksx(fmt, lext.width);
        let h_el = nblocksy(fmt, lext.height);
        let depth = if is_3d {
            lext.depth
        } else {
            u32::from(p.array_size).max(1)
        };
        let src_l = &res.image.levels[usize_from_u32(lvl)];
        let dst_l = &uncomp_img.levels[usize_from_u32(lvl)];
        let src_side = CopySide {
            base_addr: res.bo.va + src_l.offset_B,
            is_3d,
            off_x_el: 0,
            off_y_el: 0,
            off_z: 0,
            off_a: 0,
            ext_w_el: src_l.row_stride_B / bpp,
            ext_h_el: h_el,
            ext_d: if is_3d { lext.depth } else { 1 },
            bpp,
            row_stride: src_l.row_stride_B,
            array_stride: res.image.array_stride_B,
            gob_type: src_l.tiling.gob_type,
            tile_y_log2: src_l.tiling.y_log2,
            tile_z_log2: src_l.tiling.z_log2,
        };
        let dst_side = CopySide {
            base_addr: dst_va + dst_l.offset_B,
            is_3d,
            off_x_el: 0,
            off_y_el: 0,
            off_z: 0,
            off_a: 0,
            ext_w_el: dst_l.row_stride_B / bpp,
            ext_h_el: h_el,
            ext_d: if is_3d { lext.depth } else { 1 },
            bpp,
            row_stride: dst_l.row_stride_B,
            array_stride: uncomp_img.array_stride_B,
            gob_type: dst_l.tiling.gob_type,
            tile_y_log2: dst_l.tiling.y_log2,
            tile_z_log2: dst_l.tiling.z_log2,
        };
        for z in 0..depth {
            let req = CopyRectLayer {
                cls_copy: screen.info.cls_copy,
                src: &src_side,
                dst: &dst_side,
                width_el: w_el,
                height_el: h_el,
                layer: z,
                remap: None,
            };
            if emit_copy_rect_layer(&mut push, &req).is_none() {
                bo_free(screen, &mut push_bo);
                return false;
            }
        }
    }
    let size_b = u32::try_from(push.len() * 4).unwrap_or(u32::MAX);
    let ok = submit_wait(screen, push_bo.va, size_b).is_some();
    bo_free(screen, &mut push_bo);
    ok
}

fn build_uncompressed_nil_image(screen: &NvrmScreen, res: &NvrmResource) -> Option<nil_image> {
    let p = &res.base;
    let target = p.target();
    let usage = NIL_IMAGE_USAGE_UNCOMPRESSED_BIT
        | if target == PIPE_TEXTURE_3D {
            NIL_IMAGE_USAGE_2D_VIEW_BIT
        } else {
            0
        };
    let info = nil_image_init_info {
        dim: image_dim_for_target(target),
        format: nil_format {
            p_format: res.image.format.p_format,
        },
        extent_px: nil_Extent4D_Pixels {
            width: p.width0,
            height: p.height0,
            depth: u32::from(p.depth0),
            array_len: u32::from(p.array_size),
        },
        levels: u32::from(p.last_level) + 1,
        samples: u32::from(p.nr_samples).max(1),
        usage: u8::try_from(usage).unwrap_or(0),
        modifier: DRM_FORMAT_MOD_INVALID,
        explicit_row_stride_B: 0,
        max_alignment_B: 0,
    };
    let mut uncomp = MaybeUninit::<nil_image>::zeroed();
    // SAFETY: `screen.info` and `info` are valid; `uncomp` is writable output.
    if !unsafe { nil_image_init(&raw const screen.info, uncomp.as_mut_ptr(), &raw const info) } {
        return None;
    }
    // SAFETY: `nil_image_init` succeeded and initialized `uncomp`.
    Some(unsafe { uncomp.assume_init() })
}

fn rebind_uncompressed_backing(
    screen: &NvrmScreen,
    res: &mut NvrmResource,
    new_mem: nv_rm_abi::NvRmMemoryId,
    pte_kind: u8,
) -> bool {
    let old_mem = res.bo.mem;
    // SAFETY: all GPU work referencing `res.bo.va` completed before this unbind.
    let unbind_status = unsafe { nv_rm_unbind(screen.rm, res.bo.mapping) };
    if unbind_status != 0 {
        log_err(format_args!(
            "decompress_resource_in_place: nv_rm_unbind failed: {unbind_status}"
        ));
        // SAFETY: freeing unused `new_mem`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, new_mem) };
        return false;
    }
    let mut new_mapping = NvRmMappingId::default();
    // SAFETY: `res.bo.va` is still owned by `res` and freshly unbound.
    let bind_status = unsafe {
        nv_rm_bind(
            screen.rm,
            new_mem,
            0,
            res.bo.size,
            res.bo.va,
            u32::from(pte_kind),
            &raw mut new_mapping,
        )
    };
    if bind_status != 0 {
        log_err(format_args!(
            "decompress_resource_in_place: rebind at 0x{:x} failed: {bind_status}",
            res.bo.va
        ));
        // SAFETY: freeing unused `new_mem`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, new_mem) };
        return false;
    }
    // SAFETY: `old_mem` is unbound and no GPU work references it.
    let _: i32 = unsafe { nv_rm_free(screen.rm, old_mem) };
    res.bo.mem = new_mem;
    res.bo.mapping = new_mapping;
    res.image.pte_kind = pte_kind;
    res.compressed = false;
    true
}

/// Decompresses a compressible VRAM image in place while keeping its GPU VA unchanged so
/// existing sampler/image TIC descriptors remain valid after dma-buf export.
pub(crate) fn decompress_resource_in_place(
    screen: &NvrmScreen,
    pctx: *mut pipe_context,
    res: &mut NvrmResource,
) -> bool {
    if !res.compressed || !res.tiled {
        return true;
    }
    if !pctx.is_null() {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.flush_self(core::ptr::null_mut(), 0);
        if !wait_token(screen, ctx.last_token) {
            return false;
        }
    }
    if !wait_token(screen, res.last_token.load(Ordering::Acquire)) {
        return false;
    }
    let Some(uncomp_img) = build_uncompressed_nil_image(screen, res) else {
        return false;
    };

    let size = res.bo.size;
    let align = u64::from(uncomp_img.align_B).max(1u64 << 16);
    let mut alloc = NvRmAllocation::default();
    // SAFETY: `screen.rm` is a live RM device.
    let status = unsafe {
        nv_rm_alloc(
            screen.rm,
            size,
            align,
            NV_RM_PLACEMENT_VRAM,
            0,
            0,
            &raw mut alloc,
        )
    };
    if status != 0 {
        log_err(format_args!(
            "decompress_resource_in_place: nv_rm_alloc({size}) failed: {status}"
        ));
        return false;
    }

    let tmp_va = screen
        .va_heap
        .lock()
        .map_or(0, |mut h| h.alloc(size, align));
    if tmp_va == 0 {
        // SAFETY: freeing freshly allocated `alloc.id`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    }
    let mut tmp_mapping = NvRmMappingId::default();
    // SAFETY: `alloc.id` is live; `tmp_va` is exclusively reserved.
    let status = unsafe {
        nv_rm_bind(
            screen.rm,
            alloc.id,
            0,
            size,
            tmp_va,
            u32::from(uncomp_img.pte_kind),
            &raw mut tmp_mapping,
        )
    };
    if status != 0 {
        if let Ok(mut heap) = screen.va_heap.lock() {
            heap.free(tmp_va, size);
        }
        // SAFETY: freeing freshly allocated `alloc.id`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    }

    let copy_ok = copy_tiled_image_levels_sync(screen, res, &uncomp_img, tmp_va);
    // SAFETY: `copy_tiled_image_levels_sync` drained or aborted before unbinding `tmp_va`.
    let _: i32 = unsafe { nv_rm_unbind(screen.rm, tmp_mapping) };
    if let Ok(mut heap) = screen.va_heap.lock() {
        heap.free(tmp_va, size);
    }
    if !copy_ok {
        // SAFETY: freeing freshly allocated `alloc.id`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return false;
    }

    rebind_uncompressed_backing(screen, res, alloc.id, uncomp_img.pte_kind)
}

fn resource_get_handle_inner(
    screen: &NvrmScreen,
    pctx: *mut pipe_context,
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
    if res.compressed && !decompress_resource_in_place(screen, pctx, res) {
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
    pctx: *mut pipe_context,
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
            resource_get_handle_inner(screen, pctx, res, wh)
        },
    )
}

extern "C" fn resource_get_param_cb(
    pscreen: *mut pipe_screen,
    pctx: *mut pipe_context,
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
                    if !resource_get_handle_inner(screen, pctx, res, &mut wh) {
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
