// SPDX-License-Identifier: MIT
//! Copy-engine transfers (`resource_copy_region`, tiled/linear staging copies, buffer copies).

use core::ffi::c_uint;

use nv_rm_core::conv::usize_from_u32;
use nvrm_logic::emit::{
    CopyRectLayer, CopySide, emit_copy_buffer, emit_copy_rect_layer, emit_copy_remap,
    emit_flush_shader_data, emit_invalidate_mme_data, emit_invalidate_shader_data, emit_render_wfi,
};
use nvrm_logic::state::{CopyRemap, Inval, copy_buffer_dw};
use nvrm_sys::{
    NIL_GOB_TYPE_LINEAR, NIL_IMAGE_DIM_3D, PIPE_BUFFER, PIPE_FORMAT_S8_UINT_Z24_UNORM,
    PIPE_FORMAT_Z16_UNORM_S8_UINT, PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
    nil_Extent4D_Elements, nil_Extent4D_Pixels, nil_Offset4D_Pixels, nil_extent4d_px_to_el,
    nil_image, nil_image_level_extent_px, nil_offset4d_px_to_el, pipe_box, pipe_context,
    pipe_format, pipe_resource,
};

use crate::bo::wait_token;
use crate::context::{NvrmContext, fb_shadow_end, keep};
use crate::diag::{Diag, fatal};
use crate::format::{blockheight, blocksize, blockwidth, nblocksx, nblocksy, short_name};
use crate::resource::NvrmResource;
use crate::screen::NvrmScreen;

/// Records one 3D `WAIT_FOR_IDLE` into the open batch.
pub(crate) fn push_render_wfi(ctx: &mut NvrmContext) {
    let mut push = ctx.push_begin(2);
    emit_render_wfi(&mut push);
    ctx.push_end(push);
}

/// Records pitch buffer copy launches chunked at 1 MiB per push.
pub(crate) fn push_copy_buffer(ctx: &mut NvrmContext, mut dst: u64, mut src: u64, mut size_b: u64) {
    while size_b > 0 {
        let n = size_b.min(8 << 17);
        let dw = copy_buffer_dw(n);
        let mut push = ctx.push_begin(dw);
        emit_copy_buffer(&mut push, dst, src, n);
        ctx.push_end(push);
        dst += n;
        src += n;
        size_b -= n;
    }
}

/// Records copy-engine transfers between a tiled NIL image plane and a linear buffer.
#[expect(
    clippy::too_many_arguments,
    reason = "matches Gallium plane/box/linear transfer parameters"
)]
pub(crate) fn copy_image_linear_plane(
    ctx: &mut NvrmContext,
    img: &nil_image,
    va: u64,
    format: pipe_format,
    level: u32,
    box_: &pipe_box,
    linear_va: u64,
    linear_stride: u32,
    linear_layer_stride: u64,
    to_image: bool,
) {
    // SAFETY: `ctx.base.screen` is live.
    let cls_copy = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
        .info
        .cls_copy;
    let lvl = &img.levels[usize_from_u32(level)];
    if lvl.tiling.gob_type == NIL_GOB_TYPE_LINEAR {
        fatal(format_args!(
            "copy: linear-tiled image level reached the tiled copy path"
        ));
    }
    let bpp = blocksize(format);
    // SAFETY: `img` is a valid NIL image and `level < img.num_levels`.
    let lext = unsafe { nil_image_level_extent_px(img, level) };
    let lext_h_el = nblocksy(format, lext.height);
    let x_el = u32::try_from(box_.x).unwrap_or(0) / blockwidth(format);
    let y_el = u32::try_from(box_.y).unwrap_or(0) / blockheight(format);
    let w_el = nblocksx(format, u32::try_from(box_.width).unwrap_or(0));
    let h_el = nblocksy(format, u32::try_from(box_.height).unwrap_or(0));
    let is_3d = img.dim == NIL_IMAGE_DIM_3D;
    let depth = u32::try_from(box_.depth).unwrap_or(0);
    let box_z = u32::try_from(box_.z).unwrap_or(0);

    let tiled_side = CopySide {
        base_addr: va + lvl.offset_B,
        is_3d,
        off_x_el: x_el,
        off_y_el: y_el,
        off_z: if is_3d { box_z } else { 0 },
        off_a: if is_3d { 0 } else { box_z },
        ext_w_el: lvl.row_stride_B / bpp,
        ext_h_el: lext_h_el,
        ext_d: if is_3d { lext.depth } else { 1 },
        bpp,
        row_stride: lvl.row_stride_B,
        array_stride: img.array_stride_B,
        gob_type: lvl.tiling.gob_type,
        tile_y_log2: lvl.tiling.y_log2,
        tile_z_log2: lvl.tiling.z_log2,
    };
    let linear_side = CopySide {
        base_addr: linear_va,
        is_3d: false,
        off_x_el: 0,
        off_y_el: 0,
        off_z: 0,
        off_a: 0,
        ext_w_el: w_el,
        ext_h_el: h_el,
        ext_d: 1,
        bpp,
        row_stride: linear_stride,
        array_stride: linear_layer_stride,
        gob_type: NIL_GOB_TYPE_LINEAR,
        tile_y_log2: 0,
        tile_z_log2: 0,
    };
    let (src, dst) = if to_image {
        (&linear_side, &tiled_side)
    } else {
        (&tiled_side, &linear_side)
    };
    for z in 0..depth {
        let mut push = ctx.push_begin(40);
        let req = CopyRectLayer {
            cls_copy,
            src,
            dst,
            width_el: w_el,
            height_el: h_el,
            layer: z,
            remap: None,
        };
        if emit_copy_rect_layer(&mut push, &req).is_none() {
            fatal(format_args!(
                "GOB type {} has no Blackwell copy-engine kind",
                lvl.tiling.gob_type
            ));
        }
        ctx.push_end(push);
    }
}

/// Asynchronous staging-to-image upload recorded inline into the open batch.
#[expect(
    clippy::too_many_arguments,
    reason = "matches Gallium upload plane parameters"
)]
pub(crate) fn copy_image_upload_plane(
    ctx: &mut NvrmContext,
    img: &nil_image,
    va: u64,
    format: pipe_format,
    keep_res: *mut pipe_resource,
    level: u32,
    box_: &pipe_box,
    staging: *mut pipe_resource,
    linear_stride: u32,
    linear_layer_stride: u64,
) {
    keep(ctx, keep_res);
    keep(ctx, staging);
    // SAFETY: `staging` is a live `NvrmResource`.
    let st_va = unsafe { NvrmResource::from_pipe(staging) }.bo.va;
    push_render_wfi(ctx);
    copy_image_linear_plane(
        ctx,
        img,
        va,
        format,
        level,
        box_,
        st_va,
        linear_stride,
        linear_layer_stride,
        true,
    );
    ctx.inval.insert(Inval::TEX_DATA);
}

/// Synchronous image-to-linear or linear-to-image copy flushing and waiting on the GPU.
#[expect(
    clippy::too_many_arguments,
    reason = "matches Gallium sync transfer parameters"
)]
pub(crate) fn copy_image_linear_plane_sync(
    ctx: &mut NvrmContext,
    img: &nil_image,
    va: u64,
    format: pipe_format,
    level: u32,
    box_: &pipe_box,
    linear_va: u64,
    linear_stride: u32,
    linear_layer_stride: u64,
    to_image: bool,
) {
    ctx.flush_self(core::ptr::null_mut(), 0);
    push_render_wfi(ctx);
    copy_image_linear_plane(
        ctx,
        img,
        va,
        format,
        level,
        box_,
        linear_va,
        linear_stride,
        linear_layer_stride,
        to_image,
    );
    ctx.flush_self(core::ptr::null_mut(), 0);
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    if !wait_token(screen, ctx.last_token) {
        fatal(format_args!("copy-engine image transfer did not complete"));
    }
}

fn copy_rect_image(img: &nil_image, va: u64, level: u32, x: u32, y: u32, z: u32) -> CopySide {
    let is_3d = img.dim == NIL_IMAGE_DIM_3D;
    // SAFETY: `img` is a valid NIL image and `level < img.num_levels`.
    let lext = unsafe { nil_image_level_extent_px(img, level) };
    let off_px = nil_Offset4D_Pixels {
        x,
        y,
        z: if is_3d { z } else { 0 },
        a: if is_3d { 0 } else { z },
    };
    // SAFETY: pure NIL coordinate conversion.
    let off_el = unsafe { nil_offset4d_px_to_el(off_px, img.format, img.sample_layout) };
    // SAFETY: pure NIL coordinate conversion.
    let ext_el = unsafe { nil_extent4d_px_to_el(lext, img.format, img.sample_layout) };
    let lvl = &img.levels[usize_from_u32(level)];
    CopySide {
        base_addr: va + lvl.offset_B,
        is_3d,
        off_x_el: off_el.x,
        off_y_el: off_el.y,
        off_z: off_el.z,
        off_a: off_el.a,
        ext_w_el: ext_el.width,
        ext_h_el: ext_el.height,
        ext_d: ext_el.depth,
        bpp: blocksize(img.format.p_format),
        row_stride: lvl.row_stride_B,
        array_stride: img.array_stride_B,
        gob_type: lvl.tiling.gob_type,
        tile_y_log2: lvl.tiling.y_log2,
        tile_z_log2: lvl.tiling.z_log2,
    }
}

fn copy_rect_linear(res: &NvrmResource, x: u32, y: u32) -> CopySide {
    let fmt = res.base.format();
    CopySide {
        base_addr: res.bo.va + u64::from(res.plane_offset_b),
        is_3d: false,
        off_x_el: x / blockwidth(fmt),
        off_y_el: y / blockheight(fmt),
        off_z: 0,
        off_a: 0,
        ext_w_el: nblocksx(fmt, res.base.width0),
        ext_h_el: nblocksy(fmt, res.base.height0),
        ext_d: 1,
        bpp: blocksize(fmt),
        row_stride: res.stride,
        array_stride: 0,
        gob_type: NIL_GOB_TYPE_LINEAR,
        tile_y_log2: 0,
        tile_z_log2: 0,
    }
}

fn copy_side(res: &NvrmResource, stencil: bool, level: u32, x: u32, y: u32, z: u32) -> CopySide {
    if !res.tiled {
        copy_rect_linear(res, x, y)
    } else if stencil {
        copy_rect_image(&res.stencil_image, res.stencil_bo.va, level, x, y, z)
    } else {
        copy_rect_image(&res.image, res.bo.va, level, x, y, z)
    }
}

fn copy_rect(
    ctx: &mut NvrmContext,
    src: &CopySide,
    dst: &CopySide,
    extent_el: nil_Extent4D_Elements,
    remap: Option<CopyRemap>,
) {
    // SAFETY: `ctx.base.screen` is live.
    let cls_copy = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
        .info
        .cls_copy;
    if let Some(rm) = remap {
        let mut push = ctx.push_begin(2);
        emit_copy_remap(&mut push, rm);
        ctx.push_end(push);
    } else if src.bpp != dst.bpp {
        fatal(format_args!(
            "copy: byte copy between {} B and {} B elements",
            src.bpp, dst.bpp
        ));
    }

    let layers = extent_el.depth.max(extent_el.array_len);
    for z in 0..layers {
        let mut push = ctx.push_begin(31);
        let req = CopyRectLayer {
            cls_copy,
            src,
            dst,
            width_el: extent_el.width,
            height_el: extent_el.height,
            layer: z,
            remap,
        };
        if emit_copy_rect_layer(&mut push, &req).is_none() {
            fatal(format_args!(
                "copy: GOB type has no Blackwell copy-engine kind"
            ));
        }
        ctx.push_end(push);
    }
}

fn copy_texture(
    ctx: &mut NvrmContext,
    dst: &NvrmResource,
    dst_level: u32,
    dst_origin: [u32; 3],
    src: &NvrmResource,
    src_level: u32,
    box_: &pipe_box,
) {
    let [dx, dy, dz] = dst_origin;
    let src_pf = if src.tiled {
        src.image.format.p_format
    } else {
        src.base.format()
    };
    let src_3d = src.tiled && src.image.dim == NIL_IMAGE_DIM_3D;
    let bw = u32::try_from(box_.width).unwrap_or(0);
    let bh = u32::try_from(box_.height).unwrap_or(0);
    let bd = u32::try_from(box_.depth).unwrap_or(0);
    let bx = u32::try_from(box_.x).unwrap_or(0);
    let by = u32::try_from(box_.y).unwrap_or(0);
    let bz = u32::try_from(box_.z).unwrap_or(0);

    let ext_px = nil_Extent4D_Pixels {
        width: bw,
        height: bh,
        depth: if src_3d { bd } else { 1 },
        array_len: if src_3d { 1 } else { bd },
    };

    if src.separate_zs || dst.separate_zs {
        if !src.separate_zs || !dst.separate_zs || src.base.format() != dst.base.format() {
            fatal(format_args!(
                "copy: separate depth/stencil {} -> {} needs one combined format on both sides",
                short_name(src.base.format()),
                short_name(dst.base.format())
            ));
        }
        for plane in [false, true] {
            let pimg = if plane {
                &src.stencil_image
            } else {
                &src.image
            };
            let s_side = copy_side(src, plane, src_level, bx, by, bz);
            let d_side = copy_side(dst, plane, dst_level, dx, dy, dz);
            // SAFETY: pure NIL coordinate conversion.
            let extent_el =
                unsafe { nil_extent4d_px_to_el(ext_px, pimg.format, pimg.sample_layout) };
            copy_rect(ctx, &s_side, &d_side, extent_el, None);
        }
        return;
    }

    let extent_el = if src.tiled {
        // SAFETY: pure NIL coordinate conversion.
        unsafe { nil_extent4d_px_to_el(ext_px, src.image.format, src.image.sample_layout) }
    } else {
        nil_Extent4D_Elements {
            width: nblocksx(src_pf, bw),
            height: nblocksy(src_pf, bh),
            depth: 1,
            array_len: bd,
        }
    };

    let s_side = copy_side(src, false, src_level, bx, by, bz);
    let d_side = copy_side(dst, false, dst_level, dx, dy, dz);
    let remap = match src_pf {
        PIPE_FORMAT_Z24_UNORM_S8_UINT | PIPE_FORMAT_Z32_FLOAT_S8X24_UINT => None,
        PIPE_FORMAT_Z16_UNORM_S8_UINT | PIPE_FORMAT_S8_UINT_Z24_UNORM => {
            fatal(format_args!(
                "copy: packed depth/stencil {} is unsupported",
                short_name(src_pf)
            ));
        }
        _ => match CopyRemap::for_format_bpp(s_side.bpp, d_side.bpp, blocksize(src_pf)) {
            Some(rm) => Some(rm),
            None => fatal(format_args!(
                "copy: {}/{} B elements cannot remap with format {}",
                s_side.bpp,
                d_side.bpp,
                short_name(src_pf)
            )),
        },
    };
    copy_rect(ctx, &s_side, &d_side, extent_el, remap);
}

extern "C" fn resource_copy_region_cb(
    pctx: *mut pipe_context,
    pdst: *mut pipe_resource,
    dst_level: c_uint,
    dx: c_uint,
    dy: c_uint,
    dz: c_uint,
    psrc: *mut pipe_resource,
    src_level: c_uint,
    src_box: *const pipe_box,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_resource_copy_region", || {
        if pdst.is_null() || psrc.is_null() || src_box.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        // SAFETY: `pdst` and `psrc` are live `NvrmResource`s.
        let dst = unsafe { NvrmResource::from_pipe(pdst) };
        // SAFETY: `psrc` is a live `NvrmResource`.
        let src = unsafe { NvrmResource::from_pipe(psrc) };
        // SAFETY: `src_box` is valid.
        let box_ = unsafe { *src_box };

        let buffer = src.base.target() == PIPE_BUFFER;
        if buffer != (dst.base.target() == PIPE_BUFFER) {
            fatal(format_args!(
                "resource_copy_region between a buffer and a texture"
            ));
        }
        if !buffer && (src.base.nr_samples > 1) != (dst.base.nr_samples > 1) {
            fatal(format_args!(
                "resource_copy_region between {} and {} samples",
                src.base.nr_samples, dst.base.nr_samples
            ));
        }
        if !buffer && !dst.tiled && dst.plane_offset_b != 0 {
            fatal(format_args!("resource_copy_region into a YUV plane import"));
        }

        if !buffer && (!src.tiled || !dst.tiled) && (ctx.shadow_written || ctx.shadow_loaded) {
            fb_shadow_end(ctx);
            ctx.shadow_loaded = false;
        }

        keep(ctx, psrc);
        keep(ctx, pdst);

        {
            let mut push = ctx.push_begin(4);
            emit_flush_shader_data(&mut push);
            ctx.push_end(push);
        }
        if buffer {
            let src_x = u64::try_from(box_.x).unwrap_or(0);
            let width = u64::try_from(box_.width).unwrap_or(0);
            push_copy_buffer(ctx, dst.bo.va + u64::from(dx), src.bo.va + src_x, width);
        } else {
            copy_texture(ctx, dst, dst_level, [dx, dy, dz], src, src_level, &box_);
        }
        {
            // SAFETY: `ctx.base.screen` is live.
            let info = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }.info;
            let mut push = ctx.push_begin(16);
            emit_invalidate_shader_data(&mut push, info.cls_compute);
            if buffer {
                emit_invalidate_mme_data(&mut push, info.cls_eng3d);
            }
            ctx.push_end(push);
        }
    });
}

/// Wires `resource_copy_region` onto `pipe_context`.
pub(crate) fn init_copy_functions(pctx: &mut pipe_context) {
    pctx.resource_copy_region = Some(resource_copy_region_cb);
}
