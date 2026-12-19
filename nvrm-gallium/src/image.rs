// SPDX-License-Identifier: MIT
//! Shader storage images (`set_shader_images`, storage TIC generation, `texture_barrier`).

use core::ffi::c_uint;

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_logic::emit::emit_texture_barrier;
use nvrm_logic::state::{Dirty, MAX_IMAGES, NUM_SHADER_STAGES};
use nvrm_sys::{
    NIL_VIEW_TYPE_1D, NIL_VIEW_TYPE_1D_ARRAY, NIL_VIEW_TYPE_2D, NIL_VIEW_TYPE_2D_ARRAY,
    NIL_VIEW_TYPE_3D, PIPE_BUFFER, PIPE_SWIZZLE_W, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z,
    PIPE_TEXTURE_1D, PIPE_TEXTURE_1D_ARRAY, PIPE_TEXTURE_2D, PIPE_TEXTURE_2D_ARRAY,
    PIPE_TEXTURE_3D, PIPE_TEXTURE_CUBE, PIPE_TEXTURE_CUBE_ARRAY, PIPE_TEXTURE_RECT,
    mesa_shader_stage, nil_format, nil_format_supports_storage, nil_image_3d_level_as_2d_array,
    nil_image_for_level, nil_image_view_descriptor, nil_view, nil_view_type,
    nvrm_mesa_pipe_resource_reference, pipe_context, pipe_image_view, pipe_texture_target,
};

use crate::context::NvrmContext;
use crate::diag::{Diag, fatal};
use crate::format::{is_depth_or_stencil, short_name};
use crate::resource::NvrmResource;
use crate::screen::NvrmScreen;

fn image_view_type(target: pipe_texture_target, layered: bool) -> nil_view_type {
    match target {
        PIPE_TEXTURE_1D => NIL_VIEW_TYPE_1D,
        PIPE_TEXTURE_1D_ARRAY => {
            if layered {
                NIL_VIEW_TYPE_1D_ARRAY
            } else {
                NIL_VIEW_TYPE_1D
            }
        }
        PIPE_TEXTURE_2D | PIPE_TEXTURE_RECT => NIL_VIEW_TYPE_2D,
        PIPE_TEXTURE_2D_ARRAY | PIPE_TEXTURE_CUBE | PIPE_TEXTURE_CUBE_ARRAY => {
            if layered {
                NIL_VIEW_TYPE_2D_ARRAY
            } else {
                NIL_VIEW_TYPE_2D
            }
        }
        PIPE_TEXTURE_3D => NIL_VIEW_TYPE_3D,
        _ => fatal(format_args!(
            "shader image of texture target {target} is not implemented"
        )),
    }
}

fn image_tic(screen: &NvrmScreen, iv: &pipe_image_view) -> [u32; 8] {
    // SAFETY: caller ensures `iv.resource` is non-null.
    let res = unsafe { NvrmResource::from_pipe(iv.resource) };
    let target = res.base.target();
    if target == PIPE_BUFFER {
        fatal(format_args!(
            "buffer images (imageBuffer, OES_texture_buffer) are not implemented"
        ));
    }
    if !res.tiled {
        fatal(format_args!(
            "shader image of a linear resource is not implemented"
        ));
    }
    if res.base.nr_samples > 1 {
        fatal(format_args!(
            "multisampled shader images are not exposed (max_image_samples 0)"
        ));
    }
    if res.separate_zs || is_depth_or_stencil(iv.format) {
        fatal(format_args!(
            "depth/stencil shader image {} is not supported",
            short_name(iv.format)
        ));
    }
    // SAFETY: `screen.info` is valid.
    if !unsafe { nil_format_supports_storage(&raw const screen.info, iv.format) } {
        fatal(format_args!(
            "shader image format {} has no storage support (nil)",
            short_name(iv.format)
        ));
    }

    // SAFETY: `target != PIPE_BUFFER`, so `iv.u.tex` is active.
    let tex_u = unsafe { iv.u.tex };
    let first = tex_u.first_layer();
    let last = tex_u.last_layer();
    let layered = last > first || (target != PIPE_TEXTURE_3D && res.base.array_size == 1);

    let mut image = res.image;
    let mut base_addr = res.bo.va;
    let mut nv = nil_view {
        view_type: image_view_type(target, layered),
        access: 0,
        format: nil_format {
            p_format: iv.format,
        },
        base_level: tex_u.level(),
        num_levels: 1,
        base_array_layer: if target == PIPE_TEXTURE_3D { 0 } else { first },
        array_len: if target == PIPE_TEXTURE_3D {
            1
        } else {
            last - first + 1
        },
        swizzle: [
            PIPE_SWIZZLE_X,
            PIPE_SWIZZLE_Y,
            PIPE_SWIZZLE_Z,
            PIPE_SWIZZLE_W,
        ],
        min_lod_clamp: 0.0,
    };

    if target == PIPE_TEXTURE_3D
        && (tex_u.single_layer_view || (tex_u.is_2d_view_of_3d && first == last))
    {
        assert_eq!(first, last);
        let mut offset_b = 0u64;
        // SAFETY: `image` is a 3D NIL image created with `NIL_IMAGE_USAGE_2D_VIEW_BIT`.
        image = unsafe {
            nil_image_3d_level_as_2d_array(&raw const image, nv.base_level, &raw mut offset_b)
        };
        base_addr += offset_b;
        nv.view_type = NIL_VIEW_TYPE_2D;
        nv.base_level = 0;
        nv.base_array_layer = first;
        nv.array_len = 1;
    } else if target == PIPE_TEXTURE_3D {
        let mut offset_b = 0u64;
        // SAFETY: `image` is a valid NIL image and `nv.base_level < image.num_levels`.
        image = unsafe { nil_image_for_level(&raw const image, nv.base_level, &raw mut offset_b) };
        base_addr += offset_b;
        nv.base_level = 0;
        nv.base_array_layer = 0;
        nv.array_len = 1;
    }

    // SAFETY: `screen.info`, `image`, and `nv` are valid.
    let desc = unsafe {
        nil_image_view_descriptor(
            &raw const screen.info,
            &raw const image,
            &raw const nv,
            base_addr,
        )
    };
    desc.bits
}

extern "C" fn set_shader_images_cb(
    pctx: *mut pipe_context,
    shader: mesa_shader_stage,
    start: c_uint,
    count: c_uint,
    unbind_trailing: c_uint,
    images: *const pipe_image_view,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_shader_images", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        // SAFETY: `ctx.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        let max_img = const_u32_from_usize(MAX_IMAGES);
        if start + count + unbind_trailing > max_img {
            fatal(format_args!(
                "image units {start}..{} exceed {max_img}",
                start + count + unbind_trailing
            ));
        }
        let sidx = usize::try_from(shader).unwrap_or(0);
        for i in 0..(count + unbind_trailing) {
            let slot = usize_from_u32(start + i);
            let src = if !images.is_null() && i < count {
                // SAFETY: `images` has `count` entries.
                let entry_ptr = unsafe { images.add(usize_from_u32(i)) };
                // SAFETY: `entry_ptr` points to a valid `pipe_image_view`.
                Some(unsafe { &*entry_ptr })
            } else {
                None
            };
            if let Some(s) = src
                && !s.resource.is_null()
            {
                let dst = &mut ctx.images[sidx][slot];
                // SAFETY: updating refcounted resource slot.
                unsafe { nvrm_mesa_pipe_resource_reference(&raw mut dst.resource, s.resource) };
                dst.format = s.format;
                dst.access = s.access;
                dst.shader_access = s.shader_access;
                dst.u = s.u;
                ctx.image_tic[sidx][slot] = image_tic(screen, s);
            } else {
                let dst = &mut ctx.images[sidx][slot];
                // SAFETY: unbinding refcounted resource slot.
                unsafe {
                    nvrm_mesa_pipe_resource_reference(&raw mut dst.resource, core::ptr::null_mut());
                }
                ctx.image_tic[sidx][slot] = ctx.null_tic;
            }
        }
        ctx.dirty.insert(Dirty::TEXTURES);
    });
}

/// Drops all bound shader image resource references at context teardown.
pub(crate) fn image_context_destroy(ctx: &mut NvrmContext) {
    for s in 0..NUM_SHADER_STAGES {
        for i in 0..MAX_IMAGES {
            let dst = &raw mut ctx.images[s][i].resource;
            // SAFETY: dropping reference on bound image resource.
            unsafe { nvrm_mesa_pipe_resource_reference(dst, core::ptr::null_mut()) };
        }
    }
}

extern "C" fn texture_barrier_cb(pctx: *mut pipe_context, _flags: c_uint) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_texture_barrier", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let mut push = ctx.push_begin(8);
        emit_texture_barrier(&mut push);
        ctx.push_end(push);
    });
}

/// Wires `set_shader_images` and `texture_barrier` onto `pipe_context`.
pub(crate) fn init_image_functions(pctx: &mut pipe_context) {
    pctx.set_shader_images = Some(set_shader_images_cb);
    pctx.texture_barrier = Some(texture_barrier_cb);
}
