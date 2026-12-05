// SPDX-License-Identifier: MIT
//! Gallium sampler states (TSC packing), sampler views (TIC descriptors), VRAM header/sampler
//! pool ring, and per-stage texture/image handle table emission.

use core::ffi::{c_uint, c_void};

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_logic::emit::{
    DrvCbTarget, emit_cbuf_bind, emit_drv_cb_load, emit_tex_pool_write, emit_tex_pools_3d,
};
use nvrm_logic::state::{
    BATCH_RING, DRV_CB_HANDLES_B, DRV_CB_STAGE_B, DRV_CB_UNIFORM_B, Dirty, Domain, GFX_STAGES,
    GfxStage, Inval, MAX_IMAGES, MAX_TEX_UNITS, NUM_SHADER_STAGES, PackedSampler, SamplerDesc,
    TEX_CBUF_SLOT, TEX_POOL_SLOTS, cbuf_size, default_sampler_desc, pack_sampler, pack_tsc,
    tsc_for_view,
};
use nvrm_sys::{
    NIL_VIEW_TYPE_1D, NIL_VIEW_TYPE_1D_ARRAY, NIL_VIEW_TYPE_2D, NIL_VIEW_TYPE_2D_ARRAY,
    NIL_VIEW_TYPE_3D, NIL_VIEW_TYPE_CUBE, NIL_VIEW_TYPE_CUBE_ARRAY, PIPE_BUFFER,
    PIPE_FORMAT_S8_UINT, PIPE_TEXTURE_1D, PIPE_TEXTURE_1D_ARRAY, PIPE_TEXTURE_2D,
    PIPE_TEXTURE_2D_ARRAY, PIPE_TEXTURE_3D, PIPE_TEXTURE_CUBE, PIPE_TEXTURE_CUBE_ARRAY,
    PIPE_TEXTURE_RECT, mesa_shader_stage, nil_format, nil_format_supports_texturing,
    nil_image_view_descriptor, nil_null_descriptor, nil_view, nil_view_type,
    nvrm_mesa_pipe_resource_reference, nvrm_mesa_pipe_sampler_view_reference,
    nvrm_mesa_u_default_sampler_view_release, pipe_context, pipe_resource, pipe_sampler_state,
    pipe_sampler_view, pipe_texture_target, u_default_get_sample_position, u_upload_data_ref,
};

use crate::bo::{Bo, bo_alloc, bo_free};
use crate::context::{NvrmContext, PushGuard, keep};
use crate::diag::{Diag, fatal};
use crate::draw::NvrmShader;
use crate::format::{depth_only, has_depth, has_stencil, is_srgb, short_name};
use crate::image::{image_context_destroy, init_image_functions};
use crate::object::{BaseObject, from_base, into_base_ptr, take_from_base};
use crate::resource::NvrmResource;
use crate::screen::NvrmScreen;

/// Driver sampler-view CSO embedding Mesa's `pipe_sampler_view` at offset 0.
#[repr(C)]
pub(crate) struct NvrmSamplerView {
    pub(crate) base: pipe_sampler_view,
    pub(crate) tic: [u32; 8],
}

// SAFETY: `#[repr(C)]` with `pipe_sampler_view` at offset 0.
unsafe impl BaseObject for NvrmSamplerView {
    type Base = pipe_sampler_view;
}

/// Driver sampler CSO holding pre-packed TSC words plus sRGB-alpha border variants.
pub(crate) struct NvrmSampler {
    pub(crate) packed: PackedSampler,
}

fn sampler_desc_from_pipe(s: &pipe_sampler_state) -> SamplerDesc {
    // SAFETY: `border_color.f` and `border_color.ui` are fixed-size union members.
    let border_f = unsafe { s.border_color.f };
    // SAFETY: `border_color.ui` is a fixed-size union member.
    let border_ui = unsafe { s.border_color.ui };
    SamplerDesc {
        wrap_s: s.wrap_s(),
        wrap_t: s.wrap_t(),
        wrap_r: s.wrap_r(),
        compare_mode: s.compare_mode(),
        compare_func: s.compare_func(),
        max_anisotropy: s.max_anisotropy(),
        mag_img_filter: s.mag_img_filter(),
        min_img_filter: s.min_img_filter(),
        min_mip_filter: s.min_mip_filter(),
        seamless_cube_map: s.seamless_cube_map() != 0,
        reduction_mode: s.reduction_mode(),
        lod_bias: s.lod_bias,
        unnormalized_coords: s.unnormalized_coords() != 0,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
        border_color_f: border_f,
        border_color_u: border_ui,
    }
}

extern "C" fn create_sampler_state_cb(
    pctx: *mut pipe_context,
    state: *const pipe_sampler_state,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>(
        "nvrm_create_sampler_state",
        None,
        core::ptr::null_mut,
        || {
            if state.is_null() {
                return core::ptr::null_mut();
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe(pctx) };
            // SAFETY: `ctx.base.screen` is live.
            let cls_eng3d = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
                .info
                .cls_eng3d;
            // SAFETY: `state` is a valid sampler state.
            let desc = sampler_desc_from_pipe(unsafe { &*state });
            let Some(packed) = pack_sampler(cls_eng3d, &desc) else {
                fatal(format_args!(
                    "texture wrap mode ({}/{}/{}) unknown",
                    desc.wrap_s, desc.wrap_t, desc.wrap_r
                ));
            };
            Box::into_raw(Box::new(NvrmSampler { packed })).cast()
        },
    )
}

extern "C" fn bind_sampler_states_cb(
    pctx: *mut pipe_context,
    shader: mesa_shader_stage,
    start: c_uint,
    count: c_uint,
    states: *mut *mut c_void,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_sampler_states", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let max_u = const_u32_from_usize(MAX_TEX_UNITS);
        if start + count > max_u {
            fatal(format_args!(
                "sampler units {start}..{} exceed {max_u}",
                start + count
            ));
        }
        let sidx = usize::try_from(shader).unwrap_or(0);
        for i in 0..count {
            let ptr = if states.is_null() {
                core::ptr::null_mut()
            } else {
                // SAFETY: `states` has `count` entries.
                let slot_ptr = unsafe { states.add(usize_from_u32(i)) };
                // SAFETY: `slot_ptr` points to a valid sampler state pointer.
                unsafe { *slot_ptr }.cast::<NvrmSampler>()
            };
            ctx.samplers[sidx][usize_from_u32(start + i)] = ptr;
        }
        ctx.dirty.insert(Dirty::TEXTURES);
    });
}

extern "C" fn delete_sampler_state_cb(pctx: *mut pipe_context, state: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_sampler_state", || {
        if state.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let target = state.cast::<NvrmSampler>();
        for stage in &mut ctx.samplers {
            for slot in stage.iter_mut() {
                if *slot == target {
                    *slot = core::ptr::null_mut();
                }
            }
        }
        // SAFETY: `target` was created by `Box::into_raw` in `create_sampler_state_cb`.
        drop(unsafe { Box::from_raw(target) });
    });
}

// ---- TIC / sampler views ----------------------------------------------------

fn view_type(target: pipe_texture_target) -> nil_view_type {
    match target {
        PIPE_TEXTURE_1D => NIL_VIEW_TYPE_1D,
        PIPE_TEXTURE_1D_ARRAY => NIL_VIEW_TYPE_1D_ARRAY,
        PIPE_TEXTURE_2D | PIPE_TEXTURE_RECT => NIL_VIEW_TYPE_2D,
        PIPE_TEXTURE_2D_ARRAY => NIL_VIEW_TYPE_2D_ARRAY,
        PIPE_TEXTURE_3D => NIL_VIEW_TYPE_3D,
        PIPE_TEXTURE_CUBE => NIL_VIEW_TYPE_CUBE,
        PIPE_TEXTURE_CUBE_ARRAY => NIL_VIEW_TYPE_CUBE_ARRAY,
        _ => fatal(format_args!(
            "sampler view target {target} is not implemented"
        )),
    }
}

extern "C" fn create_sampler_view_cb(
    pctx: *mut pipe_context,
    pres: *mut pipe_resource,
    templ: *const pipe_sampler_view,
) -> *mut pipe_sampler_view {
    nv_ffi::guard::<Diag, _>(
        "nvrm_create_sampler_view",
        None,
        core::ptr::null_mut,
        || {
            if pres.is_null() || templ.is_null() {
                return core::ptr::null_mut();
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe(pctx) };
            // SAFETY: `ctx.base.screen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
            // SAFETY: `pres` is a live `NvrmResource`.
            let res = unsafe { NvrmResource::from_pipe(pres) };
            // SAFETY: `templ` is a valid sampler view template.
            let t = unsafe { *templ };

            if res.base.target() == PIPE_BUFFER || (!res.tiled && !res.linear_image) {
                let kind = if res.base.target() == PIPE_BUFFER {
                    "buffer"
                } else {
                    "linear"
                };
                fatal(format_args!(
                    "sampler view of a {kind} resource is not implemented"
                ));
            }
            let fmt = t.format();
            // SAFETY: `screen.info` is valid.
            if !unsafe { nil_format_supports_texturing(&raw const screen.info, fmt) } {
                fatal(format_args!(
                    "sampler view format {} is not texturable (nil)",
                    short_name(fmt)
                ));
            }

            let mut base = t;
            base.reference.count = 1;
            base.texture = core::ptr::null_mut();
            // SAFETY: taking reference on `pres` for `base.texture`.
            unsafe { nvrm_mesa_pipe_resource_reference(&raw mut base.texture, pres) };
            base.context = pctx;

            let target = t.target();
            // SAFETY: `pres` is a texture (non-buffer), so `u.tex` is active.
            let tex_u = unsafe { t.u.tex };
            let first_lvl = tex_u.first_level();
            let last_lvl = tex_u.last_level();
            let first_layer = tex_u.first_layer();
            let last_layer = tex_u.last_layer();

            let stencil_view = res.separate_zs && has_stencil(fmt) && !has_depth(fmt);
            let view_fmt = if stencil_view {
                PIPE_FORMAT_S8_UINT
            } else if res.separate_zs && has_depth(fmt) {
                depth_only(fmt)
            } else {
                fmt
            };

            let nv = nil_view {
                view_type: view_type(target),
                access: 0,
                format: nil_format { p_format: view_fmt },
                base_level: first_lvl,
                num_levels: last_lvl - first_lvl + 1,
                base_array_layer: if target == PIPE_TEXTURE_3D {
                    0
                } else {
                    first_layer
                },
                array_len: if target == PIPE_TEXTURE_3D {
                    1
                } else {
                    last_layer - first_layer + 1
                },
                swizzle: [t.swizzle_r(), t.swizzle_g(), t.swizzle_b(), t.swizzle_a()],
                min_lod_clamp: 0.0,
            };
            let img_ptr = if stencil_view {
                &raw const res.stencil_image
            } else {
                &raw const res.image
            };
            let va = if stencil_view {
                res.stencil_bo.va
            } else {
                res.bo.va + u64::from(res.plane_offset_b)
            };
            // SAFETY: `screen.info`, `img_ptr`, and `nv` are valid.
            let desc = unsafe {
                nil_image_view_descriptor(&raw const screen.info, img_ptr, &raw const nv, va)
            };
            into_base_ptr(NvrmSamplerView {
                base,
                tic: desc.bits,
            })
        },
    )
}

extern "C" fn sampler_view_destroy_cb(_pctx: *mut pipe_context, pview: *mut pipe_sampler_view) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_sampler_view_destroy", || {
        // SAFETY: `pview` was created by `create_sampler_view_cb` and its refcount reached 0.
        let Some(mut view) = (unsafe { take_from_base::<NvrmSamplerView>(pview) }) else {
            return;
        };
        // SAFETY: dropping our reference on `view.base.texture`.
        unsafe {
            nvrm_mesa_pipe_resource_reference(&raw mut view.base.texture, core::ptr::null_mut());
        }
    });
}

extern "C" fn set_sampler_views_cb(
    pctx: *mut pipe_context,
    shader: mesa_shader_stage,
    start: c_uint,
    num: c_uint,
    unbind_trailing: c_uint,
    views: *mut *mut pipe_sampler_view,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_sampler_views", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let max_u = const_u32_from_usize(MAX_TEX_UNITS);
        if start + num + unbind_trailing > max_u {
            fatal(format_args!(
                "sampler view units {start}..{} exceed {max_u}",
                start + num + unbind_trailing
            ));
        }
        let sidx = usize::try_from(shader).unwrap_or(0);
        for i in 0..num {
            let v = if views.is_null() {
                core::ptr::null_mut()
            } else {
                // SAFETY: `views` has `num` entries.
                let slot_ptr = unsafe { views.add(usize_from_u32(i)) };
                // SAFETY: `slot_ptr` points to a valid sampler view pointer.
                unsafe { *slot_ptr }
            };
            let dst = &raw mut ctx.views[sidx][usize_from_u32(start + i)];
            // SAFETY: updating refcounted sampler view slot.
            unsafe { nvrm_mesa_pipe_sampler_view_reference(dst, v) };
        }
        for i in 0..unbind_trailing {
            let dst = &raw mut ctx.views[sidx][usize_from_u32(start + num + i)];
            // SAFETY: unbinding trailing sampler view slot.
            unsafe { nvrm_mesa_pipe_sampler_view_reference(dst, core::ptr::null_mut()) };
        }
        ctx.dirty.insert(Dirty::TEXTURES);
    });
}

// ---- Context texture/driver-cbuf pools --------------------------------------

/// Initializes VRAM TIC/TSC pool ring, driver cbuf BO, and default descriptors.
pub(crate) fn texture_context_init(ctx: &mut NvrmContext) -> bool {
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    let pool_bytes = 2 * u64::from(TEX_POOL_SLOTS) * 32;
    for r in 0..BATCH_RING {
        let Some(bo) = bo_alloc(screen, pool_bytes, Domain::Vram) else {
            return false;
        };
        ctx.ring[r].tex_pool = bo;
    }
    ctx.tex_pool = ctx.ring[ctx.ring_cur].tex_pool;
    ctx.tex_slots.reset_batch();

    let drv_cb_bytes = u64::from(const_u32_from_usize(GFX_STAGES)) * u64::from(DRV_CB_STAGE_B);
    let Some(drv_cb) = bo_alloc(screen, drv_cb_bytes, Domain::Vram) else {
        return false;
    };
    ctx.drv_cb = drv_cb;

    let def = default_sampler_desc();
    let Some(def_tsc) = pack_tsc(screen.info.cls_eng3d, &def) else {
        return false;
    };
    ctx.default_tsc = def_tsc;

    // SAFETY: `screen.info` is valid; `zero_page.va` is a valid VRAM page.
    let null = unsafe { nil_null_descriptor(&raw const screen.info, screen.zero_page.va) };
    ctx.null_tic = null.bits;
    for stage in &mut ctx.image_tic {
        for slot in stage.iter_mut() {
            *slot = ctx.null_tic;
        }
    }
    true
}

/// Releases all sampler views, shader images, VRAM pools, and driver cbuf BO.
pub(crate) fn texture_context_destroy(ctx: &mut NvrmContext) {
    for s in 0..NUM_SHADER_STAGES {
        for i in 0..MAX_TEX_UNITS {
            let dst = &raw mut ctx.views[s][i];
            // SAFETY: dropping reference on bound sampler view.
            unsafe { nvrm_mesa_pipe_sampler_view_reference(dst, core::ptr::null_mut()) };
        }
    }
    image_context_destroy(ctx);
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    for slot in &mut ctx.ring {
        bo_free(screen, &mut slot.tex_pool);
    }
    ctx.tex_pool = Bo::default();
    bo_free(screen, &mut ctx.drv_cb);
}

/// Emits 3D TIC/TSC pool bindings and cache invalidations once per batch.
pub(crate) fn emit_tex_pools(ctx: &NvrmContext, push: &mut PushGuard) {
    emit_tex_pools_3d(push, ctx.tex_pool.va);
}

/// Streams newly allocated TIC/TSC pool slots into VRAM via inline-to-memory DMA.
pub(crate) fn tex_pool_write(ctx: &mut NvrmContext, push: &mut PushGuard, compute: bool) {
    let va = ctx.tex_pool.va;
    let (first, entries) = ctx.tex_slots.take_unwritten();
    emit_tex_pool_write(push, compute, va, first, entries);
}

/// Ensures room for `slots` new pool entries before opening a draw/dispatch push.
pub(crate) fn texture_reserve(ctx: &mut NvrmContext, slots: u32) {
    if ctx.tex_slots.allocated() + slots > TEX_POOL_SLOTS {
        ctx.flush_self(core::ptr::null_mut(), 0);
    }
}

fn alloc_tex_slot(ctx: &mut NvrmContext, tic: &[u32; 8], tsc: &[u32; 8]) -> u32 {
    let (slot, is_new) = ctx.tex_slots.intern(tic, tsc);
    if is_new {
        ctx.inval.insert(Inval::HEADER);
    }
    slot
}

/// Builds the bindless texture + image handle array for `stage`/`shader`.
pub(crate) fn tex_handles(
    ctx: &mut NvrmContext,
    stage: mesa_shader_stage,
    shader: &NvrmShader,
    handles: &mut [u32; MAX_TEX_UNITS + MAX_IMAGES],
) -> u32 {
    let units = shader.tex_units;
    let images = shader.image_units;
    if units == 0 && images == 0 {
        return 0;
    }
    let max_tex = const_u32_from_usize(MAX_TEX_UNITS);
    let count = if images > 0 { max_tex + images } else { units };
    handles[..usize_from_u32(count)].fill(0);
    let sidx = usize::try_from(stage).unwrap_or(0);

    for u in 0..units {
        let ui = usize_from_u32(u);
        let view_ptr = ctx.views[sidx][ui];
        let samp_ptr = ctx.samplers[sidx][ui];
        let (tic, view_fmt_srgb, view_swz, tex_res) = if view_ptr.is_null() {
            (ctx.null_tic, false, [0u8; 3], core::ptr::null_mut())
        } else {
            // SAFETY: `view_ptr` is a live `NvrmSamplerView` referenced in `ctx.views`.
            match unsafe { from_base::<NvrmSamplerView>(view_ptr) } {
                Some(v) => (
                    v.tic,
                    is_srgb(v.base.format()),
                    [
                        u8::try_from(v.base.swizzle_r()).unwrap_or(0),
                        u8::try_from(v.base.swizzle_g()).unwrap_or(0),
                        u8::try_from(v.base.swizzle_b()).unwrap_or(0),
                    ],
                    v.base.texture,
                ),
                None => (ctx.null_tic, false, [0u8; 3], core::ptr::null_mut()),
            }
        };
        let tsc = if samp_ptr.is_null() {
            ctx.default_tsc
        } else {
            // SAFETY: `samp_ptr` is a live `NvrmSampler` (cleared on delete).
            let samp = unsafe { &*samp_ptr };
            tsc_for_view(&samp.packed, view_fmt_srgb, view_swz)
        };
        let slot = alloc_tex_slot(ctx, &tic, &tsc);
        if !tex_res.is_null() {
            keep(ctx, tex_res);
        }
        handles[ui] = slot | (slot << 20);
    }

    for i in 0..images {
        let ii = usize_from_u32(i);
        let tic = ctx.image_tic[sidx][ii];
        let default_tsc = ctx.default_tsc;
        let slot = alloc_tex_slot(ctx, &tic, &default_tsc);
        handles[MAX_TEX_UNITS + ii] = slot;
        let res = ctx.images[sidx][ii].resource;
        if !res.is_null() {
            keep(ctx, res);
        }
    }
    count
}

/// Compute: uploads the handle table into upload memory for QMD cbuf slot `CS_TEX_CBUF`.
pub(crate) fn upload_tex_handles(
    ctx: &mut NvrmContext,
    stage: mesa_shader_stage,
    shader: &NvrmShader,
) -> (u64, u32) {
    let mut handles = [0u32; MAX_TEX_UNITS + MAX_IMAGES];
    let count = tex_handles(ctx, stage, shader, &mut handles);
    if count == 0 {
        return (0, 0);
    }
    let mut buf: *mut pipe_resource = core::ptr::null_mut();
    let mut offset: c_uint = 0;
    // SAFETY: `ctx.base.screen` is live.
    let align = unsafe { (*ctx.base.screen).caps.constant_buffer_offset_alignment };
    // SAFETY: `const_uploader` is live; `handles` holds `count * 4` bytes.
    unsafe {
        u_upload_data_ref(
            ctx.base.const_uploader,
            0,
            count * 4,
            align,
            handles.as_ptr().cast(),
            &raw mut offset,
            &raw mut buf,
        );
    }
    keep(ctx, buf);
    // SAFETY: `buf` is a live `NvrmResource`.
    let addr = unsafe { NvrmResource::from_pipe(buf) }.bo.va + u64::from(offset);
    // SAFETY: dropping local ref (`keep` holds batch ref).
    unsafe { nvrm_mesa_pipe_resource_reference(&raw mut buf, core::ptr::null_mut()) };
    (addr, cbuf_size(count * 4))
}

/// 3D stages: delta-loads the stage's handle table into its driver cbuf and binds `TEX_CBUF_SLOT`.
pub(crate) fn emit_textures(
    ctx: &mut NvrmContext,
    push: &mut PushGuard,
    stage: mesa_shader_stage,
    gfx: GfxStage,
    shader: &NvrmShader,
) {
    let mut handles = [0u32; MAX_TEX_UNITS + MAX_IMAGES];
    let count = tex_handles(ctx, stage, shader, &mut handles);
    if count == 0 {
        return;
    }
    let target = DrvCbTarget {
        drv_cb_va: ctx.drv_cb.va,
        stage: gfx,
        base_b: DRV_CB_UNIFORM_B,
    };
    let g = gfx.index();
    emit_drv_cb_load(
        push,
        target,
        &mut ctx.drv_cb_handles[g],
        &mut ctx.drv_cb_handles_valid_dw[g],
        &handles[..usize_from_u32(count)],
        &mut ctx.cb_diff_runs,
    );
    let sidx = usize::try_from(stage).unwrap_or(0);
    if (ctx.cb_dirty[sidx] & (1u32 << TEX_CBUF_SLOT)) != 0 {
        let addr = ctx.drv_cb.va
            + u64::from(const_u32_from_usize(g)) * u64::from(DRV_CB_STAGE_B)
            + u64::from(DRV_CB_UNIFORM_B);
        emit_cbuf_bind(
            push,
            gfx.bind_group(),
            TEX_CBUF_SLOT,
            Some((addr, DRV_CB_HANDLES_B)),
        );
        ctx.cb_dirty[sidx] &= !(1u32 << TEX_CBUF_SLOT);
    }
}

/// Wires texture, sampler, sample-position, and shader-image callbacks onto `pipe_context`.
pub(crate) fn init_texture_functions(pctx: &mut pipe_context) {
    pctx.create_sampler_state = Some(create_sampler_state_cb);
    pctx.bind_sampler_states = Some(bind_sampler_states_cb);
    pctx.delete_sampler_state = Some(delete_sampler_state_cb);
    pctx.create_sampler_view = Some(create_sampler_view_cb);
    pctx.sampler_view_destroy = Some(sampler_view_destroy_cb);
    pctx.sampler_view_release = Some(nvrm_mesa_u_default_sampler_view_release);
    pctx.set_sampler_views = Some(set_sampler_views_cb);
    pctx.get_sample_position = Some(u_default_get_sample_position);
    init_image_functions(pctx);
}
