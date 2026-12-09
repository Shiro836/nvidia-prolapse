// SPDX-License-Identifier: MIT
//! Graphics shaders (async compile queue + VRAM shader arena upload), pipeline CSOs,
//! constant buffers, vertex streams, SLM sizing, and `draw_vbo` (direct, instanced, indirect).

use core::ffi::{c_int, c_uint, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::Ordering;
use std::sync::Arc;

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_logic::emit::{
    DirectDrawParams, DrvCbTarget, DsaBlendFlags, DsaBlendParams, RasterFlags, RasterizerParams,
    RtBlendParams, ShaderEmitFlags, ShaderEmitParams, StencilSideParams, ViewportParams,
    emit_cbuf_bind, emit_draw_direct, emit_draw_indirect_pre_turing_chunk_hdr,
    emit_draw_indirect_pre_turing_setup, emit_draw_indirect_turing, emit_draw_preamble,
    emit_drv_cb_load, emit_dsa_blend, emit_index_buffer, emit_invalidates, emit_rasterizer,
    emit_render_wfi, emit_sample_layout as emit_sample_layout_hw, emit_shader, emit_slm_3d,
    emit_unused_shaders_off, emit_vertex_attr, emit_vertex_stream, emit_viewport,
    emit_zcull_disable,
};
use nvrm_logic::mthd::class;
use nvrm_logic::push::PUSH_MAX_COUNT;
use nvrm_logic::state::{
    DESC_CBUF_SLOT, DRV_CB_HANDLES_B, DRV_CB_STAGE_B, DRV_CB_UNIFORM_B, Dirty, Domain,
    EXEC_HEADROOM, GfxStage, Inval, MAX_CBUFS, MAX_RTS, MAX_SHARED_SIZE, MAX_UBOS,
    NUM_SHADER_STAGES, PUSH_SIZE_B, SHADER_CODE_ALIGN, anti_alias_mode, cbuf_size, drv_cb_load_dw,
    prim_op, shader_upload_layout, slm_layout, tex_pool_write_dw,
};
use nvrm_sys::{
    _mesa_shader_stage_to_string, MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_GEOMETRY,
    MESA_SHADER_VERTEX, NIL_SAMPLE_LAYOUT_1X1, PIPE_MAX_ATTRIBS, PIPE_POLYGON_MODE_FILL_RECTANGLE,
    PIPE_SHADER_IR_NIR, PIPE_SHADER_IR_TGSI, debug_get_bool_option, mesa_shader_stage,
    nak_nir_options, nil_choose_sample_layout, nil_sample_layout_samples, nir_shader,
    nvrm_mesa_pipe_resource_reference, nvrm_mesa_pipe_vertex_buffer_reference,
    nvrm_mesa_pipe_vertex_buffer_unreference, nvrm_mesa_util_queue_fence_destroy,
    nvrm_mesa_util_queue_fence_init, nvrm_mesa_util_queue_fence_wait, pipe_blend_color,
    pipe_blend_state, pipe_constant_buffer, pipe_context, pipe_depth_stencil_alpha_state,
    pipe_draw_indirect_info, pipe_draw_info, pipe_draw_start_count_bias, pipe_rasterizer_state,
    pipe_resource, pipe_scissor_state, pipe_shader_state, pipe_stencil_ref, pipe_vertex_buffer,
    pipe_vertex_element, pipe_viewport_state, ralloc_free, tgsi_to_nir, u_upload_data_ref,
    util_queue_add_job, util_queue_drop_job, util_queue_fence,
};

use crate::bo::{bo_alloc, bo_free, shader_arena_grow_locked, shader_heap_upload_pair};
use crate::compute::emit_ssbo_desc;
use crate::context::{
    NvrmContext, PushGuard, emit_color_target, emit_zs_target, fb_shadow_begin, keep,
};
use crate::diag::{Diag, cstr_to_lossy, fatal, log_err};
use crate::format::{get_va_format, is_pure_integer, short_name};
use crate::nir::nak_compile;
use crate::query::{emit_render_enable_state, emit_so, so_prepare};
use crate::resource::NvrmResource;
use crate::screen::NvrmScreen;
use crate::shader_cache::ShaderBin;
use crate::texture::{emit_tex_pools, emit_textures, tex_pool_write, texture_reserve};

/// Compiled (or compiling) shader object shared across contexts of a screen.
pub(crate) struct NvrmShader {
    pub(crate) screen: *const NvrmScreen,
    pub(crate) stage: mesa_shader_stage,
    pub(crate) bin: Option<Arc<ShaderBin>>,
    pub(crate) heap_addr: u64,
    pub(crate) heap_size: u64,
    pub(crate) hdr_addr: u64,
    pub(crate) tex_units: u32,
    pub(crate) image_units: u32,
    pub(crate) cbuf_mask: u32,
    pub(crate) uses_desc: bool,
    pub(crate) ready: util_queue_fence,
    pub(crate) nir: *mut nir_shader,
    pub(crate) debug: bool,
    pub(crate) failure: Option<&'static str>,
}

/// Vertex-elements CSO.
pub(crate) struct NvrmVelems {
    pub(crate) count: u32,
    pub(crate) el: [pipe_vertex_element; usize_from_u32(PIPE_MAX_ATTRIBS)],
}

fn stage_name(stage: mesa_shader_stage) -> String {
    // SAFETY: returns a static NUL-terminated stage name string.
    let ptr = unsafe { _mesa_shader_stage_to_string(u32::try_from(stage).unwrap_or(0)) };
    // SAFETY: static string from Mesa.
    unsafe { cstr_to_lossy(ptr) }
}

fn gfx_stage_from_mesa(stage: mesa_shader_stage) -> Option<GfxStage> {
    match stage {
        MESA_SHADER_VERTEX => Some(GfxStage::Vertex),
        MESA_SHADER_GEOMETRY => Some(GfxStage::Geometry),
        MESA_SHADER_FRAGMENT => Some(GfxStage::Fragment),
        _ => None,
    }
}

// ---- Shader compilation, arena upload, async queue --------------------------

fn shader_upload(screen: &NvrmScreen, shader: &mut NvrmShader, bin: Arc<ShaderBin>) {
    let cls_eng3d = screen.info.cls_eng3d;
    let code_size = u32::try_from(bin.code.len()).unwrap_or(0);
    let layout = shader_upload_layout(cls_eng3d, shader.stage == MESA_SHADER_COMPUTE, code_size);

    let (heap_addr, arena_base) = {
        let Ok(mut arena) = screen.shader_arena.lock() else {
            fatal(format_args!("shader arena mutex poisoned"));
        };
        let mut addr = arena
            .vma
            .alloc(layout.heap_size, u64::from(SHADER_CODE_ALIGN));
        while addr == 0 {
            if !shader_arena_grow_locked(screen, &mut arena) {
                fatal(format_args!(
                    "shader heap exhausted ({} B committed, {} memories, {} B requested)",
                    arena.committed,
                    arena.mems.len(),
                    layout.heap_size
                ));
            }
            addr = arena
                .vma
                .alloc(layout.heap_size, u64::from(SHADER_CODE_ALIGN));
        }
        (addr, arena.base)
    };

    let mut hdr_bytes = Vec::new();
    if layout.hdr_size > 0 {
        let hdr_words = usize_from_u32(layout.hdr_size / 4);
        hdr_bytes.reserve_exact(usize_from_u32(layout.hdr_size));
        for &w in &bin.info.hdr[..hdr_words] {
            hdr_bytes.extend_from_slice(&w.to_ne_bytes());
        }
    }
    shader_heap_upload_pair(
        screen,
        heap_addr + u64::from(layout.hdr_offset),
        &hdr_bytes,
        heap_addr + u64::from(layout.code_offset),
        &bin.code,
    );

    let guard = screen.shader_arena.lock();
    screen.shader_gen.fetch_add(1, Ordering::Release);
    drop(guard);

    let off = heap_addr - arena_base;
    shader.tex_units = bin.tex_units;
    shader.image_units = bin.image_units;
    shader.uses_desc = bin.uses_desc;
    shader.cbuf_mask = bin.cbuf_mask;
    shader.bin = Some(bin);
    shader.heap_addr = heap_addr;
    shader.heap_size = layout.heap_size;
    shader.hdr_addr = arena_base + off + u64::from(layout.hdr_offset);
    if cls_eng3d < class::VOLTA_A {
        shader.hdr_addr -= arena_base;
        assert!(shader.hdr_addr < u64::from(u32::MAX));
    }
}

extern "C" fn shader_compile_job_cb(job: *mut c_void, _gdata: *mut c_void, _thread_index: c_int) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_shader_compile_job", || {
        if job.is_null() {
            return;
        }
        // SAFETY: `job` is a live `NvrmShader` whose `ready` fence guards visibility.
        let shader = unsafe { &mut *job.cast::<NvrmShader>() };
        // SAFETY: `shader.screen` stays alive for the lifetime of the compile queue.
        let screen = unsafe { &*shader.screen };
        let nir = shader.nir;
        shader.nir = core::ptr::null_mut();

        let bin_res = if shader.debug {
            nak_compile(screen, nir, true)
        } else {
            // SAFETY: `nir` is uniquely owned by this compile job.
            let key = unsafe { screen.shader_cache.compute_key(nir) };
            if let Some(hit) = screen.shader_cache.find(screen.info.sm, &key, shader.stage) {
                // SAFETY: freeing `nir` on cache hit.
                unsafe { ralloc_free(nir.cast()) };
                Ok(hit)
            } else {
                match nak_compile(screen, nir, false) {
                    Ok(compiled) => Ok(screen.shader_cache.add(key, compiled)),
                    Err(reason) => Err(reason),
                }
            }
        };

        let bin = match bin_res {
            Ok(b) => b,
            Err(reason) => {
                shader.failure = Some(reason);
                return;
            }
        };

        if shader.stage == MESA_SHADER_COMPUTE {
            // SAFETY: `shader.stage == MESA_SHADER_COMPUTE` selects the `cs` union field.
            let smem = unsafe { bin.info.__bindgen_anon_1.cs.smem_size };
            if u32::from(smem) > MAX_SHARED_SIZE {
                log_err(format_args!(
                    "compute shader needs {smem} B shared memory (max {MAX_SHARED_SIZE})"
                ));
                shader.failure = Some("too much shared memory");
                return;
            }
        }
        shader_upload(screen, shader, bin);
    });
}

/// Queues compilation of `nir` (taking ownership) on the screen's compile queue.
pub(crate) fn compile_shader(ctx: &NvrmContext, nir: *mut nir_shader) -> *mut NvrmShader {
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe_mut(ctx.base.screen) };
    // SAFETY: static NUL-terminated option name.
    let debug = unsafe { debug_get_bool_option(c"NVRM_DEBUG_SHADERS".as_ptr(), false) };
    // SAFETY: `screen.nak` is valid; assigning NAK options onto owned `nir`.
    let nak_opts = unsafe { nak_nir_options(screen.nak) };
    // SAFETY: `nir` is uniquely owned by us.
    unsafe { (*nir).options = nak_opts };
    // SAFETY: `nir` is live.
    let stage = unsafe { (*nir).info.stage() };

    // SAFETY: zeroed fence initialized immediately below.
    let ready = unsafe { MaybeUninit::<util_queue_fence>::zeroed().assume_init() };
    let mut shader = Box::new(NvrmShader {
        screen: &raw const *screen,
        stage,
        bin: None,
        heap_addr: 0,
        heap_size: 0,
        hdr_addr: 0,
        tex_units: 0,
        image_units: 0,
        cbuf_mask: 0,
        uses_desc: false,
        ready,
        nir,
        debug,
        failure: None,
    });
    // SAFETY: initializing `util_queue_fence` at its stable heap address inside `Box<NvrmShader>`.
    unsafe { nvrm_mesa_util_queue_fence_init(&raw mut shader.ready) };
    let shader_ptr = Box::into_raw(shader);

    if debug {
        shader_compile_job_cb(shader_ptr.cast(), core::ptr::null_mut(), -1);
    } else {
        // SAFETY: `shader_ptr` and its `ready` fence stay alive until `free_shader` drops/waits.
        let fence_ptr = unsafe { &raw mut (*shader_ptr).ready };
        // SAFETY: `screen.compile_queue` is initialized and thread-safe.
        unsafe {
            util_queue_add_job(
                &raw mut screen.compile_queue,
                shader_ptr.cast(),
                fence_ptr,
                Some(shader_compile_job_cb),
                None,
                0,
            );
        }
    }
    shader_ptr
}

/// Waits for a shader's background compile job to finish and aborts if compilation failed.
pub(crate) fn shader_wait(shader: &mut NvrmShader) {
    // SAFETY: `shader.ready` is an initialized `util_queue_fence`.
    unsafe { nvrm_mesa_util_queue_fence_wait(&raw mut shader.ready) };
    if let Some(reason) = shader.failure {
        fatal(format_args!(
            "{} shader used, but its compile failed: {reason}",
            stage_name(shader.stage)
        ));
    }
}

/// Cancels or waits for a shader's compile job, schedules its arena range for deferred free,
/// and frees the `NvrmShader` object.
pub(crate) fn free_shader(ctx: &mut NvrmContext, shader_ptr: *mut NvrmShader) {
    if shader_ptr.is_null() {
        return;
    }
    // SAFETY: `shader_ptr` was allocated by `compile_shader`.
    let screen_ptr = unsafe { (*shader_ptr).screen }.cast_mut();
    // SAFETY: `shader_ptr` is live and `ready` is initialized.
    let ready_ptr = unsafe { &raw mut (*shader_ptr).ready };
    // SAFETY: `compile_queue` is live on `NvrmScreen`.
    let queue_ptr = unsafe { &raw mut (*screen_ptr).compile_queue };
    // SAFETY: drops queued job or waits for running job to finish.
    unsafe { util_queue_drop_job(queue_ptr, ready_ptr) };

    // SAFETY: compile job is guaranteed done or cancelled; reclaim `Box<NvrmShader>`.
    let mut shader = unsafe { Box::from_raw(shader_ptr) };
    if !shader.nir.is_null() {
        // SAFETY: `nir` was never consumed by the dropped job.
        unsafe { ralloc_free(shader.nir.cast()) };
    }
    if shader.heap_size > 0 {
        ctx.shader_frees.push((shader.heap_addr, shader.heap_size));
    }
    // SAFETY: `shader.ready` is signalled and no longer referenced by any queue job.
    unsafe { nvrm_mesa_util_queue_fence_destroy(&raw mut shader.ready) };
}

extern "C" fn create_shader_state_cb(
    pctx: *mut pipe_context,
    state: *const pipe_shader_state,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>(
        "nvrm_create_shader_state",
        None,
        core::ptr::null_mut,
        || {
            if state.is_null() {
                return core::ptr::null_mut();
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe(pctx) };
            // SAFETY: `state` is a valid shader state descriptor.
            let s = unsafe { &*state };
            let nir = if s.type_ == PIPE_SHADER_IR_NIR {
                // SAFETY: `type_ == PIPE_SHADER_IR_NIR` selects `ir.nir`.
                unsafe { s.ir.nir }.cast::<nir_shader>()
            } else if s.type_ == PIPE_SHADER_IR_TGSI {
                // SAFETY: `s.tokens` and `ctx.base.screen` are valid.
                unsafe { tgsi_to_nir(s.tokens.cast(), ctx.base.screen, false) }
            } else {
                fatal(format_args!(
                    "shader IR type {} is neither NIR nor TGSI",
                    s.type_
                ));
            };
            compile_shader(ctx, nir).cast()
        },
    )
}

extern "C" fn delete_shader_state_cb(pctx: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_shader_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        free_shader(ctx, s.cast::<NvrmShader>());
    });
}

extern "C" fn bind_vs_state_cb(pctx: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_vs_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.vs = s.cast();
        ctx.dirty.insert(Dirty::SHADERS.union(Dirty::TEXTURES));
    });
}

extern "C" fn bind_gs_state_cb(pctx: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_gs_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.gs = s.cast();
        ctx.dirty.insert(Dirty::SHADERS.union(Dirty::TEXTURES));
    });
}

extern "C" fn bind_fs_state_cb(pctx: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_fs_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.fs = s.cast();
        ctx.dirty.insert(Dirty::SHADERS.union(Dirty::TEXTURES));
    });
}

// ---- CSOs & dynamic state setters -------------------------------------------

extern "C" fn create_blend_cb(_p: *mut pipe_context, s: *const pipe_blend_state) -> *mut c_void {
    nv_ffi::guard::<Diag, _>("nvrm_create_blend", None, core::ptr::null_mut, || {
        if s.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `s` is a valid blend state template.
        Box::into_raw(Box::new(unsafe { *s })).cast()
    })
}

extern "C" fn bind_blend_cb(p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_blend", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        ctx.blend = s.cast();
        ctx.dirty.insert(Dirty::DSA_BLEND);
    });
}

extern "C" fn delete_blend_cb(_p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_blend", || {
        if !s.is_null() {
            // SAFETY: `s` was created by `create_blend_cb`.
            drop(unsafe { Box::from_raw(s.cast::<pipe_blend_state>()) });
        }
    });
}

extern "C" fn create_rasterizer_cb(
    _p: *mut pipe_context,
    s: *const pipe_rasterizer_state,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>("nvrm_create_rasterizer", None, core::ptr::null_mut, || {
        if s.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `s` is a valid rasterizer state template.
        Box::into_raw(Box::new(unsafe { *s })).cast()
    })
}

extern "C" fn bind_rasterizer_cb(p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_rasterizer", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        ctx.rast = s.cast();
        ctx.dirty.insert(Dirty::RAST.union(Dirty::VIEWPORT));
    });
}

extern "C" fn delete_rasterizer_cb(_p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_rasterizer", || {
        if !s.is_null() {
            // SAFETY: `s` was created by `create_rasterizer_cb`.
            drop(unsafe { Box::from_raw(s.cast::<pipe_rasterizer_state>()) });
        }
    });
}

extern "C" fn create_dsa_cb(
    _p: *mut pipe_context,
    s: *const pipe_depth_stencil_alpha_state,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>("nvrm_create_dsa", None, core::ptr::null_mut, || {
        if s.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `s` is a valid DSA state template.
        Box::into_raw(Box::new(unsafe { *s })).cast()
    })
}

extern "C" fn bind_dsa_cb(p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_dsa", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        ctx.dsa = s.cast();
        ctx.dirty.insert(Dirty::DSA_BLEND);
    });
}

extern "C" fn delete_dsa_cb(_p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_dsa", || {
        if !s.is_null() {
            // SAFETY: `s` was created by `create_dsa_cb`.
            drop(unsafe { Box::from_raw(s.cast::<pipe_depth_stencil_alpha_state>()) });
        }
    });
}

extern "C" fn create_vertex_elements_cb(
    _p: *mut pipe_context,
    count: c_uint,
    elements: *const pipe_vertex_element,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>(
        "nvrm_create_vertex_elements",
        None,
        core::ptr::null_mut,
        || {
            let clamped = count.min(PIPE_MAX_ATTRIBS);
            // SAFETY: zero-initialized plain C struct array.
            let mut el = unsafe {
                MaybeUninit::<[pipe_vertex_element; usize_from_u32(PIPE_MAX_ATTRIBS)]>::zeroed()
                    .assume_init()
            };
            if clamped > 0 && !elements.is_null() {
                let n = usize_from_u32(clamped);
                // SAFETY: `elements` holds `count >= clamped` valid entries.
                let src = unsafe { core::slice::from_raw_parts(elements, n) };
                el[..n].copy_from_slice(src);
            }
            Box::into_raw(Box::new(NvrmVelems { count: clamped, el })).cast()
        },
    )
}

extern "C" fn bind_vertex_elements_cb(p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_vertex_elements", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        ctx.velems = s.cast();
        ctx.dirty.insert(Dirty::VERTEX);
    });
}

extern "C" fn delete_vertex_elements_cb(_p: *mut pipe_context, s: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_vertex_elements", || {
        if !s.is_null() {
            // SAFETY: `s` was created by `create_vertex_elements_cb`.
            drop(unsafe { Box::from_raw(s.cast::<NvrmVelems>()) });
        }
    });
}

extern "C" fn set_viewport_states_cb(
    p: *mut pipe_context,
    start: c_uint,
    n: c_uint,
    v: *const pipe_viewport_state,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_viewport_states", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        if start == 0 && n > 0 && !v.is_null() {
            // SAFETY: `v` points to at least 1 viewport state.
            ctx.viewport = unsafe { *v };
        }
        ctx.dirty.insert(Dirty::VIEWPORT);
    });
}

extern "C" fn set_scissor_states_cb(
    p: *mut pipe_context,
    start: c_uint,
    n: c_uint,
    s: *const pipe_scissor_state,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_scissor_states", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        if start == 0 && n > 0 && !s.is_null() {
            // SAFETY: `s` points to at least 1 scissor state.
            ctx.scissor = unsafe { *s };
        }
        ctx.dirty.insert(Dirty::VIEWPORT);
    });
}

extern "C" fn set_blend_color_cb(p: *mut pipe_context, c: *const pipe_blend_color) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_blend_color", || {
        if c.is_null() {
            return;
        }
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        // SAFETY: `c` is valid.
        ctx.blend_color = unsafe { *c };
        ctx.dirty.insert(Dirty::DSA_BLEND);
    });
}

extern "C" fn set_stencil_ref_cb(p: *mut pipe_context, r: pipe_stencil_ref) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_stencil_ref", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        ctx.stencil_ref = r;
        ctx.dirty.insert(Dirty::DSA_BLEND);
    });
}

extern "C" fn set_sample_mask_cb(p: *mut pipe_context, m: c_uint) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_sample_mask", || {
        // SAFETY: `p` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(p) };
        ctx.sample_mask = m;
        ctx.dirty.insert(Dirty::RAST);
    });
}

fn set_user_drv_cb(
    ctx: &mut NvrmContext,
    g: GfxStage,
    sidx: usize,
    index: c_uint,
    was_user: bool,
    cb: &pipe_constant_buffer,
) {
    if index != 0 || cb.buffer_size > DRV_CB_UNIFORM_B {
        fatal(format_args!(
            "user constants of {} B in slot {index} (driver cbuf: slot 0, {DRV_CB_UNIFORM_B} B)",
            cb.buffer_size
        ));
    }
    ctx.cb_user[sidx] = true;
    ctx.cb[sidx][0].buffer_size = cb.buffer_size;
    ctx.cb[sidx][0].user_buffer = cb.user_buffer;
    if !was_user {
        ctx.cb_dirty[sidx] |= 1u32;
    }
    let size_b = cb.buffer_size & !3u32;
    if size_b == 0 {
        return;
    }
    let nwords = usize_from_u32(size_b / 4);
    // SAFETY: `cb.user_buffer` holds at least `size_b` readable bytes.
    let bytes = unsafe { core::slice::from_raw_parts(cb.user_buffer.cast::<u8>(), nwords * 4) };
    for (dst, &chunk) in ctx.drv_cb_scratch[..nwords]
        .iter_mut()
        .zip(bytes.as_chunks::<4>().0)
    {
        *dst = u32::from_ne_bytes(chunk);
    }
    let mut push = ctx.push_begin(drv_cb_load_dw(size_b));
    let target = DrvCbTarget {
        drv_cb_va: ctx.drv_cb.va,
        stage: g,
        base_b: 0,
    };
    let gi = g.index();
    emit_drv_cb_load(
        &mut push,
        target,
        &mut ctx.drv_cb_uniforms[gi],
        &mut ctx.drv_cb_uniforms_valid_dw[gi],
        &ctx.drv_cb_scratch[..nwords],
        &mut ctx.cb_diff_runs,
    );
    ctx.push_end(push);
}

extern "C" fn set_constant_buffer_cb(
    pctx: *mut pipe_context,
    shader: mesa_shader_stage,
    index: c_uint,
    cb_ptr: *const pipe_constant_buffer,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_constant_buffer", || {
        if shader != MESA_SHADER_VERTEX
            && shader != MESA_SHADER_GEOMETRY
            && shader != MESA_SHADER_FRAGMENT
            && shader != MESA_SHADER_COMPUTE
        {
            return;
        }
        let max_cb = const_u32_from_usize(MAX_CBUFS);
        let max_ubo = const_u32_from_usize(MAX_UBOS);
        if index >= max_cb || index >= max_ubo {
            fatal(format_args!(
                "constant buffer slot {index} exceeds limit {max_cb}/{max_ubo}"
            ));
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let sidx = usize::try_from(shader).unwrap_or(0);
        let idx = usize_from_u32(index);
        let gfx = gfx_stage_from_mesa(shader);
        let was_user = ctx.cb_user[sidx] && index == 0;

        let dst_buf = &raw mut ctx.cb[sidx][idx].buffer;
        // SAFETY: releasing previous constant buffer reference.
        unsafe { nvrm_mesa_pipe_resource_reference(dst_buf, core::ptr::null_mut()) };
        // SAFETY: zeroing constant buffer slot.
        ctx.cb[sidx][idx] = unsafe { MaybeUninit::<pipe_constant_buffer>::zeroed().assume_init() };
        if index == 0 {
            ctx.cb_user[sidx] = false;
        }

        if !cb_ptr.is_null() {
            // SAFETY: `cb_ptr` is a valid constant buffer descriptor.
            let cb = unsafe { &*cb_ptr };
            if !cb.user_buffer.is_null()
                && let Some(g) = gfx
            {
                set_user_drv_cb(ctx, g, sidx, index, was_user, cb);
                return;
            }
        }

        ctx.dirty.insert(Dirty::CBUFS);
        ctx.cb_dirty[sidx] |= 1u32 << index;
        if cb_ptr.is_null() {
            return;
        }
        // SAFETY: `cb_ptr` is valid.
        let cb = unsafe { &*cb_ptr };
        if !cb.user_buffer.is_null() {
            // SAFETY: `ctx.base.screen` is live.
            let align = unsafe { (*ctx.base.screen).caps.constant_buffer_offset_alignment };
            let slot = &mut ctx.cb[sidx][idx];
            // SAFETY: uploading compute user constants into `const_uploader`.
            unsafe {
                u_upload_data_ref(
                    ctx.base.const_uploader,
                    0,
                    cb.buffer_size,
                    align,
                    cb.user_buffer,
                    &raw mut slot.buffer_offset,
                    &raw mut slot.buffer,
                );
            }
            slot.buffer_size = cb.buffer_size;
            return;
        }
        let slot = &mut ctx.cb[sidx][idx];
        // SAFETY: taking reference on `cb.buffer`.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut slot.buffer, cb.buffer) };
        slot.buffer_offset = cb.buffer_offset;
        slot.buffer_size = cb.buffer_size;
    });
}

extern "C" fn set_vertex_buffers_cb(
    pctx: *mut pipe_context,
    count: c_uint,
    vbs: *const pipe_vertex_buffer,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_vertex_buffers", || {
        if count > PIPE_MAX_ATTRIBS {
            fatal(format_args!(
                "{count} vertex buffers exceed {PIPE_MAX_ATTRIBS}"
            ));
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        for i in 0..count {
            let idx = usize_from_u32(i);
            // SAFETY: `vbs` holds `count` valid descriptors.
            let src_ptr = unsafe { vbs.add(idx) };
            // SAFETY: `src_ptr` points to a valid `pipe_vertex_buffer`.
            let src = unsafe { &*src_ptr };
            if src.is_user_buffer {
                fatal(format_args!("user vertex buffers are not advertised"));
            }
            // SAFETY: updating refcounted vertex buffer slot.
            unsafe { nvrm_mesa_pipe_vertex_buffer_reference(&raw mut ctx.vb[idx], src) };
        }
        for i in count..ctx.num_vb {
            let idx = usize_from_u32(i);
            // SAFETY: unreferencing trailing vertex buffer slot.
            unsafe { nvrm_mesa_pipe_vertex_buffer_unreference(&raw mut ctx.vb[idx]) };
        }
        ctx.num_vb = count;
        ctx.dirty.insert(Dirty::VERTEX);
    });
}

// ---- Pipeline state emission ------------------------------------------------

/// Emits `SET_ANTI_ALIAS`, `SET_HYBRID_ANTI_ALIAS_CONTROL`, and `MAXWELL_B`+ sample locations.
pub(crate) fn emit_sample_layout(ctx: &NvrmContext, push: &mut PushGuard) {
    let fb = &ctx.fb;
    let mut layout = NIL_SAMPLE_LAYOUT_1X1;
    for i in 0..usize::from(fb.nr_cbufs) {
        let tex = fb.cbufs[i].texture;
        if !tex.is_null() {
            // SAFETY: `tex` is a live `NvrmResource`.
            let res = unsafe { NvrmResource::from_pipe(tex) };
            if res.tiled {
                layout = res.image.sample_layout;
                break;
            }
        }
    }
    if layout == NIL_SAMPLE_LAYOUT_1X1 && !fb.zsbuf.texture.is_null() {
        // SAFETY: `fb.zsbuf.texture` is a live `NvrmResource`.
        layout = unsafe { NvrmResource::from_pipe(fb.zsbuf.texture) }
            .image
            .sample_layout;
    }
    let mut any_target = !fb.zsbuf.texture.is_null();
    for i in 0..usize::from(fb.nr_cbufs) {
        any_target |= !fb.cbufs[i].texture.is_null();
    }
    if !any_target && fb.samples > 1 {
        // SAFETY: pure NIL sample layout lookup.
        layout = unsafe { nil_choose_sample_layout(u32::from(fb.samples)) };
    }
    let Some(aa_mode) = anti_alias_mode(layout) else {
        fatal(format_args!(
            "sample layout {layout} has no SET_ANTI_ALIAS mode"
        ));
    };
    // SAFETY: pure NIL sample count lookup.
    let samples = unsafe { nil_sample_layout_samples(layout) };
    // SAFETY: `ctx.base.screen` is live.
    let cls_eng3d = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
        .info
        .cls_eng3d;
    if emit_sample_layout_hw(push, cls_eng3d, aa_mode, samples).is_none() {
        fatal(format_args!(
            "{samples} samples have no standard sample positions"
        ));
    }
}

fn emit_framebuffer(ctx: &mut NvrmContext, push: &mut PushGuard) {
    emit_render_wfi(push);
    emit_zcull_disable(push);
    ctx.zcull_active = false;
    emit_color_target(ctx, push);
    emit_zs_target(ctx, push);
    emit_sample_layout(ctx, push);
}

fn emit_viewport_state(ctx: &NvrmContext, push: &mut PushGuard) {
    // SAFETY: `ctx.base.screen` is live.
    let cls_eng3d = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
        .info
        .cls_eng3d;
    // SAFETY: `ctx.rast` was checked non-null in `draw_vbo`.
    let rs = unsafe { &*ctx.rast };
    let vp = &ctx.viewport;
    let sc = &ctx.scissor;
    let params = ViewportParams {
        scale: vp.scale,
        translate: vp.translate,
        clip_halfz: rs.clip_halfz() != 0,
        z_clip_both: rs.depth_clip_near() != 0 && rs.depth_clip_far() != 0,
        scissor: if rs.scissor() != 0 {
            Some([
                u16::try_from(sc.minx).unwrap_or(0),
                u16::try_from(sc.miny).unwrap_or(0),
                u16::try_from(sc.maxx).unwrap_or(0),
                u16::try_from(sc.maxy).unwrap_or(0),
            ])
        } else {
            None
        },
    };
    emit_viewport(push, cls_eng3d, &params);
}

fn emit_rasterizer_state(ctx: &NvrmContext, push: &mut PushGuard) {
    // SAFETY: `ctx.base.screen` is live.
    let cls_eng3d = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
        .info
        .cls_eng3d;
    // SAFETY: `ctx.rast` was checked non-null in `draw_vbo`.
    let rs = unsafe { &*ctx.rast };
    if rs.fill_front() == PIPE_POLYGON_MODE_FILL_RECTANGLE
        || rs.fill_back() == PIPE_POLYGON_MODE_FILL_RECTANGLE
        || rs.poly_stipple_enable() != 0
        || rs.line_stipple_enable() != 0
        || rs.sprite_coord_enable != 0
        || rs.clip_plane_enable() != 0
    {
        fatal(format_args!(
            "rasterizer state outside supported subset (fill {}/{}, stipple {}/{}, sprite 0x{:x}, clip 0x{:x})",
            rs.fill_front(),
            rs.fill_back(),
            rs.poly_stipple_enable(),
            rs.line_stipple_enable(),
            rs.sprite_coord_enable,
            rs.clip_plane_enable()
        ));
    }
    let mut bits = 0u32;
    if rs.multisample() != 0 {
        bits |= RasterFlags::MULTISAMPLE;
    }
    if rs.rasterizer_discard() != 0 {
        bits |= RasterFlags::DISCARD;
    }
    if rs.depth_clip_near() != 0 {
        bits |= RasterFlags::DEPTH_CLIP_NEAR;
    }
    if rs.depth_clip_far() != 0 {
        bits |= RasterFlags::DEPTH_CLIP_FAR;
    }
    if rs.flatshade() != 0 {
        bits |= RasterFlags::FLATSHADE;
    }
    if rs.front_ccw() != 0 {
        bits |= RasterFlags::FRONT_CCW;
    }
    if rs.offset_point() != 0 {
        bits |= RasterFlags::OFFSET_POINT;
    }
    if rs.offset_line() != 0 {
        bits |= RasterFlags::OFFSET_LINE;
    }
    if rs.offset_tri() != 0 {
        bits |= RasterFlags::OFFSET_TRI;
    }
    if rs.offset_units_unscaled() != 0 {
        bits |= RasterFlags::OFFSET_UNSCALED;
    }
    if rs.flatshade_first() != 0 {
        bits |= RasterFlags::FLATSHADE_FIRST;
    }
    if rs.line_smooth() != 0 {
        bits |= RasterFlags::LINE_SMOOTH;
    }
    if rs.line_rectangular() != 0 {
        bits |= RasterFlags::LINE_RECTANGULAR;
    }
    let params = RasterizerParams {
        flags: RasterFlags::from_bits(bits),
        fill_front: rs.fill_front(),
        fill_back: rs.fill_back(),
        cull_face: rs.cull_face(),
        offset_scale: rs.offset_scale,
        offset_units: rs.offset_units,
        offset_clamp: rs.offset_clamp,
        line_width: rs.line_width,
        point_size: rs.point_size,
        sample_mask: ctx.sample_mask,
    };
    emit_rasterizer(push, cls_eng3d, &params);
}

fn emit_dsa_blend_state(ctx: &NvrmContext, push: &mut PushGuard) {
    // SAFETY: `ctx.dsa` and `ctx.blend` were checked non-null in `draw_vbo`.
    let dsa = unsafe { &*ctx.dsa };
    // SAFETY: `ctx.blend` is non-null.
    let bl = unsafe { &*ctx.blend };
    if dsa.alpha_enabled() != 0 || dsa.depth_bounds_test() != 0 {
        fatal(format_args!(
            "alpha test / depth bounds test are not implemented"
        ));
    }
    if bl.logicop_enable() != 0 {
        fatal(format_args!("logic op is not implemented"));
    }

    let front = &dsa.stencil[0];
    let back_enabled = dsa.stencil[1].enabled() != 0;
    let back = if back_enabled {
        &dsa.stencil[1]
    } else {
        &dsa.stencil[0]
    };

    let stencil_front = StencilSideParams {
        fail_op: front.fail_op(),
        zfail_op: front.zfail_op(),
        zpass_op: front.zpass_op(),
        func: front.func(),
        ref_val: ctx.stencil_ref.ref_value[0],
        valuemask: u8::try_from(front.valuemask()).unwrap_or(0),
        writemask: u8::try_from(front.writemask()).unwrap_or(0),
    };
    let stencil_back = StencilSideParams {
        fail_op: back.fail_op(),
        zfail_op: back.zfail_op(),
        zpass_op: back.zpass_op(),
        func: back.func(),
        ref_val: ctx.stencil_ref.ref_value[usize::from(back_enabled)],
        valuemask: u8::try_from(back.valuemask()).unwrap_or(0),
        writemask: u8::try_from(back.writemask()).unwrap_or(0),
    };

    let indep = bl.independent_blend_enable() != 0;
    let rt: [RtBlendParams; MAX_RTS] = core::array::from_fn(|i| {
        let r = &bl.rt[if indep { i } else { 0 }];
        let int_target = i < usize::from(ctx.fb.nr_cbufs)
            && !ctx.fb.cbufs[i].texture.is_null()
            && is_pure_integer(ctx.fb.cbufs[i].format());
        RtBlendParams {
            enable: r.blend_enable() != 0 && !int_target,
            rgb_func: r.rgb_func(),
            rgb_src_factor: r.rgb_src_factor(),
            rgb_dst_factor: r.rgb_dst_factor(),
            alpha_func: r.alpha_func(),
            alpha_src_factor: r.alpha_src_factor(),
            alpha_dst_factor: r.alpha_dst_factor(),
            colormask: u8::try_from(r.colormask()).unwrap_or(0),
        }
    });

    let mut fbits = 0u32;
    if dsa.depth_enabled() != 0 {
        fbits |= DsaBlendFlags::DEPTH_ENABLE;
    }
    if dsa.depth_writemask() != 0 {
        fbits |= DsaBlendFlags::DEPTH_WRITE;
    }
    if front.enabled() != 0 {
        fbits |= DsaBlendFlags::STENCIL_ENABLE;
    }
    if bl.alpha_to_coverage() != 0 {
        fbits |= DsaBlendFlags::ALPHA_TO_COVERAGE;
    }
    if bl.alpha_to_one() != 0 {
        fbits |= DsaBlendFlags::ALPHA_TO_ONE;
    }

    let params = DsaBlendParams {
        flags: DsaBlendFlags::from_bits(fbits),
        depth_func: dsa.depth_func(),
        stencil_front,
        stencil_back,
        rt,
        blend_color: ctx.blend_color.color,
    };
    if emit_dsa_blend(push, &params).is_none() {
        fatal(format_args!(
            "unsupported stencil op, blend op, or blend factor in DSA/blend state"
        ));
    }
}

fn emit_one_shader(screen: &NvrmScreen, push: &mut PushGuard, shader: &NvrmShader, last_vtg: bool) {
    let Some(gfx) = gfx_stage_from_mesa(shader.stage) else {
        fatal(format_args!(
            "{} shader bound to a graphics slot",
            stage_name(shader.stage)
        ));
    };
    let Some(bin) = shader.bin.as_ref() else {
        fatal(format_args!("shader binary missing at emit"));
    };
    let info = &bin.info;
    let mut fbits = 0u32;
    if last_vtg {
        fbits |= ShaderEmitFlags::LAST_VTG;
    }
    if shader.stage == MESA_SHADER_FRAGMENT {
        // SAFETY: `shader.stage == MESA_SHADER_FRAGMENT` selects `info.__bindgen_anon_1.fs`.
        let fs = unsafe { info.__bindgen_anon_1.fs };
        if fs.early_fragment_tests {
            fbits |= ShaderEmitFlags::EARLY_FRAGMENT_TESTS;
        }
        if fs.post_depth_coverage {
            assert!(screen.info.cls_eng3d >= class::MAXWELL_B);
            fbits |= ShaderEmitFlags::POST_DEPTH_COVERAGE;
        }
        if fs.writes_depth {
            fbits |= ShaderEmitFlags::WRITES_DEPTH;
        }
    }
    let vtg = &info.vtg;
    if vtg.writes_layer {
        fbits |= ShaderEmitFlags::WRITES_LAYER;
    }
    if vtg.writes_vprs_table_index {
        fbits |= ShaderEmitFlags::WRITES_VPRS;
    }

    let mut xfb_words = [[0u32; 32]; 4];
    for (b, dst_words) in xfb_words.iter_mut().enumerate() {
        for (w_idx, &chunk) in vtg.xfb.attr_index[b].as_chunks::<4>().0.iter().enumerate() {
            dst_words[w_idx] = u32::from_ne_bytes(chunk);
        }
    }
    let xfb_stride = core::array::from_fn(|b| u16::try_from(vtg.xfb.stride[b]).unwrap_or(0));
    let params = ShaderEmitParams {
        stage: gfx,
        hdr_addr: shader.hdr_addr,
        num_gprs: info.num_gprs,
        flags: ShaderEmitFlags::from_bits(fbits),
        clip_enable: vtg.clip_enable,
        cull_enable: vtg.cull_enable,
        xfb_stream: vtg.xfb.stream,
        xfb_attr_count: vtg.xfb.attr_count,
        xfb_stride,
        xfb_attr_words: [&xfb_words[0], &xfb_words[1], &xfb_words[2], &xfb_words[3]],
    };
    emit_shader(push, screen.info.cls_eng3d, &params);
}

fn emit_shaders(ctx: &NvrmContext, push: &mut PushGuard) {
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    if ctx.vs.is_null() || ctx.fs.is_null() {
        fatal(format_args!(
            "draw without a vertex and a fragment shader bound"
        ));
    }
    emit_unused_shaders_off(push, !ctx.gs.is_null());
    // SAFETY: `ctx.vs` is non-null and waited on.
    emit_one_shader(screen, push, unsafe { &*ctx.vs }, ctx.gs.is_null());
    if !ctx.gs.is_null() {
        // SAFETY: `ctx.gs` is non-null and waited on.
        emit_one_shader(screen, push, unsafe { &*ctx.gs }, true);
    }
    // SAFETY: `ctx.fs` is non-null and waited on.
    emit_one_shader(screen, push, unsafe { &*ctx.fs }, false);
}

fn emit_cbufs(ctx: &mut NvrmContext, push: &mut PushGuard) {
    let stages: [(mesa_shader_stage, GfxStage, *mut NvrmShader); 3] = [
        (MESA_SHADER_VERTEX, GfxStage::Vertex, ctx.vs),
        (MESA_SHADER_GEOMETRY, GfxStage::Geometry, ctx.gs),
        (MESA_SHADER_FRAGMENT, GfxStage::Fragment, ctx.fs),
    ];
    let hw_mask = (1u32 << DESC_CBUF_SLOT) - 1;
    for (ps, gfx, sh_ptr) in stages {
        if sh_ptr.is_null() {
            continue;
        }
        // SAFETY: `sh_ptr` is non-null and waited on.
        let mask = unsafe { (*sh_ptr).cbuf_mask };
        let sidx = usize::try_from(ps).unwrap_or(0);
        let group = gfx.bind_group();
        let rebind = ctx.cb_dirty[sidx] & mask & hw_mask;
        let mut bits = rebind;
        while bits != 0 {
            let i = bits.trailing_zeros();
            bits &= bits - 1;
            let ii = usize_from_u32(i);
            if i == 0 && ctx.cb_user[sidx] {
                let addr = ctx.drv_cb.va
                    + u64::from(const_u32_from_usize(gfx.index())) * u64::from(DRV_CB_STAGE_B);
                emit_cbuf_bind(push, group, i, Some((addr, DRV_CB_UNIFORM_B)));
            } else {
                let (buf, off, sz) = {
                    let cb = &ctx.cb[sidx][ii];
                    (cb.buffer, cb.buffer_offset, cb.buffer_size)
                };
                if buf.is_null() {
                    emit_cbuf_bind(push, group, i, None);
                } else {
                    keep(ctx, buf);
                    // SAFETY: `buf` is a live `NvrmResource`.
                    let addr = unsafe { NvrmResource::from_pipe(buf) }.bo.va + u64::from(off);
                    emit_cbuf_bind(push, group, i, Some((addr, cbuf_size(sz))));
                }
            }
        }
        ctx.cb_dirty[sidx] &= !rebind;
    }
}

fn emit_pending_invalidates(ctx: &mut NvrmContext, push: &mut PushGuard) {
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    let shader_gen = screen.shader_gen.load(Ordering::Acquire);
    if shader_gen != ctx.shader_gen_seen {
        ctx.inval.insert(Inval::INSTR);
        ctx.shader_gen_seen = shader_gen;
    }
    if !ctx.inval.is_empty() {
        emit_invalidates(push, ctx.inval);
        ctx.inval = Inval::EMPTY;
    }
}

fn emit_vertex(ctx: &mut NvrmContext, push: &mut PushGuard) {
    let (cls_eng3d, zero_va) = {
        // SAFETY: `ctx.base.screen` is live.
        let s = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        (s.info.cls_eng3d, s.zero_page.va)
    };
    // SAFETY: `ctx.velems` was checked non-null in `draw_vbo`.
    let ve = unsafe { &*ctx.velems };
    let mut stride = [0u32; usize_from_u32(PIPE_MAX_ATTRIBS)];
    let mut divisor = [0u32; usize_from_u32(PIPE_MAX_ATTRIBS)];
    let mut used = 0u32;

    for a in 0..ve.count {
        let el = &ve.el[usize_from_u32(a)];
        let Some(fmt) = get_va_format(u32::from(el.src_format)) else {
            fatal(format_args!(
                "vertex format {} is not implemented",
                short_name(u32::from(el.src_format))
            ));
        };
        let vb_idx = u32::from(el.vertex_buffer_index());
        emit_vertex_attr(
            push,
            a,
            vb_idx,
            u32::from(el.src_offset),
            fmt.widths,
            fmt.num_type,
            fmt.swap_rb,
        );
        used |= 1u32 << vb_idx;
        let vi = usize_from_u32(vb_idx);
        stride[vi] = el.src_stride;
        divisor[vi] = el.instance_divisor;
    }

    let streams = ctx.num_vb.max(ctx.emitted_vb_count);
    for b in 0..streams {
        let bi = usize_from_u32(b);
        let res_ptr = if b < ctx.num_vb && (used & (1u32 << b)) != 0 {
            // SAFETY: `is_user_buffer` was rejected in `set_vertex_buffers_cb`.
            unsafe { ctx.vb[bi].buffer.resource }
        } else {
            core::ptr::null_mut()
        };
        if res_ptr.is_null() {
            emit_vertex_stream(push, cls_eng3d, zero_va, b, None);
            continue;
        }
        let vb_off = ctx.vb[bi].buffer_offset;
        keep(ctx, res_ptr);
        let (bo_va, width0) = {
            // SAFETY: `res_ptr` is a live `NvrmResource`.
            let r = unsafe { NvrmResource::from_pipe(res_ptr) };
            (r.bo.va, r.base.width0)
        };
        let size = width0.saturating_sub(vb_off);
        let addr = bo_va + u64::from(vb_off);
        emit_vertex_stream(
            push,
            cls_eng3d,
            zero_va,
            b,
            Some((addr, size, stride[bi], divisor[bi])),
        );
    }
    ctx.emitted_vb_count = ctx.num_vb;
}

// ---- Shader local memory ----------------------------------------------------

/// Ensures the per-context VRAM SLM area is large enough for `(bytes_per_lane, crs_per_warp)`.
pub(crate) fn slm_ensure(ctx: &mut NvrmContext, bytes_per_lane: u32, crs_per_warp: u32) {
    if bytes_per_lane <= ctx.slm_bytes_per_lane && crs_per_warp <= ctx.slm_crs_per_warp {
        return;
    }
    let bpl = bytes_per_lane.max(ctx.slm_bytes_per_lane);
    let crs = crs_per_warp.max(ctx.slm_crs_per_warp);
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    let layout = slm_layout(
        bpl,
        crs,
        screen.info.max_warps_per_mp,
        screen.info.mp_per_tpc,
        screen.info.tpc_count,
    );
    ctx.flush_self(core::ptr::null_mut(), 0);
    bo_free(screen, &mut ctx.slm);
    let Some(bo) = bo_alloc(screen, layout.total_size, Domain::Vram) else {
        fatal(format_args!(
            "local memory area of {} B could not be allocated",
            layout.total_size
        ));
    };
    ctx.slm = bo;
    ctx.slm_bytes_per_lane = bpl;
    ctx.slm_crs_per_warp = crs;
    ctx.slm_per_warp = layout.per_warp;
    ctx.slm_per_tpc = layout.per_tpc;
    ctx.dirty.insert(Dirty::POOLS);
}

// ---- draw_vbo ---------------------------------------------------------------

struct DrawShadersInfo {
    max_slm: u32,
    max_crs: u32,
    tex_slots: u32,
    vs_desc: bool,
    gs_desc: bool,
    fs_desc: bool,
}

fn prepare_index_buffer(
    ctx: &mut NvrmContext,
    info: &pipe_draw_info,
    draws: &[pipe_draw_start_count_bias],
) -> (*mut pipe_resource, c_uint) {
    let mut ib: *mut pipe_resource = core::ptr::null_mut();
    let mut ib_offset: c_uint = 0;
    let index_size = u32::from(info.index_size);
    if index_size == 0 {
        return (ib, ib_offset);
    }
    if info.has_user_indices() {
        let start_b = draws[0].start * index_size;
        let mut span = 0u32;
        for d in draws {
            span = span.max((d.start + d.count) * index_size);
        }
        // SAFETY: `has_user_indices()` selects `info.index.user`.
        let user_ptr = unsafe { info.index.user }.cast::<u8>();
        // SAFETY: `user_ptr + start_b` holds `span - start_b` bytes.
        let src_ptr = unsafe { user_ptr.add(usize_from_u32(start_b)) };
        // SAFETY: uploading user index buffer into `stream_uploader`.
        unsafe {
            u_upload_data_ref(
                ctx.base.stream_uploader,
                start_b,
                span - start_b,
                4,
                src_ptr.cast(),
                &raw mut ib_offset,
                &raw mut ib,
            );
        }
        ib_offset = ib_offset.wrapping_sub(start_b);
    } else {
        // SAFETY: `!has_user_indices()` selects `info.index.resource`.
        let res_ib = unsafe { info.index.resource };
        // SAFETY: taking reference on index buffer.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut ib, res_ib) };
    }
    (ib, ib_offset)
}

fn wait_one_shader(ptr: *mut NvrmShader) -> (u32, u32, u32, bool) {
    if ptr.is_null() {
        return (0, 0, 0, false);
    }
    // SAFETY: `ptr` is a live `NvrmShader` bound on the context.
    let sh = unsafe { &mut *ptr };
    shader_wait(sh);
    let (slm, crs) = sh
        .bin
        .as_ref()
        .map_or((0, 0), |x| (x.info.slm_size, x.info.crs_size));
    (slm, crs, sh.tex_units + sh.image_units, sh.uses_desc)
}

fn wait_draw_shaders(ctx: &NvrmContext) -> DrawShadersInfo {
    if ctx.vs.is_null() || ctx.fs.is_null() {
        fatal(format_args!(
            "draw without a vertex and a fragment shader bound"
        ));
    }
    let (vs_slm, vs_crs, vs_tex, vs_desc) = wait_one_shader(ctx.vs);
    let (fs_slm, fs_crs, fs_tex, fs_desc) = wait_one_shader(ctx.fs);
    let (gs_slm, gs_crs, gs_tex, gs_desc) = wait_one_shader(ctx.gs);
    DrawShadersInfo {
        max_slm: vs_slm.max(fs_slm).max(gs_slm),
        max_crs: vs_crs.max(fs_crs).max(gs_crs),
        tex_slots: vs_tex + fs_tex + gs_tex,
        vs_desc,
        gs_desc,
        fs_desc,
    }
}

fn emit_draw_dirty_state(ctx: &mut NvrmContext, push: &mut PushGuard, sh: &DrawShadersInfo) {
    let d = ctx.dirty;
    if d.intersects(Dirty::BATCH) {
        ctx.cb_dirty.fill(u32::MAX);
        ctx.inval.insert(Inval::BATCH);
    }
    if d.intersects(Dirty::FB) {
        ctx.inval.insert(Inval::TEX_DATA);
    }
    if d.intersects(Dirty::POOLS) {
        emit_tex_pools(ctx, push);
        if ctx.slm.is_valid() {
            emit_slm_3d(push, ctx.slm.va, ctx.slm.size, ctx.slm_per_warp);
        }
    }
    if d.intersects(Dirty::FB) {
        emit_framebuffer(ctx, push);
    }
    if d.intersects(Dirty::VIEWPORT) {
        emit_viewport_state(ctx, push);
    }
    if d.intersects(Dirty::RAST) {
        emit_rasterizer_state(ctx, push);
    }
    if d.intersects(Dirty::DSA_BLEND) {
        emit_dsa_blend_state(ctx, push);
    }
    if d.intersects(Dirty::SHADERS) {
        emit_shaders(ctx, push);
    }
    emit_cbufs(ctx, push);
    if d.intersects(Dirty::SSBO.union(Dirty::SHADERS).union(Dirty::CBUFS)) {
        if sh.vs_desc {
            emit_ssbo_desc(ctx, push, MESA_SHADER_VERTEX, GfxStage::Vertex.bind_group());
        }
        if sh.gs_desc {
            emit_ssbo_desc(
                ctx,
                push,
                MESA_SHADER_GEOMETRY,
                GfxStage::Geometry.bind_group(),
            );
        }
        if sh.fs_desc {
            emit_ssbo_desc(
                ctx,
                push,
                MESA_SHADER_FRAGMENT,
                GfxStage::Fragment.bind_group(),
            );
        }
    }
    if d.intersects(Dirty::VERTEX) {
        emit_vertex(ctx, push);
    }
    if d.intersects(Dirty::COND) {
        emit_render_enable_state(ctx, push);
    }
    if d.intersects(Dirty::SO) {
        emit_so(ctx, push);
    }
    if d.intersects(Dirty::TEXTURES) {
        let vs_ptr = ctx.vs;
        let gs_ptr = ctx.gs;
        let fs_ptr = ctx.fs;
        // SAFETY: `vs_ptr` is waited on and stays live across `draw_vbo`.
        emit_textures(ctx, push, MESA_SHADER_VERTEX, GfxStage::Vertex, unsafe {
            &*vs_ptr
        });
        if !gs_ptr.is_null() {
            // SAFETY: `gs_ptr` is waited on and stays live across `draw_vbo`.
            emit_textures(
                ctx,
                push,
                MESA_SHADER_GEOMETRY,
                GfxStage::Geometry,
                unsafe { &*gs_ptr },
            );
        }
        // SAFETY: `fs_ptr` is waited on and stays live across `draw_vbo`.
        emit_textures(
            ctx,
            push,
            MESA_SHADER_FRAGMENT,
            GfxStage::Fragment,
            unsafe { &*fs_ptr },
        );
        tex_pool_write(ctx, push, false);
    }
    emit_pending_invalidates(ctx, push);
    ctx.dirty = Dirty::EMPTY;
}

struct DrawKick<'a> {
    cls_eng3d: u16,
    info: &'a pipe_draw_info,
    drawid_offset: c_uint,
    indirect: Option<&'a pipe_draw_indirect_info>,
    draws: &'a [pipe_draw_start_count_bias],
    indirect_stride: u32,
    indirect_cmd_b: u32,
    begin_op: u32,
}

fn emit_draw_kick(ctx: &mut NvrmContext, push: &mut PushGuard, k: &DrawKick<'_>) {
    let DrawKick {
        cls_eng3d,
        info,
        drawid_offset,
        indirect,
        draws,
        indirect_stride,
        indirect_cmd_b,
        begin_op,
    } = *k;
    let indexed = info.index_size != 0;
    if let Some(ind) = indirect {
        keep(ctx, ind.buffer);
        // SAFETY: `ind.buffer` is a live `NvrmResource`.
        let mut addr = unsafe { NvrmResource::from_pipe(ind.buffer) }.bo.va + u64::from(ind.offset);
        if cls_eng3d >= class::TURING_A {
            emit_draw_indirect_turing(
                push,
                cls_eng3d,
                begin_op,
                indexed,
                addr,
                ind.draw_count,
                indirect_stride,
            );
        } else {
            emit_draw_indirect_pre_turing_setup(push, cls_eng3d, begin_op);
            let max_per_push = ((PUSH_MAX_COUNT - 3) * 4) / indirect_stride;
            let pad_dw = (indirect_stride - indirect_cmd_b) / 4;
            let mut remaining = ind.draw_count;
            while remaining > 0 {
                let count = remaining.min(max_per_push);
                let range = u64::from(count) * u64::from(indirect_stride);
                let range_u32 = u32::try_from(range).unwrap_or(0);
                emit_draw_indirect_pre_turing_chunk_hdr(
                    push,
                    indexed,
                    count,
                    pad_dw,
                    range_u32 / 4,
                );
                ctx.push_indirect(push, addr, range_u32);
                addr += range;
                remaining -= count;
            }
        }
        return;
    }

    for (d_idx, draw) in draws.iter().enumerate() {
        if draw.count == 0 {
            continue;
        }
        let index_bias = if !indexed {
            0
        } else if info.index_bias_varies() {
            draw.index_bias
        } else {
            draws[0].index_bias
        };
        let params = DirectDrawParams {
            op: begin_op,
            indexed,
            draw_id: drawid_offset + u32::try_from(d_idx).unwrap_or(0),
            start: draw.start,
            count: draw.count,
            index_bias,
            start_instance: info.start_instance,
            instance_count: info.instance_count,
        };
        emit_draw_direct(push, cls_eng3d, &params);
    }
}

fn compute_draw_budget(
    cls_eng3d: u16,
    info: &pipe_draw_info,
    indirect: Option<&pipe_draw_indirect_info>,
    num_draws: u32,
    tex_slots: u32,
) -> (u32, u32, u32) {
    let hw_instancing = cls_eng3d >= class::PASCAL_B;
    let mme_instancing = !hw_instancing && info.instance_count > 1;
    let inst_mult = if hw_instancing || mme_instancing {
        1u64
    } else {
        u64::from(info.instance_count.max(1))
    };
    let mut draw_dw = 8u64 * u64::from(num_draws) * inst_mult;

    let indirect_cmd_b: u32 = if info.index_size != 0 { 20 } else { 16 };
    let indirect_stride = match indirect {
        Some(ind) if ind.draw_count > 1 => ind.stride,
        _ => indirect_cmd_b,
    };
    let mut indirect_chunks = 0u32;
    if let Some(ind) = indirect
        && cls_eng3d < class::TURING_A
    {
        if indirect_stride < indirect_cmd_b || !indirect_stride.is_multiple_of(4) {
            fatal(format_args!(
                "indirect draw stride {indirect_stride} (command {indirect_cmd_b} B)"
            ));
        }
        let per_chunk = ((PUSH_MAX_COUNT - 3) * 4) / indirect_stride;
        indirect_chunks = ind.draw_count.div_ceil(per_chunk);
        let headroom = const_u32_from_usize(EXEC_HEADROOM);
        if 2 * indirect_chunks + 2 > headroom {
            fatal(format_args!(
                "indirect draw of {} commands needs {indirect_chunks} push-indirect chunks; max {}",
                ind.draw_count,
                (headroom - 2) / 2
            ));
        }
    }
    draw_dw += 4 + 4 * u64::from(indirect_chunks);
    let total_dw = 2048u64
        + 3 * u64::from(drv_cb_load_dw(DRV_CB_HANDLES_B))
        + u64::from(tex_pool_write_dw(tex_slots))
        + draw_dw;
    if 2048u64 + 3 * u64::from(drv_cb_load_dw(DRV_CB_HANDLES_B)) + draw_dw
        > u64::from(PUSH_SIZE_B / 4)
    {
        fatal(format_args!(
            "draw of {num_draws} x {} instances needs {} push dwords on 3D class 0x{cls_eng3d:04x}; push buffer holds {}",
            info.instance_count,
            2048 + draw_dw,
            PUSH_SIZE_B / 4
        ));
    }
    let reserve_dw = u32::try_from(total_dw).unwrap_or(PUSH_SIZE_B / 4);
    (reserve_dw, indirect_stride, indirect_cmd_b)
}

extern "C" fn draw_vbo_cb(
    pctx: *mut pipe_context,
    info_ptr: *const pipe_draw_info,
    drawid_offset: c_uint,
    indirect_ptr: *const pipe_draw_indirect_info,
    draws_ptr: *const pipe_draw_start_count_bias,
    num_draws: c_uint,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_draw_vbo", || {
        if info_ptr.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let (cls_eng3d, zero_va) = {
            // SAFETY: `ctx.base.screen` is live.
            let s = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
            (s.info.cls_eng3d, s.zero_page.va)
        };
        // SAFETY: `info_ptr` is a valid draw info struct.
        let info = unsafe { &*info_ptr };
        let indirect = if indirect_ptr.is_null() {
            None
        } else {
            // SAFETY: `indirect_ptr` is valid.
            Some(unsafe { &*indirect_ptr })
        };
        if let Some(ind) = indirect
            && (!ind.count_from_stream_output.is_null() || !ind.indirect_draw_count.is_null())
        {
            fatal(format_args!(
                "draw-count / transform-feedback indirect draws are not supported"
            ));
        }
        if ctx.rast.is_null() || ctx.blend.is_null() || ctx.dsa.is_null() || ctx.velems.is_null() {
            fatal(format_args!(
                "draw without rasterizer/blend/dsa/vertex-elements state"
            ));
        }

        let draws: &[pipe_draw_start_count_bias] = if num_draws == 0 || draws_ptr.is_null() {
            &[]
        } else {
            // SAFETY: `draws_ptr` holds `num_draws` entries.
            unsafe { core::slice::from_raw_parts(draws_ptr, usize_from_u32(num_draws)) }
        };
        let (mut ib, ib_offset) = prepare_index_buffer(ctx, info, draws);
        let sh = wait_draw_shaders(ctx);

        slm_ensure(ctx, sh.max_slm, sh.max_crs);
        if ctx.dirty.intersects(Dirty::TEXTURES) {
            texture_reserve(ctx, sh.tex_slots);
        }
        so_prepare(ctx);

        let (reserve_dw, indirect_stride, indirect_cmd_b) =
            compute_draw_budget(cls_eng3d, info, indirect, num_draws, sh.tex_slots);
        fb_shadow_begin(ctx);
        if ctx.shadow_mask != 0 {
            ctx.shadow_written = true;
        }
        let mut push = ctx.push_begin(reserve_dw);
        emit_draw_dirty_state(ctx, &mut push, &sh);
        ctx.gfx_dirty_for_compute = true;

        let Some(begin_op) = prim_op(info.mode) else {
            fatal(format_args!("primitive {} is not implemented", info.mode));
        };
        let index_size = u32::from(info.index_size);
        let indexed = index_size != 0;
        if indexed {
            let (bo_va, width0) = {
                // SAFETY: `ib` is a live `NvrmResource`.
                let r = unsafe { NvrmResource::from_pipe(ib) };
                (r.bo.va, r.base.width0)
            };
            let size = width0.saturating_sub(ib_offset);
            let addr = bo_va + u64::from(ib_offset);
            let idx_u8 = u8::try_from(index_size).unwrap_or(4);
            emit_index_buffer(&mut push, cls_eng3d, zero_va, addr, size, idx_u8);
        }
        emit_draw_preamble(
            &mut push,
            indexed && info.primitive_restart(),
            info.restart_index,
            info.start_instance,
        );
        emit_draw_kick(
            ctx,
            &mut push,
            &DrawKick {
                cls_eng3d,
                info,
                drawid_offset,
                indirect,
                draws,
                indirect_stride,
                indirect_cmd_b,
                begin_op,
            },
        );

        ctx.push_end(push);
        if !ib.is_null() {
            keep(ctx, ib);
            // SAFETY: dropping local ref (`keep` holds batch ref).
            unsafe { nvrm_mesa_pipe_resource_reference(&raw mut ib, core::ptr::null_mut()) };
        }
    });
}

/// Wires draw, shader, CSO, and dynamic state callbacks onto `pipe_context`.
pub(crate) fn init_draw_functions(ctx: &mut NvrmContext) {
    ctx.sample_mask = 0xffff;
    let p = &mut ctx.base;
    p.draw_vbo = Some(draw_vbo_cb);
    p.create_blend_state = Some(create_blend_cb);
    p.bind_blend_state = Some(bind_blend_cb);
    p.delete_blend_state = Some(delete_blend_cb);
    p.create_rasterizer_state = Some(create_rasterizer_cb);
    p.bind_rasterizer_state = Some(bind_rasterizer_cb);
    p.delete_rasterizer_state = Some(delete_rasterizer_cb);
    p.create_depth_stencil_alpha_state = Some(create_dsa_cb);
    p.bind_depth_stencil_alpha_state = Some(bind_dsa_cb);
    p.delete_depth_stencil_alpha_state = Some(delete_dsa_cb);
    p.create_vertex_elements_state = Some(create_vertex_elements_cb);
    p.bind_vertex_elements_state = Some(bind_vertex_elements_cb);
    p.delete_vertex_elements_state = Some(delete_vertex_elements_cb);
    p.create_vs_state = Some(create_shader_state_cb);
    p.bind_vs_state = Some(bind_vs_state_cb);
    p.delete_vs_state = Some(delete_shader_state_cb);
    p.create_gs_state = Some(create_shader_state_cb);
    p.bind_gs_state = Some(bind_gs_state_cb);
    p.delete_gs_state = Some(delete_shader_state_cb);
    p.create_fs_state = Some(create_shader_state_cb);
    p.bind_fs_state = Some(bind_fs_state_cb);
    p.delete_fs_state = Some(delete_shader_state_cb);
    p.set_viewport_states = Some(set_viewport_states_cb);
    p.set_scissor_states = Some(set_scissor_states_cb);
    p.set_blend_color = Some(set_blend_color_cb);
    p.set_stencil_ref = Some(set_stencil_ref_cb);
    p.set_sample_mask = Some(set_sample_mask_cb);
    p.set_constant_buffer = Some(set_constant_buffer_cb);
    p.set_vertex_buffers = Some(set_vertex_buffers_cb);
}

/// Drops bound constant buffers, vertex buffers, and the per-context SLM BO at teardown.
pub(crate) fn draw_context_destroy(ctx: &mut NvrmContext) {
    for s in 0..NUM_SHADER_STAGES {
        for i in 0..MAX_CBUFS {
            let dst = &raw mut ctx.cb[s][i].buffer;
            // SAFETY: dropping constant buffer reference.
            unsafe { nvrm_mesa_pipe_resource_reference(dst, core::ptr::null_mut()) };
        }
    }
    for i in 0..usize_from_u32(ctx.num_vb) {
        let dst = &raw mut ctx.vb[i];
        // SAFETY: unreferencing bound vertex buffer.
        unsafe { nvrm_mesa_pipe_vertex_buffer_unreference(dst) };
    }
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    bo_free(screen, &mut ctx.slm);
}
