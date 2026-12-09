// SPDX-License-Identifier: MIT
//! Compute shader CSOs, SSBO/UBO descriptor tables, `memory_barrier`, and `launch_grid`.

use core::ffi::{c_uint, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::Ordering;

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_logic::emit::{
    emit_cbuf_bind, emit_dispatch_indirect_pre_turing_hdr, emit_dispatch_indirect_pre_turing_tail,
    emit_dispatch_indirect_turing, emit_dispatch_pcas, emit_flush_shader_data,
    emit_inval_sked_caches, emit_inval_tex_pools_compute, emit_invalidate_mme_data,
    emit_invalidate_shader_data, emit_invalidates, emit_render_wfi, emit_slm_compute,
    emit_tex_pools_compute,
};
use nvrm_logic::mthd::class;
use nvrm_logic::state::{
    CS_DESC_CBUF, CS_TEX_CBUF, DESC_CBUF_SLOT, DESC_SIZE, DescTable, Dirty, Inval, MAX_SSBOS,
    MAX_UBOS, NUM_SHADER_STAGES, QMD_TAIL_PAD_B, cbuf_size, tex_pool_write_dw,
};
use nvrm_sys::{
    MESA_SHADER_COMPUTE, NAK_MAX_QMD_SIZE_B, NAK_QMD_ALIGN_B, PIPE_BARRIER_INDIRECT_BUFFER,
    PIPE_BARRIER_UPDATE, PIPE_SHADER_IR_NIR, mesa_shader_stage, nak_fill_qmd, nak_qmd_cbuf,
    nak_qmd_info, nak_qmd_size_B, nir_shader, nvrm_mesa_pipe_resource_reference,
    pipe_compute_state, pipe_compute_state_object_info, pipe_context, pipe_grid_info,
    pipe_resource, pipe_shader_buffer, u_upload_data_ref,
};

use crate::context::{NvrmContext, PushGuard, keep};
use crate::diag::{Diag, fatal};
use crate::draw::{NvrmShader, compile_shader, free_shader, shader_wait, slm_ensure};
use crate::resource::NvrmResource;
use crate::screen::NvrmScreen;
use crate::texture::{tex_pool_write, texture_reserve, upload_tex_handles};

extern "C" fn set_shader_buffers_cb(
    pctx: *mut pipe_context,
    shader: mesa_shader_stage,
    start: c_uint,
    count: c_uint,
    buffers: *const pipe_shader_buffer,
    writable_bitmask: c_uint,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_shader_buffers", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let max_ssbo = const_u32_from_usize(MAX_SSBOS);
        if start + count > max_ssbo {
            fatal(format_args!(
                "shader buffers {start}..{} exceed {max_ssbo}",
                start + count
            ));
        }
        let sidx = usize::try_from(shader).unwrap_or(0);
        for i in 0..count {
            let slot = &mut ctx.ssbo[sidx][usize_from_u32(start + i)];
            if buffers.is_null() {
                // SAFETY: unbinding SSBO buffer ref.
                unsafe {
                    nvrm_mesa_pipe_resource_reference(&raw mut slot.buffer, core::ptr::null_mut());
                }
                slot.buffer_offset = 0;
                slot.buffer_size = 0;
            } else {
                // SAFETY: `buffers` has `count` entries.
                let buf_ptr = unsafe { buffers.add(usize_from_u32(i)) };
                // SAFETY: `buf_ptr` points to a valid `pipe_shader_buffer`.
                let src = unsafe { &*buf_ptr };
                // SAFETY: updating refcounted SSBO buffer slot.
                unsafe { nvrm_mesa_pipe_resource_reference(&raw mut slot.buffer, src.buffer) };
                slot.buffer_offset = src.buffer_offset;
                slot.buffer_size = src.buffer_size;
            }
        }
        let mask = if count >= 32 {
            u32::MAX
        } else {
            ((1u32 << count) - 1) << start
        };
        ctx.ssbo_writable[sidx] =
            (ctx.ssbo_writable[sidx] & !mask) | (writable_bitmask.wrapping_shl(start) & mask);
        ctx.dirty.insert(Dirty::SSBO);
    });
}

/// Fills the stage's SSBO/UBO/`num_workgroups` descriptor table and uploads it to constant memory.
pub(crate) fn upload_desc(
    ctx: &mut NvrmContext,
    stage: mesa_shader_stage,
    num_wg: Option<[u32; 3]>,
) -> u64 {
    let mut table = DescTable::new();
    let sidx = usize::try_from(stage).unwrap_or(0);
    for i in 0..MAX_SSBOS {
        let (buf, off, sz) = {
            let sb = &ctx.ssbo[sidx][i];
            (sb.buffer, sb.buffer_offset, sb.buffer_size)
        };
        if !buf.is_null() {
            keep(ctx, buf);
            // SAFETY: `buf` is a live `NvrmResource`.
            let r = unsafe { NvrmResource::from_pipe(buf) };
            let avail = r.base.width0.saturating_sub(off);
            table.set_ssbo(i, r.bo.va + u64::from(off), sz.min(avail));
        }
    }
    for i in 0..MAX_UBOS {
        let (buf, off, sz) = {
            let cb = &ctx.cb[sidx][i];
            (cb.buffer, cb.buffer_offset, cb.buffer_size)
        };
        if !buf.is_null() {
            keep(ctx, buf);
            // SAFETY: `buf` is a live `NvrmResource`.
            let r = unsafe { NvrmResource::from_pipe(buf) };
            let avail = r.base.width0.saturating_sub(off);
            table.set_ubo(i, r.bo.va + u64::from(off), sz.min(avail));
        }
    }
    if let Some(wg) = num_wg {
        table.set_num_workgroups(wg);
    }

    let mut buf: *mut pipe_resource = core::ptr::null_mut();
    let mut offset: c_uint = 0;
    // SAFETY: `ctx.base.screen` is live.
    let align = unsafe { (*ctx.base.screen).caps.constant_buffer_offset_alignment };
    // SAFETY: `const_uploader` is live; `table.as_words()` holds `DESC_SIZE` bytes.
    unsafe {
        u_upload_data_ref(
            ctx.base.const_uploader,
            0,
            const_u32_from_usize(DESC_SIZE),
            align,
            table.as_words().as_ptr().cast(),
            &raw mut offset,
            &raw mut buf,
        );
    }
    if buf.is_null() {
        fatal(format_args!("descriptor table upload failed"));
    }
    keep(ctx, buf);
    // SAFETY: `buf` is a live `NvrmResource`.
    let addr = unsafe { NvrmResource::from_pipe(buf) }.bo.va + u64::from(offset);
    // SAFETY: dropping local ref (`keep` holds batch ref).
    unsafe { nvrm_mesa_pipe_resource_reference(&raw mut buf, core::ptr::null_mut()) };
    addr
}

/// Graphics: uploads and binds the stage's descriptor table as constant buffer `DESC_CBUF_SLOT`.
pub(crate) fn emit_ssbo_desc(
    ctx: &mut NvrmContext,
    push: &mut PushGuard,
    stage: mesa_shader_stage,
    group: u32,
) {
    let addr = upload_desc(ctx, stage, None);
    emit_cbuf_bind(
        push,
        group,
        DESC_CBUF_SLOT,
        Some((addr, const_u32_from_usize(DESC_SIZE))),
    );
}

extern "C" fn create_compute_state_cb(
    pctx: *mut pipe_context,
    cso: *const pipe_compute_state,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>(
        "nvrm_create_compute_state",
        None,
        core::ptr::null_mut,
        || {
            if cso.is_null() {
                return core::ptr::null_mut();
            }
            // SAFETY: `cso` is a valid compute CSO template.
            let c = unsafe { &*cso };
            if c.ir_type != PIPE_SHADER_IR_NIR {
                fatal(format_args!(
                    "compute shader IR type {} (only NIR)",
                    c.ir_type
                ));
            }
            let nir = c.prog.cast_mut().cast::<nir_shader>();
            // SAFETY: `nir` is a valid NIR shader passed by Mesa.
            let shared_sz = unsafe { (*nir).info.shared_size };
            if c.static_shared_mem > shared_sz {
                fatal(format_args!(
                    "compute state asks {} B static shared memory beyond the shader's {shared_sz} B",
                    c.static_shared_mem
                ));
            }
            // SAFETY: `nir` is valid.
            if unsafe { (*nir).info.workgroup_size_variable() } {
                fatal(format_args!("variable workgroup size is not advertised"));
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe(pctx) };
            compile_shader(ctx, nir).cast()
        },
    )
}

extern "C" fn bind_compute_state_cb(pctx: *mut pipe_context, shader: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_bind_compute_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.cs = shader.cast::<NvrmShader>();
    });
}

extern "C" fn delete_compute_state_cb(pctx: *mut pipe_context, shader: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_delete_compute_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let sh = shader.cast::<NvrmShader>();
        if ctx.cs == sh {
            ctx.cs = core::ptr::null_mut();
        }
        free_shader(ctx, sh);
    });
}

extern "C" fn get_compute_state_info_cb(
    _pctx: *mut pipe_context,
    shader: *mut c_void,
    info: *mut pipe_compute_state_object_info,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_get_compute_state_info", || {
        if shader.is_null() || info.is_null() {
            return;
        }
        // SAFETY: `shader` is a live `NvrmShader`.
        let sh = unsafe { &mut *shader.cast::<NvrmShader>() };
        shader_wait(sh);
        let slm_size = sh.bin.as_ref().map_or(0, |b| b.info.slm_size);
        // SAFETY: `info` is a valid out-pointer.
        let out = unsafe { &mut *info };
        out.max_threads = 1024;
        out.preferred_simd_size = 32;
        out.simd_sizes = 32;
        out.private_memory = slm_size;
    });
}

extern "C" fn memory_barrier_cb(pctx: *mut pipe_context, flags: c_uint) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_memory_barrier", || {
        if (flags & !PIPE_BARRIER_UPDATE) == 0 {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        // SAFETY: `ctx.base.screen` is live.
        let info = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }.info;
        let mut push = ctx.push_begin(32);
        emit_render_wfi(&mut push);
        emit_flush_shader_data(&mut push);
        emit_invalidate_shader_data(&mut push, info.cls_compute);
        if (flags & PIPE_BARRIER_INDIRECT_BUFFER) != 0 {
            emit_invalidate_mme_data(&mut push, info.cls_eng3d);
        }
        ctx.push_end(push);
        ctx.gfx_dirty_for_compute = false;
        ctx.inval = Inval::EMPTY;
    });
}

struct QmdUpload<'a> {
    screen_info: &'a nvrm_sys::nv_device_info,
    si: &'a nvrm_sys::nak_shader_info,
    hdr_addr: u64,
    smem_size: u32,
    grid: [u32; 3],
    desc_addr: u64,
    tex_addr: u64,
    tex_size_b: u32,
}

fn upload_qmd(ctx: &mut NvrmContext, q: &QmdUpload<'_>) -> u64 {
    let QmdUpload {
        screen_info,
        si,
        hdr_addr,
        smem_size,
        grid,
        desc_addr,
        tex_addr,
        tex_size_b,
    } = *q;
    // SAFETY: zero-initialized plain C struct before filling QMD fields.
    let mut qi = unsafe { MaybeUninit::<nak_qmd_info>::zeroed().assume_init() };
    qi.addr = hdr_addr;
    qi.smem_size = smem_size;
    qi.global_size = grid;

    let cs_idx = usize::try_from(MESA_SHADER_COMPUTE).unwrap_or(5);
    let cb0_buf = ctx.cb[cs_idx][0].buffer;
    let cb0_off = ctx.cb[cs_idx][0].buffer_offset;
    let cb0_sz = ctx.cb[cs_idx][0].buffer_size;
    if !cb0_buf.is_null() {
        keep(ctx, cb0_buf);
        // SAFETY: `cb0_buf` is a live `NvrmResource`.
        let cb0_va = unsafe { NvrmResource::from_pipe(cb0_buf) }.bo.va + u64::from(cb0_off);
        let idx = usize_from_u32(qi.num_cbufs);
        qi.cbufs[idx] = nak_qmd_cbuf {
            index: 0,
            size: cbuf_size(cb0_sz),
            addr: cb0_va,
        };
        qi.num_cbufs += 1;
    }
    {
        let idx = usize_from_u32(qi.num_cbufs);
        qi.cbufs[idx] = nak_qmd_cbuf {
            index: CS_DESC_CBUF,
            size: const_u32_from_usize(DESC_SIZE),
            addr: desc_addr,
        };
        qi.num_cbufs += 1;
    }
    if tex_addr != 0 {
        let idx = usize_from_u32(qi.num_cbufs);
        qi.cbufs[idx] = nak_qmd_cbuf {
            index: CS_TEX_CBUF,
            size: tex_size_b,
            addr: tex_addr,
        };
        qi.num_cbufs += 1;
    }

    // SAFETY: `screen_info` is valid.
    let qmd_size_b = unsafe { nak_qmd_size_B(screen_info) };
    let qmd_pad_u32 = const_u32_from_usize(QMD_TAIL_PAD_B);
    let mut qmd = [0u32; (usize_from_u32(NAK_MAX_QMD_SIZE_B) + QMD_TAIL_PAD_B) / 4];
    // SAFETY: `qmd` has capacity `NAK_MAX_QMD_SIZE_B + QMD_TAIL_PAD_B >= qmd_size_b`.
    unsafe {
        nak_fill_qmd(
            screen_info,
            si,
            &raw const qi,
            qmd.as_mut_ptr().cast(),
            usize_from_u32(qmd_size_b),
        );
    }

    let mut qbuf: *mut pipe_resource = core::ptr::null_mut();
    let mut qoff: c_uint = 0;
    // SAFETY: `stream_uploader` is live; `qmd` holds `qmd_size_b + QMD_TAIL_PAD_B` bytes.
    unsafe {
        u_upload_data_ref(
            ctx.base.stream_uploader,
            0,
            qmd_size_b + qmd_pad_u32,
            NAK_QMD_ALIGN_B,
            qmd.as_ptr().cast(),
            &raw mut qoff,
            &raw mut qbuf,
        );
    }
    if qbuf.is_null() {
        fatal(format_args!("QMD upload failed"));
    }
    keep(ctx, qbuf);
    // SAFETY: `qbuf` is a live `NvrmResource`.
    let qmd_addr = unsafe { NvrmResource::from_pipe(qbuf) }.bo.va + u64::from(qoff);
    // SAFETY: dropping local ref (`keep` holds batch ref).
    unsafe { nvrm_mesa_pipe_resource_reference(&raw mut qbuf, core::ptr::null_mut()) };
    qmd_addr
}

extern "C" fn launch_grid_cb(pctx: *mut pipe_context, info_ptr: *const pipe_grid_info) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_launch_grid", || {
        if info_ptr.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        // SAFETY: `info_ptr` is a valid grid descriptor.
        let info = unsafe { &*info_ptr };
        let cs_ptr = ctx.cs;
        if cs_ptr.is_null() {
            fatal(format_args!("launch_grid without a compute shader bound"));
        }
        // SAFETY: `cs_ptr` is a live `NvrmShader`.
        let cs = unsafe { &mut *cs_ptr };
        shader_wait(cs);

        if info.variable_shared_mem != 0
            || info.work_dim > 3
            || info.grid_base[0] != 0
            || info.grid_base[1] != 0
            || info.grid_base[2] != 0
        {
            fatal(format_args!(
                "launch_grid with variable shared memory / base groups is not supported"
            ));
        }

        let Some(bin) = cs.bin.as_ref() else {
            fatal(format_args!("compute shader binary missing after wait"));
        };
        let si = bin.info;
        // SAFETY: `cs` is a compute shader, so `si.__bindgen_anon_1.cs` is active.
        let cs_info = unsafe { si.__bindgen_anon_1.cs };
        for i in 0..3 {
            if info.block[i] != u32::from(cs_info.local_size[i]) {
                fatal(format_args!(
                    "launch_grid block {}x{}x{} differs from the shader's {}x{}x{}",
                    info.block[0],
                    info.block[1],
                    info.block[2],
                    cs_info.local_size[0],
                    cs_info.local_size[1],
                    cs_info.local_size[2]
                ));
            }
        }
        let indirect = !info.indirect.is_null();
        if !indirect && (info.grid[0] == 0 || info.grid[1] == 0 || info.grid[2] == 0) {
            return;
        }
        let grid = if indirect { [0, 0, 0] } else { info.grid };

        slm_ensure(ctx, si.slm_size, si.crs_size);
        let tex_slots = cs.tex_units + cs.image_units;
        let tex_write_dw = tex_pool_write_dw(tex_slots);
        ctx.push_reserve(96 + tex_write_dw);
        texture_reserve(ctx, tex_slots);

        let desc_addr = upload_desc(ctx, MESA_SHADER_COMPUTE, Some(grid));
        let (tex_addr, tex_size_b) = upload_tex_handles(ctx, MESA_SHADER_COMPUTE, cs);
        // SAFETY: `ctx.base.screen` is live.
        let screen_info = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }.info;
        let qmd_addr = upload_qmd(
            ctx,
            &QmdUpload {
                screen_info: &screen_info,
                si: &si,
                hdr_addr: cs.hdr_addr,
                smem_size: u32::from(cs_info.smem_size),
                grid,
                desc_addr,
                tex_addr,
                tex_size_b,
            },
        );
        emit_compute_kick(
            ctx,
            &screen_info,
            info,
            tex_write_dw,
            tex_addr,
            desc_addr,
            qmd_addr,
        );
    });
}

fn emit_compute_kick(
    ctx: &mut NvrmContext,
    screen_info: &nvrm_sys::nv_device_info,
    info: &pipe_grid_info,
    tex_write_dw: u32,
    tex_addr: u64,
    desc_addr: u64,
    qmd_addr: u64,
) {
    let cur_shader_gen = {
        // SAFETY: `ctx.base.screen` is live.
        unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
            .shader_gen
            .load(Ordering::Acquire)
    };
    let mut push = ctx.push_begin(96 + tex_write_dw);
    if ctx.gfx_dirty_for_compute {
        // Order compute reads after prior 3D ROP writes in the same batch without requiring
        // an explicit `glMemoryBarrier` (OpenGL FBO -> texture readback coherence).
        emit_render_wfi(&mut push);
        ctx.inval.insert(Inval::TEX_DATA);
        ctx.gfx_dirty_for_compute = false;
    }
    if cur_shader_gen != ctx.shader_gen_seen {
        ctx.inval.insert(Inval::INSTR);
        ctx.shader_gen_seen = cur_shader_gen;
    }
    let new_batch = ctx.cs_batch_seq != ctx.flush_seq + 1;
    if new_batch {
        emit_inval_sked_caches(&mut push, screen_info.cls_compute);
        ctx.inval.insert(Inval::BATCH);
        ctx.cs_batch_seq = ctx.flush_seq + 1;
    }
    if !ctx.inval.is_empty() {
        emit_invalidates(&mut push, ctx.inval);
        ctx.inval = Inval::EMPTY;
    }
    tex_pool_write(ctx, &mut push, true);

    if tex_addr != 0 {
        if ctx.cs_pools_seq != ctx.flush_seq + 1 {
            emit_tex_pools_compute(&mut push, ctx.tex_pool.va);
            ctx.cs_pools_seq = ctx.flush_seq + 1;
        }
        emit_inval_tex_pools_compute(&mut push);
    }

    if ctx.slm.is_valid()
        && (new_batch || ctx.cs_slm_va != ctx.slm.va || ctx.cs_slm_per_tpc != ctx.slm_per_tpc)
    {
        emit_slm_compute(
            &mut push,
            screen_info.cls_compute,
            ctx.slm.va,
            ctx.slm_per_tpc,
        );
        ctx.cs_slm_va = ctx.slm.va;
        ctx.cs_slm_per_tpc = ctx.slm_per_tpc;
    }

    if !info.indirect.is_null() {
        keep(ctx, info.indirect);
        // SAFETY: `info.indirect` is a live `NvrmResource`.
        let dispatch_addr = unsafe { NvrmResource::from_pipe(info.indirect) }.bo.va
            + u64::from(info.indirect_offset);
        if screen_info.cls_eng3d >= class::TURING_A {
            emit_dispatch_indirect_turing(
                &mut push,
                screen_info.cls_compute,
                dispatch_addr,
                desc_addr,
                qmd_addr,
            );
        } else {
            emit_dispatch_indirect_pre_turing_hdr(&mut push);
            ctx.push_indirect(&mut push, dispatch_addr, 3 * 4);
            emit_dispatch_indirect_pre_turing_tail(&mut push, desc_addr, qmd_addr);
        }
    }

    emit_dispatch_pcas(&mut push, screen_info.cls_compute, qmd_addr);
    ctx.push_end(push);
    ctx.inval
        .insert(Inval::TEX_DATA.union(Inval::GLOBAL).union(Inval::CONSTANT));
}

/// Wires compute CSO, dispatch, SSBO, and memory-barrier callbacks onto `pipe_context`.
pub(crate) fn init_compute_functions(pctx: &mut pipe_context) {
    pctx.create_compute_state = Some(create_compute_state_cb);
    pctx.bind_compute_state = Some(bind_compute_state_cb);
    pctx.delete_compute_state = Some(delete_compute_state_cb);
    pctx.get_compute_state_info = Some(get_compute_state_info_cb);
    pctx.launch_grid = Some(launch_grid_cb);
    pctx.set_shader_buffers = Some(set_shader_buffers_cb);
    pctx.memory_barrier = Some(memory_barrier_cb);
}

/// Releases all bound SSBO resource references at context teardown.
pub(crate) fn compute_context_destroy(ctx: &mut NvrmContext) {
    for s in 0..NUM_SHADER_STAGES {
        for i in 0..MAX_SSBOS {
            let dst = &raw mut ctx.ssbo[s][i].buffer;
            // SAFETY: dropping reference on bound SSBO resource.
            unsafe { nvrm_mesa_pipe_resource_reference(dst, core::ptr::null_mut()) };
        }
    }
}
