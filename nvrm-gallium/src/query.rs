// SPDX-License-Identifier: MIT
//! Occlusion / primitive queries, conditional rendering, and transform feedback (stream output).

use core::ffi::c_uint;
use core::mem::MaybeUninit;

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_logic::emit::{
    emit_query_report, emit_render_enable, emit_so_buffer, emit_so_disable, emit_so_enable,
    emit_so_pause_end, emit_so_pause_report, emit_zpass_enable,
};
use nvrm_logic::state::{Dirty, Domain, MAX_SO};
use nvrm_sys::{
    MESA_PRIM_UNKNOWN, PIPE_QUERY_OCCLUSION_COUNTER, PIPE_QUERY_OCCLUSION_PREDICATE,
    PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE, PIPE_QUERY_PRIMITIVES_EMITTED,
    PIPE_QUERY_PRIMITIVES_GENERATED, PIPE_RENDER_COND_BY_REGION_WAIT, PIPE_RENDER_COND_WAIT,
    mesa_prim, nvrm_mesa_pipe_resource_reference, nvrm_mesa_pipe_so_target_reference, pipe_context,
    pipe_query, pipe_query_result, pipe_render_cond_flag, pipe_resource, pipe_stream_output_target,
};

use crate::bo::{Bo, bo_alloc, bo_free, token_done, wait_token};
use crate::context::{NvrmContext, PushGuard, keep, seq_token};
use crate::diag::{Diag, fatal, log_err};
use crate::object::{BaseObject, from_base_mut, into_base_ptr, take_from_base};
use crate::resource::NvrmResource;
use crate::screen::NvrmScreen;

/// Opaque Gallium query object (`pipe_query`).
pub(crate) struct NvrmQuery {
    pub(crate) qtype: u32,
    pub(crate) index: u32,
    pub(crate) bo: Bo,
    pub(crate) flush_seq: u64,
    pub(crate) active: bool,
}

/// Transform-feedback stream-output target embedding `pipe_stream_output_target` at offset 0.
#[repr(C)]
pub(crate) struct NvrmSoTarget {
    pub(crate) base: pipe_stream_output_target,
    pub(crate) counter: Bo,
    pub(crate) flush_seq: u64,
    pub(crate) counter_written: bool,
}

// SAFETY: `#[repr(C)]` with `pipe_stream_output_target` at offset 0.
unsafe impl BaseObject for NvrmSoTarget {
    type Base = pipe_stream_output_target;
}

fn is_occlusion(qtype: u32) -> bool {
    matches!(
        qtype,
        PIPE_QUERY_OCCLUSION_COUNTER
            | PIPE_QUERY_OCCLUSION_PREDICATE
            | PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE
    )
}

extern "C" fn create_query_cb(
    pctx: *mut pipe_context,
    qtype: c_uint,
    index: c_uint,
) -> *mut pipe_query {
    nv_ffi::guard::<Diag, _>("nvrm_create_query", None, core::ptr::null_mut, || {
        match qtype {
            PIPE_QUERY_OCCLUSION_COUNTER
            | PIPE_QUERY_OCCLUSION_PREDICATE
            | PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE
            | PIPE_QUERY_PRIMITIVES_GENERATED
            | PIPE_QUERY_PRIMITIVES_EMITTED => {}
            _ => {
                log_err(format_args!("query type {qtype} is not implemented"));
                return core::ptr::null_mut();
            }
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe(pctx) };
        // SAFETY: `ctx.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        let Some(bo) = bo_alloc(screen, 64, Domain::Gart) else {
            log_err(format_args!("query buffer could not be allocated"));
            return core::ptr::null_mut();
        };
        // SAFETY: `bo.map` is a valid persistent GART mapping of at least 64 bytes.
        unsafe { core::ptr::write_bytes(bo.map.cast::<u8>(), 0, 64) };
        Box::into_raw(Box::new(NvrmQuery {
            qtype,
            index,
            bo,
            flush_seq: 0,
            active: false,
        }))
        .cast()
    })
}

extern "C" fn destroy_query_cb(pctx: *mut pipe_context, pq: *mut pipe_query) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_destroy_query", || {
        if pq.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        if ctx.has_pending() {
            ctx.flush_self(core::ptr::null_mut(), 0);
        }
        if ctx.cond_query == pq {
            ctx.cond_query = core::ptr::null_mut();
        }
        // SAFETY: `pq` was created by `create_query_cb`.
        let mut q = unsafe { Box::from_raw(pq.cast::<NvrmQuery>()) };
        // SAFETY: `ctx.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        bo_free(screen, &mut q.bo);
    });
}

fn query_report(ctx: &mut NvrmContext, q: &NvrmQuery, end: bool) {
    let addr = q.bo.va + if end { 0 } else { 16 };
    let zpass = !end && ctx.queries_enabled;
    let mut push = ctx.push_begin(16);
    emit_query_report(&mut push, q.qtype, q.index, addr, zpass);
    ctx.push_end(push);
}

extern "C" fn begin_query_cb(pctx: *mut pipe_context, pq: *mut pipe_query) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_begin_query",
        None,
        || false,
        || {
            if pq.is_null() {
                return false;
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
            // SAFETY: `pq` is a live `NvrmQuery`.
            let q = unsafe { &mut *pq.cast::<NvrmQuery>() };
            if is_occlusion(q.qtype) {
                if !ctx.occlusion_query.is_null() {
                    fatal(format_args!("two occlusion queries active at once"));
                }
                ctx.occlusion_query = pq.cast();
            }
            q.active = true;
            query_report(ctx, q, false);
            true
        },
    )
}

extern "C" fn end_query_cb(pctx: *mut pipe_context, pq: *mut pipe_query) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_end_query",
        None,
        || false,
        || {
            if pq.is_null() {
                return false;
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
            // SAFETY: `pq` is a live `NvrmQuery`.
            let q = unsafe { &mut *pq.cast::<NvrmQuery>() };
            query_report(ctx, q, true);
            if ctx.occlusion_query == pq.cast() {
                ctx.occlusion_query = core::ptr::null_mut();
            }
            q.active = false;
            q.flush_seq = ctx.flush_seq;
            true
        },
    )
}

extern "C" fn get_query_result_cb(
    pctx: *mut pipe_context,
    pq: *mut pipe_query,
    wait: bool,
    result: *mut pipe_query_result,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_get_query_result",
        None,
        || false,
        || {
            if pq.is_null() || result.is_null() {
                return false;
            }
            // SAFETY: `pctx` is a live `NvrmContext`.
            let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
            // SAFETY: `pq` is a live `NvrmQuery`.
            let q = unsafe { &*pq.cast::<NvrmQuery>() };
            if q.flush_seq == ctx.flush_seq {
                ctx.flush_self(core::ptr::null_mut(), 0);
            }
            // SAFETY: `ctx.base.screen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
            let token = seq_token(ctx, q.flush_seq);
            if !wait && !token_done(screen, token) {
                return false;
            }
            if !wait_token(screen, token) {
                log_err(format_args!("query result wait failed"));
                return false;
            }
            // SAFETY: `q.bo.map` is a valid 64-byte GART buffer holding GPU report qwords.
            let end_val = unsafe { core::ptr::read_volatile(q.bo.map.cast::<u64>()) };
            // SAFETY: begin report sits at offset 16 (qword index 2) inside the 64-byte GART buffer.
            let beg_ptr = unsafe { q.bo.map.cast::<u64>().add(2) };
            // SAFETY: `beg_ptr` is aligned and within `q.bo.map`.
            let beg_val = unsafe { core::ptr::read_volatile(beg_ptr) };
            let diff = end_val.wrapping_sub(beg_val);
            // SAFETY: `result` is a valid out-pointer to `pipe_query_result`.
            let out = unsafe { &mut *result };
            match q.qtype {
                PIPE_QUERY_OCCLUSION_PREDICATE | PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE => {
                    out.b = diff != 0;
                }
                _ => {
                    out.u64_ = diff;
                }
            }
            true
        },
    )
}

extern "C" fn set_active_query_state_cb(pctx: *mut pipe_context, enable: bool) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_active_query_state", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.queries_enabled = enable;
        if ctx.occlusion_query.is_null() {
            return;
        }
        let mut push = ctx.push_begin(4);
        emit_zpass_enable(&mut push, enable);
        ctx.push_end(push);
    });
}

// ---- Conditional rendering --------------------------------------------------

extern "C" fn render_condition_cb(
    pctx: *mut pipe_context,
    pq: *mut pipe_query,
    condition: bool,
    mode: pipe_render_cond_flag,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_render_condition", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.cond_query = pq;
        ctx.cond_cond = condition;
        ctx.cond_mode = mode;
        ctx.dirty.insert(Dirty::COND);
    });
}

/// Emits `SET_RENDER_ENABLE_*` for the active conditional render state.
pub(crate) fn emit_render_enable_state(ctx: &NvrmContext, push: &mut PushGuard) {
    let wait =
        ctx.cond_mode == PIPE_RENDER_COND_WAIT || ctx.cond_mode == PIPE_RENDER_COND_BY_REGION_WAIT;
    if ctx.cond_query.is_null() || !wait {
        emit_render_enable(push, None);
        return;
    }
    // SAFETY: `ctx.cond_query` is a live `NvrmQuery` (cleared on destroy).
    let q = unsafe { &*ctx.cond_query.cast::<NvrmQuery>() };
    if !is_occlusion(q.qtype)
        && q.qtype != PIPE_QUERY_PRIMITIVES_GENERATED
        && q.qtype != PIPE_QUERY_PRIMITIVES_EMITTED
    {
        fatal(format_args!("conditional render on query type {}", q.qtype));
    }
    emit_render_enable(push, Some((q.bo.va, ctx.cond_cond)));
}

// ---- Transform feedback (stream output) -------------------------------------

extern "C" fn create_so_target_cb(
    pctx: *mut pipe_context,
    res: *mut pipe_resource,
    buffer_offset: c_uint,
    buffer_size: c_uint,
) -> *mut pipe_stream_output_target {
    nv_ffi::guard::<Diag, _>("nvrm_create_so_target", None, core::ptr::null_mut, || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe(pctx) };
        // SAFETY: `ctx.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        let Some(counter) = bo_alloc(screen, 64, Domain::Gart) else {
            log_err(format_args!(
                "transform feedback counter could not be allocated"
            ));
            return core::ptr::null_mut();
        };
        // SAFETY: `counter.map` is a valid 64-byte GART mapping.
        unsafe { core::ptr::write_bytes(counter.map.cast::<u8>(), 0, 64) };
        // SAFETY: zero-initialized plain C struct before populating fields.
        let mut base = unsafe { MaybeUninit::<pipe_stream_output_target>::zeroed().assume_init() };
        base.reference.count = 1;
        // SAFETY: taking reference on `res` for `base.buffer`.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut base.buffer, res) };
        base.context = pctx;
        base.buffer_offset = buffer_offset;
        base.buffer_size = buffer_size;
        into_base_ptr(NvrmSoTarget {
            base,
            counter,
            flush_seq: 0,
            counter_written: false,
        })
    })
}

extern "C" fn so_target_destroy_cb(pctx: *mut pipe_context, pt: *mut pipe_stream_output_target) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_so_target_destroy", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        if ctx.has_pending() {
            ctx.flush_self(core::ptr::null_mut(), 0);
        }
        // SAFETY: `pt` was created by `create_so_target_cb` and its refcount reached 0.
        let Some(mut t) = (unsafe { take_from_base::<NvrmSoTarget>(pt) }) else {
            return;
        };
        // SAFETY: dropping reference on `t.base.buffer`.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut t.base.buffer, core::ptr::null_mut()) };
        // SAFETY: `ctx.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        bo_free(screen, &mut t.counter);
    });
}

fn so_counter_wait(ctx: &NvrmContext, flush_seq: u64) {
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    let tok = seq_token(ctx, flush_seq);
    if !wait_token(screen, tok) {
        fatal(format_args!("stream output counter wait failed"));
    }
}

/// Pauses active stream output and records per-buffer `STREAMING_BYTE_COUNT` reports.
pub(crate) fn so_pause(ctx: &mut NvrmContext) {
    if !ctx.so_active {
        return;
    }
    ctx.so_active = false;
    let max_so = const_u32_from_usize(MAX_SO);
    let mut push = ctx.push_begin(8 + 6 * max_so);
    emit_so_disable(&mut push);
    let num_so = ctx.num_so;
    let flush_seq = ctx.flush_seq;
    for i in 0..num_so {
        let idx = usize_from_u32(i);
        let pt = ctx.so[idx];
        if pt.is_null() {
            continue;
        }
        // SAFETY: `pt` is a live `NvrmSoTarget`.
        let Some(t) = (unsafe { from_base_mut::<NvrmSoTarget>(pt) }) else {
            continue;
        };
        emit_so_pause_report(&mut push, t.counter.va, i);
        t.counter_written = true;
        t.flush_seq = flush_seq;
        ctx.so_load[idx] = u32::MAX;
    }
    emit_so_pause_end(&mut push);
    ctx.push_end(push);
}

extern "C" fn set_stream_output_targets_cb(
    pctx: *mut pipe_context,
    num: c_uint,
    targets: *mut *mut pipe_stream_output_target,
    offsets: *const c_uint,
    _output_prim: mesa_prim,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_stream_output_targets", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let max_so = const_u32_from_usize(MAX_SO);
        if num > max_so {
            fatal(format_args!("{num} stream output targets (max {max_so})"));
        }
        so_pause(ctx);
        for i in 0..max_so {
            let idx = usize_from_u32(i);
            let t = if i < num && !targets.is_null() {
                // SAFETY: `targets` has `num` entries.
                let tp = unsafe { targets.add(idx) };
                // SAFETY: `tp` points to a valid `pipe_stream_output_target` pointer.
                unsafe { *tp }
            } else {
                core::ptr::null_mut()
            };
            let dst = &raw mut ctx.so[idx];
            // SAFETY: updating refcounted SO target slot.
            unsafe { nvrm_mesa_pipe_so_target_reference(dst, t) };
            ctx.so_load[idx] = if !t.is_null() && !offsets.is_null() {
                // SAFETY: `offsets` has `num` entries.
                let op = unsafe { offsets.add(idx) };
                // SAFETY: `op` points to a valid `u32` offset.
                unsafe { *op }
            } else {
                0
            };
        }
        ctx.num_so = num;
        ctx.dirty.insert(Dirty::SO);
    });
}

/// Resolves any `u32::MAX` (append) stream-output offsets before a draw opens its push.
pub(crate) fn so_prepare(ctx: &mut NvrmContext) {
    let num_so = ctx.num_so;
    for i in 0..num_so {
        let idx = usize_from_u32(i);
        let pt = ctx.so[idx];
        if pt.is_null() || ctx.so_load[idx] != u32::MAX {
            continue;
        }
        let (written, fseq, map) = {
            // SAFETY: `pt` is a live `NvrmSoTarget`.
            let Some(t) = (unsafe { from_base_mut::<NvrmSoTarget>(pt) }) else {
                continue;
            };
            (t.counter_written, t.flush_seq, t.counter.map)
        };
        if written && fseq == ctx.flush_seq {
            ctx.flush_self(core::ptr::null_mut(), 0);
        }
        if written {
            so_counter_wait(ctx, fseq);
            // SAFETY: `map` is a live 64-byte GART counter buffer written by the completed batch.
            ctx.so_load[idx] = unsafe { core::ptr::read_volatile(map.cast::<u32>()) };
        } else {
            ctx.so_load[idx] = 0;
        }
    }
}

/// Emits transform-feedback buffer bindings and enables stream output for the draw.
pub(crate) fn emit_so(ctx: &mut NvrmContext, push: &mut PushGuard) {
    if ctx.num_so == 0 {
        emit_so_disable(push);
        return;
    }
    for i in 0..const_u32_from_usize(MAX_SO) {
        let idx = usize_from_u32(i);
        let pt = if i < ctx.num_so {
            ctx.so[idx]
        } else {
            core::ptr::null_mut()
        };
        if pt.is_null() {
            emit_so_buffer(push, i, None);
            continue;
        }
        let (buf_res, buf_off, buf_sz, fseq, counter_map) = {
            // SAFETY: `pt` is a live `NvrmSoTarget`.
            let Some(t) = (unsafe { from_base_mut::<NvrmSoTarget>(pt) }) else {
                continue;
            };
            (
                t.base.buffer,
                t.base.buffer_offset,
                t.base.buffer_size,
                t.flush_seq,
                t.counter.map,
            )
        };
        if ctx.so_load[idx] == u32::MAX {
            if fseq == ctx.flush_seq {
                fatal(format_args!(
                    "stream output resume before its counter landed"
                ));
            }
            so_counter_wait(ctx, fseq);
            // SAFETY: `counter_map` holds the completed GPU counter report.
            ctx.so_load[idx] = unsafe { core::ptr::read_volatile(counter_map.cast::<u32>()) };
        }
        keep(ctx, buf_res);
        // SAFETY: `buf_res` is a live `NvrmResource`.
        let addr = unsafe { NvrmResource::from_pipe(buf_res) }.bo.va + u64::from(buf_off);
        emit_so_buffer(push, i, Some((addr, buf_sz, ctx.so_load[idx])));
    }
    emit_so_enable(push);
    ctx.so_active = true;
}

/// Wires query, conditional-render, and stream-output callbacks onto `pipe_context`.
pub(crate) fn init_query_functions(ctx: &mut NvrmContext) {
    ctx.queries_enabled = true;
    let p = &mut ctx.base;
    p.create_query = Some(create_query_cb);
    p.destroy_query = Some(destroy_query_cb);
    p.begin_query = Some(begin_query_cb);
    p.end_query = Some(end_query_cb);
    p.get_query_result = Some(get_query_result_cb);
    p.set_active_query_state = Some(set_active_query_state_cb);
    p.render_condition = Some(render_condition_cb);
    p.create_stream_output_target = Some(create_so_target_cb);
    p.stream_output_target_destroy = Some(so_target_destroy_cb);
    p.set_stream_output_targets = Some(set_stream_output_targets_cb);
}

/// Releases all bound stream-output targets at context teardown.
pub(crate) fn query_context_destroy(ctx: &mut NvrmContext) {
    for slot in &mut ctx.so {
        let dst = &raw mut *slot;
        // SAFETY: dropping reference on bound SO target.
        unsafe { nvrm_mesa_pipe_so_target_reference(dst, core::ptr::null_mut()) };
    }
}

/// Constant re-export for `blitter_save` SO primitive.
pub(crate) const SO_SAVE_PRIM: mesa_prim = MESA_PRIM_UNKNOWN;
