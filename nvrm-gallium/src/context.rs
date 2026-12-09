// SPDX-License-Identifier: MIT
//! Gallium `pipe_context`: GPFIFO push chunk ring, batch submission & flush, linear render
//! shadows, `CLEAR_SURFACE` clears, `u_blitter` blits, and native sync-file fences.

use core::ffi::{c_int, c_uint, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::Ordering;
use std::collections::{HashSet, VecDeque};

use nv_rm_abi::{NV_RM_EXEC_INCOMPLETE, NV_RM_EXEC_NO_PREFETCH, NvRmExec};
use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_logic::emit::{
    ClearSurfacesParams, ColorTargetDesc, StencilTargetDesc, ZsTargetDesc, emit_clear_surfaces,
    emit_color_target as emit_color_target_hw, emit_ct_select, emit_render_wfi, emit_surface_clip,
    emit_zcull_clear, emit_zcull_disable, emit_zcull_setup, emit_zs_target as emit_zs_target_hw,
    pascal_a_clear_begin_dw, pascal_a_clear_end_dw,
};
use nvrm_logic::mthd::class;
use nvrm_logic::push::PushSink;
use nvrm_logic::state::{
    BATCH_RING, CbDiffRun, DRV_CB_HANDLES_B, DRV_CB_UNIFORM_B, Dirty, Domain, EXEC_HEADROOM,
    GFX_STAGES, Inval, MAX_CBUFS, MAX_EXECS, MAX_IMAGES, MAX_RTS, MAX_SO, MAX_SSBOS, MAX_TEX_UNITS,
    NUM_SHADER_STAGES, PUSH_BATCH_MAX_CHUNKS, PUSH_MEM_MAX_B, PUSH_SIZE_B, SeqTokenRing,
    TexSlotTable,
};
use nvrm_logic::zcull::{ZcullDeviceInfo, ZcullRegion, ZcullZFormat};
use nvrm_sys::{
    MESA_SHADER_FRAGMENT, NIL_IMAGE_DIM_3D, PIPE_BIND_RENDER_TARGET, PIPE_BUFFER,
    PIPE_CLEAR_COLOR0, PIPE_CLEAR_DEPTH, PIPE_CLEAR_STENCIL, PIPE_FD_TYPE_NATIVE_SYNC,
    PIPE_FORMAT_S8_UINT, PIPE_FORMAT_S8_UINT_Z24_UNORM, PIPE_FORMAT_X8Z24_UNORM,
    PIPE_FORMAT_Z16_UNORM, PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_FORMAT_Z24X8_UNORM,
    PIPE_FORMAT_Z32_FLOAT, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, PIPE_MASK_S, PIPE_MASK_Z,
    PIPE_MAX_ATTRIBS, PIPE_TEXTURE_2D, blitter_context, nil_format_to_color_target,
    nil_format_to_depth_stencil, nil_image_level_extent_sa, nil_image_level_z_offset_B,
    nvrm_mesa_pipe_resource_reference, nvrm_mesa_pipe_sampler_view_reference,
    nvrm_mesa_pipe_so_target_reference, nvrm_mesa_pipe_vertex_buffer_reference,
    nvrm_mesa_u_default_resource_release, nvrm_mesa_u_default_sampler_view_release,
    os_dupfd_cloexec, pipe_blend_color, pipe_blend_state, pipe_clip_state, pipe_constant_buffer,
    pipe_context, pipe_depth_stencil_alpha_state, pipe_fd_type, pipe_fence_handle,
    pipe_framebuffer_state, pipe_poly_stipple, pipe_query, pipe_rasterizer_state, pipe_reference,
    pipe_render_cond_flag, pipe_resource, pipe_sampler_view, pipe_scissor_state, pipe_screen,
    pipe_shader_buffer, pipe_stencil_ref, pipe_stream_output_target, pipe_surface,
    pipe_vertex_buffer, pipe_viewport_state, u_upload_create_default, u_upload_destroy,
    util_blitter_blit, util_blitter_clear_depth_stencil, util_blitter_create,
    util_blitter_default_dst_texture, util_blitter_destroy, util_blitter_is_blit_supported,
    util_blitter_stencil_fallback, util_copy_framebuffer_state, util_unreference_framebuffer_state,
};

use crate::bo::{Bo, PendingShaderFree, bo_alloc, bo_free, submit_async, token_done, wait_token};
use crate::compute::{compute_context_destroy, init_compute_functions};
use crate::copy::{copy_image_linear_plane, init_copy_functions, push_render_wfi};
use crate::diag::{Diag, close_fd, fatal, log_err};
use crate::draw::{
    NvrmShader, NvrmVelems, draw_context_destroy, emit_sample_layout, init_draw_functions,
};
use crate::format::{blocksize, has_depth, has_stencil, short_name};
use crate::handle::decompress_resource_in_place;
use crate::object::{BaseObject, from_base, from_base_mut, into_base_ptr_box, take_from_base};
use crate::query::{
    NvrmQuery, SO_SAVE_PRIM, emit_render_enable_state, init_query_functions, query_context_destroy,
    so_pause,
};
use crate::resource::{NvrmResource, init_transfer_functions};
use crate::screen::{NvrmFence, NvrmScreen};
use crate::texture::{
    NvrmSampler, init_texture_functions, texture_context_destroy, texture_context_init,
};

/// One GART pushbuffer chunk owned by a context.
pub(crate) struct PushChunk {
    pub(crate) bo: Bo,
    pub(crate) token: u64,
}

/// One batch slot in the per-context texture/sampler pool ring.
#[derive(Default)]
pub(crate) struct BatchSlot {
    pub(crate) tex_pool: Bo,
    pub(crate) token: u64,
}

/// Zero-copy pushbuffer writer into the currently active mapped GART chunk.
pub(crate) struct PushGuard {
    cur: *mut u32,
    limit: *mut u32,
    last_hdr: *mut u32,
}

impl PushGuard {
    fn new(start: *mut u32, dw: u32) -> Self {
        // SAFETY: `ctx.push_reserve(dw)` guaranteed at least `dw` dwords remain in the chunk.
        let limit = unsafe { start.add(usize_from_u32(dw)) };
        Self {
            cur: start,
            limit,
            last_hdr: core::ptr::null_mut(),
        }
    }

    #[inline]
    pub(crate) fn cur_ptr(&self) -> *mut u32 {
        self.cur
    }

    #[inline]
    pub(crate) fn into_cur_ptr(self) -> *mut u32 {
        self.cur
    }
}

impl PushSink for PushGuard {
    #[inline]
    fn push_hdr(&mut self, hdr: u32) {
        assert!(self.cur < self.limit, "pushbuffer reservation overflow");
        self.last_hdr = self.cur;
        // SAFETY: `self.cur < self.limit` lies inside the reserved GART chunk range.
        unsafe { self.cur.write(hdr) };
        // SAFETY: advancing within `[start, limit]`.
        self.cur = unsafe { self.cur.add(1) };
    }

    #[inline]
    fn push_raw(&mut self, dw: u32) {
        assert!(self.cur < self.limit, "pushbuffer reservation overflow");
        // SAFETY: `self.cur < self.limit` lies inside the reserved GART chunk range.
        unsafe { self.cur.write(dw) };
        // SAFETY: advancing within `[start, limit]`.
        self.cur = unsafe { self.cur.add(1) };
    }

    #[inline]
    fn push_raw_slice(&mut self, dws: &[u32]) {
        // SAFETY: checking remaining capacity in dwords.
        let rem = usize::try_from(unsafe { self.limit.offset_from(self.cur) }).unwrap_or(0);
        assert!(dws.len() <= rem, "pushbuffer reservation overflow");
        // SAFETY: `dws.len() <= rem` guarantees destination is in bounds and non-overlapping.
        unsafe { core::ptr::copy_nonoverlapping(dws.as_ptr(), self.cur, dws.len()) };
        // SAFETY: advancing within `[start, limit]`.
        self.cur = unsafe { self.cur.add(dws.len()) };
    }

    #[inline]
    fn update_last_count(&mut self, extra: u32) {
        assert!(!self.last_hdr.is_null(), "update_last_count with no header");
        // SAFETY: `self.last_hdr` points to the most recently emitted header word.
        let hdr = unsafe { self.last_hdr.read() };
        let count = ((hdr >> 16) & 0x1fff) + extra;
        assert!(count <= 0x1fff, "push method count overflow");
        // SAFETY: updating count field in place.
        unsafe { self.last_hdr.write((hdr & !(0x1fff << 16)) | (count << 16)) };
    }
}

/// Driver Gallium context embedding Mesa's `pipe_context` at offset 0.
#[repr(C)]
pub(crate) struct NvrmContext {
    pub(crate) base: pipe_context,
    pub(crate) push_chunk: Option<PushChunk>,
    pub(crate) push_bo: Bo,
    pub(crate) push_start: *mut u32,
    pub(crate) push_cur: *mut u32,
    pub(crate) push_batch_chunks: Vec<PushChunk>,
    pub(crate) push_free_chunks: VecDeque<PushChunk>,
    pub(crate) push_chunk_count: u32,
    pub(crate) execs: Vec<NvRmExec>,
    pub(crate) keep_set: HashSet<usize>,
    pub(crate) fb: pipe_framebuffer_state,
    pub(crate) render_linear: bool,
    pub(crate) shadow_mask: u8,
    pub(crate) shadow_loaded: bool,
    pub(crate) shadow_written: bool,
    pub(crate) shadow_discarded: u8,
    pub(crate) blitter: *mut blitter_context,

    // Graphics pipeline state
    pub(crate) vs: *mut NvrmShader,
    pub(crate) gs: *mut NvrmShader,
    pub(crate) fs: *mut NvrmShader,
    pub(crate) cs: *mut NvrmShader,
    pub(crate) blend: *mut pipe_blend_state,
    pub(crate) rast: *mut pipe_rasterizer_state,
    pub(crate) dsa: *mut pipe_depth_stencil_alpha_state,
    pub(crate) velems: *mut NvrmVelems,
    pub(crate) viewport: pipe_viewport_state,
    pub(crate) scissor: pipe_scissor_state,
    pub(crate) blend_color: pipe_blend_color,
    pub(crate) stencil_ref: pipe_stencil_ref,
    pub(crate) sample_mask: u32,
    pub(crate) cb: [[pipe_constant_buffer; MAX_CBUFS]; NUM_SHADER_STAGES],
    pub(crate) cb_user: [bool; NUM_SHADER_STAGES],
    pub(crate) cb_dirty: [u32; NUM_SHADER_STAGES],
    pub(crate) ssbo: [[pipe_shader_buffer; MAX_SSBOS]; NUM_SHADER_STAGES],
    pub(crate) ssbo_writable: [u32; NUM_SHADER_STAGES],
    pub(crate) vb: [pipe_vertex_buffer; usize_from_u32(PIPE_MAX_ATTRIBS)],
    pub(crate) num_vb: u32,
    pub(crate) emitted_vb_count: u32,

    // Textures & shader images
    pub(crate) samplers: [[*mut NvrmSampler; MAX_TEX_UNITS]; NUM_SHADER_STAGES],
    pub(crate) views: [[*mut pipe_sampler_view; MAX_TEX_UNITS]; NUM_SHADER_STAGES],
    pub(crate) images: [[nvrm_sys::pipe_image_view; MAX_IMAGES]; NUM_SHADER_STAGES],
    pub(crate) image_tic: [[[u32; 8]; MAX_IMAGES]; NUM_SHADER_STAGES],
    pub(crate) ring: [BatchSlot; BATCH_RING],
    pub(crate) ring_cur: usize,
    pub(crate) tex_pool: Bo,
    pub(crate) tex_slots: TexSlotTable,
    pub(crate) drv_cb: Bo,
    pub(crate) drv_cb_uniforms: [Vec<u32>; GFX_STAGES],
    pub(crate) drv_cb_uniforms_valid_dw: [u32; GFX_STAGES],
    pub(crate) drv_cb_handles: [[u32; usize_from_u32(DRV_CB_HANDLES_B / 4)]; GFX_STAGES],
    pub(crate) drv_cb_handles_valid_dw: [u32; GFX_STAGES],
    pub(crate) drv_cb_scratch: Vec<u32>,
    pub(crate) cb_diff_runs: Vec<CbDiffRun>,
    pub(crate) default_tsc: [u32; 8],
    pub(crate) null_tic: [u32; 8],

    // Shader local memory
    pub(crate) slm: Bo,
    pub(crate) slm_bytes_per_lane: u32,
    pub(crate) slm_crs_per_warp: u32,
    pub(crate) slm_per_warp: u64,
    pub(crate) slm_per_tpc: u64,

    // Dirty & cache-invalidate tracking
    pub(crate) dirty: Dirty,
    pub(crate) inval: Inval,
    pub(crate) shader_gen_seen: u64,
    pub(crate) cs_pools_seq: u64,
    pub(crate) cs_batch_seq: u64,
    pub(crate) cs_slm_va: u64,
    pub(crate) cs_slm_per_tpc: u64,
    pub(crate) zcull_active: bool,
    pub(crate) gfx_dirty_for_compute: bool,

    // Queries & stream output
    pub(crate) occlusion_query: *mut NvrmQuery,
    pub(crate) queries_enabled: bool,
    pub(crate) cond_query: *mut pipe_query,
    pub(crate) cond_cond: bool,
    pub(crate) cond_mode: pipe_render_cond_flag,
    pub(crate) so: [*mut pipe_stream_output_target; MAX_SO],
    pub(crate) so_load: [u32; MAX_SO],
    pub(crate) num_so: u32,
    pub(crate) so_active: bool,

    // Submission tracking
    pub(crate) flush_seq: u64,
    pub(crate) last_token: u64,
    pub(crate) seq_ring: SeqTokenRing,
    pub(crate) shader_frees: Vec<(u64, u64)>,
    pub(crate) wait_fds: Vec<c_int>,
}

// SAFETY: `#[repr(C)]` with `pipe_context` at offset 0.
unsafe impl BaseObject for NvrmContext {
    type Base = pipe_context;
}

impl NvrmContext {
    /// Recovers a shared reference from a non-null Mesa `pipe_context` pointer.
    ///
    /// # Safety
    /// `pctx` must point to a live `NvrmContext`.
    pub(crate) unsafe fn from_pipe<'a>(pctx: *const pipe_context) -> &'a Self {
        // SAFETY: caller guarantees `pctx` is a live `NvrmContext`.
        match unsafe { from_base::<Self>(pctx) } {
            Some(c) => c,
            None => fatal(format_args!("null pipe_context pointer")),
        }
    }

    /// Recovers an exclusive reference from a non-null Mesa `pipe_context` pointer.
    ///
    /// # Safety
    /// `pctx` must point to a live `NvrmContext` with exclusive access.
    pub(crate) unsafe fn from_pipe_mut<'a>(pctx: *mut pipe_context) -> &'a mut Self {
        // SAFETY: caller guarantees `pctx` is a live `NvrmContext` with exclusive access.
        match unsafe { from_base_mut::<Self>(pctx) } {
            Some(c) => c,
            None => fatal(format_args!("null pipe_context pointer")),
        }
    }

    fn push_limit(&self) -> *mut u32 {
        // SAFETY: `self.push_bo.map` is a live `PUSH_SIZE_B`-byte mapping.
        unsafe {
            self.push_bo
                .map
                .cast::<u8>()
                .add(usize_from_u32(PUSH_SIZE_B))
                .cast()
        }
    }

    fn push_use_chunk(&mut self, chunk: PushChunk) {
        self.push_bo = chunk.bo;
        let ptr = chunk.bo.map.cast::<u32>();
        self.push_start = ptr;
        self.push_cur = ptr;
        self.push_chunk = Some(chunk);
    }

    fn push_get_chunk(&mut self) -> PushChunk {
        // SAFETY: `self.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(self.base.screen) };
        let at_budget =
            u64::from(self.push_chunk_count + 1) * u64::from(PUSH_SIZE_B) > PUSH_MEM_MAX_B;
        let reuse_oldest = match self.push_free_chunks.front() {
            Some(oldest) => at_budget || token_done(screen, oldest.token),
            None => false,
        };
        if !reuse_oldest {
            if at_budget {
                fatal(format_args!(
                    "push chunk budget of {PUSH_MEM_MAX_B} B exhausted by unsubmitted commands"
                ));
            }
            let Some(bo) = bo_alloc(screen, u64::from(PUSH_SIZE_B), Domain::Gart) else {
                fatal(format_args!(
                    "push chunk of {PUSH_SIZE_B} B could not be allocated ({} chunks owned)",
                    self.push_chunk_count
                ));
            };
            self.push_chunk_count += 1;
            return PushChunk { bo, token: 0 };
        }
        let Some(mut oldest) = self.push_free_chunks.pop_front() else {
            fatal(format_args!("push free list unexpectedly empty"));
        };
        if !wait_token(screen, oldest.token) {
            fatal(format_args!("push chunk recycle wait failed"));
        }
        oldest.token = 0;
        oldest
    }

    fn push_next_chunk(&mut self) {
        self.close_segment(false);
        if let Some(cur) = self.push_chunk.take() {
            self.push_batch_chunks.push(cur);
        }
        let next = self.push_get_chunk();
        self.push_use_chunk(next);
    }

    /// Reserves room for `dw` dwords without flushing inside a later `push_begin`.
    pub(crate) fn push_reserve(&mut self, dw: u32) {
        if self.execs.len() + EXEC_HEADROOM > MAX_EXECS
            || self.push_batch_chunks.len() >= PUSH_BATCH_MAX_CHUNKS
        {
            self.flush_self(core::ptr::null_mut(), 0);
        }
        // SAFETY: `self.push_cur` and `self.push_limit()` are within the same chunk mapping.
        let end_needed = unsafe { self.push_cur.add(usize_from_u32(dw)) };
        if end_needed > self.push_limit() {
            self.push_next_chunk();
        }
    }

    /// Opens a pushbuffer write guard with room for `dw` dwords.
    pub(crate) fn push_begin(&mut self, dw: u32) -> PushGuard {
        if dw > PUSH_SIZE_B / 4 {
            fatal(format_args!(
                "push of {dw} dwords is larger than a push chunk"
            ));
        }
        self.push_reserve(dw);
        PushGuard::new(self.push_cur, dw)
    }

    /// Commits words written to `push` back to `self.push_cur`.
    #[inline]
    pub(crate) fn push_end(&mut self, push: PushGuard) {
        self.push_cur = push.into_cur_ptr();
    }

    /// Returns true if any push dwords or GPFIFO entries are queued in the open batch.
    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.push_cur != self.push_start || !self.execs.is_empty()
    }

    fn close_segment(&mut self, incomplete: bool) {
        if self.push_cur == self.push_start {
            return;
        }
        // SAFETY: `push_start` lies within `push_bo.map`.
        let offset = usize::try_from(unsafe {
            self.push_start
                .cast::<u8>()
                .offset_from(self.push_bo.map.cast::<u8>())
        })
        .unwrap_or(0);
        // SAFETY: `push_cur >= push_start` within the same chunk mapping.
        let size_b = u32::try_from(unsafe {
            self.push_cur
                .cast::<u8>()
                .offset_from(self.push_start.cast::<u8>())
        })
        .unwrap_or(0);
        self.execs.push(NvRmExec {
            address: self.push_bo.va + u64::try_from(offset).unwrap_or(0),
            size_B: size_b,
            flags: if incomplete { NV_RM_EXEC_INCOMPLETE } else { 0 },
        });
        self.push_start = self.push_cur;
    }

    /// Inserts a `NO_PREFETCH` GPFIFO entry mid-method for pre-Turing indirect draws/dispatches.
    pub(crate) fn push_indirect(&mut self, push: &mut PushGuard, addr: u64, range: u32) {
        if range == 0 || (addr & 3) != 0 || (range & 3) != 0 {
            fatal(format_args!(
                "push-indirect range 0x{addr:x}+{range} is not a dword range"
            ));
        }
        if self.execs.len() + 2 > MAX_EXECS {
            fatal(format_args!(
                "push-indirect: more than {MAX_EXECS} GPFIFO entries in one command"
            ));
        }
        self.push_cur = push.cur_ptr();
        self.close_segment(true);
        self.execs.push(NvRmExec {
            address: addr,
            size_B: range,
            flags: NV_RM_EXEC_NO_PREFETCH,
        });
    }

    /// Submits the open batch asynchronously and rotates the texture-pool ring slot.
    pub(crate) fn flush_self(&mut self, fence: *mut *mut pipe_fence_handle, _flags: u32) {
        // SAFETY: `self.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(self.base.screen) };
        let mut token = 0u64;
        fb_shadow_end(self);
        so_pause(self);

        if self.has_pending() || !fence.is_null() {
            self.close_segment(false);
            if let Some(last) = self.execs.last()
                && (last.flags & NV_RM_EXEC_INCOMPLETE) != 0
            {
                fatal(format_args!(
                    "flush: batch ends inside a method (incomplete push)"
                ));
            }
            let Some(tok) = submit_async(screen, &self.execs, &self.wait_fds) else {
                fatal(format_args!(
                    "flush: submission of {} entries ({} waits) failed",
                    self.execs.len(),
                    self.wait_fds.len()
                ));
            };
            token = tok;
            self.execs.clear();
            for fd in self.wait_fds.drain(..) {
                close_fd(fd);
            }
            self.last_token = token;
            self.ring[self.ring_cur].token = token;
            for &raw in &self.keep_set {
                let pres = core::ptr::with_exposed_provenance_mut::<pipe_resource>(raw);
                // SAFETY: `pres` is retained in `self.keep_set`.
                let res = unsafe { NvrmResource::from_pipe(pres) };
                res.last_token.fetch_max(token, Ordering::AcqRel);
            }
            for mut c in self.push_batch_chunks.drain(..) {
                c.token = token;
                self.push_free_chunks.push_back(c);
            }
            if let Some(cur) = self.push_chunk.as_mut() {
                cur.token = token;
            }
            self.ring_cur = (self.ring_cur + 1) % BATCH_RING;
            let next_tok = self.ring[self.ring_cur].token;
            if !wait_token(screen, next_tok) {
                fatal(format_args!("flush: batch slot recycle wait failed"));
            }
            self.tex_pool = self.ring[self.ring_cur].tex_pool;
            self.tex_slots.reset_batch();
        }

        release_kept(self);

        if !self.shader_frees.is_empty() {
            let last = screen.last_token.load(Ordering::Acquire);
            if let Ok(mut arena) = screen.shader_arena.lock() {
                for (addr, size) in self.shader_frees.drain(..) {
                    arena.pending.push(PendingShaderFree {
                        addr,
                        size,
                        token: last,
                    });
                }
            } else {
                self.shader_frees.clear();
            }
        }
        reclaim_shader_ranges(screen);

        self.dirty = Dirty::ALL;
        self.zcull_active = false;
        self.gfx_dirty_for_compute = false;
        self.seq_ring.record(self.flush_seq, self.last_token);
        self.flush_seq += 1;
        self.shadow_loaded = false;

        if !fence.is_null() {
            let f = Box::into_raw(Box::new(NvrmFence {
                reference: pipe_reference { count: 1 },
                token,
                fd: -1,
            }))
            .cast::<pipe_fence_handle>();
            // SAFETY: `self.base.screen` is live and `fence_reference` is set.
            if let Some(fref) = unsafe { (*self.base.screen).fence_reference } {
                // SAFETY: dropping any previous fence in `*fence`.
                unsafe { fref(self.base.screen, fence, core::ptr::null_mut()) };
            }
            // SAFETY: `fence` is a valid out-pointer.
            unsafe { *fence = f };
        }
    }
}

fn reclaim_shader_ranges(screen: &NvrmScreen) {
    let Ok(mut arena) = screen.shader_arena.lock() else {
        return;
    };
    let mut kept = Vec::with_capacity(arena.pending.len());
    let pending = core::mem::take(&mut arena.pending);
    for entry in pending {
        if token_done(screen, entry.token) {
            arena.vma.free(entry.addr, entry.size);
        } else {
            kept.push(entry);
        }
    }
    arena.pending = kept;
}

// ---- Batch resource retention & busy tracking -------------------------------

/// Retains a reference to `pres` until the current batch is submitted.
pub(crate) fn keep(ctx: &mut NvrmContext, pres: *mut pipe_resource) {
    if pres.is_null() {
        return;
    }
    let key = pres.expose_provenance();
    if ctx.keep_set.insert(key) {
        let mut r: *mut pipe_resource = core::ptr::null_mut();
        // SAFETY: taking one reference matching the entry inserted into `keep_set`.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut r, pres) };
    }
}

/// Returns true if `pres` is referenced by the currently open unsubmitted batch.
pub(crate) fn kept(ctx: &NvrmContext, pres: *const pipe_resource) -> bool {
    !pres.is_null() && ctx.keep_set.contains(&pres.expose_provenance())
}

fn release_kept(ctx: &mut NvrmContext) {
    for raw in ctx.keep_set.drain() {
        let mut pres = core::ptr::with_exposed_provenance_mut::<pipe_resource>(raw);
        // SAFETY: releasing the reference acquired in `keep`.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut pres, core::ptr::null_mut()) };
    }
}

/// Returns true if `pres` is in the open batch or still in flight on the GPU.
pub(crate) fn resource_busy(ctx: &NvrmContext, pres: *const pipe_resource) -> bool {
    if kept(ctx, pres) {
        return true;
    }
    // SAFETY: `ctx.base.screen` and `pres` are live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    // SAFETY: `pres` is a live `NvrmResource`.
    let tok = unsafe { NvrmResource::from_pipe(pres) }
        .last_token
        .load(Ordering::Acquire);
    !token_done(screen, tok)
}

/// Flushes if `pres` is in the open batch and waits for its last submitted GPU token.
pub(crate) fn resource_wait_idle(ctx: &mut NvrmContext, pres: *const pipe_resource) {
    if kept(ctx, pres) {
        ctx.flush_self(core::ptr::null_mut(), 0);
    }
    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    // SAFETY: `pres` is a live `NvrmResource`.
    let tok = unsafe { NvrmResource::from_pipe(pres) }
        .last_token
        .load(Ordering::Acquire);
    if !wait_token(screen, tok) {
        fatal(format_args!("wait for a resource's GPU work failed"));
    }
}

/// Maps a past `flush_seq` to its submission token (clamped to the ring horizon if evicted).
pub(crate) fn seq_token(ctx: &NvrmContext, seq: u64) -> u64 {
    ctx.seq_ring.lookup(ctx.flush_seq, seq)
}

// ---- Linear render shadows --------------------------------------------------

fn fb_renders_linear(fb: &pipe_framebuffer_state) -> bool {
    if !fb.zsbuf.texture.is_null() {
        return false;
    }
    for i in 0..usize::from(fb.nr_cbufs) {
        let tex = fb.cbufs[i].texture;
        if tex.is_null() {
            continue;
        }
        // SAFETY: `tex` is a live `NvrmResource`.
        let res = unsafe { NvrmResource::from_pipe(tex) };
        if res.tiled {
            return false;
        }
        let addr = res.bo.va + u64::from(res.plane_offset_b);
        if addr % 128 != 0 || res.stride % 128 != 0 {
            return false;
        }
    }
    true
}

fn fb_linear_cbuf(surf: &pipe_surface) -> &NvrmResource {
    // SAFETY: caller ensures `surf.texture` is non-null.
    let res = unsafe { NvrmResource::from_pipe(surf.texture) };
    if res.plane_offset_b != 0 {
        fatal(format_args!(
            "colour target on a YUV plane import (offset {} B): YUV dma-bufs are imported for sampling only",
            res.plane_offset_b
        ));
    }
    if surf.level != 0 || surf.first_layer() != 0 || surf.last_layer() != 0 {
        fatal(format_args!(
            "linear colour target level {} layers {}-{}",
            surf.level,
            surf.first_layer(),
            surf.last_layer()
        ));
    }
    res
}

fn fb_shadow_copy(ctx: &mut NvrmContext, to_shadow: bool) {
    push_render_wfi(ctx);
    let mask = ctx.shadow_mask;
    for i in 0..MAX_RTS {
        if (mask & (1u8 << i)) == 0 {
            continue;
        }
        let surf = ctx.fb.cbufs[i];
        let (shadow_ptr, lin_va, lin_stride, w, h) = {
            let res = fb_linear_cbuf(&surf);
            (
                res.render_shadow.load(Ordering::Acquire),
                res.bo.va,
                res.stride,
                res.base.width0,
                res.base.height0,
            )
        };
        let (s_img, s_va, s_fmt) = {
            // SAFETY: `shadow_ptr` is a live tiled `NvrmResource`.
            let sr = unsafe { NvrmResource::from_pipe(shadow_ptr) };
            (sr.image, sr.bo.va, sr.base.format())
        };
        let box_ = nvrm_sys::pipe_box {
            x: 0,
            y: 0,
            z: 0,
            width: i32::try_from(w).unwrap_or(0),
            height: i32::try_from(h).unwrap_or(0),
            depth: 1,
        };
        copy_image_linear_plane(
            ctx, &s_img, s_va, s_fmt, 0, &box_, lin_va, lin_stride, 0, to_shadow,
        );
    }
}

fn fb_shadow_alloc(ctx: &NvrmContext) {
    let pscreen = ctx.base.screen;
    let mask = ctx.shadow_mask;
    for i in 0..MAX_RTS {
        if (mask & (1u8 << i)) == 0 {
            continue;
        }
        let res = fb_linear_cbuf(&ctx.fb.cbufs[i]);
        if !res.render_shadow.load(Ordering::Acquire).is_null() {
            continue;
        }
        // SAFETY: zero-initialized plain C resource template.
        let mut templ = unsafe { MaybeUninit::<pipe_resource>::zeroed().assume_init() };
        templ.set_target(PIPE_TEXTURE_2D);
        templ.set_format(res.base.format());
        templ.width0 = res.base.width0;
        templ.height0 = res.base.height0;
        templ.depth0 = 1;
        templ.array_size = 1;
        templ.bind = PIPE_BIND_RENDER_TARGET;
        // SAFETY: `pscreen` is live and `resource_create` is set.
        let create_fn = unsafe { (*pscreen).resource_create };
        let mut shadow = match create_fn {
            // SAFETY: calling our `resource_create` vtable entry.
            Some(f) => unsafe { f(pscreen, &raw const templ) },
            None => core::ptr::null_mut(),
        };
        let tiled = !shadow.is_null()
            // SAFETY: `shadow` was just created by `resource_create`.
            && unsafe { NvrmResource::from_pipe(shadow) }.tiled;
        if !tiled {
            fatal(format_args!(
                "block-linear render shadow for a linear {} {}x{} colour buffer could not be created",
                short_name(res.base.format()),
                res.base.width0,
                res.base.height0
            ));
        }
        if res
            .render_shadow
            .compare_exchange(
                core::ptr::null_mut(),
                shadow,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            // SAFETY: another context installed a shadow first; drop ours.
            unsafe { nvrm_mesa_pipe_resource_reference(&raw mut shadow, core::ptr::null_mut()) };
        }
    }
}

/// Copies linear color targets into their block-linear shadows before rendering.
pub(crate) fn fb_shadow_begin(ctx: &mut NvrmContext) {
    if ctx.shadow_mask == 0 || ctx.shadow_loaded {
        return;
    }
    fb_shadow_alloc(ctx);
    fb_shadow_copy(ctx, true);
    ctx.shadow_loaded = true;
}

/// Copies block-linear shadows back out to their linear color targets at pass end.
pub(crate) fn fb_shadow_end(ctx: &mut NvrmContext) {
    if !ctx.shadow_written {
        return;
    }
    ctx.shadow_written = false;
    fb_shadow_copy(ctx, false);
}

fn fb_shadow_begin_overwritten(ctx: &mut NvrmContext) {
    if ctx.shadow_mask == 0 || ctx.shadow_loaded {
        return;
    }
    fb_shadow_alloc(ctx);
    ctx.shadow_loaded = true;
}

// ---- Color and depth/stencil target emission --------------------------------

fn emit_one_color_target(
    ctx: &mut NvrmContext,
    push: &mut PushGuard,
    i: u32,
    surf: Option<&pipe_surface>,
) {
    let Some(s) = surf else {
        emit_color_target_hw(push, i, ColorTargetDesc::Disabled);
        return;
    };
    if s.texture.is_null() {
        emit_color_target_hw(push, i, ColorTargetDesc::Disabled);
        return;
    }
    let mut tex_ptr = s.texture;
    // SAFETY: `tex_ptr` is a live `NvrmResource`.
    let is_tiled = unsafe { NvrmResource::from_pipe(tex_ptr) }.tiled;
    if !is_tiled && !ctx.render_linear {
        let lin = fb_linear_cbuf(s);
        let shadow = lin.render_shadow.load(Ordering::Acquire);
        if (ctx.shadow_mask & (1u8 << i)) == 0 || shadow.is_null() {
            fatal(format_args!(
                "linear colour target {i} emitted without its render shadow"
            ));
        }
        tex_ptr = shadow;
        ctx.shadow_written = true;
    }
    keep(ctx, tex_ptr);
    // SAFETY: pure NIL format lookup.
    let ct_format = unsafe { nil_format_to_color_target(s.format()) };
    // SAFETY: `tex_ptr` is a live `NvrmResource`.
    let res = unsafe { NvrmResource::from_pipe(tex_ptr) };

    let desc = if res.tiled {
        let img = &res.image;
        let lvl = &img.levels[usize_from_u32(s.level)];
        // SAFETY: `img` is valid and `s.level < img.num_levels`.
        let ext = unsafe { nil_image_level_extent_sa(img, s.level) };
        let first_layer = s.first_layer();
        let last_layer = s.last_layer();
        let layers = last_layer - first_layer + 1;
        let mut addr = res.bo.va + lvl.offset_B;
        if img.dim == NIL_IMAGE_DIM_3D {
            // SAFETY: `img` is a valid 3D image.
            addr += unsafe { nil_image_level_z_offset_B(img, s.level, first_layer) };
        } else {
            addr += u64::from(first_layer) * img.array_stride_B;
        }
        ColorTargetDesc::Tiled {
            addr,
            width_el: lvl.row_stride_B / blocksize(s.format()),
            height_sa: ext.height,
            ct_format,
            y_log2: lvl.tiling.y_log2,
            z_log2: lvl.tiling.z_log2,
            is_3d: img.dim == NIL_IMAGE_DIM_3D,
            layers,
            array_stride_b: img.array_stride_B,
            compressed: res.compressed,
        }
    } else {
        let _: &NvrmResource = fb_linear_cbuf(s);
        ColorTargetDesc::Linear {
            addr: res.bo.va,
            stride_b: res.stride,
            height: res.base.height0,
            ct_format,
        }
    };
    emit_color_target_hw(push, i, desc);
}

/// Emits surface clip, all color targets, and `SET_CT_SELECT`.
pub(crate) fn emit_color_target(ctx: &mut NvrmContext, push: &mut PushGuard) {
    let nr_cbufs = u32::from(ctx.fb.nr_cbufs);
    let max_rts = const_u32_from_usize(MAX_RTS);
    if nr_cbufs > max_rts {
        fatal(format_args!(
            "framebuffer with {nr_cbufs} colour targets (max {max_rts})"
        ));
    }
    emit_surface_clip(push, ctx.fb.width, ctx.fb.height);
    let count = nr_cbufs.max(1);
    for i in 0..count {
        let surf = if i < nr_cbufs {
            Some(ctx.fb.cbufs[usize_from_u32(i)])
        } else {
            None
        };
        emit_one_color_target(ctx, push, i, surf.as_ref());
    }
    emit_ct_select(push, count);
}

/// Emits depth/stencil target state (including Blackwell `SET_ST_*` separate stencil).
pub(crate) fn emit_zs_target(ctx: &mut NvrmContext, push: &mut PushGuard) {
    // SAFETY: `ctx.base.screen` is live.
    let cls_eng3d = unsafe { NvrmScreen::from_pipe(ctx.base.screen) }
        .info
        .cls_eng3d;
    let zs = ctx.fb.zsbuf;
    if zs.texture.is_null() {
        emit_zs_target_hw(push, cls_eng3d, None);
        return;
    }
    let (tiled, separate_zs, compressed, tex_fmt, img, va, simg, sva) = {
        // SAFETY: `zs.texture` is a live `NvrmResource`.
        let r = unsafe { NvrmResource::from_pipe(zs.texture) };
        (
            r.tiled,
            r.separate_zs,
            r.compressed,
            r.base.format(),
            r.image,
            r.bo.va,
            r.stencil_image,
            r.stencil_bo.va,
        )
    };
    if !tiled {
        fatal(format_args!("linear depth/stencil target"));
    }
    if img.dim == NIL_IMAGE_DIM_3D {
        fatal(format_args!("3D depth/stencil target is not implemented"));
    }
    keep(ctx, zs.texture);

    let first_layer = zs.first_layer();
    let last_layer = zs.last_layer();
    let layers = last_layer - first_layer + 1;
    let lvl = &img.levels[usize_from_u32(zs.level)];
    // SAFETY: `img` is valid and `zs.level < img.num_levels`.
    let ext = unsafe { nil_image_level_extent_sa(&raw const img, zs.level) };
    // SAFETY: pure NIL format lookup.
    let zs_format = unsafe { nil_format_to_depth_stencil(tex_fmt) };

    let s8_only = tex_fmt == PIPE_FORMAT_S8_UINT;
    let stencil = if cls_eng3d >= class::BLACKWELL_A && (separate_zs || s8_only) {
        let (si, sb_va) = if separate_zs {
            (&simg, sva)
        } else {
            (&img, va)
        };
        let slvl = &si.levels[usize_from_u32(zs.level)];
        // SAFETY: `si` is valid and `zs.level < si.num_levels`.
        let sext = unsafe { nil_image_level_extent_sa(si, zs.level) };
        Some(StencilTargetDesc {
            addr: sb_va + slvl.offset_B,
            y_log2: slvl.tiling.y_log2,
            array_stride_b: si.array_stride_B,
            width_el: slvl.row_stride_B / blocksize(PIPE_FORMAT_S8_UINT),
            height_sa: sext.height,
        })
    } else {
        None
    };

    let desc = ZsTargetDesc {
        addr: va + lvl.offset_B,
        zs_format: u8::try_from(zs_format).unwrap_or(0),
        separate_zs,
        y_log2: lvl.tiling.y_log2,
        array_stride_b: img.array_stride_B,
        width_el: lvl.row_stride_B / blocksize(img.format.p_format),
        height_sa: ext.height,
        first_layer,
        layers,
        stencil,
        compressed,
    };
    emit_zs_target_hw(push, cls_eng3d, Some(&desc));
}

// ---- Clears, framebuffer state, blits, invalidate, fences -------------------

extern "C" fn flush_cb(pctx: *mut pipe_context, fence: *mut *mut pipe_fence_handle, flags: c_uint) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_flush", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        ctx.flush_self(fence, flags);
    });
}

fn clear_prepare_shadows(
    ctx: &mut NvrmContext,
    color_mask: u32,
    sc: Option<pipe_scissor_state>,
) -> bool {
    let shadow_mask_u32 = u32::from(ctx.shadow_mask);
    let mut overwrites_shadows =
        (color_mask & shadow_mask_u32) == shadow_mask_u32 && ctx.cond_query.is_null();
    for i in 0..MAX_RTS {
        if (ctx.shadow_mask & (1u8 << i)) == 0 {
            continue;
        }
        // SAFETY: shadowed slot has a live texture.
        let t = unsafe { &*ctx.fb.cbufs[i].texture };
        if ctx.fb.width < t.width0
            || ctx.fb.height < t.height0
            || sc.is_some_and(|s| {
                s.minx != 0 || s.miny != 0 || s.maxx < t.width0 || s.maxy < t.height0
            })
        {
            overwrites_shadows = false;
        }
    }
    let writes_shadows = (color_mask & shadow_mask_u32) != 0;
    if !writes_shadows {
        fb_shadow_alloc(ctx);
    } else if overwrites_shadows {
        fb_shadow_begin_overwritten(ctx);
    } else {
        fb_shadow_begin(ctx);
    }
    writes_shadows
}

fn zcull_format_for_pipe(fmt: nvrm_sys::pipe_format) -> Option<ZcullZFormat> {
    match fmt {
        PIPE_FORMAT_Z32_FLOAT | PIPE_FORMAT_Z32_FLOAT_S8X24_UINT => Some(ZcullZFormat::Float32),
        PIPE_FORMAT_Z16_UNORM
        | PIPE_FORMAT_Z24_UNORM_S8_UINT
        | PIPE_FORMAT_Z24X8_UNORM
        | PIPE_FORMAT_S8_UINT_Z24_UNORM
        | PIPE_FORMAT_X8Z24_UNORM => Some(ZcullZFormat::FixedPoint),
        _ => None,
    }
}

fn zcull_device_info(screen: &NvrmScreen) -> Option<ZcullDeviceInfo> {
    if !screen.info.has_zcull_info {
        return None;
    }
    let z = screen.info.zcull_info;
    Some(ZcullDeviceInfo {
        width_align_pixels: z.width_align_pixels,
        height_align_pixels: z.height_align_pixels,
        pixel_squares_by_aliquots: z.pixel_squares_by_aliquots,
        aliquot_total: z.aliquot_total,
        zcull_region_byte_multiplier: z.zcull_region_byte_multiplier,
        zcull_region_header_size: z.zcull_region_header_size,
        zcull_subregion_header_size: z.zcull_subregion_header_size,
        subregion_count: z.subregion_count,
        subregion_width_align_pixels: z.subregion_width_align_pixels,
        subregion_height_align_pixels: z.subregion_height_align_pixels,
    })
}

fn compute_clear_zcull_plan(
    ctx: &NvrmContext,
    zc_dev: Option<ZcullDeviceInfo>,
    clear_z: bool,
    rect: [u32; 4],
    zs_layers: u32,
    zs_samples: u8,
) -> Option<(ZcullRegion, ZcullZFormat)> {
    let w = ctx.fb.width;
    let h = ctx.fb.height;
    let full_rect = rect == [0, 0, w, h] && w > 0 && h > 0;
    if !clear_z || !full_rect || zs_layers != 1 || zs_samples > 1 || !ctx.cond_query.is_null() {
        return None;
    }
    let zs_fmt = ctx.fb.zsbuf.format();
    zc_dev
        .zip(zcull_format_for_pipe(zs_fmt))
        .and_then(|(dev, zfmt)| ZcullRegion::new(&dev, 0, 0, w, h).map(|r| (r, zfmt)))
}

fn emit_clear_state_and_surfaces(
    ctx: &mut NvrmContext,
    cls_eng3d: u16,
    dw: u32,
    writes_shadows: bool,
    zcull_plan: Option<(ZcullRegion, ZcullZFormat)>,
    params: &ClearSurfacesParams,
) {
    let mut push = ctx.push_begin(dw);
    if ctx.dirty.intersects(Dirty::FB) {
        // Drain prior SM/TEX reads of the newly bound render target before ROP clears overwrite it.
        emit_render_wfi(&mut push);
        emit_color_target(ctx, &mut push);
        emit_zs_target(ctx, &mut push);
        emit_sample_layout(ctx, &mut push);
        ctx.dirty.remove(Dirty::FB);
        ctx.inval.insert(Inval::TEX_DATA);
        if zcull_plan.is_none() {
            emit_zcull_disable(&mut push);
            ctx.zcull_active = false;
        }
    } else if writes_shadows {
        ctx.shadow_written = true;
    }
    if ctx.dirty.intersects(Dirty::COND) {
        emit_render_enable_state(ctx, &mut push);
        ctx.dirty.remove(Dirty::COND);
    }
    if let Some((ref region, zfmt)) = zcull_plan {
        emit_zcull_setup(&mut push, region, zfmt);
    } else if params.clear_z && ctx.zcull_active {
        emit_zcull_disable(&mut push);
        ctx.zcull_active = false;
    }
    emit_clear_surfaces(&mut push, cls_eng3d, params);
    if zcull_plan.is_some() {
        emit_zcull_clear(&mut push);
        ctx.zcull_active = true;
    }
    ctx.push_end(push);
    ctx.gfx_dirty_for_compute = true;
}

extern "C" fn clear_cb(
    pctx: *mut pipe_context,
    buffers: c_uint,
    _color_clear_mask: u32,
    _stencil_clear_mask: u8,
    scissor: *const pipe_scissor_state,
    color: *const nvrm_sys::pipe_color_union,
    depth: f64,
    stencil: c_uint,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_clear", || {
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let (cls_eng3d, zc_dev) = {
            // SAFETY: `ctx.base.screen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
            (screen.info.cls_eng3d, zcull_device_info(screen))
        };

        let nr_cbufs = u32::from(ctx.fb.nr_cbufs);
        let mut color_mask = 0u32;
        let mut color_layers_total = 0u32;
        let mut rt_layers = [0u32; MAX_RTS];
        for i in 0..nr_cbufs {
            let surf = &ctx.fb.cbufs[usize_from_u32(i)];
            if (buffers & (PIPE_CLEAR_COLOR0 << i)) != 0 && !surf.texture.is_null() {
                color_mask |= 1u32 << i;
                let layers = (surf.last_layer() - surf.first_layer()) + 1;
                rt_layers[usize_from_u32(i)] = layers;
                color_layers_total += layers;
            }
        }
        let zs_tex = ctx.fb.zsbuf.texture;
        let zs_fmt = ctx.fb.zsbuf.format();
        let clear_z = (buffers & PIPE_CLEAR_DEPTH) != 0 && !zs_tex.is_null() && has_depth(zs_fmt);
        let clear_s =
            (buffers & PIPE_CLEAR_STENCIL) != 0 && !zs_tex.is_null() && has_stencil(zs_fmt);
        if color_mask == 0 && !clear_z && !clear_s {
            return;
        }
        let zs_layers = if clear_z || clear_s {
            (ctx.fb.zsbuf.last_layer() - ctx.fb.zsbuf.first_layer()) + 1
        } else {
            0
        };
        let zs_samples = if zs_tex.is_null() {
            1
        } else {
            // SAFETY: `zs_tex` is a live `pipe_resource`.
            unsafe { (*zs_tex).nr_samples }.max(1)
        };

        let sc = if scissor.is_null() {
            None
        } else {
            // SAFETY: `scissor` is a valid scissor rect.
            Some(unsafe { *scissor })
        };
        let prev_shadow_written = ctx.shadow_written;
        let prev_flush_seq = ctx.flush_seq;
        let writes_shadows = clear_prepare_shadows(ctx, color_mask, sc);

        let w = ctx.fb.width;
        let h = ctx.fb.height;
        let rect = match sc {
            Some(s) => [s.minx, s.miny, s.maxx.min(w), s.maxy.min(h)],
            None => [0, 0, w, h],
        };
        let zcull_plan =
            compute_clear_zcull_plan(ctx, zc_dev, clear_z, rect, zs_layers, zs_samples);
        let dw = 460
            + 2 * (color_layers_total + zs_layers)
            + pascal_a_clear_begin_dw(cls_eng3d)
            + pascal_a_clear_end_dw(cls_eng3d);
        let color_ui = if color.is_null() {
            [0u32; 4]
        } else {
            // SAFETY: `color` is non-null from Gallium.
            let c = unsafe { *color };
            // SAFETY: `pipe_color_union` is a plain POD union of `[u32; 4]` / `[f32; 4]`.
            unsafe { c.ui }
        };
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Gallium clear depth is f64 narrowed to IEEE-754 f32 for hardware SET_Z_CLEAR_VALUE"
        )]
        let depth_f32 = depth as f32;
        let params = ClearSurfacesParams {
            color_ui,
            depth_f32,
            stencil: stencil & 0xff,
            rect,
            color_layers: rt_layers,
            clear_z,
            clear_s,
            zs_layers,
        };
        emit_clear_state_and_surfaces(ctx, cls_eng3d, dw, writes_shadows, zcull_plan, &params);
        if !writes_shadows {
            ctx.shadow_written = prev_shadow_written && ctx.flush_seq == prev_flush_seq;
        }
    });
}

extern "C" fn set_framebuffer_state_cb(
    pctx: *mut pipe_context,
    fb_ptr: *const pipe_framebuffer_state,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_framebuffer_state", || {
        if fb_ptr.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        fb_shadow_end(ctx);
        // SAFETY: `ctx.fb` and `fb_ptr` are valid framebuffer states.
        unsafe { util_copy_framebuffer_state(&raw mut ctx.fb, fb_ptr) };
        ctx.render_linear = fb_renders_linear(&ctx.fb);
        ctx.shadow_mask = 0;
        ctx.shadow_loaded = false;
        ctx.shadow_discarded = 0;
        if !ctx.render_linear {
            for i in 0..usize::from(ctx.fb.nr_cbufs) {
                let tex = ctx.fb.cbufs[i].texture;
                if !tex.is_null()
                    // SAFETY: `tex` is a live `NvrmResource`.
                    && !unsafe { NvrmResource::from_pipe(tex) }.tiled
                {
                    ctx.shadow_mask |= 1u8 << i;
                }
            }
        }
        ctx.zcull_active = false;
        ctx.dirty.insert(Dirty::FB.union(Dirty::DSA_BLEND));
    });
}

/// Pure-Rust equivalent of `u_blitter.h`'s `util_blitter_save_*` inline functions.
fn blitter_save(ctx: &NvrmContext) {
    // SAFETY: `ctx.blitter` is initialized during `context_create` and owned by `ctx`.
    let b = unsafe { &mut *ctx.blitter };
    let num_vb = usize_from_u32(ctx.num_vb);
    for i in 0..num_vb {
        // SAFETY: updating blitter's saved vertex buffer slot.
        unsafe {
            nvrm_mesa_pipe_vertex_buffer_reference(
                &raw mut b.saved_vertex_buffers[i],
                &raw const ctx.vb[i],
            );
        }
    }
    b.saved_num_vb = ctx.num_vb;
    b.saved_velem_state = ctx.velems.cast();
    b.saved_vs = ctx.vs.cast();
    b.saved_gs = ctx.gs.cast();
    b.saved_rs_state = ctx.rast.cast();
    b.saved_viewport = ctx.viewport;
    b.saved_scissor = ctx.scissor;
    b.saved_fs = ctx.fs.cast();
    b.saved_blend_state = ctx.blend.cast();
    b.saved_dsa_state = ctx.dsa.cast();
    b.saved_stencil_ref = ctx.stencil_ref;
    b.is_sample_mask_saved = true;
    b.saved_sample_mask = ctx.sample_mask;
    b.saved_min_samples = 0;
    b.saved_fb_state.nr_cbufs = 0;
    // SAFETY: copying framebuffer state into blitter's saved slot.
    unsafe { util_copy_framebuffer_state(&raw mut b.saved_fb_state, &raw const ctx.fb) };
    b.saved_num_so_targets = ctx.num_so;
    b.saved_so_output_prim = SO_SAVE_PRIM;
    for i in 0..usize_from_u32(ctx.num_so) {
        // SAFETY: saving SO target reference.
        unsafe { nvrm_mesa_pipe_so_target_reference(&raw mut b.saved_so_targets[i], ctx.so[i]) };
    }
    b.saved_render_cond_query = ctx.cond_query;
    b.saved_render_cond_cond = ctx.cond_cond;
    b.saved_render_cond_mode = ctx.cond_mode;

    let fs_idx = usize::try_from(MESA_SHADER_FRAGMENT).unwrap_or(4);
    b.saved_num_sampler_states = const_u32_from_usize(MAX_TEX_UNITS);
    for i in 0..MAX_TEX_UNITS {
        b.saved_sampler_states[i] = ctx.samplers[fs_idx][i].cast();
    }
    b.saved_num_sampler_views = const_u32_from_usize(MAX_TEX_UNITS);
    for i in 0..MAX_TEX_UNITS {
        // SAFETY: saving sampler view reference.
        unsafe {
            nvrm_mesa_pipe_sampler_view_reference(
                &raw mut b.saved_sampler_views[i],
                ctx.views[fs_idx][i],
            );
        }
    }
    let cb_slot = usize_from_u32(b.cb_slot);
    let src_cb = &ctx.cb[fs_idx][cb_slot];
    // SAFETY: updating saved constant buffer resource reference.
    unsafe {
        nvrm_mesa_pipe_resource_reference(
            &raw mut b.saved_fs_constant_buffer.buffer,
            src_cb.buffer,
        );
    }
    b.saved_fs_constant_buffer = *src_cb;
}

fn blit_impl(pctx: *mut pipe_context, info: &nvrm_sys::pipe_blit_info) {
    // SAFETY: `pctx` is a live `NvrmContext`.
    let ctx = unsafe { NvrmContext::from_pipe(pctx) };
    // SAFETY: `ctx.blitter` and `info` are valid.
    let supported = unsafe { util_blitter_is_blit_supported(ctx.blitter, info) };
    if (info.mask & PIPE_MASK_S) != 0 && info.num_window_rectangles == 0 && !supported {
        if (info.mask & PIPE_MASK_Z) != 0 {
            let mut z = *info;
            z.mask = PIPE_MASK_Z;
            blit_impl(pctx, &z);
        }
        let mut dst_templ = MaybeUninit::<pipe_surface>::zeroed();
        // SAFETY: initializing temporary surface descriptor.
        unsafe {
            util_blitter_default_dst_texture(
                dst_templ.as_mut_ptr(),
                info.dst.resource,
                info.dst.level,
                u32::try_from(info.dst.box_.z).unwrap_or(0),
            );
        }
        // SAFETY: `util_blitter_default_dst_texture` initialized `dst_templ`.
        let mut dst_surf = unsafe { dst_templ.assume_init() };
        // SAFETY: re-borrowing `ctx` cleanly.
        let ctx_ref = unsafe { NvrmContext::from_pipe(pctx) };
        blitter_save(ctx_ref);
        // SAFETY: clearing stencil via `u_blitter`.
        unsafe {
            util_blitter_clear_depth_stencil(
                ctx_ref.blitter,
                &raw mut dst_surf,
                PIPE_CLEAR_STENCIL,
                0.0,
                0,
                u32::try_from(info.dst.box_.x).unwrap_or(0),
                u32::try_from(info.dst.box_.y).unwrap_or(0),
                u32::try_from(info.dst.box_.width).unwrap_or(0),
                u32::try_from(info.dst.box_.height).unwrap_or(0),
            );
        }
        // SAFETY: re-borrowing `ctx` after `u_blitter` callbacks.
        let ctx_ref2 = unsafe { NvrmContext::from_pipe(pctx) };
        blitter_save(ctx_ref2);
        let sc_ptr = if info.scissor_enable {
            &raw const info.scissor
        } else {
            core::ptr::null()
        };
        // SAFETY: stencil fallback blit via `u_blitter`.
        unsafe {
            util_blitter_stencil_fallback(
                ctx_ref2.blitter,
                info.dst.resource,
                info.dst.level,
                &raw const info.dst.box_,
                info.src.resource,
                info.src.level,
                &raw const info.src.box_,
                sc_ptr,
            );
        }
        return;
    }

    if info.window_rectangle_include || info.num_window_rectangles != 0 || !supported {
        fatal(format_args!(
            "blit {} -> {} (mask 0x{:x}, filter {}) is not supported by u_blitter",
            short_name(info.src.format),
            short_name(info.dst.format),
            info.mask,
            info.filter
        ));
    }
    blitter_save(ctx);
    // SAFETY: `ctx.blitter` and `info` are valid.
    unsafe { util_blitter_blit(ctx.blitter, info, core::ptr::null_mut()) };
}

extern "C" fn blit_cb(pctx: *mut pipe_context, info: *const nvrm_sys::pipe_blit_info) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_blit", || {
        if info.is_null() {
            return;
        }
        // SAFETY: `info` is valid.
        let i = unsafe { *info };
        blit_impl(pctx, &i);
    });
}

extern "C" fn invalidate_resource_cb(pctx: *mut pipe_context, res: *mut pipe_resource) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_invalidate_resource", || {
        if res.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        if ctx.shadow_mask == 0 {
            return;
        }
        // SAFETY: `res` is a live `NvrmResource`.
        if unsafe { NvrmResource::from_pipe(res) }.base.target() == PIPE_BUFFER {
            return;
        }
        let mut discarded = 0u8;
        for i in 0..MAX_RTS {
            if (ctx.shadow_mask & (1u8 << i)) != 0 && ctx.fb.cbufs[i].texture == res {
                discarded |= 1u8 << i;
            }
        }
        if discarded == 0 {
            return;
        }
        ctx.shadow_discarded |= discarded;
        if ctx.shadow_discarded != ctx.shadow_mask {
            return;
        }
        ctx.shadow_discarded = 0;
        ctx.shadow_written = false;
        fb_shadow_begin_overwritten(ctx);
        ctx.dirty.insert(Dirty::FB);
    });
}

extern "C" fn set_min_samples_cb(_p: *mut pipe_context, _m: c_uint) {}
extern "C" fn set_clip_state_cb(_p: *mut pipe_context, _c: *const pipe_clip_state) {}
extern "C" fn set_polygon_stipple_cb(_p: *mut pipe_context, _s: *const pipe_poly_stipple) {}
extern "C" fn flush_resource_cb(pctx: *mut pipe_context, pres: *mut pipe_resource) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_flush_resource", || {
        if pctx.is_null() || pres.is_null() {
            return;
        }
        // SAFETY: `pres` is a live `NvrmResource`.
        let res = unsafe { NvrmResource::from_pipe_mut(pres) };
        if !res.compressed {
            return;
        }
        // SAFETY: `pctx` is a live `pipe_context`.
        let pscreen = unsafe { (*pctx).screen };
        // SAFETY: `pscreen` is a live `NvrmScreen`.
        let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
        let _: bool = decompress_resource_in_place(screen, pctx, res);
    });
}

extern "C" fn create_fence_fd_cb(
    _pctx: *mut pipe_context,
    fence: *mut *mut pipe_fence_handle,
    fd: c_int,
    fd_type: pipe_fd_type,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_create_fence_fd", || {
        if fence.is_null() {
            return;
        }
        // SAFETY: `fence` is a valid out-pointer.
        unsafe { *fence = core::ptr::null_mut() };
        if fd_type != PIPE_FD_TYPE_NATIVE_SYNC {
            log_err(format_args!(
                "create_fence_fd: fd type {fd_type} (only native sync_file)"
            ));
            return;
        }
        // SAFETY: `fd` is a sync_file descriptor passed by Mesa.
        let dup = unsafe { os_dupfd_cloexec(fd) };
        if dup < 0 {
            log_err(format_args!("create_fence_fd: dup({fd}) failed"));
            return;
        }
        let f = Box::into_raw(Box::new(NvrmFence {
            reference: pipe_reference { count: 1 },
            token: 0,
            fd: dup,
        }))
        .cast::<pipe_fence_handle>();
        // SAFETY: `fence` is a valid out-pointer.
        unsafe { *fence = f };
    });
}

extern "C" fn fence_server_sync_cb(
    pctx: *mut pipe_context,
    fence: *mut pipe_fence_handle,
    _value: u64,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_fence_server_sync", || {
        if fence.is_null() {
            return;
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        // SAFETY: `fence` points to a live `NvrmFence`.
        let fd = unsafe { (*fence.cast::<NvrmFence>()).fd };
        if fd < 0 {
            return;
        }
        // SAFETY: `fd` is a valid sync_file descriptor.
        let dup = unsafe { os_dupfd_cloexec(fd) };
        if dup < 0 {
            fatal(format_args!(
                "fence_server_sync: dup failed; refusing silent CPU wait"
            ));
        }
        ctx.wait_fds.push(dup);
    });
}

fn destroy_context_box(mut ctx: Box<NvrmContext>) {
    if !ctx.blitter.is_null() {
        // SAFETY: `ctx.blitter` was created by `util_blitter_create`.
        unsafe { util_blitter_destroy(ctx.blitter) };
        ctx.blitter = core::ptr::null_mut();
    }
    ctx.flush_self(core::ptr::null_mut(), 0);
    draw_context_destroy(&mut ctx);
    compute_context_destroy(&mut ctx);
    query_context_destroy(&mut ctx);
    texture_context_destroy(&mut ctx);
    if !ctx.base.stream_uploader.is_null() {
        // SAFETY: `stream_uploader` was created by `u_upload_create_default`.
        unsafe { u_upload_destroy(ctx.base.stream_uploader) };
        ctx.base.stream_uploader = core::ptr::null_mut();
        ctx.base.const_uploader = core::ptr::null_mut();
    }
    ctx.flush_self(core::ptr::null_mut(), 0);
    release_kept(&mut ctx);

    // SAFETY: `ctx.base.screen` is live.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    if screen.debug_stats {
        drop(std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!(
                "nvrm stats at context destruction: {} submissions, {} CPU waits (screen totals)\n",
                screen.stat_submits.load(Ordering::Relaxed),
                screen.stat_cpu_waits.load(Ordering::Relaxed),
            ),
        ));
    }
    for fd in ctx.wait_fds.drain(..) {
        close_fd(fd);
    }
    // SAFETY: releasing framebuffer surface references.
    unsafe { util_unreference_framebuffer_state(&raw mut ctx.fb) };

    for mut c in ctx.push_batch_chunks.drain(..) {
        bo_free(screen, &mut c.bo);
    }
    for mut c in ctx.push_free_chunks.drain(..) {
        bo_free(screen, &mut c.bo);
    }
    if let Some(mut cur) = ctx.push_chunk.take() {
        bo_free(screen, &mut cur.bo);
    }
}

extern "C" fn context_destroy_cb(pctx: *mut pipe_context) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_context_destroy", || {
        // SAFETY: `pctx` was created by `context_create_cb`.
        if let Some(ctx) = unsafe { take_from_base::<NvrmContext>(pctx) } {
            destroy_context_box(ctx);
        }
    });
}

struct ZeroedGalliumState {
    base: pipe_context,
    fb: pipe_framebuffer_state,
    viewport: pipe_viewport_state,
    scissor: pipe_scissor_state,
    blend_color: pipe_blend_color,
    stencil_ref: pipe_stencil_ref,
    cb: [[pipe_constant_buffer; MAX_CBUFS]; NUM_SHADER_STAGES],
    ssbo: [[pipe_shader_buffer; MAX_SSBOS]; NUM_SHADER_STAGES],
    vb: [pipe_vertex_buffer; usize_from_u32(PIPE_MAX_ATTRIBS)],
    images: [[nvrm_sys::pipe_image_view; MAX_IMAGES]; NUM_SHADER_STAGES],
}

fn zeroed_gallium_state() -> ZeroedGalliumState {
    // SAFETY: zero-initializing plain C Gallium structs before setting fields.
    let base = unsafe { MaybeUninit::<pipe_context>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C framebuffer state.
    let fb = unsafe { MaybeUninit::<pipe_framebuffer_state>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C viewport state.
    let viewport = unsafe { MaybeUninit::<pipe_viewport_state>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C scissor state.
    let scissor = unsafe { MaybeUninit::<pipe_scissor_state>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C blend color.
    let blend_color = unsafe { MaybeUninit::<pipe_blend_color>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C stencil ref.
    let stencil_ref = unsafe { MaybeUninit::<pipe_stencil_ref>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C constant buffers array.
    let cb = unsafe {
        MaybeUninit::<[[pipe_constant_buffer; MAX_CBUFS]; NUM_SHADER_STAGES]>::zeroed()
            .assume_init()
    };
    // SAFETY: zero-initializing plain C shader buffers array.
    let ssbo = unsafe {
        MaybeUninit::<[[pipe_shader_buffer; MAX_SSBOS]; NUM_SHADER_STAGES]>::zeroed().assume_init()
    };
    // SAFETY: zero-initializing plain C vertex buffers array.
    let vb = unsafe {
        MaybeUninit::<[pipe_vertex_buffer; usize_from_u32(PIPE_MAX_ATTRIBS)]>::zeroed()
            .assume_init()
    };
    // SAFETY: zero-initializing plain C shader images array.
    let images = unsafe {
        MaybeUninit::<[[nvrm_sys::pipe_image_view; MAX_IMAGES]; NUM_SHADER_STAGES]>::zeroed()
            .assume_init()
    };
    ZeroedGalliumState {
        base,
        fb,
        viewport,
        scissor,
        blend_color,
        stencil_ref,
        cb,
        ssbo,
        vb,
        images,
    }
}

fn alloc_context_box() -> Box<NvrmContext> {
    let ZeroedGalliumState {
        base,
        fb,
        viewport,
        scissor,
        blend_color,
        stencil_ref,
        cb,
        ssbo,
        vb,
        images,
    } = zeroed_gallium_state();

    Box::new(NvrmContext {
        base,
        push_chunk: None,
        push_bo: Bo::default(),
        push_start: core::ptr::null_mut(),
        push_cur: core::ptr::null_mut(),
        push_batch_chunks: Vec::new(),
        push_free_chunks: VecDeque::new(),
        push_chunk_count: 1,
        execs: Vec::new(),
        keep_set: HashSet::new(),
        fb,
        render_linear: false,
        shadow_mask: 0,
        shadow_loaded: false,
        shadow_written: false,
        shadow_discarded: 0,
        blitter: core::ptr::null_mut(),
        vs: core::ptr::null_mut(),
        gs: core::ptr::null_mut(),
        fs: core::ptr::null_mut(),
        cs: core::ptr::null_mut(),
        blend: core::ptr::null_mut(),
        rast: core::ptr::null_mut(),
        dsa: core::ptr::null_mut(),
        velems: core::ptr::null_mut(),
        viewport,
        scissor,
        blend_color,
        stencil_ref,
        sample_mask: 0xffff,
        cb,
        cb_user: [false; NUM_SHADER_STAGES],
        cb_dirty: [0; NUM_SHADER_STAGES],
        ssbo,
        ssbo_writable: [0; NUM_SHADER_STAGES],
        vb,
        num_vb: 0,
        emitted_vb_count: 0,
        samplers: [[core::ptr::null_mut(); MAX_TEX_UNITS]; NUM_SHADER_STAGES],
        views: [[core::ptr::null_mut(); MAX_TEX_UNITS]; NUM_SHADER_STAGES],
        images,
        image_tic: [[[0; 8]; MAX_IMAGES]; NUM_SHADER_STAGES],
        ring: core::array::from_fn(|_| BatchSlot::default()),
        ring_cur: 0,
        tex_pool: Bo::default(),
        tex_slots: TexSlotTable::new(),
        drv_cb: Bo::default(),
        drv_cb_uniforms: core::array::from_fn(|_| vec![0u32; usize_from_u32(DRV_CB_UNIFORM_B / 4)]),
        drv_cb_uniforms_valid_dw: [0; GFX_STAGES],
        drv_cb_handles: [[0; usize_from_u32(DRV_CB_HANDLES_B / 4)]; GFX_STAGES],
        drv_cb_handles_valid_dw: [0; GFX_STAGES],
        drv_cb_scratch: vec![0u32; usize_from_u32(DRV_CB_UNIFORM_B / 4)],
        cb_diff_runs: Vec::new(),
        default_tsc: [0; 8],
        null_tic: [0; 8],
        slm: Bo::default(),
        slm_bytes_per_lane: 0,
        slm_crs_per_warp: 0,
        slm_per_warp: 0,
        slm_per_tpc: 0,
        dirty: Dirty::ALL,
        inval: Inval::EMPTY,
        shader_gen_seen: 0,
        cs_pools_seq: 0,
        cs_batch_seq: 0,
        cs_slm_va: 0,
        cs_slm_per_tpc: 0,
        zcull_active: false,
        gfx_dirty_for_compute: false,
        occlusion_query: core::ptr::null_mut(),
        queries_enabled: true,
        cond_query: core::ptr::null_mut(),
        cond_cond: false,
        cond_mode: 0,
        so: [core::ptr::null_mut(); MAX_SO],
        so_load: [0; MAX_SO],
        num_so: 0,
        so_active: false,
        flush_seq: 0,
        last_token: 0,
        seq_ring: SeqTokenRing::new(),
        shader_frees: Vec::new(),
        wait_fds: Vec::new(),
    })
}

/// `pipe_screen::context_create` callback.
pub(crate) extern "C" fn context_create_cb(
    pscreen: *mut pipe_screen,
    priv_ptr: *mut c_void,
    _flags: c_uint,
) -> *mut pipe_context {
    nv_ffi::guard::<Diag, _>("nvrm_context_create", None, core::ptr::null_mut, || {
        // SAFETY: `pscreen` is a live `NvrmScreen`.
        let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
        let Some(first_bo) = bo_alloc(screen, u64::from(PUSH_SIZE_B), Domain::Gart) else {
            return core::ptr::null_mut();
        };
        let first_chunk = PushChunk {
            bo: first_bo,
            token: 0,
        };
        let mut ctx = alloc_context_box();
        ctx.push_use_chunk(first_chunk);
        {
            let p = &mut ctx.base;
            p.screen = pscreen;
            p.priv_ = priv_ptr;
            p.destroy = Some(context_destroy_cb);
            p.flush = Some(flush_cb);
            p.clear = Some(clear_cb);
            p.resource_release = Some(nvrm_mesa_u_default_resource_release);
            p.sampler_view_release = Some(nvrm_mesa_u_default_sampler_view_release);
            p.set_framebuffer_state = Some(set_framebuffer_state_cb);
            p.blit = Some(blit_cb);
            p.invalidate_resource = Some(invalidate_resource_cb);
            p.set_min_samples = Some(set_min_samples_cb);
            p.set_clip_state = Some(set_clip_state_cb);
            p.set_polygon_stipple = Some(set_polygon_stipple_cb);
            p.flush_resource = Some(flush_resource_cb);
            p.create_fence_fd = Some(create_fence_fd_cb);
            p.fence_server_sync = Some(fence_server_sync_cb);
            init_copy_functions(p);
            init_transfer_functions(p);
            init_texture_functions(p);
            init_compute_functions(p);
        }
        init_draw_functions(&mut ctx);
        init_query_functions(&mut ctx);

        let pctx_raw: *mut pipe_context = &raw mut ctx.base;
        // SAFETY: `pctx_raw` points to the stable heap-allocated `Box<NvrmContext>`.
        let uploader = unsafe { u_upload_create_default(pctx_raw) };
        if uploader.is_null() {
            destroy_context_box(ctx);
            return core::ptr::null_mut();
        }
        ctx.base.stream_uploader = uploader;
        ctx.base.const_uploader = uploader;

        if !texture_context_init(&mut ctx) {
            destroy_context_box(ctx);
            return core::ptr::null_mut();
        }
        // SAFETY: `pctx_raw` is a live `pipe_context` at a stable heap address.
        let blitter = unsafe { util_blitter_create(pctx_raw) };
        if blitter.is_null() {
            destroy_context_box(ctx);
            return core::ptr::null_mut();
        }
        ctx.blitter = blitter;

        into_base_ptr_box(ctx)
    })
}
