// SPDX-License-Identifier: MIT
//! `libnv_framegen.so`: in-window frame generation (NVIDIA Smooth Motion IPC + vendored MIT
//! `openfg` AMD `FidelityFX` Optical Flow 1.1.2 + static-UI mask), BSD-3-Clause Qualcomm SGSR 1
//! spatial upscaler, and translucent in-window HUD/toast overlay.
//!
//! Exports exactly the ten C ABI entry points declared in `framegen/include/nv_framegen.h`
//! (`framegen/libnv_framegen.ver`). Every entry point runs inside [`nv_ffi::guard`] or
//! [`nv_ffi::guard_or_abort`] so no Rust panic unwinds into C (RUST.md §4). Zero work happens
//! at `dlopen`; Vulkan and daemon IPC initialize lazily on first active frame (RUST.md §13).

mod diag;
mod ipc_client;
pub mod os;
pub mod shaders;
mod vk_engine;
mod vk_helpers;
mod vk_loader;

use std::{
    ffi::{CStr, c_char},
    os::fd::{AsRawFd as _, OwnedFd},
    ptr,
    sync::Mutex,
};

use framegen_logic::{
    config::{
        ABI_VERSION, BackendKind, BypassReason, FgConfig, FgMode, FgStats, FrameAction, FrameFlags,
        MAX_GEN_FRAMES, UpscaleMode,
    },
    hud::HudController,
    ipc::WireDmabufMeta,
    pacing::{PacingState, SM_NO_GEN_FALLBACK_THRESHOLD, SmHealthAction, SmoothMotionHealth},
};
use framegen_sys as vk;
use nv_ffi::{FailFlag, Failable, guard, guard_or_abort};
use nv_rm_core::conv::usize_from_u32;

use crate::{
    diag::{FramegenPanicLog, fg_err, fg_info},
    ipc_client::SmIpcClient,
    os::{ProcessBound, dup_fd_cloexec, into_raw_c_fd, neg_errno, wait_sync_fd_bounded},
    vk_engine::VkEngine,
};

/// Stored output ring slot owned by [`FgState`] (duped `O_CLOEXEC` fd + metadata).
#[derive(Debug)]
struct StoredRingSlot {
    raw: vk::nv_fg_dmabuf_t,
    wire: WireDmabufMeta,
    fd: OwnedFd,
}

#[derive(Debug)]
struct FgState {
    config: FgConfig,
    pacing: PacingState,
    hud: HudController,
    stats: FgStats,
    ring_slots: Vec<StoredRingSlot>,
    vk_engine: Option<VkEngine>,
    vk_ring_synced: bool,
    sm_client: Option<SmIpcClient>,
    sm_probed_unavailable: bool,
    sm_health: SmoothMotionHealth,
    last_time_ns: u64,
}

impl FgState {
    fn new(config: FgConfig) -> Self {
        Self {
            config,
            pacing: PacingState::new(),
            hud: HudController::new(),
            stats: FgStats::default(),
            ring_slots: Vec::new(),
            vk_engine: None,
            vk_ring_synced: false,
            sm_client: None,
            sm_probed_unavailable: false,
            sm_health: SmoothMotionHealth::new(),
            last_time_ns: 0,
        }
    }

    fn ensure_vk_engine(&mut self) -> Result<&mut VkEngine, i32> {
        if self.vk_engine.is_none() {
            let engine = VkEngine::new().map_err(|e| {
                fg_err!("Vulkan compute engine init failed: {e}");
                neg_errno(libc::ENODEV)
            })?;
            self.vk_engine = Some(engine);
            self.vk_ring_synced = false;
        }
        let engine = self
            .vk_engine
            .as_mut()
            .expect("vk_engine initialized above");
        if !self.vk_ring_synced && !self.ring_slots.is_empty() {
            let raw_slots: Vec<vk::nv_fg_dmabuf_t> = self
                .ring_slots
                .iter()
                .map(|s| vk::nv_fg_dmabuf_t {
                    prime_fd: s.fd.as_raw_fd(),
                    ..s.raw
                })
                .collect();
            engine.register_output_ring(&raw_slots).map_err(|e| {
                fg_err!("VkEngine register_output_ring failed: {e}");
                neg_errno(libc::EIO)
            })?;
            self.vk_ring_synced = true;
        }
        Ok(engine)
    }

    fn ensure_sm_client(&mut self, explicit: bool) -> Result<bool, i32> {
        if self.ring_slots.is_empty() {
            return Err(neg_errno(libc::EINVAL));
        }
        if !explicit && self.sm_probed_unavailable {
            return Ok(false);
        }
        if self.sm_client.is_none() {
            match SmIpcClient::connect() {
                Ok(client) => self.sm_client = Some(client),
                Err(e) => {
                    if explicit {
                        fg_err!(
                            "Smooth Motion explicitly requested but nvpresent-daemon is unavailable ({e}); start nvpresent-daemon or set mode to auto/optical-flow"
                        );
                        return Err(neg_errno(libc::ENODEV));
                    }
                    fg_info!("nvpresent-daemon unavailable ({e}); using FFX Optical Flow backend");
                    self.sm_probed_unavailable = true;
                    return Ok(false);
                }
            }
        }
        let client = self.sm_client.as_mut().expect("sm_client connected above");
        if !client.is_ready() {
            let metas: Vec<WireDmabufMeta> = self.ring_slots.iter().map(|s| s.wire).collect();
            let fds: Vec<i32> = self.ring_slots.iter().map(|s| s.fd.as_raw_fd()).collect();
            if let Err(e) = client.register_ring(&metas, &fds) {
                self.sm_client = None;
                if explicit {
                    fg_err!(
                        "nvpresent-daemon failed to initialize Smooth Motion ({e}); verify RTX 40/50 GPU and libnvidia-present.so"
                    );
                    return Err(neg_errno(libc::ENODEV));
                }
                fg_info!(
                    "nvpresent-daemon Smooth Motion unavailable ({e}); using FFX Optical Flow"
                );
                self.sm_probed_unavailable = true;
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Opaque context handle handed to C as `*mut nv_fg_ctx_t`.
#[derive(Debug)]
struct FgContext {
    bound: ProcessBound,
    failed: FailFlag,
    state: Mutex<FgState>,
}

impl Failable for FgContext {
    fn failed(&self) -> bool {
        self.failed.is_set()
    }
    fn mark_failed(&self) {
        self.failed.set();
    }
}

/// Borrow an opaque `*mut nv_fg_ctx_t` handed in from C, returning `None` if null or misaligned.
///
/// # Safety
/// If non-null, `raw` must point to a live `FgContext` created by `nv_fg_create` that has not
/// yet been passed to `nv_fg_destroy`.
unsafe fn ctx_from_raw<'a>(raw: *mut vk::nv_fg_ctx_t) -> Option<&'a FgContext> {
    let ptr = raw.cast::<FgContext>();
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: caller guarantees `raw` is a live `FgContext` from `nv_fg_create`.
    Some(unsafe { &*ptr })
}

fn dmabuf_to_wire(d: &vk::nv_fg_dmabuf_t) -> WireDmabufMeta {
    WireDmabufMeta {
        buffer_id: d.buffer_id,
        width: d.width,
        height: d.height,
        stride: d.stride,
        offset: d.offset,
        drm_format: d.drm_format,
        pad: 0,
        modifier: d.modifier,
    }
}

fn init_empty_result(status: i32, bypass_reason: BypassReason) -> vk::nv_fg_frame_result_t {
    vk::nv_fg_frame_result_t {
        status,
        action: FrameAction::Passthrough.as_raw(),
        gen_count: 0,
        gen_slots: [0; 3],
        gen_fences: [-1; 3],
        gen_delays_ns: [0; 3],
        real_slot: 0,
        real_fence: -1,
        real_delay_ns: 0,
        bypass_reason: bypass_reason.as_raw(),
    }
}

/// Return the shared C ABI version (`NV_FRAMEGEN_ABI_VERSION`). Thread-safe.
#[unsafe(no_mangle)]
pub extern "C" fn nv_fg_abi_version() -> u32 {
    ABI_VERSION
}

/// Create a new frame-generation context. Caller owns the returned handle and must release it
/// via [`nv_fg_destroy`]. Returns null on invalid configuration or OS failure.
///
/// # Safety
/// `config` must be null (uses defaults: OFF) or point to a valid `nv_fg_config_t` for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_create(config: *const vk::nv_fg_config_t) -> *mut vk::nv_fg_ctx_t {
    guard::<FramegenPanicLog, _>("nv_fg_create", None, ptr::null_mut, || {
        let cfg = if config.is_null() {
            match FgConfig::from_raw(0, 0, 0, 0.0, 60.0, 95) {
                Ok(c) => c,
                Err(_) => return ptr::null_mut(),
            }
        } else {
            if !config.is_aligned() {
                fg_err!("nv_fg_create: misaligned config pointer");
                return ptr::null_mut();
            }
            // SAFETY: caller guarantees `config` points to a readable `nv_fg_config_t`.
            let raw = unsafe { &*config };
            match FgConfig::from_raw(
                raw.mode,
                raw.upscale,
                raw.hud,
                raw.sharpness,
                raw.display_hz,
                raw.auto_bypass_pct,
            ) {
                Ok(c) => c,
                Err(e) => {
                    fg_err!("nv_fg_create: {e}");
                    return ptr::null_mut();
                }
            }
        };

        let bound = match ProcessBound::new() {
            Ok(b) => b,
            Err(e) => {
                fg_err!("nv_fg_create: {e}");
                return ptr::null_mut();
            }
        };
        let ctx = Box::new(FgContext {
            bound,
            failed: FailFlag::default(),
            state: Mutex::new(FgState::new(cfg)),
        });
        Box::into_raw(ctx).cast::<vk::nv_fg_ctx_t>()
    })
}

/// Destroy a context returned by [`nv_fg_create`]. Null is a no-op.
///
/// # Safety
/// If non-null, `ctx` must have been created by `nv_fg_create` and not yet destroyed; no other
/// thread may concurrently access `ctx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_destroy(ctx: *mut vk::nv_fg_ctx_t) {
    guard_or_abort::<FramegenPanicLog, _>("nv_fg_destroy", || {
        let ptr = ctx.cast::<FgContext>();
        if ptr.is_null() || !ptr.is_aligned() {
            return;
        }
        // SAFETY: `ptr` was allocated by `Box::into_raw` in `nv_fg_create` and is reclaimed once here.
        let _owned = unsafe { Box::from_raw(ptr) };
    });
}

/// Update runtime configuration. Returns `0` on success or a negative POSIX errno.
///
/// # Safety
/// `ctx` must be a live handle from `nv_fg_create`; `config` must point to a valid `nv_fg_config_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_set_config(
    ctx: *mut vk::nv_fg_ctx_t,
    config: *const vk::nv_fg_config_t,
) -> i32 {
    // SAFETY: `ctx` is validated for null/alignment and lives for the call.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_set_config",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                fg_err!(
                    "nv_fg_set_config: context created by pid {} used in forked child",
                    ctx_ref.bound.creator_pid()
                );
                return neg_errno(libc::ENODEV);
            }
            if config.is_null() || !config.is_aligned() {
                return neg_errno(libc::EINVAL);
            }
            // SAFETY: `config` is non-null, aligned, and caller-owned for this call.
            let raw = unsafe { &*config };
            let new_cfg = match FgConfig::from_raw(
                raw.mode,
                raw.upscale,
                raw.hud,
                raw.sharpness,
                raw.display_hz,
                raw.auto_bypass_pct,
            ) {
                Ok(c) => c,
                Err(e) => {
                    fg_err!("nv_fg_set_config: {e}");
                    return neg_errno(libc::EINVAL);
                }
            };
            let Ok(mut st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            let mode_changed = st.config.mode != new_cfg.mode;
            st.config = new_cfg;
            if mode_changed {
                st.pacing.reset();
                st.sm_probed_unavailable = false;
                st.sm_health.reset();
                if let Some(vk_eng) = &mut st.vk_engine {
                    vk_eng.reset_history();
                }
            }
            0
        },
    )
}

/// Show a transient in-window toast notification (`duration_ms == 0` defaults to 2500 ms).
///
/// # Safety
/// `ctx` must be a live handle from `nv_fg_create`; `text` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_show_toast(
    ctx: *mut vk::nv_fg_ctx_t,
    text: *const c_char,
    duration_ms: u32,
) -> i32 {
    // SAFETY: `ctx` is validated for null/alignment and lives for the call.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_show_toast",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                return neg_errno(libc::ENODEV);
            }
            if text.is_null() {
                return neg_errno(libc::EINVAL);
            }
            // SAFETY: caller guarantees `text` is a valid NUL-terminated C string.
            let cstr = unsafe { CStr::from_ptr(text) };
            let msg = cstr.to_string_lossy();
            let Ok(mut st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            let now_ns = st.last_time_ns;
            st.hud.show_toast(&msg, now_ns, duration_ms);
            0
        },
    )
}

/// Register the caller-owned output `dma-buf` ring (`prime_fd`s are dup'd with `O_CLOEXEC`).
///
/// # Safety
/// `ctx` must be a live handle; `slots` must point to `slot_count` readable `nv_fg_dmabuf_t` items.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_register_output_ring(
    ctx: *mut vk::nv_fg_ctx_t,
    slots: *const vk::nv_fg_dmabuf_t,
    slot_count: u32,
) -> i32 {
    // SAFETY: `ctx` is validated for null/alignment.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_register_output_ring",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                return neg_errno(libc::ENODEV);
            }
            let count = usize_from_u32(slot_count);
            if slots.is_null()
                || !slots.is_aligned()
                || count == 0
                || count > framegen_logic::ipc::MAX_RING_SLOTS
            {
                return neg_errno(libc::EINVAL);
            }
            // SAFETY: caller guarantees `slots` points to `count` valid `nv_fg_dmabuf_t` entries.
            let slice = unsafe { core::slice::from_raw_parts(slots, count) };
            let mut stored = Vec::with_capacity(count);
            for s in slice {
                if s.width == 0 || s.height == 0 || s.prime_fd < 0 {
                    return neg_errno(libc::EINVAL);
                }
                let dup = match dup_fd_cloexec(s.prime_fd) {
                    Ok(fd) => fd,
                    Err(e) => {
                        fg_err!("nv_fg_register_output_ring: {e}");
                        return neg_errno(libc::EBADF);
                    }
                };
                stored.push(StoredRingSlot {
                    raw: *s,
                    wire: dmabuf_to_wire(s),
                    fd: dup,
                });
            }

            let Ok(mut st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            st.ring_slots = stored;
            st.vk_ring_synced = false;
            st.sm_probed_unavailable = false;
            st.sm_health.reset();
            // Re-register with an already-connected Smooth Motion daemon on ring change/resize.
            if let Some(mut client) = st.sm_client.take() {
                let metas: Vec<WireDmabufMeta> = st.ring_slots.iter().map(|s| s.wire).collect();
                let fds: Vec<i32> = st.ring_slots.iter().map(|s| s.fd.as_raw_fd()).collect();
                if client.register_ring(&metas, &fds).is_ok() {
                    st.sm_client = Some(client);
                }
            }
            if st.vk_engine.is_some()
                && let Err(rc) = st.ensure_vk_engine()
            {
                return rc;
            }
            0
        },
    )
}

/// Evict a cached input `dma-buf` by `buffer_id`.
///
/// # Safety
/// `ctx` must be a live handle from `nv_fg_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_evict_input(ctx: *mut vk::nv_fg_ctx_t, buffer_id: u64) -> i32 {
    // SAFETY: `ctx` is validated for null/alignment.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_evict_input",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                return neg_errno(libc::ENODEV);
            }
            let Ok(mut st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            if let Some(vk_eng) = &mut st.vk_engine {
                vk_eng.evict_input(buffer_id);
            }
            if let Some(client) = &mut st.sm_client
                && let Err(e) = client.evict_input(buffer_id)
            {
                fg_err!("nv_fg_evict_input daemon error: {e}");
                st.sm_client = None;
            }
            0
        },
    )
}

/// Reset temporal optical-flow and Smooth Motion history.
///
/// # Safety
/// `ctx` must be a live handle from `nv_fg_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_reset_history(ctx: *mut vk::nv_fg_ctx_t) -> i32 {
    // SAFETY: `ctx` is validated for null/alignment.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_reset_history",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                return neg_errno(libc::ENODEV);
            }
            let Ok(mut st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            st.pacing.reset();
            st.sm_health.reset();
            if let Some(vk_eng) = &mut st.vk_engine {
                vk_eng.reset_history();
            }
            if let Some(client) = &mut st.sm_client
                && let Err(e) = client.reset_history()
            {
                fg_err!("nv_fg_reset_history daemon error: {e}");
                st.sm_client = None;
            }
            0
        },
    )
}

/// Process one incoming frame.
///
/// Ownership: `input->prime_fd` and `acquire_fence_fd` are borrowed (dup'd internally with
/// `O_CLOEXEC` when needed); caller owns every returned non-negative fence fd in
/// `out->gen_fences[i]` and `out->real_fence` and must close them.
///
/// # Safety
/// `ctx` must be a live handle from `nv_fg_create`; `input` and `out` must point to valid
/// readable/writable structs for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_process_frame(
    ctx: *mut vk::nv_fg_ctx_t,
    input: *const vk::nv_fg_dmabuf_t,
    acquire_fence_fd: i32,
    present_time_ns: u64,
    flags: u32,
    out: *mut vk::nv_fg_frame_result_t,
) -> i32 {
    if !out.is_null() && out.is_aligned() {
        // SAFETY: `out` is non-null, aligned, and caller-provided out-parameter.
        unsafe {
            out.write(init_empty_result(
                neg_errno(libc::EINVAL),
                BypassReason::Off,
            ));
        }
    }
    // SAFETY: `ctx` is validated for null/alignment.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_process_frame",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                return neg_errno(libc::ENODEV);
            }
            if input.is_null() || !input.is_aligned() || out.is_null() || !out.is_aligned() {
                return neg_errno(libc::EINVAL);
            }
            // SAFETY: validated non-null aligned caller pointers.
            let in_buf = unsafe { &*input };
            if in_buf.width == 0 || in_buf.height == 0 || in_buf.prime_fd < 0 {
                return neg_errno(libc::EINVAL);
            }
            let frame_flags = match FrameFlags::try_from(flags) {
                Ok(f) => f,
                Err(e) => {
                    fg_err!("nv_fg_process_frame: {e}");
                    return neg_errno(libc::EINVAL);
                }
            };

            let Ok(mut st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            let result = process_frame_inner(
                &mut st,
                in_buf,
                acquire_fence_fd,
                present_time_ns,
                frame_flags,
            );
            match result {
                Ok(res) => {
                    // SAFETY: `out` was validated non-null and aligned above.
                    unsafe { out.write(res) };
                    0
                }
                Err(rc) => {
                    // SAFETY: `out` was validated non-null and aligned above.
                    unsafe { out.write(init_empty_result(rc, BypassReason::Off)) };
                    rc
                }
            }
        },
    )
}

/// Copy live statistics into `*out`. Returns `0` on success or negative errno.
///
/// # Safety
/// `ctx` must be a live handle from `nv_fg_create`; `out` must point to a writable `nv_fg_stats_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_fg_get_stats(
    ctx: *mut vk::nv_fg_ctx_t,
    out: *mut vk::nv_fg_stats_t,
) -> i32 {
    // SAFETY: `ctx` is validated for null/alignment.
    let Some(ctx_ref) = (unsafe { ctx_from_raw(ctx) }) else {
        return neg_errno(libc::EINVAL);
    };
    guard::<FramegenPanicLog, _>(
        "nv_fg_get_stats",
        Some(ctx_ref),
        || neg_errno(libc::EIO),
        || {
            if !ctx_ref.bound.is_current() {
                return neg_errno(libc::ENODEV);
            }
            if out.is_null() || !out.is_aligned() {
                return neg_errno(libc::EINVAL);
            }
            let Ok(st) = ctx_ref.state.lock() else {
                ctx_ref.mark_failed();
                return neg_errno(libc::EIO);
            };
            let raw = vk::nv_fg_stats_t {
                real_fps: st.stats.real_fps,
                presented_fps: st.stats.presented_fps,
                flow_gpu_us: st.stats.flow_gpu_us,
                upscale_gpu_us: st.stats.upscale_gpu_us,
                active_multiplier: st.stats.active_multiplier,
                active_backend: st.stats.active_backend.as_raw(),
                bypass_reason: st.stats.bypass_reason.as_raw(),
                real_frames: st.stats.real_frames,
                generated_frames: st.stats.generated_frames,
                scene_cuts: st.stats.scene_cuts,
            };
            // SAFETY: `out` was validated non-null and aligned above.
            unsafe { out.write(raw) };
            0
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "routes one frame through passthrough, Smooth Motion IPC + optional HUD, or local FFX + SGSR 1"
)]
fn process_frame_inner(
    st: &mut FgState,
    in_buf: &vk::nv_fg_dmabuf_t,
    acquire_fence_fd: i32,
    present_time_ns: u64,
    flags: FrameFlags,
) -> Result<vk::nv_fg_frame_result_t, i32> {
    st.last_time_ns = present_time_ns;
    let cfg = st.config;
    let decision = st.pacing.evaluate(&cfg, present_time_ns, flags);
    let hud_visible = st.hud.is_visible(cfg.hud, present_time_ns);

    // Zero-overhead passthrough when frame generation, upscaling, and HUD/toast are all inactive.
    if !decision.generate && cfg.upscale == UpscaleMode::Off && !hud_visible {
        st.stats.real_frames = st.stats.real_frames.saturating_add(1);
        st.stats.real_fps = decision.real_fps;
        st.stats.presented_fps = decision.real_fps;
        st.stats.active_multiplier = 1;
        st.stats.active_backend = BackendKind::None;
        st.stats.bypass_reason = decision.bypass_reason;
        return Ok(init_empty_result(0, decision.bypass_reason));
    }

    if st.ring_slots.is_empty() {
        fg_err!("nv_fg_process_frame: output ring not registered");
        return Err(neg_errno(libc::EINVAL));
    }

    // Smooth Motion path via host `nvpresent-daemon` (AUTO or explicit SMOOTH_MOTION).
    if decision.generate && cfg.mode.uses_smooth_motion() {
        let explicit_sm = cfg.mode == FgMode::SmoothMotion;
        let sm_ok = st.ensure_sm_client(explicit_sm)?;
        if sm_ok {
            let acq_opt = if acquire_fence_fd >= 0 {
                Some(acquire_fence_fd)
            } else {
                None
            };
            let sm_res = {
                let client = st.sm_client.as_mut().expect("sm_client ready");
                if decision.reset_history {
                    st.sm_health.reset();
                    if let Err(e) = client.reset_history() {
                        fg_err!("nvpresent-daemon reset_history failed: {e}");
                    }
                }
                client.process_frame(
                    dmabuf_to_wire(in_buf),
                    in_buf.prime_fd,
                    acq_opt,
                    cfg.upscale,
                    cfg.sharpness,
                )
            };
            match sm_res {
                Ok(mut reply) => match st.sm_health.observe(reply.gen_count, explicit_sm) {
                    SmHealthAction::FallbackToOpticalFlow => {
                        fg_info!(
                            "Smooth Motion produced no generated frames across {SM_NO_GEN_FALLBACK_THRESHOLD} consecutive submits; falling back to FFX Optical Flow"
                        );
                        if let Some(fence) = reply.real_fence.take()
                            && !wait_sync_fd_bounded(fence.as_raw_fd(), 2000)
                        {
                            fg_err!(
                                "Smooth Motion release fence timed out during fallback to FFX Optical Flow"
                            );
                        }
                        st.sm_client = None;
                        st.sm_probed_unavailable = true;
                        st.sm_health.reset();
                    }
                    action @ (SmHealthAction::Continue | SmHealthAction::LogExplicitNoGenError) => {
                        if action == SmHealthAction::LogExplicitNoGenError {
                            fg_err!(
                                "Smooth Motion explicitly requested but produced no generated frames across {SM_NO_GEN_FALLBACK_THRESHOLD} consecutive submits; verify RTX 40/50 GPU and NVIDIA driver Smooth Motion support"
                            );
                        }
                        let hud_update = if hud_visible {
                            st.hud.update_if_needed(&cfg, &st.stats, present_time_ns)
                        } else {
                            None
                        };
                        if hud_visible {
                            let eng = st.ensure_vk_engine()?;
                            if reply.gen_count > 0 {
                                let wait_fd =
                                    reply.gen_fence.as_ref().map_or(-1, OwnedFd::as_raw_fd);
                                if let Ok(new_fd) = eng.overlay_hud_on_slot(
                                    reply.gen_slot,
                                    wait_fd,
                                    hud_update.as_ref(),
                                ) {
                                    reply.gen_fence = new_fd;
                                }
                            }
                            let wait_fd = reply.real_fence.as_ref().map_or(-1, OwnedFd::as_raw_fd);
                            let second_upd = if reply.gen_count > 0 {
                                None
                            } else {
                                hud_update.as_ref()
                            };
                            if let Ok(new_fd) =
                                eng.overlay_hud_on_slot(reply.real_slot, wait_fd, second_upd)
                            {
                                reply.real_fence = new_fd;
                            }
                        }

                        let mut out = init_empty_result(0, BypassReason::None);
                        out.action = reply.action;
                        out.gen_count = reply.gen_count.min(1);
                        if out.gen_count > 0 {
                            out.gen_slots[0] = reply.gen_slot;
                            out.gen_fences[0] = reply.gen_fence.map_or(-1, into_raw_c_fd);
                            out.gen_delays_ns = decision.gen_delays_ns;
                            out.real_delay_ns = decision.real_delay_ns;
                        }
                        out.real_slot = reply.real_slot;
                        out.real_fence = reply.real_fence.map_or(-1, into_raw_c_fd);
                        out.bypass_reason = reply.bypass_reason;

                        let bypass = BypassReason::try_from(reply.bypass_reason)
                            .unwrap_or(BypassReason::None);
                        st.stats.real_frames = st.stats.real_frames.saturating_add(1);
                        st.stats.generated_frames = st
                            .stats
                            .generated_frames
                            .saturating_add(u64::from(out.gen_count));
                        st.stats.real_fps = decision.real_fps;
                        #[expect(
                            clippy::as_conversions,
                            clippy::cast_precision_loss,
                            reason = "multiplier is 1 or 2, exact in f32"
                        )]
                        let mult_f = (out.gen_count + 1) as f32;
                        st.stats.presented_fps = decision.real_fps * mult_f;
                        st.stats.flow_gpu_us = reply.flow_gpu_us;
                        st.stats.upscale_gpu_us = reply.upscale_gpu_us;
                        st.stats.active_multiplier = out.gen_count + 1;
                        st.stats.active_backend = BackendKind::SmoothMotion;
                        st.stats.bypass_reason = bypass;
                        return Ok(out);
                    }
                },
                Err(e) => {
                    st.sm_client = None;
                    if explicit_sm {
                        fg_err!("nvpresent-daemon frame processing failed: {e}");
                        return Err(neg_errno(libc::EIO));
                    }
                    fg_info!(
                        "nvpresent-daemon disconnected ({e}); falling back to FFX Optical Flow"
                    );
                    st.sm_probed_unavailable = true;
                }
            }
        }
    }

    // Local Vulkan Compute path (MIT openfg FFX Optical Flow + SGSR 1 + HUD/toast).
    let hud_update = if hud_visible {
        st.hud.update_if_needed(&cfg, &st.stats, present_time_ns)
    } else {
        None
    };
    let eng = st.ensure_vk_engine()?;
    if decision.reset_history {
        eng.reset_history();
    }
    let local = eng
        .process_frame_local(
            in_buf,
            acquire_fence_fd,
            decision.generate,
            decision.gen_count,
            decision.interp_t,
            cfg.upscale,
            cfg.sharpness,
            hud_visible,
            hud_update.as_ref(),
        )
        .map_err(|e| {
            fg_err!("VkEngine process_frame_local failed: {e}");
            neg_errno(libc::EIO)
        })?;

    let bypass = if local.was_warmup {
        BypassReason::Warmup
    } else {
        decision.bypass_reason
    };
    let action = if local.gen_count > 0 {
        FrameAction::Interpolated
    } else {
        FrameAction::ProcessedOnly
    };
    let mut gen_fences = [-1i32; MAX_GEN_FRAMES];
    for (dst, fd_opt) in gen_fences.iter_mut().zip(local.gen_fences) {
        *dst = fd_opt.map_or(-1, into_raw_c_fd);
    }

    let out = vk::nv_fg_frame_result_t {
        status: 0,
        action: action.as_raw(),
        gen_count: local.gen_count,
        gen_slots: local.gen_slots,
        gen_fences,
        gen_delays_ns: if local.gen_count > 0 {
            decision.gen_delays_ns
        } else {
            [0; MAX_GEN_FRAMES]
        },
        real_slot: local.real_slot,
        real_fence: local.real_fence.map_or(-1, into_raw_c_fd),
        real_delay_ns: if local.gen_count > 0 {
            decision.real_delay_ns
        } else {
            0
        },
        bypass_reason: bypass.as_raw(),
    };

    st.stats.real_frames = st.stats.real_frames.saturating_add(1);
    st.stats.generated_frames = st
        .stats
        .generated_frames
        .saturating_add(u64::from(local.gen_count));
    st.stats.scene_cuts = st.stats.scene_cuts.saturating_add(local.new_scene_cuts);
    st.stats.real_fps = decision.real_fps;
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "multiplier is 1..=4, exact in f32"
    )]
    let mult_f = (local.gen_count + 1) as f32;
    st.stats.presented_fps = decision.real_fps * mult_f;
    st.stats.flow_gpu_us = local.flow_gpu_us;
    st.stats.upscale_gpu_us = local.upscale_gpu_us;
    st.stats.active_multiplier = local.gen_count + 1;
    st.stats.active_backend = if decision.generate {
        BackendKind::OpticalFlow
    } else {
        BackendKind::None
    };
    st.stats.bypass_reason = bypass;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_abi_version_lifecycle_and_null_guards() {
        assert_eq!(nv_fg_abi_version(), vk::NV_FRAMEGEN_ABI_VERSION);

        // Null context calls fail cleanly with -EINVAL.
        assert_eq!(
            // SAFETY: testing null pointer rejection at FFI boundary.
            unsafe { nv_fg_set_config(ptr::null_mut(), ptr::null()) },
            -libc::EINVAL
        );
        assert_eq!(
            // SAFETY: testing null pointer rejection at FFI boundary.
            unsafe { nv_fg_show_toast(ptr::null_mut(), ptr::null(), 0) },
            -libc::EINVAL
        );
        assert_eq!(
            // SAFETY: testing null pointer rejection at FFI boundary.
            unsafe { nv_fg_register_output_ring(ptr::null_mut(), ptr::null(), 0) },
            -libc::EINVAL
        );
        assert_eq!(
            // SAFETY: testing null pointer rejection at FFI boundary.
            unsafe { nv_fg_evict_input(ptr::null_mut(), 1) },
            -libc::EINVAL
        );
        assert_eq!(
            // SAFETY: testing null pointer rejection at FFI boundary.
            unsafe { nv_fg_reset_history(ptr::null_mut()) },
            -libc::EINVAL
        );
        assert_eq!(
            // SAFETY: testing null pointer rejection at FFI boundary.
            unsafe { nv_fg_get_stats(ptr::null_mut(), ptr::null_mut()) },
            -libc::EINVAL
        );
        // SAFETY: null destroy is a no-op.
        unsafe { nv_fg_destroy(ptr::null_mut()) };

        // Invalid config returns null.
        let bad_cfg = vk::nv_fg_config_t {
            mode: 99,
            upscale: 0,
            hud: 0,
            sharpness: 2.0,
            display_hz: 120.0,
            auto_bypass_pct: 95,
        };
        // SAFETY: `bad_cfg` is a valid stack struct.
        assert!(unsafe { nv_fg_create(&raw const bad_cfg) }.is_null());

        // Valid OFF context runs zero-GPU passthrough without Vulkan init (Miri-safe!).
        let off_cfg = vk::nv_fg_config_t {
            mode: vk::NV_FG_MODE_OFF,
            upscale: vk::NV_FG_UPSCALE_OFF,
            hud: vk::NV_FG_HUD_OFF,
            sharpness: 2.0,
            display_hz: 120.0,
            auto_bypass_pct: 95,
        };
        // SAFETY: `off_cfg` is a valid stack struct.
        let ctx = unsafe { nv_fg_create(&raw const off_cfg) };
        assert!(!ctx.is_null());

        let dummy_in = vk::nv_fg_dmabuf_t {
            buffer_id: 7,
            prime_fd: 0,
            width: 1280,
            height: 720,
            stride: 5120,
            offset: 0,
            drm_format: vk::FRAMEGEN_SYS_DRM_FORMAT_ABGR8888,
            modifier: vk::FRAMEGEN_SYS_DRM_FORMAT_MOD_LINEAR,
        };
        let mut res = init_empty_result(-1, BypassReason::None);
        // SAFETY: `ctx`, `dummy_in`, and `res` are valid live pointers.
        let rc = unsafe {
            nv_fg_process_frame(ctx, &raw const dummy_in, -1, 1_000_000_000, 0, &raw mut res)
        };
        assert_eq!(rc, 0);
        assert_eq!(res.status, 0);
        assert_eq!(res.action, vk::NV_FG_ACTION_PASSTHROUGH);
        assert_eq!(res.bypass_reason, vk::NV_FG_BYPASS_OFF);

        let mut stats = vk::nv_fg_stats_t {
            real_fps: 0.0,
            presented_fps: 0.0,
            flow_gpu_us: 0.0,
            upscale_gpu_us: 0.0,
            active_multiplier: 0,
            active_backend: 0,
            bypass_reason: 0,
            real_frames: 0,
            generated_frames: 0,
            scene_cuts: 0,
        };
        // SAFETY: `ctx` and `stats` are valid live pointers.
        assert_eq!(unsafe { nv_fg_get_stats(ctx, &raw mut stats) }, 0);
        assert_eq!(stats.real_frames, 1);
        assert_eq!(stats.active_multiplier, 1);

        // SAFETY: `ctx` was returned by `nv_fg_create` and is destroyed once here.
        unsafe { nv_fg_destroy(ctx) };
    }
}
