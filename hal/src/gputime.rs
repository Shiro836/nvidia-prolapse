// SPDX-License-Identifier: MIT
//! Opt-in GPU timestamp profiler (`debug.nvhal.gputime` / `NVHAL_GPUTIME`) and the diagnostic
//! `hostvis_to_bar` memory-type remap experiment.
//!
//! Disabled by default: when `DeviceState::gt` is `None`, `vkGetDeviceProcAddr` returns the
//! normal HAL/ICD function pointers untouched and zero code in this module executes.

use std::{
    collections::HashMap,
    ffi::{CString, c_void},
    fs::OpenOptions,
    io::Write as _,
    sync::{
        Arc, LazyLock, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use hal_logic::gputime::{
    GT_MAX_POOLS, GT_NOQ, GT_QP_SIZE, GT_TOP_N, GtKind, GtRecord, GtWindow, GtWindowSnapshot,
    GtXferOp, compute_hostvis_to_bar_remap, fnv1a_64,
};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan C constants and structs imported from hal-sys"
    )
)]
use hal_sys::*;
use nv_rm_core::conv::usize_from_u32;

use crate::{
    diag::{guard_vk, guard_void, log_err, log_info, log_warn},
    nd::{nd_is_null, nd_null, nd_to_u64},
    os::{
        cast_pfn, erase_vk_proc, errno_desc, mkdir_if_missing, monotonic_now_ns, read_prop_or_env,
        write_new_file_cloexec,
    },
    state::{DeviceState, cmd_get, device_get, queue_device},
};

#[derive(Default, Clone, Copy)]
#[expect(non_snake_case, reason = "mirrors exact Vulkan command names")]
struct GtNext {
    AllocateCommandBuffers: PFN_vkAllocateCommandBuffers,
    BeginCommandBuffer: PFN_vkBeginCommandBuffer,
    EndCommandBuffer: PFN_vkEndCommandBuffer,
    QueueSubmit: PFN_vkQueueSubmit,
    QueueSubmit2: PFN_vkQueueSubmit2,
    QueueSubmit2KHR: PFN_vkQueueSubmit2,
    CmdBindPipeline: PFN_vkCmdBindPipeline,
    CmdBeginRenderPass: PFN_vkCmdBeginRenderPass,
    CmdBeginRenderPass2: PFN_vkCmdBeginRenderPass2,
    CmdBeginRenderPass2KHR: PFN_vkCmdBeginRenderPass2,
    CmdEndRenderPass: PFN_vkCmdEndRenderPass,
    CmdEndRenderPass2: PFN_vkCmdEndRenderPass2,
    CmdEndRenderPass2KHR: PFN_vkCmdEndRenderPass2,
    CmdBeginRendering: PFN_vkCmdBeginRendering,
    CmdBeginRenderingKHR: PFN_vkCmdBeginRendering,
    CmdEndRendering: PFN_vkCmdEndRendering,
    CmdEndRenderingKHR: PFN_vkCmdEndRendering,
    CmdDraw: PFN_vkCmdDraw,
    CmdDrawIndexed: PFN_vkCmdDrawIndexed,
    CmdDrawIndirect: PFN_vkCmdDrawIndirect,
    CmdDrawIndexedIndirect: PFN_vkCmdDrawIndexedIndirect,
    CmdDrawIndirectCount: PFN_vkCmdDrawIndirectCount,
    CmdDrawIndirectCountKHR: PFN_vkCmdDrawIndirectCount,
    CmdDrawIndexedIndirectCount: PFN_vkCmdDrawIndexedIndirectCount,
    CmdDrawIndexedIndirectCountKHR: PFN_vkCmdDrawIndexedIndirectCount,
    CmdDrawMultiEXT: PFN_vkCmdDrawMultiEXT,
    CmdDrawMultiIndexedEXT: PFN_vkCmdDrawMultiIndexedEXT,
    CmdClearAttachments: PFN_vkCmdClearAttachments,
    CmdDispatch: PFN_vkCmdDispatch,
    CmdDispatchBase: PFN_vkCmdDispatchBase,
    CmdDispatchBaseKHR: PFN_vkCmdDispatchBase,
    CmdDispatchIndirect: PFN_vkCmdDispatchIndirect,
    CmdCopyBuffer: PFN_vkCmdCopyBuffer,
    CmdCopyImage: PFN_vkCmdCopyImage,
    CmdCopyBufferToImage: PFN_vkCmdCopyBufferToImage,
    CmdCopyImageToBuffer: PFN_vkCmdCopyImageToBuffer,
    CmdBlitImage: PFN_vkCmdBlitImage,
    CmdResolveImage: PFN_vkCmdResolveImage,
    CmdClearColorImage: PFN_vkCmdClearColorImage,
    CmdClearDepthStencilImage: PFN_vkCmdClearDepthStencilImage,
    CmdFillBuffer: PFN_vkCmdFillBuffer,
    CmdUpdateBuffer: PFN_vkCmdUpdateBuffer,
    CmdCopyBuffer2: PFN_vkCmdCopyBuffer2,
    CmdCopyBuffer2KHR: PFN_vkCmdCopyBuffer2,
    CmdCopyImage2: PFN_vkCmdCopyImage2,
    CmdCopyImage2KHR: PFN_vkCmdCopyImage2,
    CmdCopyBufferToImage2: PFN_vkCmdCopyBufferToImage2,
    CmdCopyBufferToImage2KHR: PFN_vkCmdCopyBufferToImage2,
    CmdCopyImageToBuffer2: PFN_vkCmdCopyImageToBuffer2,
    CmdCopyImageToBuffer2KHR: PFN_vkCmdCopyImageToBuffer2,
    CmdBlitImage2: PFN_vkCmdBlitImage2,
    CmdBlitImage2KHR: PFN_vkCmdBlitImage2,
    CmdResolveImage2: PFN_vkCmdResolveImage2,
    CmdResolveImage2KHR: PFN_vkCmdResolveImage2,
    CmdExecuteCommands: PFN_vkCmdExecuteCommands,
    CreateShaderModule: PFN_vkCreateShaderModule,
    DestroyShaderModule: PFN_vkDestroyShaderModule,
    CreateGraphicsPipelines: PFN_vkCreateGraphicsPipelines,
    CreateComputePipelines: PFN_vkCreateComputePipelines,
    DestroyPipeline: PFN_vkDestroyPipeline,
    AllocateMemory: PFN_vkAllocateMemory,
    FreeMemory: PFN_vkFreeMemory,
    BindBufferMemory: PFN_vkBindBufferMemory,
    BindBufferMemory2: PFN_vkBindBufferMemory2,
    BindBufferMemory2KHR: PFN_vkBindBufferMemory2,
    UpdateDescriptorSets: PFN_vkUpdateDescriptorSets,
    UpdateDescriptorSetWithTemplate: PFN_vkUpdateDescriptorSetWithTemplate,
    UpdateDescriptorSetWithTemplateKHR: PFN_vkUpdateDescriptorSetWithTemplate,
    CmdBindDescriptorSets: PFN_vkCmdBindDescriptorSets,
}

/// Per-device GPU timing context.
#[expect(non_snake_case, reason = "mirrors exact Vulkan command names")]
pub(crate) struct GtDevice {
    dev_handle: VkDevice,
    level: i32,
    period: f64,
    next: Mutex<GtNext>,
    CreateQueryPool: PFN_vkCreateQueryPool,
    DestroyQueryPool: PFN_vkDestroyQueryPool,
    GetQueryPoolResults: PFN_vkGetQueryPoolResults,
    CmdResetQueryPool: PFN_vkCmdResetQueryPool,
    CmdWriteTimestamp: PFN_vkCmdWriteTimestamp,
    window: Mutex<GtWindow>,
    dir: String,
}

// SAFETY: `VkDevice` is an opaque Vulkan token; mutable fields are guarded by `Mutex`.
unsafe impl Send for GtDevice {}
// SAFETY: see above.
unsafe impl Sync for GtDevice {}

/// Per-command-buffer GPU timing query pools and recorded regions.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent per-command-buffer recording state flags"
)]
pub(crate) struct GtCmdBuf {
    g: Arc<GtDevice>,
    primary: bool,
    active: bool,
    in_rp: bool,
    rp_secondary: bool,
    submitted: bool,
    qp: [VkQueryPool; GT_MAX_POOLS],
    npools: usize,
    nq: u32,
    last_q: u32,
    want_q: u32,
    overflow: bool,
    rec: Vec<GtRecord>,
    rp_rec: usize,
    gfx: u64,
    cs: u64,
    cset: [u64; 8],
    first_gfx: u64,
    draws: u32,
}

// SAFETY: `VkQueryPool` handles are opaque Vulkan tokens only accessed under `CmdEntry::gt` mutex.
unsafe impl Send for GtCmdBuf {}

#[derive(Clone, Copy)]
struct GtPipeInfo {
    h: [u64; 4],
    bp: VkPipelineBindPoint,
}

static GT_ANY: LazyLock<RwLock<Option<Arc<GtDevice>>>> = LazyLock::new(|| RwLock::new(None));
static GT_DIR: LazyLock<Mutex<String>> = LazyLock::new(|| Mutex::new(String::new()));
static GT_MODULES: LazyLock<RwLock<HashMap<u64, u64>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static GT_PIPES: LazyLock<RwLock<HashMap<u64, GtPipeInfo>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static GT_MEM: LazyLock<RwLock<HashMap<u64, u64>>> = LazyLock::new(|| RwLock::new(HashMap::new()));
static GT_BUF: LazyLock<RwLock<HashMap<u64, u64>>> = LazyLock::new(|| RwLock::new(HashMap::new()));
type SetBindingsMap = HashMap<u64, Vec<(u32, u64)>>;
static GT_SETS: LazyLock<RwLock<SetBindingsMap>> = LazyLock::new(|| RwLock::new(HashMap::new()));
static GT_TEMPL_UPDATES: AtomicU64 = AtomicU64::new(0);

fn gt_for_device(device: VkDevice) -> Option<Arc<GtDevice>> {
    if let Some(d) = device_get(device)
        && let Some(ref g) = d.gt
    {
        return Some(Arc::clone(g));
    }
    GT_ANY
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn gt_for_queue(q: VkQueue) -> Option<Arc<GtDevice>> {
    if let Some(d) = queue_device(q)
        && let Some(ref g) = d.gt
    {
        return Some(Arc::clone(g));
    }
    GT_ANY
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn gt_for_cb(cb: VkCommandBuffer) -> Option<Arc<GtDevice>> {
    if let Some(e) = cmd_get(cb)
        && let Some(ref g) = e.dev.gt
    {
        return Some(Arc::clone(g));
    }
    GT_ANY
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn dump_spirv(h: u64, bytes: &[u8]) {
    let dir = GT_DIR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if dir.is_empty() {
        return;
    }
    let path = format!("{dir}/{h:016x}.spv");
    write_new_file_cloexec(&path, bytes);
}

unsafe fn stage_hash(s: &VkPipelineShaderStageCreateInfo) -> u64 {
    if !nd_is_null(s.module) {
        return GT_MODULES
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&nd_to_u64(s.module))
            .copied()
            .unwrap_or(0);
    }
    let mut cur = s.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
        let n = unsafe { &*cur.cast::<VkBaseInStructure>() };
        if n.sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO {
            // SAFETY: matched `VkShaderModuleCreateInfo`.
            let m = unsafe { &*cur.cast::<VkShaderModuleCreateInfo>() };
            if !m.pCode.is_null() && m.codeSize > 0 {
                // SAFETY: `m.pCode` has `m.codeSize` readable bytes.
                let bytes = unsafe { std::slice::from_raw_parts(m.pCode.cast::<u8>(), m.codeSize) };
                let h = fnv1a_64(bytes);
                dump_spirv(h, bytes);
                return h;
            }
        }
        cur = n.pNext.cast();
    }
    0
}

fn stage_slot(stage: VkShaderStageFlagBits) -> usize {
    match stage {
        VK_SHADER_STAGE_VERTEX_BIT => 0,
        VK_SHADER_STAGE_FRAGMENT_BIT => 1,
        VK_SHADER_STAGE_COMPUTE_BIT => 2,
        _ => 3,
    }
}

unsafe fn pipe_record(
    p: VkPipeline,
    bp: VkPipelineBindPoint,
    stages: &[VkPipelineShaderStageCreateInfo],
    p_next: *const c_void,
) {
    if nd_is_null(p) {
        return;
    }
    let mut gp = GtPipeInfo { h: [0; 4], bp };
    for st in stages {
        // SAFETY: `st` is valid.
        gp.h[stage_slot(st.stage)] = unsafe { stage_hash(st) };
    }
    let mut cur = p_next;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        if s.sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR {
            // SAFETY: matched `VkPipelineLibraryCreateInfoKHR`.
            let l = unsafe { &*cur.cast::<VkPipelineLibraryCreateInfoKHR>() };
            if l.libraryCount > 0 && !l.pLibraries.is_null() {
                // SAFETY: `pLibraries` has `libraryCount` entries.
                let libs = unsafe {
                    std::slice::from_raw_parts(l.pLibraries, usize_from_u32(l.libraryCount))
                };
                let map = GT_PIPES
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for &lib in libs {
                    if let Some(info) = map.get(&nd_to_u64(lib)) {
                        for k in 0..4 {
                            if gp.h[k] == 0 {
                                gp.h[k] = info.h[k];
                            }
                        }
                    }
                }
            }
        }
        cur = s.pNext.cast();
    }
    GT_PIPES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(nd_to_u64(p), gp);
}

fn pipe_label(p: u64) -> String {
    if p == 0 {
        return String::from("no-pipeline");
    }
    let info = GT_PIPES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&p)
        .copied();
    match info {
        None => format!("P{p:x} (unknown)"),
        Some(gp) if gp.bp == VK_PIPELINE_BIND_POINT_COMPUTE => {
            format!("P{p:x} cs={:016x}", gp.h[2])
        }
        Some(gp) => format!(
            "P{p:x} vs={:016x} fs={:016x}{}",
            gp.h[0],
            gp.h[1],
            if gp.h[3] != 0 { " +gs/ts" } else { "" }
        ),
    }
}

fn pick_dir() -> String {
    let dir = {
        #[cfg(target_os = "android")]
        {
            let cmdline = std::fs::read_to_string("/proc/self/cmdline").unwrap_or_default();
            let first = cmdline.split('\0').next().unwrap_or("");
            let pkg = first.split(':').next().unwrap_or("");
            if !pkg.is_empty() && !pkg.contains('/') {
                format!("/data/data/{pkg}/nvhal-gputime")
            } else {
                String::from("/data/local/tmp/nvhal-gputime")
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let env_dir = std::env::var("NVHAL_GPUTIME_DIR").unwrap_or_default();
            if env_dir.is_empty() {
                String::from("/tmp/nvhal-gputime")
            } else {
                env_dir
            }
        }
    };
    if let Ok(c_dir) = CString::new(dir.as_str())
        && let Err(e) = mkdir_if_missing(&c_dir)
    {
        log_err!(
            "gputime: cannot create {dir} ({}); SPIR-V dumps and the report file are disabled \
             (logcat only)",
            errno_desc(e)
        );
        return String::new();
    }
    dir
}

/// Initialise opt-in GPU timing on `d` if `debug.nvhal.gputime` / `NVHAL_GPUTIME` > 0.
pub(crate) fn device_init(d: &DeviceState) -> Option<Arc<GtDevice>> {
    let lvl_str = read_prop_or_env(c"debug.nvhal.gputime", "NVHAL_GPUTIME");
    let level: i32 = lvl_str.trim().parse().unwrap_or(0);
    if level <= 0 {
        return None;
    }
    let win_str = read_prop_or_env(c"debug.nvhal.gputime.window", "NVHAL_GPUTIME_WINDOW");
    let ws: f64 = win_str.trim().parse().unwrap_or(3.0);
    let clamped_ws = if ws > 0.2 { ws } else { 3.0 };
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped_ws is positive finite seconds converted to nanoseconds"
    )]
    let window_ns = (clamped_ws * 1e9) as u64;

    // SAFETY: plain C struct safe to zero-initialise.
    let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
    if let Some(gpdp) = d.inst.GetPhysicalDeviceProperties {
        // SAFETY: `d.physical_device` is valid.
        unsafe { gpdp(d.physical_device, &raw mut props) };
    }
    let gdpa = d.GetDeviceProcAddr?;
    macro_rules! fetch {
        ($sym:literal) => {{
            // SAFETY: `gdpa` is valid for `d.handle`; `$sym` is NUL-terminated.
            let raw = unsafe { gdpa(d.handle, $sym.as_ptr()) };
            // SAFETY: `$sym` matches the target `PFN_vk*` signature per Vulkan spec.
            unsafe { cast_pfn(raw) }
        }};
    }
    let cqp: PFN_vkCreateQueryPool = fetch!(c"vkCreateQueryPool");
    let dqp: PFN_vkDestroyQueryPool = fetch!(c"vkDestroyQueryPool");
    let gqpr: PFN_vkGetQueryPoolResults = fetch!(c"vkGetQueryPoolResults");
    let reset_qp: PFN_vkCmdResetQueryPool = fetch!(c"vkCmdResetQueryPool");
    let cwts: PFN_vkCmdWriteTimestamp = fetch!(c"vkCmdWriteTimestamp");

    if cqp.is_none()
        || dqp.is_none()
        || gqpr.is_none()
        || reset_qp.is_none()
        || cwts.is_none()
        || props.limits.timestampComputeAndGraphics == 0
    {
        log_err!("gputime: the ICD lacks timestamp queries on all queues; GPU timing stays off");
        return None;
    }

    let dir = {
        let mut guard = GT_DIR
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_empty() {
            *guard = pick_dir();
        }
        guard.clone()
    };

    let period = f64::from(props.limits.timestampPeriod);
    let g = Arc::new(GtDevice {
        dev_handle: d.handle,
        level,
        period,
        next: Mutex::new(GtNext::default()),
        CreateQueryPool: cqp,
        DestroyQueryPool: dqp,
        GetQueryPoolResults: gqpr,
        CmdResetQueryPool: reset_qp,
        CmdWriteTimestamp: cwts,
        window: Mutex::new(GtWindow::new(window_ns)),
        dir: dir.clone(),
    });
    {
        let mut any = GT_ANY
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if any.is_none() {
            *any = Some(Arc::clone(&g));
        }
    }
    log_warn!(
        "gputime: GPU timing ON (level {level}, {clamped_ws:.1} s windows, timestampPeriod \
         {period:.3} ns); report and SPIR-V in {}",
        if dir.is_empty() {
            "(logcat only)"
        } else {
            &dir
        }
    );
    Some(g)
}

/// Tear down GPU timing references for `d` on `vkDestroyDevice`.
pub(crate) fn device_teardown(d: &DeviceState) {
    let Some(ref g) = d.gt else {
        return;
    };
    let mut any = GT_ANY
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if any.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, g)) {
        *any = None;
    }
}

/// Count one presented frame in the GPU-timing window.
pub(crate) fn frame(g: &GtDevice) {
    let now = monotonic_now_ns();
    g.window
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .note_frame(now);
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "diagnostic timing report formats tick/nanosecond counts as floating-point milliseconds"
)]
fn u64_f64(v: u64) -> f64 {
    v as f64
}

fn emit_report(g: &GtDevice, snap: &GtWindowSnapshot) {
    let wall_ms = u64_f64(snap.wall_ns) / 1e6;
    let fr = if snap.frames > 0 {
        u64_f64(snap.frames)
    } else {
        1.0
    };
    let busy_ms = u64_f64(snap.busy_ticks) * g.period / 1e6;
    let span_ms = u64_f64(snap.span_ticks) * g.period / 1e6;
    let top_ms = u64_f64(snap.top_ticks) * g.period / 1e6;
    let draw_ms = u64_f64(snap.draw_ticks) * g.period / 1e6;
    let templ = GT_TEMPL_UPDATES.load(Ordering::Relaxed);

    let mut file = if g.dir.is_empty() {
        None
    } else {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{}/gputime.txt", g.dir))
            .ok()
    };

    let mut emit_line = |line: String| {
        log_info!("gputime: {line}");
        if let Some(ref mut f) = file {
            drop(writeln!(f, "{line}"));
        }
    };

    let fps = if wall_ms > 0.0 {
        u64_f64(snap.frames) * 1000.0 / wall_ms
    } else {
        0.0
    };
    emit_line(format!(
        "=== window {wall_ms:.0} ms, {} frames ({fps:.1} fps), {:.1} submits/frame, {:.1} \
         cmdbufs/frame; GPU per frame: busy {:.3} ms (span {span_ms:.1} ms/window), timed regions \
         {:.3} ms, draws(level 2) {:.3} ms; dropped {} overflow {} templ-updates {templ}",
        snap.frames,
        u64_f64(snap.submits) / fr,
        u64_f64(snap.cbs) / fr,
        busy_ms / fr,
        top_ms / fr,
        draw_ms / fr,
        snap.dropped,
        snap.overflows
    ));

    for s in snap.stats.iter().take(GT_TOP_N) {
        let pl = pipe_label(s.pipe);
        let ms = u64_f64(s.ticks) * g.period / 1e6;
        let det = match s.kind {
            GtKind::RenderPass => format!(
                "rp={:x} {}x{} att={} draws/inst={:.1} first: {pl}",
                s.rp,
                s.w,
                s.h,
                s.op,
                u64_f64(s.draws) / u64_f64(s.count.max(1))
            ),
            GtKind::Dispatch => {
                if s.ssbo_sys > 0 {
                    format!(
                        "groups(max-time inst) {}x{}x{} ssbo {}, NOT device-local {} (type {}) \
                         {pl}",
                        s.w, s.h, s.z, s.ssbo_n, s.ssbo_sys, s.ssbo_type
                    )
                } else {
                    format!(
                        "groups(max-time inst) {}x{}x{} ssbo {} {pl}",
                        s.w, s.h, s.z, s.ssbo_n
                    )
                }
            }
            GtKind::Transfer => {
                String::from(GtXferOp::from_u8(s.op).map_or("xfer", GtXferOp::name))
            }
            GtKind::ExecuteCommands => String::from("vkCmdExecuteCommands"),
            GtKind::Draw | GtKind::ClearAttachments => pl,
        };
        emit_line(format!(
            "{:<8} {:8.3} ms/frame {:7.1}/frame avg {:8.1} us max {:8.1} us  {det}",
            s.kind.name(),
            ms / fr,
            u64_f64(s.count) / fr,
            ms * 1000.0 / u64_f64(s.count.max(1)),
            u64_f64(s.max_ticks) * g.period / 1e3
        ));
    }
}

fn harvest(c: &mut GtCmdBuf) {
    let nq = c.nq;
    let sub = c.submitted;
    let recs = std::mem::take(&mut c.rec);
    c.nq = 0;
    c.submitted = false;
    if !sub || nq == 0 || recs.is_empty() {
        return;
    }
    let Some(get_results) = c.g.GetQueryPoolResults else {
        return;
    };
    let nq_usize = usize_from_u32(nq);
    let mut query_vals = vec![0u64; nq_usize * 2];
    let qp_sz = usize_from_u32(GT_QP_SIZE);
    for p in 0..c.npools {
        let base = p * qp_sz;
        if base >= nq_usize {
            break;
        }
        let cnt = (nq_usize - base).min(qp_sz);
        let cnt_u32 = u32::try_from(cnt).unwrap_or(GT_QP_SIZE);
        let dst_slice = &mut query_vals[base * 2..(base + cnt) * 2];
        // SAFETY: `dst_slice` holds `cnt * 16` writable bytes for 64-bit value+availability pairs.
        let r = unsafe {
            get_results(
                c.g.dev_handle,
                c.qp[p],
                0,
                cnt_u32,
                cnt * 16,
                dst_slice.as_mut_ptr().cast(),
                16,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
            )
        };
        if r != VK_SUCCESS && r != VK_NOT_READY {
            for i in 0..cnt {
                dst_slice[i * 2 + 1] = 0;
            }
        }
    }

    let is_avail = |q: u32| -> bool {
        q != GT_NOQ && usize_from_u32(q) < nq_usize && query_vals[usize_from_u32(q) * 2 + 1] != 0
    };
    let ts_val = |q: u32| -> u64 { query_vals[usize_from_u32(q) * 2] };

    let mut lo = u64::MAX;
    let mut hi = 0u64;
    for q in 0..nq {
        if is_avail(q) {
            let v = ts_val(q);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mut folded = Vec::with_capacity(recs.len());
    for rec in recs {
        if is_avail(rec.qs) && is_avail(rec.qe) {
            let t0 = ts_val(rec.qs);
            let t1 = ts_val(rec.qe);
            if t1 >= t0 {
                folded.push((rec, t1 - t0));
            }
        }
    }
    let span = (hi > lo).then_some((lo, hi));
    let now = monotonic_now_ns();
    let snap =
        c.g.window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fold_cb(now, &folded, span);
    if let Some(s) = snap {
        emit_report(&c.g, &s);
    }
}

/// Harvest and destroy query pools of a freed command buffer.
pub(crate) fn gt_cb_free(mut c: GtCmdBuf) {
    harvest(&mut c);
    if let Some(destroy_qp) = c.g.DestroyQueryPool {
        for i in 0..c.npools {
            if !nd_is_null(c.qp[i]) {
                // SAFETY: destroying query pool owned by `c`.
                unsafe { destroy_qp(c.g.dev_handle, c.qp[i], std::ptr::null()) };
            }
        }
    }
}

// ---- Storage-buffer memory placement tracking ----

fn ssbo_census(c: &GtCmdBuf, r: &mut GtRecord) {
    let sets = GT_SETS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let bufs = GT_BUF
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &cs in &c.cset {
        if cs == 0 {
            continue;
        }
        let Some(entries) = sets.get(&cs) else {
            continue;
        };
        for &(_, buf_key) in entries {
            r.ssbo_n = r.ssbo_n.saturating_add(1);
            if let Some(&v) = bufs.get(&buf_key) {
                let flags = u32::try_from((v >> 8) & 0xffff_ffff).unwrap_or(0);
                if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0 {
                    if r.ssbo_sys == 0 {
                        r.ssbo_type = u8::try_from((v & 0xff).saturating_sub(1)).unwrap_or(0);
                    }
                    r.ssbo_sys = r.ssbo_sys.saturating_add(1);
                }
            }
        }
    }
}

fn write_ts(c: &mut GtCmdBuf, cb: VkCommandBuffer) -> u32 {
    if !c.active {
        return GT_NOQ;
    }
    let cap = u32::try_from(c.npools)
        .unwrap_or(0)
        .saturating_mul(GT_QP_SIZE);
    if c.nq >= cap {
        c.overflow = true;
        return GT_NOQ;
    }
    let i = c.nq;
    c.nq += 1;
    if let Some(f) = c.g.CmdWriteTimestamp {
        let pool_idx = usize_from_u32(i / GT_QP_SIZE);
        // SAFETY: `c.qp[pool_idx]` is a live timestamp query pool and `i % GT_QP_SIZE < GT_QP_SIZE`.
        unsafe {
            f(
                cb,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                c.qp[pool_idx],
                i % GT_QP_SIZE,
            );
        }
    }
    c.last_q = i;
    i
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors GtRecord fields directly for lightweight region recording"
)]
fn record_region(
    c: &mut GtCmdBuf,
    cb: VkCommandBuffer,
    kind: GtKind,
    op: u8,
    pipe: u64,
    w: u32,
    h: u32,
    z: u32,
) {
    if !c.active || c.in_rp {
        return;
    }
    let qs = c.last_q;
    let qe = write_ts(c, cb);
    if qe == GT_NOQ {
        return;
    }
    let mut rec = GtRecord {
        qs,
        qe,
        kind,
        op,
        w,
        h,
        z,
        draws: 0,
        pipe,
        rp: 0,
        ssbo_n: 0,
        ssbo_sys: 0,
        ssbo_type: 0,
    };
    if kind == GtKind::Dispatch {
        ssbo_census(c, &mut rec);
    }
    c.rec.push(rec);
}

fn after_draw(cb: VkCommandBuffer, kind: GtKind) {
    let Some(e) = cmd_get(cb) else {
        return;
    };
    let mut guard =
        e.gt.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref mut c) = *guard else {
        return;
    };
    if !c.primary {
        if c.first_gfx == 0 {
            c.first_gfx = c.gfx;
        }
        c.draws = c.draws.saturating_add(1);
        return;
    }
    if !c.in_rp {
        return;
    }
    let rp_idx = c.rp_rec;
    if let Some(rp) = c.rec.get_mut(rp_idx) {
        rp.draws = rp.draws.saturating_add(1);
        if rp.pipe == 0 && kind == GtKind::Draw {
            rp.pipe = c.gfx;
        }
    }
    if c.g.level < 2 || c.rp_secondary {
        return;
    }
    let qs = c.last_q;
    let qe = write_ts(c, cb);
    if qe == GT_NOQ {
        return;
    }
    c.rec.push(GtRecord {
        qs,
        qe,
        kind,
        op: 0,
        w: 0,
        h: 0,
        z: 0,
        draws: 0,
        pipe: if kind == GtKind::Draw { c.gfx } else { 0 },
        rp: 0,
        ssbo_n: 0,
        ssbo_sys: 0,
        ssbo_type: 0,
    });
}

fn rp_pre(cb: VkCommandBuffer) -> u32 {
    let Some(e) = cmd_get(cb) else {
        return GT_NOQ;
    };
    let mut guard =
        e.gt.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref mut c) = *guard else {
        return GT_NOQ;
    };
    if !c.active || c.in_rp {
        return GT_NOQ;
    }
    write_ts(c, cb)
}

fn rp_begin(cb: VkCommandBuffer, qs: u32, rp: u64, area: VkRect2D, natt: u32, secondary: bool) {
    if qs == GT_NOQ {
        return;
    }
    let Some(e) = cmd_get(cb) else {
        return;
    };
    let mut guard =
        e.gt.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref mut c) = *guard else {
        return;
    };
    if !c.active {
        return;
    }
    c.rec.push(GtRecord {
        qs,
        qe: GT_NOQ,
        kind: GtKind::RenderPass,
        op: u8::try_from(natt.min(255)).unwrap_or(255),
        w: area.extent.width,
        h: area.extent.height,
        z: 0,
        draws: 0,
        pipe: 0,
        rp,
        ssbo_n: 0,
        ssbo_sys: 0,
        ssbo_type: 0,
    });
    c.rp_rec = c.rec.len() - 1;
    c.in_rp = true;
    c.rp_secondary = secondary;
}

fn rp_end(cb: VkCommandBuffer) {
    let Some(e) = cmd_get(cb) else {
        return;
    };
    let mut guard =
        e.gt.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref mut c) = *guard else {
        return;
    };
    if !c.active || !c.in_rp {
        return;
    }
    c.in_rp = false;
    let qe = write_ts(c, cb);
    let idx = c.rp_rec;
    if let Some(r) = c.rec.get_mut(idx) {
        r.qe = qe;
    }
}

// ---- Wrapped entry points ----

unsafe extern "C" fn gt_allocate_command_buffers(
    device: VkDevice,
    ai: *const VkCommandBufferAllocateInfo,
    out: *mut VkCommandBuffer,
) -> VkResult {
    guard_vk("gt_AllocateCommandBuffers", || {
        let Some(g) = gt_for_device(device) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .AllocateCommandBuffers;
        let Some(f) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkAllocateCommandBuffers`.
        let r = unsafe { f(device, ai, out) };
        if r != VK_SUCCESS || ai.is_null() || out.is_null() {
            return r;
        }
        // SAFETY: caller guarantees `ai` is valid and ICD filled `out`.
        let ai_ref = unsafe { &*ai };
        let count = usize_from_u32(ai_ref.commandBufferCount);
        // SAFETY: `out` has `count` handles.
        let cbs = unsafe { std::slice::from_raw_parts(out, count) };
        let primary = ai_ref.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        for &cb in cbs {
            if let Some(e) = cmd_get(cb) {
                let old =
                    e.gt.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .replace(GtCmdBuf {
                            g: Arc::clone(&g),
                            primary,
                            active: false,
                            in_rp: false,
                            rp_secondary: false,
                            submitted: false,
                            qp: [nd_null(); GT_MAX_POOLS],
                            npools: 0,
                            nq: 0,
                            last_q: GT_NOQ,
                            want_q: GT_QP_SIZE,
                            overflow: false,
                            rec: Vec::new(),
                            rp_rec: 0,
                            gfx: 0,
                            cs: 0,
                            cset: [0; 8],
                            first_gfx: 0,
                            draws: 0,
                        });
                if let Some(prev) = old {
                    gt_cb_free(prev);
                }
            }
        }
        r
    })
}

unsafe extern "C" fn gt_begin_command_buffer(
    cb: VkCommandBuffer,
    bi: *const VkCommandBufferBeginInfo,
) -> VkResult {
    guard_vk("gt_BeginCommandBuffer", || {
        let Some(g) = gt_for_cb(cb) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let entry = cmd_get(cb);
        if let Some(ref e) = entry
            && let Some(ref mut c) = *e
                .gt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            harvest(c);
        }
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .BeginCommandBuffer;
        let Some(f) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkBeginCommandBuffer`.
        let r = unsafe { f(cb, bi) };
        if r != VK_SUCCESS {
            return r;
        }
        if let Some(ref e) = entry
            && let Some(ref mut c) = *e
                .gt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            c.in_rp = false;
            c.rp_secondary = false;
            c.overflow = false;
            c.gfx = 0;
            c.cs = 0;
            c.first_gfx = 0;
            c.cset = [0; 8];
            c.draws = 0;
            c.last_q = GT_NOQ;
            c.active = c.primary;
            if c.active {
                let want = usize_from_u32(c.want_q.div_ceil(GT_QP_SIZE)).min(GT_MAX_POOLS);
                if let Some(cqp) = c.g.CreateQueryPool {
                    while c.npools < want {
                        let qi = VkQueryPoolCreateInfo {
                            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                            pNext: std::ptr::null(),
                            flags: 0,
                            queryType: VK_QUERY_TYPE_TIMESTAMP,
                            queryCount: GT_QP_SIZE,
                            pipelineStatistics: 0,
                        };
                        let mut qp: VkQueryPool = nd_null();
                        // SAFETY: creating timestamp query pool.
                        if unsafe {
                            cqp(c.g.dev_handle, &raw const qi, std::ptr::null(), &raw mut qp)
                        } != VK_SUCCESS
                        {
                            break;
                        }
                        c.qp[c.npools] = qp;
                        c.npools += 1;
                    }
                }
                if c.npools == 0 {
                    c.active = false;
                } else {
                    if let Some(reset_fn) = c.g.CmdResetQueryPool {
                        for i in 0..c.npools {
                            // SAFETY: resetting query pool at start of primary cb recording.
                            unsafe { reset_fn(cb, c.qp[i], 0, GT_QP_SIZE) };
                        }
                    }
                    let _: u32 = write_ts(c, cb);
                }
            }
        }
        r
    })
}

unsafe extern "C" fn gt_end_command_buffer(cb: VkCommandBuffer) -> VkResult {
    guard_vk("gt_EndCommandBuffer", || {
        let Some(g) = gt_for_cb(cb) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if let Some(e) = cmd_get(cb)
            && let Some(ref mut c) = *e
                .gt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            && c.active
        {
            if c.overflow {
                c.want_q = u32::try_from(c.npools)
                    .unwrap_or(1)
                    .saturating_mul(GT_QP_SIZE)
                    .saturating_mul(2);
                g.window
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .note_overflow();
            } else if c.nq.saturating_add(64) > c.want_q {
                c.want_q = c.nq.saturating_add(64);
            }
        }
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .EndCommandBuffer;
        let Some(f) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkEndCommandBuffer`.
        unsafe { f(cb) }
    })
}

fn mark_submitted(cb: VkCommandBuffer) {
    if let Some(e) = cmd_get(cb)
        && let Some(ref mut c) = *e
            .gt
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        c.submitted = true;
    }
}

unsafe extern "C" fn gt_queue_submit(
    queue: VkQueue,
    count: u32,
    submits_ptr: *const VkSubmitInfo,
    fence: VkFence,
) -> VkResult {
    guard_vk("gt_QueueSubmit", || {
        let Some(g) = gt_for_queue(queue) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if count > 0 && !submits_ptr.is_null() {
            // SAFETY: `submits_ptr` has `count` entries.
            let submits = unsafe { std::slice::from_raw_parts(submits_ptr, usize_from_u32(count)) };
            for si in submits {
                if si.commandBufferCount > 0 && !si.pCommandBuffers.is_null() {
                    // SAFETY: `pCommandBuffers` has `commandBufferCount` entries.
                    let cbs = unsafe {
                        std::slice::from_raw_parts(
                            si.pCommandBuffers,
                            usize_from_u32(si.commandBufferCount),
                        )
                    };
                    for &cb in cbs {
                        mark_submitted(cb);
                    }
                }
            }
        }
        g.window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .note_submit();
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .QueueSubmit;
        let Some(func) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkQueueSubmit`.
        unsafe { func(queue, count, submits_ptr, fence) }
    })
}

unsafe fn submit2_impl(
    queue: VkQueue,
    count: u32,
    submits_ptr: *const VkSubmitInfo2,
    fence: VkFence,
    khr: bool,
) -> VkResult {
    let Some(g) = gt_for_queue(queue) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if count > 0 && !submits_ptr.is_null() {
        // SAFETY: `submits_ptr` has `count` entries.
        let submits = unsafe { std::slice::from_raw_parts(submits_ptr, usize_from_u32(count)) };
        for si in submits {
            if si.commandBufferInfoCount > 0 && !si.pCommandBufferInfos.is_null() {
                // SAFETY: `pCommandBufferInfos` has `commandBufferInfoCount` entries.
                let infos = unsafe {
                    std::slice::from_raw_parts(
                        si.pCommandBufferInfos,
                        usize_from_u32(si.commandBufferInfoCount),
                    )
                };
                for ci in infos {
                    mark_submitted(ci.commandBuffer);
                }
            }
        }
    }
    g.window
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .note_submit();
    let next = {
        let guard = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if khr {
            guard.QueueSubmit2KHR
        } else {
            guard.QueueSubmit2
        }
    };
    let Some(func) = next else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: chaining to wrapped `vkQueueSubmit2[KHR]`.
    unsafe { func(queue, count, submits_ptr, fence) }
}

unsafe extern "C" fn gt_queue_submit2(
    q: VkQueue,
    n: u32,
    s: *const VkSubmitInfo2,
    f: VkFence,
) -> VkResult {
    guard_vk("gt_QueueSubmit2", || {
        // SAFETY: caller passes a valid `VkSubmitInfo2` array of length `n`.
        unsafe { submit2_impl(q, n, s, f, false) }
    })
}

unsafe extern "C" fn gt_queue_submit2_khr(
    q: VkQueue,
    n: u32,
    s: *const VkSubmitInfo2,
    f: VkFence,
) -> VkResult {
    guard_vk("gt_QueueSubmit2KHR", || {
        // SAFETY: caller passes a valid `VkSubmitInfo2` array of length `n`.
        unsafe { submit2_impl(q, n, s, f, true) }
    })
}

unsafe extern "C" fn gt_cmd_bind_pipeline(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    p: VkPipeline,
) {
    guard_void("gt_CmdBindPipeline", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdBindPipeline;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdBindPipeline`.
            unsafe { f(cb, bp, p) };
        }
        if let Some(e) = cmd_get(cb)
            && let Some(ref mut c) = *e
                .gt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            if bp == VK_PIPELINE_BIND_POINT_GRAPHICS {
                c.gfx = nd_to_u64(p);
            } else if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
                c.cs = nd_to_u64(p);
            }
        }
    });
}

unsafe extern "C" fn gt_cmd_bind_descriptor_sets(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    l: VkPipelineLayout,
    first: u32,
    n: u32,
    sets: *const VkDescriptorSet,
    ndyn: u32,
    dyn_off: *const u32,
) {
    guard_void("gt_CmdBindDescriptorSets", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdBindDescriptorSets;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdBindDescriptorSets`.
            unsafe { f(cb, bp, l, first, n, sets, ndyn, dyn_off) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE
            && n > 0
            && !sets.is_null()
            && let Some(e) = cmd_get(cb)
            && let Some(ref mut c) = *e
                .gt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            // SAFETY: `sets` has `n` entries.
            let sl = unsafe { std::slice::from_raw_parts(sets, usize_from_u32(n)) };
            for (i, &s) in sl.iter().enumerate() {
                let idx = usize_from_u32(first) + i;
                if idx >= c.cset.len() {
                    break;
                }
                c.cset[idx] = nd_to_u64(s);
            }
        }
    });
}

unsafe extern "C" fn gt_cmd_begin_render_pass(
    cb: VkCommandBuffer,
    bi: *const VkRenderPassBeginInfo,
    sc: VkSubpassContents,
) {
    guard_void("gt_CmdBeginRenderPass", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let qs = rp_pre(cb);
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdBeginRenderPass;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdBeginRenderPass`.
            unsafe { f(cb, bi, sc) };
        }
        if !bi.is_null() {
            // SAFETY: `bi` is valid.
            let b = unsafe { &*bi };
            rp_begin(
                cb,
                qs,
                nd_to_u64(b.renderPass),
                b.renderArea,
                0,
                sc != VK_SUBPASS_CONTENTS_INLINE,
            );
        }
    });
}

unsafe fn begin_rp2_impl(
    cb: VkCommandBuffer,
    bi: *const VkRenderPassBeginInfo,
    si: *const VkSubpassBeginInfo,
    khr: bool,
) {
    let Some(g) = gt_for_cb(cb) else {
        return;
    };
    let qs = rp_pre(cb);
    let next = {
        let guard = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if khr {
            guard.CmdBeginRenderPass2KHR
        } else {
            guard.CmdBeginRenderPass2
        }
    };
    if let Some(f) = next {
        // SAFETY: chaining to wrapped `vkCmdBeginRenderPass2[KHR]`.
        unsafe { f(cb, bi, si) };
    }
    if !bi.is_null() && !si.is_null() {
        // SAFETY: `bi` and `si` are valid.
        let b = unsafe { &*bi };
        // SAFETY: `si` is valid.
        let s = unsafe { &*si };
        rp_begin(
            cb,
            qs,
            nd_to_u64(b.renderPass),
            b.renderArea,
            0,
            s.contents != VK_SUBPASS_CONTENTS_INLINE,
        );
    }
}

unsafe extern "C" fn gt_cmd_begin_render_pass2(
    cb: VkCommandBuffer,
    bi: *const VkRenderPassBeginInfo,
    si: *const VkSubpassBeginInfo,
) {
    guard_void("gt_CmdBeginRenderPass2", || {
        // SAFETY: caller passes valid render-pass begin and subpass info pointers.
        unsafe { begin_rp2_impl(cb, bi, si, false) };
    });
}

unsafe extern "C" fn gt_cmd_begin_render_pass2_khr(
    cb: VkCommandBuffer,
    bi: *const VkRenderPassBeginInfo,
    si: *const VkSubpassBeginInfo,
) {
    guard_void("gt_CmdBeginRenderPass2KHR", || {
        // SAFETY: caller passes valid render-pass begin and subpass info pointers.
        unsafe { begin_rp2_impl(cb, bi, si, true) };
    });
}

unsafe extern "C" fn gt_cmd_end_render_pass(cb: VkCommandBuffer) {
    guard_void("gt_CmdEndRenderPass", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdEndRenderPass;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdEndRenderPass`.
            unsafe { f(cb) };
        }
        rp_end(cb);
    });
}

unsafe extern "C" fn gt_cmd_end_render_pass2(cb: VkCommandBuffer, ei: *const VkSubpassEndInfo) {
    guard_void("gt_CmdEndRenderPass2", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdEndRenderPass2;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdEndRenderPass2`.
            unsafe { f(cb, ei) };
        }
        rp_end(cb);
    });
}

unsafe extern "C" fn gt_cmd_end_render_pass2_khr(cb: VkCommandBuffer, ei: *const VkSubpassEndInfo) {
    guard_void("gt_CmdEndRenderPass2KHR", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdEndRenderPass2KHR;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdEndRenderPass2KHR`.
            unsafe { f(cb, ei) };
        }
        rp_end(cb);
    });
}

unsafe fn begin_rendering_impl(cb: VkCommandBuffer, ri: *const VkRenderingInfo, khr: bool) {
    let Some(g) = gt_for_cb(cb) else {
        return;
    };
    let qs = rp_pre(cb);
    let next = {
        let guard = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if khr {
            guard.CmdBeginRenderingKHR
        } else {
            guard.CmdBeginRendering
        }
    };
    if let Some(f) = next {
        // SAFETY: chaining to wrapped `vkCmdBeginRendering[KHR]`.
        unsafe { f(cb, ri) };
    }
    if !ri.is_null() {
        // SAFETY: `ri` is valid.
        let r = unsafe { &*ri };
        let natt = r
            .colorAttachmentCount
            .saturating_add(u32::from(!r.pDepthAttachment.is_null()));
        rp_begin(
            cb,
            qs,
            0,
            r.renderArea,
            natt,
            (r.flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) != 0,
        );
    }
}

unsafe extern "C" fn gt_cmd_begin_rendering(cb: VkCommandBuffer, ri: *const VkRenderingInfo) {
    guard_void("gt_CmdBeginRendering", || {
        // SAFETY: caller passes a valid `VkRenderingInfo` pointer.
        unsafe { begin_rendering_impl(cb, ri, false) };
    });
}

unsafe extern "C" fn gt_cmd_begin_rendering_khr(cb: VkCommandBuffer, ri: *const VkRenderingInfo) {
    guard_void("gt_CmdBeginRenderingKHR", || {
        // SAFETY: caller passes a valid `VkRenderingInfo` pointer.
        unsafe { begin_rendering_impl(cb, ri, true) };
    });
}

unsafe extern "C" fn gt_cmd_end_rendering(cb: VkCommandBuffer) {
    guard_void("gt_CmdEndRendering", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdEndRendering;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdEndRendering`.
            unsafe { f(cb) };
        }
        rp_end(cb);
    });
}

unsafe extern "C" fn gt_cmd_end_rendering_khr(cb: VkCommandBuffer) {
    guard_void("gt_CmdEndRenderingKHR", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdEndRenderingKHR;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdEndRenderingKHR`.
            unsafe { f(cb) };
        }
        rp_end(cb);
    });
}

macro_rules! gt_draw_fn {
    ($fn_name:ident, $field:ident, $kind:expr, ($($p:ident : $t:ty),*)) => {
        unsafe extern "C" fn $fn_name(cb: VkCommandBuffer, $($p: $t),*) {
            guard_void(stringify!($fn_name), || {
                let Some(g) = gt_for_cb(cb) else { return; };
                let next = g
                    .next
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .$field;
                if let Some(f) = next {
                    // SAFETY: chaining to wrapped draw/clear command.
                    unsafe { f(cb, $($p),*) };
                }
                after_draw(cb, $kind);
            });
        }
    };
}

gt_draw_fn!(gt_cmd_draw, CmdDraw, GtKind::Draw, (a: u32, b: u32, x: u32, y: u32));
gt_draw_fn!(gt_cmd_draw_indexed, CmdDrawIndexed, GtKind::Draw, (a: u32, b: u32, x: u32, o: i32, y: u32));
gt_draw_fn!(gt_cmd_draw_indirect, CmdDrawIndirect, GtKind::Draw, (bf: VkBuffer, o: VkDeviceSize, n: u32, s: u32));
gt_draw_fn!(gt_cmd_draw_indexed_indirect, CmdDrawIndexedIndirect, GtKind::Draw, (bf: VkBuffer, o: VkDeviceSize, n: u32, s: u32));
gt_draw_fn!(gt_cmd_draw_indirect_count, CmdDrawIndirectCount, GtKind::Draw, (bf: VkBuffer, o: VkDeviceSize, cbf: VkBuffer, co: VkDeviceSize, m: u32, s: u32));
gt_draw_fn!(gt_cmd_draw_indirect_count_khr, CmdDrawIndirectCountKHR, GtKind::Draw, (bf: VkBuffer, o: VkDeviceSize, cbf: VkBuffer, co: VkDeviceSize, m: u32, s: u32));
gt_draw_fn!(gt_cmd_draw_indexed_indirect_count, CmdDrawIndexedIndirectCount, GtKind::Draw, (bf: VkBuffer, o: VkDeviceSize, cbf: VkBuffer, co: VkDeviceSize, m: u32, s: u32));
gt_draw_fn!(gt_cmd_draw_indexed_indirect_count_khr, CmdDrawIndexedIndirectCountKHR, GtKind::Draw, (bf: VkBuffer, o: VkDeviceSize, cbf: VkBuffer, co: VkDeviceSize, m: u32, s: u32));
gt_draw_fn!(gt_cmd_draw_multi_ext, CmdDrawMultiEXT, GtKind::Draw, (n: u32, i: *const VkMultiDrawInfoEXT, ic: u32, fi: u32, st: u32));
gt_draw_fn!(gt_cmd_draw_multi_indexed_ext, CmdDrawMultiIndexedEXT, GtKind::Draw, (n: u32, i: *const VkMultiDrawIndexedInfoEXT, ic: u32, fi: u32, st: u32, vo: *const i32));
gt_draw_fn!(gt_cmd_clear_attachments, CmdClearAttachments, GtKind::ClearAttachments, (n: u32, a: *const VkClearAttachment, rn: u32, r: *const VkClearRect));

fn after_dispatch(cb: VkCommandBuffer, x: u32, y: u32, z: u32) {
    if let Some(e) = cmd_get(cb)
        && let Some(ref mut c) = *e
            .gt
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        let pipe = c.cs;
        record_region(c, cb, GtKind::Dispatch, 0, pipe, x, y, z);
    }
}

unsafe extern "C" fn gt_cmd_dispatch(cb: VkCommandBuffer, x: u32, y: u32, z: u32) {
    guard_void("gt_CmdDispatch", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdDispatch;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdDispatch`.
            unsafe { f(cb, x, y, z) };
        }
        after_dispatch(cb, x, y, z);
    });
}

unsafe extern "C" fn gt_cmd_dispatch_base(
    cb: VkCommandBuffer,
    bx: u32,
    by: u32,
    bz: u32,
    x: u32,
    y: u32,
    z: u32,
) {
    guard_void("gt_CmdDispatchBase", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdDispatchBase;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdDispatchBase`.
            unsafe { f(cb, bx, by, bz, x, y, z) };
        }
        after_dispatch(cb, x, y, z);
    });
}

unsafe extern "C" fn gt_cmd_dispatch_base_khr(
    cb: VkCommandBuffer,
    bx: u32,
    by: u32,
    bz: u32,
    x: u32,
    y: u32,
    z: u32,
) {
    guard_void("gt_CmdDispatchBaseKHR", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdDispatchBaseKHR;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdDispatchBaseKHR`.
            unsafe { f(cb, bx, by, bz, x, y, z) };
        }
        after_dispatch(cb, x, y, z);
    });
}

unsafe extern "C" fn gt_cmd_dispatch_indirect(cb: VkCommandBuffer, b: VkBuffer, o: VkDeviceSize) {
    guard_void("gt_CmdDispatchIndirect", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdDispatchIndirect;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdDispatchIndirect`.
            unsafe { f(cb, b, o) };
        }
        after_dispatch(cb, 0, 0, 0);
    });
}

fn after_xfer(cb: VkCommandBuffer, op: GtXferOp) {
    if let Some(e) = cmd_get(cb)
        && let Some(ref mut c) = *e
            .gt
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        record_region(c, cb, GtKind::Transfer, op.as_u8(), 0, 0, 0, 0);
    }
}

macro_rules! gt_xfer_fn {
    ($fn_name:ident, $field:ident, $op:expr, ($($p:ident : $t:ty),*)) => {
        unsafe extern "C" fn $fn_name(cb: VkCommandBuffer, $($p: $t),*) {
            guard_void(stringify!($fn_name), || {
                let Some(g) = gt_for_cb(cb) else { return; };
                let next = g
                    .next
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .$field;
                if let Some(f) = next {
                    // SAFETY: chaining to wrapped transfer command.
                    unsafe { f(cb, $($p),*) };
                }
                after_xfer(cb, $op);
            });
        }
    };
}

gt_xfer_fn!(gt_cmd_copy_buffer, CmdCopyBuffer, GtXferOp::CopyBuffer, (s: VkBuffer, d: VkBuffer, n: u32, r: *const VkBufferCopy));
gt_xfer_fn!(gt_cmd_copy_image, CmdCopyImage, GtXferOp::CopyImage, (s: VkImage, sl: VkImageLayout, d: VkImage, dl: VkImageLayout, n: u32, r: *const VkImageCopy));
gt_xfer_fn!(gt_cmd_copy_buffer_to_image, CmdCopyBufferToImage, GtXferOp::CopyBufferToImage, (s: VkBuffer, d: VkImage, dl: VkImageLayout, n: u32, r: *const VkBufferImageCopy));
gt_xfer_fn!(gt_cmd_copy_image_to_buffer, CmdCopyImageToBuffer, GtXferOp::CopyImageToBuffer, (s: VkImage, sl: VkImageLayout, d: VkBuffer, n: u32, r: *const VkBufferImageCopy));
gt_xfer_fn!(gt_cmd_blit_image, CmdBlitImage, GtXferOp::BlitImage, (s: VkImage, sl: VkImageLayout, d: VkImage, dl: VkImageLayout, n: u32, r: *const VkImageBlit, f: VkFilter));
gt_xfer_fn!(gt_cmd_resolve_image, CmdResolveImage, GtXferOp::ResolveImage, (s: VkImage, sl: VkImageLayout, d: VkImage, dl: VkImageLayout, n: u32, r: *const VkImageResolve));
gt_xfer_fn!(gt_cmd_clear_color_image, CmdClearColorImage, GtXferOp::ClearColorImage, (i: VkImage, l: VkImageLayout, v: *const VkClearColorValue, n: u32, r: *const VkImageSubresourceRange));
gt_xfer_fn!(gt_cmd_clear_depth_stencil_image, CmdClearDepthStencilImage, GtXferOp::ClearDepthStencil, (i: VkImage, l: VkImageLayout, v: *const VkClearDepthStencilValue, n: u32, r: *const VkImageSubresourceRange));
gt_xfer_fn!(gt_cmd_fill_buffer, CmdFillBuffer, GtXferOp::FillBuffer, (b: VkBuffer, o: VkDeviceSize, s: VkDeviceSize, v: u32));
gt_xfer_fn!(gt_cmd_update_buffer, CmdUpdateBuffer, GtXferOp::UpdateBuffer, (b: VkBuffer, o: VkDeviceSize, s: VkDeviceSize, p: *const c_void));
gt_xfer_fn!(gt_cmd_copy_buffer2, CmdCopyBuffer2, GtXferOp::CopyBuffer, (i: *const VkCopyBufferInfo2));
gt_xfer_fn!(gt_cmd_copy_buffer2_khr, CmdCopyBuffer2KHR, GtXferOp::CopyBuffer, (i: *const VkCopyBufferInfo2));
gt_xfer_fn!(gt_cmd_copy_image2, CmdCopyImage2, GtXferOp::CopyImage, (i: *const VkCopyImageInfo2));
gt_xfer_fn!(gt_cmd_copy_image2_khr, CmdCopyImage2KHR, GtXferOp::CopyImage, (i: *const VkCopyImageInfo2));
gt_xfer_fn!(gt_cmd_copy_buffer_to_image2, CmdCopyBufferToImage2, GtXferOp::CopyBufferToImage, (i: *const VkCopyBufferToImageInfo2));
gt_xfer_fn!(gt_cmd_copy_buffer_to_image2_khr, CmdCopyBufferToImage2KHR, GtXferOp::CopyBufferToImage, (i: *const VkCopyBufferToImageInfo2));
gt_xfer_fn!(gt_cmd_copy_image_to_buffer2, CmdCopyImageToBuffer2, GtXferOp::CopyImageToBuffer, (i: *const VkCopyImageToBufferInfo2));
gt_xfer_fn!(gt_cmd_copy_image_to_buffer2_khr, CmdCopyImageToBuffer2KHR, GtXferOp::CopyImageToBuffer, (i: *const VkCopyImageToBufferInfo2));
gt_xfer_fn!(gt_cmd_blit_image2, CmdBlitImage2, GtXferOp::BlitImage, (i: *const VkBlitImageInfo2));
gt_xfer_fn!(gt_cmd_blit_image2_khr, CmdBlitImage2KHR, GtXferOp::BlitImage, (i: *const VkBlitImageInfo2));
gt_xfer_fn!(gt_cmd_resolve_image2, CmdResolveImage2, GtXferOp::ResolveImage, (i: *const VkResolveImageInfo2));
gt_xfer_fn!(gt_cmd_resolve_image2_khr, CmdResolveImage2KHR, GtXferOp::ResolveImage, (i: *const VkResolveImageInfo2));

unsafe extern "C" fn gt_cmd_execute_commands(
    cb: VkCommandBuffer,
    n: u32,
    sec: *const VkCommandBuffer,
) {
    guard_void("gt_CmdExecuteCommands", || {
        let Some(g) = gt_for_cb(cb) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CmdExecuteCommands;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkCmdExecuteCommands`.
            unsafe { f(cb, n, sec) };
        }
        let Some(e) = cmd_get(cb) else {
            return;
        };
        let mut guard =
            e.gt.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ref mut c) = *guard else {
            return;
        };
        if !c.active {
            return;
        }
        if c.in_rp {
            let mut total_draws = 0u32;
            let mut first_gfx = 0u64;
            if n > 0 && !sec.is_null() {
                // SAFETY: `sec` has `n` entries.
                let slice = unsafe { std::slice::from_raw_parts(sec, usize_from_u32(n)) };
                for &scb in slice {
                    if let Some(se) = cmd_get(scb)
                        && !Arc::ptr_eq(&se, &e)
                        && let Some(ref sc) = *se
                            .gt
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                    {
                        total_draws = total_draws.saturating_add(sc.draws);
                        if first_gfx == 0 {
                            first_gfx = sc.first_gfx;
                        }
                    }
                }
            }
            let idx = c.rp_rec;
            if let Some(rp) = c.rec.get_mut(idx) {
                rp.draws = rp.draws.saturating_add(total_draws);
                if rp.pipe == 0 {
                    rp.pipe = first_gfx;
                }
            }
            return;
        }
        record_region(c, cb, GtKind::ExecuteCommands, 0, 0, n, 0, 0);
    });
}

unsafe extern "C" fn gt_create_shader_module(
    device: VkDevice,
    ci: *const VkShaderModuleCreateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkShaderModule,
) -> VkResult {
    guard_vk("gt_CreateShaderModule", || {
        let Some(gt) = gt_for_device(device) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let next = gt
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CreateShaderModule;
        let Some(create_fn) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkCreateShaderModule`.
        let res = unsafe { create_fn(device, ci, alloc, out) };
        if res == VK_SUCCESS && !ci.is_null() && !out.is_null() {
            // SAFETY: `ci` is valid and ICD wrote `*out`.
            let info = unsafe { &*ci };
            if !info.pCode.is_null() && info.codeSize > 0 {
                // SAFETY: `info.pCode` has `info.codeSize` bytes.
                let bytes =
                    unsafe { std::slice::from_raw_parts(info.pCode.cast::<u8>(), info.codeSize) };
                let hash = fnv1a_64(bytes);
                dump_spirv(hash, bytes);
                // SAFETY: ICD wrote `*out`.
                let module = unsafe { *out };
                GT_MODULES
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(nd_to_u64(module), hash);
            }
        }
        res
    })
}

unsafe extern "C" fn gt_destroy_shader_module(
    device: VkDevice,
    m: VkShaderModule,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("gt_DestroyShaderModule", || {
        let Some(g) = gt_for_device(device) else {
            return;
        };
        if !nd_is_null(m) {
            GT_MODULES
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&nd_to_u64(m));
        }
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .DestroyShaderModule;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkDestroyShaderModule`.
            unsafe { f(device, m, alloc) };
        }
    });
}

unsafe extern "C" fn gt_create_graphics_pipelines(
    device: VkDevice,
    pc: VkPipelineCache,
    n: u32,
    ci: *const VkGraphicsPipelineCreateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkPipeline,
) -> VkResult {
    guard_vk("gt_CreateGraphicsPipelines", || {
        let Some(g) = gt_for_device(device) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CreateGraphicsPipelines;
        let Some(f) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkCreateGraphicsPipelines`.
        let r = unsafe { f(device, pc, n, ci, alloc, out) };
        if r >= 0 && n > 0 && !ci.is_null() && !out.is_null() {
            let count = usize_from_u32(n);
            // SAFETY: `ci` and `out` have `n` entries.
            let cis = unsafe { std::slice::from_raw_parts(ci, count) };
            // SAFETY: `out` has `n` entries.
            let pipes = unsafe { std::slice::from_raw_parts(out, count) };
            for (c, &p) in cis.iter().zip(pipes.iter()) {
                let stages = if c.stageCount == 0 || c.pStages.is_null() {
                    &[]
                } else {
                    // SAFETY: `c.pStages` has `c.stageCount` entries.
                    unsafe { std::slice::from_raw_parts(c.pStages, usize_from_u32(c.stageCount)) }
                };
                // SAFETY: `c.pNext` is a valid Vulkan chain.
                unsafe { pipe_record(p, VK_PIPELINE_BIND_POINT_GRAPHICS, stages, c.pNext) };
            }
        }
        r
    })
}

unsafe extern "C" fn gt_create_compute_pipelines(
    device: VkDevice,
    pc: VkPipelineCache,
    n: u32,
    ci: *const VkComputePipelineCreateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkPipeline,
) -> VkResult {
    guard_vk("gt_CreateComputePipelines", || {
        let Some(g) = gt_for_device(device) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .CreateComputePipelines;
        let Some(f) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkCreateComputePipelines`.
        let r = unsafe { f(device, pc, n, ci, alloc, out) };
        if r >= 0 && n > 0 && !ci.is_null() && !out.is_null() {
            let count = usize_from_u32(n);
            // SAFETY: `ci` and `out` have `n` entries.
            let cis = unsafe { std::slice::from_raw_parts(ci, count) };
            // SAFETY: `out` has `n` entries.
            let pipes = unsafe { std::slice::from_raw_parts(out, count) };
            for (c, &p) in cis.iter().zip(pipes.iter()) {
                // SAFETY: `c.stage` and `c.pNext` are valid.
                unsafe {
                    pipe_record(
                        p,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        std::slice::from_ref(&c.stage),
                        c.pNext,
                    );
                }
            }
        }
        r
    })
}

unsafe extern "C" fn gt_destroy_pipeline(
    device: VkDevice,
    p: VkPipeline,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("gt_DestroyPipeline", || {
        let Some(g) = gt_for_device(device) else {
            return;
        };
        if !nd_is_null(p) {
            GT_PIPES
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&nd_to_u64(p));
        }
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .DestroyPipeline;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkDestroyPipeline`.
            unsafe { f(device, p, alloc) };
        }
    });
}

unsafe extern "C" fn gt_allocate_memory(
    device: VkDevice,
    ai: *const VkMemoryAllocateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkDeviceMemory,
) -> VkResult {
    guard_vk("gt_AllocateMemory", || {
        let Some(g) = gt_for_device(device) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .AllocateMemory;
        let Some(f) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkAllocateMemory`.
        let r = unsafe { f(device, ai, alloc, out) };
        if r == VK_SUCCESS
            && !ai.is_null()
            && !out.is_null()
            && let Some(d) = device_get(device)
        {
            // SAFETY: `ai` is valid.
            let mti = unsafe { (*ai).memoryTypeIndex };
            if mti < d.mem_props.memoryTypeCount {
                let flags = d.mem_props.memoryTypes[usize_from_u32(mti)].propertyFlags;
                let v = u64::from(mti + 1) | (u64::from(flags) << 8);
                // SAFETY: ICD wrote `*out`.
                let mem = unsafe { *out };
                GT_MEM
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(nd_to_u64(mem), v);
            }
        }
        r
    })
}

unsafe extern "C" fn gt_free_memory(
    device: VkDevice,
    m: VkDeviceMemory,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("gt_FreeMemory", || {
        let Some(g) = gt_for_device(device) else {
            return;
        };
        if !nd_is_null(m) {
            GT_MEM
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&nd_to_u64(m));
        }
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .FreeMemory;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkFreeMemory`.
            unsafe { f(device, m, alloc) };
        }
    });
}

fn buf_bound(b: VkBuffer, m: VkDeviceMemory) {
    let val = GT_MEM
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&nd_to_u64(m))
        .copied();
    let mut bufs = GT_BUF
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = val {
        bufs.insert(nd_to_u64(b), v);
    } else {
        bufs.remove(&nd_to_u64(b));
    }
}

unsafe extern "C" fn gt_bind_buffer_memory(
    device: VkDevice,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
) -> VkResult {
    guard_vk("gt_BindBufferMemory", || {
        let Some(gt) = gt_for_device(device) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let next = gt
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .BindBufferMemory;
        let Some(bind_fn) = next else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: chaining to wrapped `vkBindBufferMemory`.
        let res = unsafe { bind_fn(device, buffer, memory, offset) };
        if res == VK_SUCCESS {
            buf_bound(buffer, memory);
        }
        res
    })
}

unsafe fn bind_buf2_impl(
    device: VkDevice,
    n: u32,
    bi: *const VkBindBufferMemoryInfo,
    khr: bool,
) -> VkResult {
    let Some(g) = gt_for_device(device) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let next = {
        let guard = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if khr {
            guard.BindBufferMemory2KHR
        } else {
            guard.BindBufferMemory2
        }
    };
    let Some(f) = next else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: chaining to wrapped `vkBindBufferMemory2[KHR]`.
    let r = unsafe { f(device, n, bi) };
    if r == VK_SUCCESS && n > 0 && !bi.is_null() {
        // SAFETY: `bi` has `n` entries.
        let slice = unsafe { std::slice::from_raw_parts(bi, usize_from_u32(n)) };
        for item in slice {
            buf_bound(item.buffer, item.memory);
        }
    }
    r
}

unsafe extern "C" fn gt_bind_buffer_memory2(
    device: VkDevice,
    n: u32,
    bi: *const VkBindBufferMemoryInfo,
) -> VkResult {
    guard_vk("gt_BindBufferMemory2", || {
        // SAFETY: caller passes a valid `VkBindBufferMemoryInfo` array of length `n`.
        unsafe { bind_buf2_impl(device, n, bi, false) }
    })
}

unsafe extern "C" fn gt_bind_buffer_memory2_khr(
    device: VkDevice,
    n: u32,
    bi: *const VkBindBufferMemoryInfo,
) -> VkResult {
    guard_vk("gt_BindBufferMemory2KHR", || {
        // SAFETY: caller passes a valid `VkBindBufferMemoryInfo` array of length `n`.
        unsafe { bind_buf2_impl(device, n, bi, true) }
    })
}

unsafe extern "C" fn gt_update_descriptor_sets(
    device: VkDevice,
    nw: u32,
    w: *const VkWriteDescriptorSet,
    nc: u32,
    c: *const VkCopyDescriptorSet,
) {
    guard_void("gt_UpdateDescriptorSets", || {
        let Some(g) = gt_for_device(device) else {
            return;
        };
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .UpdateDescriptorSets;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped `vkUpdateDescriptorSets`.
            unsafe { f(device, nw, w, nc, c) };
        }
        if nw == 0 || w.is_null() {
            return;
        }
        // SAFETY: `w` has `nw` entries.
        let writes = unsafe { std::slice::from_raw_parts(w, usize_from_u32(nw)) };
        let mut sets_map = GT_SETS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for item in writes {
            if item.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                && item.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
            {
                continue;
            }
            if item.descriptorCount == 0 || item.pBufferInfo.is_null() {
                continue;
            }
            // SAFETY: `pBufferInfo` has `descriptorCount` entries.
            let infos = unsafe {
                std::slice::from_raw_parts(item.pBufferInfo, usize_from_u32(item.descriptorCount))
            };
            let entry = sets_map.entry(nd_to_u64(item.dstSet)).or_default();
            for (k, bi) in infos.iter().enumerate() {
                let binding = item
                    .dstBinding
                    .saturating_add(item.dstArrayElement)
                    .saturating_add(u32::try_from(k).unwrap_or(0));
                let bkey = nd_to_u64(bi.buffer);
                if let Some(slot) = entry.iter_mut().find(|e| e.0 == binding) {
                    slot.1 = bkey;
                } else if entry.len() < 16 {
                    entry.push((binding, bkey));
                }
            }
        }
    });
}

unsafe extern "C" fn gt_update_descriptor_set_with_template(
    device: VkDevice,
    set: VkDescriptorSet,
    t: VkDescriptorUpdateTemplate,
    data: *const c_void,
) {
    guard_void("gt_UpdateDescriptorSetWithTemplate", || {
        let Some(g) = gt_for_device(device) else {
            return;
        };
        GT_TEMPL_UPDATES.fetch_add(1, Ordering::Relaxed);
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .UpdateDescriptorSetWithTemplate;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped command.
            unsafe { f(device, set, t, data) };
        }
    });
}

unsafe extern "C" fn gt_update_descriptor_set_with_template_khr(
    device: VkDevice,
    set: VkDescriptorSet,
    t: VkDescriptorUpdateTemplate,
    data: *const c_void,
) {
    guard_void("gt_UpdateDescriptorSetWithTemplateKHR", || {
        let Some(g) = gt_for_device(device) else {
            return;
        };
        GT_TEMPL_UPDATES.fetch_add(1, Ordering::Relaxed);
        let next = g
            .next
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .UpdateDescriptorSetWithTemplateKHR;
        if let Some(f) = next {
            // SAFETY: chaining to wrapped command.
            unsafe { f(device, set, t, data) };
        }
    });
}

/// Wrap `fn_ptr` in a GPU-timing shim if `d.gt` is active and `name` is a timed command.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive flat dispatch table of all 68 GPU-timed Vulkan commands"
)]
pub(crate) fn wrap(d: &DeviceState, name: &str, fn_ptr: PFN_vkVoidFunction) -> PFN_vkVoidFunction {
    let Some(ref g) = d.gt else {
        return fn_ptr;
    };
    fn_ptr?;

    macro_rules! gt_match {
        ($cmd:literal, $field:ident, $wrapper:ident, $ty:ty) => {
            if name == $cmd {
                let mut next = g
                    .next
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // SAFETY: `fn_ptr` was resolved for `$cmd` and matches `$field`'s prototype.
                next.$field = unsafe { cast_pfn(fn_ptr) };
                let f: $ty = $wrapper;
                // SAFETY: `$wrapper` is a non-null `unsafe extern "C" fn` matching `$cmd`.
                return unsafe { erase_vk_proc(f) };
            }
        };
    }

    gt_match!(
        "vkAllocateCommandBuffers",
        AllocateCommandBuffers,
        gt_allocate_command_buffers,
        unsafe extern "C" fn(
            VkDevice,
            *const VkCommandBufferAllocateInfo,
            *mut VkCommandBuffer,
        ) -> VkResult
    );
    gt_match!(
        "vkBeginCommandBuffer",
        BeginCommandBuffer,
        gt_begin_command_buffer,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult
    );
    gt_match!(
        "vkEndCommandBuffer",
        EndCommandBuffer,
        gt_end_command_buffer,
        unsafe extern "C" fn(VkCommandBuffer) -> VkResult
    );
    gt_match!(
        "vkQueueSubmit",
        QueueSubmit,
        gt_queue_submit,
        unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult
    );
    gt_match!(
        "vkQueueSubmit2",
        QueueSubmit2,
        gt_queue_submit2,
        unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo2, VkFence) -> VkResult
    );
    gt_match!(
        "vkQueueSubmit2KHR",
        QueueSubmit2KHR,
        gt_queue_submit2_khr,
        unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo2, VkFence) -> VkResult
    );
    gt_match!(
        "vkCmdBindPipeline",
        CmdBindPipeline,
        gt_cmd_bind_pipeline,
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineBindPoint, VkPipeline)
    );
    gt_match!(
        "vkCmdBindDescriptorSets",
        CmdBindDescriptorSets,
        gt_cmd_bind_descriptor_sets,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineBindPoint,
            VkPipelineLayout,
            u32,
            u32,
            *const VkDescriptorSet,
            u32,
            *const u32,
        )
    );
    gt_match!(
        "vkCmdBeginRenderPass",
        CmdBeginRenderPass,
        gt_cmd_begin_render_pass,
        unsafe extern "C" fn(VkCommandBuffer, *const VkRenderPassBeginInfo, VkSubpassContents)
    );
    gt_match!(
        "vkCmdBeginRenderPass2",
        CmdBeginRenderPass2,
        gt_cmd_begin_render_pass2,
        unsafe extern "C" fn(
            VkCommandBuffer,
            *const VkRenderPassBeginInfo,
            *const VkSubpassBeginInfo,
        )
    );
    gt_match!(
        "vkCmdBeginRenderPass2KHR",
        CmdBeginRenderPass2KHR,
        gt_cmd_begin_render_pass2_khr,
        unsafe extern "C" fn(
            VkCommandBuffer,
            *const VkRenderPassBeginInfo,
            *const VkSubpassBeginInfo,
        )
    );
    gt_match!(
        "vkCmdEndRenderPass",
        CmdEndRenderPass,
        gt_cmd_end_render_pass,
        unsafe extern "C" fn(VkCommandBuffer)
    );
    gt_match!(
        "vkCmdEndRenderPass2",
        CmdEndRenderPass2,
        gt_cmd_end_render_pass2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkSubpassEndInfo)
    );
    gt_match!(
        "vkCmdEndRenderPass2KHR",
        CmdEndRenderPass2KHR,
        gt_cmd_end_render_pass2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkSubpassEndInfo)
    );
    gt_match!(
        "vkCmdBeginRendering",
        CmdBeginRendering,
        gt_cmd_begin_rendering,
        unsafe extern "C" fn(VkCommandBuffer, *const VkRenderingInfo)
    );
    gt_match!(
        "vkCmdBeginRenderingKHR",
        CmdBeginRenderingKHR,
        gt_cmd_begin_rendering_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkRenderingInfo)
    );
    gt_match!(
        "vkCmdEndRendering",
        CmdEndRendering,
        gt_cmd_end_rendering,
        unsafe extern "C" fn(VkCommandBuffer)
    );
    gt_match!(
        "vkCmdEndRenderingKHR",
        CmdEndRenderingKHR,
        gt_cmd_end_rendering_khr,
        unsafe extern "C" fn(VkCommandBuffer)
    );
    gt_match!(
        "vkCmdDraw",
        CmdDraw,
        gt_cmd_draw,
        unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32, u32)
    );
    gt_match!(
        "vkCmdDrawIndexed",
        CmdDrawIndexed,
        gt_cmd_draw_indexed,
        unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32, i32, u32)
    );
    gt_match!(
        "vkCmdDrawIndirect",
        CmdDrawIndirect,
        gt_cmd_draw_indirect,
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32)
    );
    gt_match!(
        "vkCmdDrawIndexedIndirect",
        CmdDrawIndexedIndirect,
        gt_cmd_draw_indexed_indirect,
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32)
    );
    gt_match!(
        "vkCmdDrawIndirectCount",
        CmdDrawIndirectCount,
        gt_cmd_draw_indirect_count,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkBuffer,
            VkDeviceSize,
            VkBuffer,
            VkDeviceSize,
            u32,
            u32,
        )
    );
    gt_match!(
        "vkCmdDrawIndirectCountKHR",
        CmdDrawIndirectCountKHR,
        gt_cmd_draw_indirect_count_khr,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkBuffer,
            VkDeviceSize,
            VkBuffer,
            VkDeviceSize,
            u32,
            u32,
        )
    );
    gt_match!(
        "vkCmdDrawIndexedIndirectCount",
        CmdDrawIndexedIndirectCount,
        gt_cmd_draw_indexed_indirect_count,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkBuffer,
            VkDeviceSize,
            VkBuffer,
            VkDeviceSize,
            u32,
            u32,
        )
    );
    gt_match!(
        "vkCmdDrawIndexedIndirectCountKHR",
        CmdDrawIndexedIndirectCountKHR,
        gt_cmd_draw_indexed_indirect_count_khr,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkBuffer,
            VkDeviceSize,
            VkBuffer,
            VkDeviceSize,
            u32,
            u32,
        )
    );
    gt_match!(
        "vkCmdDrawMultiEXT",
        CmdDrawMultiEXT,
        gt_cmd_draw_multi_ext,
        unsafe extern "C" fn(VkCommandBuffer, u32, *const VkMultiDrawInfoEXT, u32, u32, u32)
    );
    gt_match!(
        "vkCmdDrawMultiIndexedEXT",
        CmdDrawMultiIndexedEXT,
        gt_cmd_draw_multi_indexed_ext,
        unsafe extern "C" fn(
            VkCommandBuffer,
            u32,
            *const VkMultiDrawIndexedInfoEXT,
            u32,
            u32,
            u32,
            *const i32,
        )
    );
    gt_match!(
        "vkCmdClearAttachments",
        CmdClearAttachments,
        gt_cmd_clear_attachments,
        unsafe extern "C" fn(
            VkCommandBuffer,
            u32,
            *const VkClearAttachment,
            u32,
            *const VkClearRect,
        )
    );
    gt_match!(
        "vkCmdDispatch",
        CmdDispatch,
        gt_cmd_dispatch,
        unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32)
    );
    gt_match!(
        "vkCmdDispatchBase",
        CmdDispatchBase,
        gt_cmd_dispatch_base,
        unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32, u32, u32, u32)
    );
    gt_match!(
        "vkCmdDispatchBaseKHR",
        CmdDispatchBaseKHR,
        gt_cmd_dispatch_base_khr,
        unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32, u32, u32, u32)
    );
    gt_match!(
        "vkCmdDispatchIndirect",
        CmdDispatchIndirect,
        gt_cmd_dispatch_indirect,
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize)
    );
    gt_match!(
        "vkCmdCopyBuffer",
        CmdCopyBuffer,
        gt_cmd_copy_buffer,
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy)
    );
    gt_match!(
        "vkCmdCopyImage",
        CmdCopyImage,
        gt_cmd_copy_image,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkImage,
            VkImageLayout,
            u32,
            *const VkImageCopy,
        )
    );
    gt_match!(
        "vkCmdCopyBufferToImage",
        CmdCopyBufferToImage,
        gt_cmd_copy_buffer_to_image,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkBuffer,
            VkImage,
            VkImageLayout,
            u32,
            *const VkBufferImageCopy,
        )
    );
    gt_match!(
        "vkCmdCopyImageToBuffer",
        CmdCopyImageToBuffer,
        gt_cmd_copy_image_to_buffer,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkBuffer,
            u32,
            *const VkBufferImageCopy,
        )
    );
    gt_match!(
        "vkCmdBlitImage",
        CmdBlitImage,
        gt_cmd_blit_image,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkImage,
            VkImageLayout,
            u32,
            *const VkImageBlit,
            VkFilter,
        )
    );
    gt_match!(
        "vkCmdResolveImage",
        CmdResolveImage,
        gt_cmd_resolve_image,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkImage,
            VkImageLayout,
            u32,
            *const VkImageResolve,
        )
    );
    gt_match!(
        "vkCmdClearColorImage",
        CmdClearColorImage,
        gt_cmd_clear_color_image,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            *const VkClearColorValue,
            u32,
            *const VkImageSubresourceRange,
        )
    );
    gt_match!(
        "vkCmdClearDepthStencilImage",
        CmdClearDepthStencilImage,
        gt_cmd_clear_depth_stencil_image,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            *const VkClearDepthStencilValue,
            u32,
            *const VkImageSubresourceRange,
        )
    );
    gt_match!(
        "vkCmdFillBuffer",
        CmdFillBuffer,
        gt_cmd_fill_buffer,
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32)
    );
    gt_match!(
        "vkCmdUpdateBuffer",
        CmdUpdateBuffer,
        gt_cmd_update_buffer,
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, *const c_void)
    );
    gt_match!(
        "vkCmdCopyBuffer2",
        CmdCopyBuffer2,
        gt_cmd_copy_buffer2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyBufferInfo2)
    );
    gt_match!(
        "vkCmdCopyBuffer2KHR",
        CmdCopyBuffer2KHR,
        gt_cmd_copy_buffer2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyBufferInfo2)
    );
    gt_match!(
        "vkCmdCopyImage2",
        CmdCopyImage2,
        gt_cmd_copy_image2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageInfo2)
    );
    gt_match!(
        "vkCmdCopyImage2KHR",
        CmdCopyImage2KHR,
        gt_cmd_copy_image2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageInfo2)
    );
    gt_match!(
        "vkCmdCopyBufferToImage2",
        CmdCopyBufferToImage2,
        gt_cmd_copy_buffer_to_image2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyBufferToImageInfo2)
    );
    gt_match!(
        "vkCmdCopyBufferToImage2KHR",
        CmdCopyBufferToImage2KHR,
        gt_cmd_copy_buffer_to_image2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyBufferToImageInfo2)
    );
    gt_match!(
        "vkCmdCopyImageToBuffer2",
        CmdCopyImageToBuffer2,
        gt_cmd_copy_image_to_buffer2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageToBufferInfo2)
    );
    gt_match!(
        "vkCmdCopyImageToBuffer2KHR",
        CmdCopyImageToBuffer2KHR,
        gt_cmd_copy_image_to_buffer2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageToBufferInfo2)
    );
    gt_match!(
        "vkCmdBlitImage2",
        CmdBlitImage2,
        gt_cmd_blit_image2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBlitImageInfo2)
    );
    gt_match!(
        "vkCmdBlitImage2KHR",
        CmdBlitImage2KHR,
        gt_cmd_blit_image2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBlitImageInfo2)
    );
    gt_match!(
        "vkCmdResolveImage2",
        CmdResolveImage2,
        gt_cmd_resolve_image2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkResolveImageInfo2)
    );
    gt_match!(
        "vkCmdResolveImage2KHR",
        CmdResolveImage2KHR,
        gt_cmd_resolve_image2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkResolveImageInfo2)
    );
    gt_match!(
        "vkCmdExecuteCommands",
        CmdExecuteCommands,
        gt_cmd_execute_commands,
        unsafe extern "C" fn(VkCommandBuffer, u32, *const VkCommandBuffer)
    );
    gt_match!(
        "vkCreateShaderModule",
        CreateShaderModule,
        gt_create_shader_module,
        unsafe extern "C" fn(
            VkDevice,
            *const VkShaderModuleCreateInfo,
            *const VkAllocationCallbacks,
            *mut VkShaderModule,
        ) -> VkResult
    );
    gt_match!(
        "vkDestroyShaderModule",
        DestroyShaderModule,
        gt_destroy_shader_module,
        unsafe extern "C" fn(VkDevice, VkShaderModule, *const VkAllocationCallbacks)
    );
    gt_match!(
        "vkCreateGraphicsPipelines",
        CreateGraphicsPipelines,
        gt_create_graphics_pipelines,
        unsafe extern "C" fn(
            VkDevice,
            VkPipelineCache,
            u32,
            *const VkGraphicsPipelineCreateInfo,
            *const VkAllocationCallbacks,
            *mut VkPipeline,
        ) -> VkResult
    );
    gt_match!(
        "vkCreateComputePipelines",
        CreateComputePipelines,
        gt_create_compute_pipelines,
        unsafe extern "C" fn(
            VkDevice,
            VkPipelineCache,
            u32,
            *const VkComputePipelineCreateInfo,
            *const VkAllocationCallbacks,
            *mut VkPipeline,
        ) -> VkResult
    );
    gt_match!(
        "vkDestroyPipeline",
        DestroyPipeline,
        gt_destroy_pipeline,
        unsafe extern "C" fn(VkDevice, VkPipeline, *const VkAllocationCallbacks)
    );
    gt_match!(
        "vkAllocateMemory",
        AllocateMemory,
        gt_allocate_memory,
        unsafe extern "C" fn(
            VkDevice,
            *const VkMemoryAllocateInfo,
            *const VkAllocationCallbacks,
            *mut VkDeviceMemory,
        ) -> VkResult
    );
    gt_match!(
        "vkFreeMemory",
        FreeMemory,
        gt_free_memory,
        unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const VkAllocationCallbacks)
    );
    gt_match!(
        "vkBindBufferMemory",
        BindBufferMemory,
        gt_bind_buffer_memory,
        unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult
    );
    gt_match!(
        "vkBindBufferMemory2",
        BindBufferMemory2,
        gt_bind_buffer_memory2,
        unsafe extern "C" fn(VkDevice, u32, *const VkBindBufferMemoryInfo) -> VkResult
    );
    gt_match!(
        "vkBindBufferMemory2KHR",
        BindBufferMemory2KHR,
        gt_bind_buffer_memory2_khr,
        unsafe extern "C" fn(VkDevice, u32, *const VkBindBufferMemoryInfo) -> VkResult
    );
    gt_match!(
        "vkUpdateDescriptorSets",
        UpdateDescriptorSets,
        gt_update_descriptor_sets,
        unsafe extern "C" fn(
            VkDevice,
            u32,
            *const VkWriteDescriptorSet,
            u32,
            *const VkCopyDescriptorSet,
        )
    );
    gt_match!(
        "vkUpdateDescriptorSetWithTemplate",
        UpdateDescriptorSetWithTemplate,
        gt_update_descriptor_set_with_template,
        unsafe extern "C" fn(VkDevice, VkDescriptorSet, VkDescriptorUpdateTemplate, *const c_void)
    );
    gt_match!(
        "vkUpdateDescriptorSetWithTemplateKHR",
        UpdateDescriptorSetWithTemplateKHR,
        gt_update_descriptor_set_with_template_khr,
        unsafe extern "C" fn(VkDevice, VkDescriptorSet, VkDescriptorUpdateTemplate, *const c_void)
    );

    fn_ptr
}

// ---- Diagnostic experiment: host-visible sysmem -> BAR ----

/// Initialise the opt-in `hostvis_to_bar` memory-type remap table on `d`.
pub(crate) fn exp_mem_init(d: &mut DeviceState) {
    let val = read_prop_or_env(
        c"debug.nvhal.exp.hostvis_to_bar",
        "NVHAL_EXP_HOSTVIS_TO_BAR",
    );
    if val.trim().parse::<i32>().unwrap_or(0) <= 0 {
        return;
    }
    d.mem_remap = compute_hostvis_to_bar_remap(&d.mem_props);
    for (i, &mapped) in d.mem_remap.iter().enumerate() {
        if mapped == 0 {
            continue;
        }
        let j = usize::from(mapped - 1);
        let src_ty = d.mem_props.memoryTypes[i];
        let dst_ty = d.mem_props.memoryTypes[j];
        let heap_mib = d.mem_props.memoryHeaps[usize_from_u32(dst_ty.heapIndex)].size >> 20;
        log_warn!(
            "EXPERIMENT debug.nvhal.exp.hostvis_to_bar: memory type {i} (flags 0x{:x}, heap {}) \
             is allocated from type {j} (flags 0x{:x}, heap {}, {heap_mib} MiB)",
            src_ty.propertyFlags,
            src_ty.heapIndex,
            dst_ty.propertyFlags,
            dst_ty.heapIndex
        );
    }
}

/// Apply the `hostvis_to_bar` remap to `ai` in place (`true` if remapped).
pub(crate) fn exp_mem_remap(d: &DeviceState, ai: &mut VkMemoryAllocateInfo) -> bool {
    let idx = usize_from_u32(ai.memoryTypeIndex);
    if idx >= d.mem_remap.len() || d.mem_remap[idx] == 0 {
        return false;
    }
    let mut cur = ai.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO
            | VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT
            | VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO
            | VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO => {}
            _ => return false,
        }
        cur = s.pNext.cast();
    }
    ai.memoryTypeIndex = u32::from(d.mem_remap[idx] - 1);
    true
}
