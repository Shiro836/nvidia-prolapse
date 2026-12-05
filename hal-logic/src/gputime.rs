// SPDX-License-Identifier: MIT
//! Pure GPU-timing aggregation, FNV-1a 64-bit SPIR-V hashing, busy-interval union math, and
//! host-visible-to-BAR memory-type remapping policy.
//!
//! Stateless math functions and owned per-window aggregation state (`GtWindow`); callers guard
//! concurrent window updates with a mutex.

use hal_sys::{
    VK_MAX_MEMORY_TYPES, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VkPhysicalDeviceMemoryProperties,
};
use nv_rm_core::conv::usize_from_u32;

/// Number of timestamp slots per query pool.
pub const GT_QP_SIZE: u32 = 4096;

/// Maximum query pools per primary command buffer.
pub const GT_MAX_POOLS: usize = 8;

/// Aggregation hash table capacity (power of two).
pub const GT_TAB_CAP: usize = 8192;

/// Maximum top entries printed per report window.
pub const GT_TOP_N: usize = 45;

/// Sentinel timestamp query index indicating no timestamp was recorded.
pub const GT_NOQ: u32 = u32::MAX;

/// Timed GPU region kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GtKind {
    /// Render pass or dynamic rendering instance.
    RenderPass = 0,
    /// Draw command (level 2).
    Draw = 1,
    /// `vkCmdClearAttachments` (level 2).
    ClearAttachments = 2,
    /// Compute dispatch.
    Dispatch = 3,
    /// Transfer/clear/fill/update command.
    Transfer = 4,
    /// `vkCmdExecuteCommands` outside a render pass.
    ExecuteCommands = 5,
}

impl GtKind {
    /// Numeric discriminant for aggregation key hashing.
    pub const fn tag(self) -> u64 {
        match self {
            Self::RenderPass => 0,
            Self::Draw => 1,
            Self::ClearAttachments => 2,
            Self::Dispatch => 3,
            Self::Transfer => 4,
            Self::ExecuteCommands => 5,
        }
    }

    /// Column label used in gputime reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::RenderPass => "RPASS",
            Self::Draw => "draw",
            Self::ClearAttachments => "clratt",
            Self::Dispatch => "DISPATCH",
            Self::Transfer => "XFER",
            Self::ExecuteCommands => "EXEC",
        }
    }
}

/// Specific transfer operation subtype for [`GtKind::Transfer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GtXferOp {
    /// `vkCmdCopyBuffer[2]`.
    CopyBuffer = 0,
    /// `vkCmdCopyImage[2]`.
    CopyImage = 1,
    /// `vkCmdCopyBufferToImage[2]`.
    CopyBufferToImage = 2,
    /// `vkCmdCopyImageToBuffer[2]`.
    CopyImageToBuffer = 3,
    /// `vkCmdBlitImage[2]`.
    BlitImage = 4,
    /// `vkCmdResolveImage[2]`.
    ResolveImage = 5,
    /// `vkCmdClearColorImage`.
    ClearColorImage = 6,
    /// `vkCmdClearDepthStencilImage`.
    ClearDepthStencil = 7,
    /// `vkCmdFillBuffer`.
    FillBuffer = 8,
    /// `vkCmdUpdateBuffer`.
    UpdateBuffer = 9,
}

impl GtXferOp {
    /// Numeric transfer subtype discriminant matching the `#[repr(u8)]` layout.
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::CopyBuffer => 0,
            Self::CopyImage => 1,
            Self::CopyBufferToImage => 2,
            Self::CopyImageToBuffer => 3,
            Self::BlitImage => 4,
            Self::ResolveImage => 5,
            Self::ClearColorImage => 6,
            Self::ClearDepthStencil => 7,
            Self::FillBuffer => 8,
            Self::UpdateBuffer => 9,
        }
    }
}

impl GtXferOp {
    /// Operation name printed in gputime reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CopyBuffer => "copyBuffer",
            Self::CopyImage => "copyImage",
            Self::CopyBufferToImage => "copyBufferToImage",
            Self::CopyImageToBuffer => "copyImageToBuffer",
            Self::BlitImage => "blitImage",
            Self::ResolveImage => "resolveImage",
            Self::ClearColorImage => "clearColorImage",
            Self::ClearDepthStencil => "clearDepthStencil",
            Self::FillBuffer => "fillBuffer",
            Self::UpdateBuffer => "updateBuffer",
        }
    }

    /// Decode a raw `u8` subtype stored in [`GtRecord::op`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::CopyBuffer),
            1 => Some(Self::CopyImage),
            2 => Some(Self::CopyBufferToImage),
            3 => Some(Self::CopyImageToBuffer),
            4 => Some(Self::BlitImage),
            5 => Some(Self::ResolveImage),
            6 => Some(Self::ClearColorImage),
            7 => Some(Self::ClearDepthStencil),
            8 => Some(Self::FillBuffer),
            9 => Some(Self::UpdateBuffer),
            _ => None,
        }
    }
}

/// One timed region recorded in a primary command buffer.
#[derive(Debug, Clone, Copy)]
pub struct GtRecord {
    /// Start timestamp query index.
    pub qs: u32,
    /// End timestamp query index.
    pub qe: u32,
    /// Region kind.
    pub kind: GtKind,
    /// Transfer op index (`GtXferOp as u8`) or render-pass attachment count.
    pub op: u8,
    /// Render area width or dispatch group X.
    pub w: u32,
    /// Render area height or dispatch group Y.
    pub h: u32,
    /// Dispatch group Z.
    pub z: u32,
    /// Draw count inside a render pass.
    pub draws: u32,
    /// Bound pipeline handle key (or first pipeline used in a render pass).
    pub pipe: u64,
    /// Render pass handle key (`0` for dynamic rendering).
    pub rp: u64,
    /// Storage buffers bound in compute sets.
    pub ssbo_n: u8,
    /// Storage buffers not backed by `DEVICE_LOCAL` memory.
    pub ssbo_sys: u8,
    /// Memory type index of the first non-`DEVICE_LOCAL` storage buffer.
    pub ssbo_type: u8,
}

/// Aggregated statistics for one distinct region key within a report window.
#[derive(Debug, Clone, Copy)]
pub struct GtStat {
    /// Non-zero aggregation key.
    pub key: u64,
    /// Region kind.
    pub kind: GtKind,
    /// Transfer op or attachment count.
    pub op: u8,
    /// Width / dispatch X of the max-duration instance.
    pub w: u32,
    /// Height / dispatch Y of the max-duration instance.
    pub h: u32,
    /// Dispatch Z of the max-duration instance.
    pub z: u32,
    /// Pipeline handle key.
    pub pipe: u64,
    /// Render pass handle key.
    pub rp: u64,
    /// Total GPU ticks accumulated.
    pub ticks: u64,
    /// Instance count.
    pub count: u64,
    /// Maximum single-instance GPU ticks.
    pub max_ticks: u64,
    /// Accumulated draw count (for render passes).
    pub draws: u64,
    /// Storage buffers bound.
    pub ssbo_n: u8,
    /// Non-`DEVICE_LOCAL` storage buffers bound.
    pub ssbo_sys: u8,
    /// Memory type index of the first non-`DEVICE_LOCAL` storage buffer.
    pub ssbo_type: u8,
}

/// FNV-1a 64-bit hash over SPIR-V bytes (never returns `0`; `0` is remapped to `1`).
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

const fn mix_u64(mut h: u64, v: u64) -> u64 {
    // Wrapping mixing hash for aggregation keys.
    h ^= v
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h
}

/// Compute the aggregation hash key for a timed record.
pub fn record_key(r: &GtRecord) -> u64 {
    let mut key = mix_u64(0, r.kind.tag());
    match r.kind {
        GtKind::RenderPass => {
            key = mix_u64(key, r.rp);
            key = mix_u64(key, u64::from(r.w));
            key = mix_u64(key, u64::from(r.h));
            key = mix_u64(key, r.pipe);
            key = mix_u64(key, u64::from(r.op));
        }
        GtKind::Draw | GtKind::ClearAttachments | GtKind::Dispatch => {
            key = mix_u64(key, r.pipe);
        }
        GtKind::Transfer => {
            key = mix_u64(key, u64::from(r.op));
        }
        GtKind::ExecuteCommands => {}
    }
    if key == 0 { 1 } else { key }
}

/// Compute `(busy_ticks, span_ticks)` from the union of GPU timestamp intervals `[a, b]`.
pub fn union_busy_span_ticks(intervals: &mut [(u64, u64)]) -> (u64, u64) {
    if intervals.is_empty() {
        return (0, 0);
    }
    intervals.sort_unstable_by_key(|&(a, _)| a);
    let (mut cur_a, mut cur_b) = intervals[0];
    let lo = cur_a;
    let mut hi = cur_b;
    let mut busy = 0u64;
    for &(a, b) in &intervals[1..] {
        if b > hi {
            hi = b;
        }
        if a > cur_b {
            busy = busy.saturating_add(cur_b.saturating_sub(cur_a));
            cur_a = a;
            cur_b = b;
        } else if b > cur_b {
            cur_b = b;
        }
    }
    busy = busy.saturating_add(cur_b.saturating_sub(cur_a));
    (busy, hi.saturating_sub(lo))
}

/// Snapshot of a completed gputime report window.
#[derive(Debug)]
pub struct GtWindowSnapshot {
    /// Elapsed wall-clock nanoseconds in this window.
    pub wall_ns: u64,
    /// Presented frame count.
    pub frames: u64,
    /// `vkQueueSubmit[2]` count.
    pub submits: u64,
    /// Harvested command buffers.
    pub cbs: u64,
    /// Records dropped due to full aggregation table.
    pub dropped: u64,
    /// Query-pool overflow count.
    pub overflows: u64,
    /// Total GPU busy ticks (union of intervals).
    pub busy_ticks: u64,
    /// Total GPU span ticks (`max_ts - min_ts`).
    pub span_ticks: u64,
    /// Total ticks across non-draw top-level regions.
    pub top_ticks: u64,
    /// Total ticks across level-2 draws and `vkCmdClearAttachments`.
    pub draw_ticks: u64,
    /// All active stats sorted descending by total ticks.
    pub stats: Vec<GtStat>,
}

/// Per-device GPU-timing aggregation window.
#[derive(Debug)]
pub struct GtWindow {
    window_ns: u64,
    win_t0: u64,
    frames: u64,
    submits: u64,
    cbs: u64,
    dropped: u64,
    overflows: u64,
    tab: Vec<Option<GtStat>>,
    ntab: usize,
    intervals: Vec<(u64, u64)>,
}

impl GtWindow {
    /// Create a new aggregation window with duration `window_ns`.
    pub fn new(window_ns: u64) -> Self {
        Self {
            window_ns,
            win_t0: 0,
            frames: 0,
            submits: 0,
            cbs: 0,
            dropped: 0,
            overflows: 0,
            tab: vec![None; GT_TAB_CAP],
            ntab: 0,
            intervals: Vec::new(),
        }
    }

    /// Record a presented frame at monotonic timestamp `now_ns`.
    pub fn note_frame(&mut self, now_ns: u64) {
        if self.win_t0 == 0 {
            self.win_t0 = now_ns;
        }
        self.frames = self.frames.saturating_add(1);
    }

    /// Record a queue submission.
    pub fn note_submit(&mut self) {
        self.submits = self.submits.saturating_add(1);
    }

    /// Record a command-buffer query-pool overflow.
    pub fn note_overflow(&mut self) {
        self.overflows = self.overflows.saturating_add(1);
    }

    /// Insert one timed region's tick delta into the open-addressed table.
    pub fn add_stat(&mut self, r: &GtRecord, ticks: u64) {
        let key = record_key(r);
        let mask = GT_TAB_CAP - 1;
        let mut idx = usize_from_u32(nv_rm_core::conv::low_u32(key ^ (key >> 29))) & mask;
        for _ in 0..GT_TAB_CAP {
            match &mut self.tab[idx] {
                Some(s) if s.key == key => {
                    s.ticks = s.ticks.saturating_add(ticks);
                    s.count = s.count.saturating_add(1);
                    s.draws = s.draws.saturating_add(u64::from(r.draws));
                    if ticks > s.max_ticks {
                        s.max_ticks = ticks;
                        s.w = r.w;
                        s.h = r.h;
                        s.z = r.z;
                    }
                    return;
                }
                Some(_) => {
                    idx = (idx + 1) & mask;
                }
                slot @ None => {
                    if self.ntab >= (GT_TAB_CAP * 3) / 4 {
                        break;
                    }
                    *slot = Some(GtStat {
                        key,
                        kind: r.kind,
                        op: r.op,
                        w: r.w,
                        h: r.h,
                        z: r.z,
                        pipe: r.pipe,
                        rp: r.rp,
                        ticks,
                        count: 1,
                        max_ticks: ticks,
                        draws: u64::from(r.draws),
                        ssbo_n: r.ssbo_n,
                        ssbo_sys: r.ssbo_sys,
                        ssbo_type: r.ssbo_type,
                    });
                    self.ntab += 1;
                    return;
                }
            }
        }
        self.dropped = self.dropped.saturating_add(1);
    }

    /// Fold one harvested command buffer into the window and emit a snapshot if the window elapsed.
    pub fn fold_cb(
        &mut self,
        now_ns: u64,
        records: &[(GtRecord, u64)],
        span: Option<(u64, u64)>,
    ) -> Option<GtWindowSnapshot> {
        if self.win_t0 == 0 {
            self.win_t0 = now_ns;
        }
        self.cbs = self.cbs.saturating_add(1);
        for &(rec, ticks) in records {
            self.add_stat(&rec, ticks);
        }
        if let Some((lo, hi)) = span
            && hi > lo
        {
            self.intervals.push((lo, hi));
        }
        if self.frames > 0 && now_ns.saturating_sub(self.win_t0) >= self.window_ns {
            return Some(self.take_snapshot(now_ns));
        }
        None
    }

    fn take_snapshot(&mut self, now_ns: u64) -> GtWindowSnapshot {
        let (busy_ticks, span_ticks) = union_busy_span_ticks(&mut self.intervals);
        let mut stats = Vec::with_capacity(self.ntab);
        let mut top_ticks = 0u64;
        let mut draw_ticks = 0u64;
        for slot in &mut self.tab {
            if let Some(s) = slot.take() {
                match s.kind {
                    GtKind::Draw | GtKind::ClearAttachments => {
                        draw_ticks = draw_ticks.saturating_add(s.ticks);
                    }
                    GtKind::RenderPass
                    | GtKind::Dispatch
                    | GtKind::Transfer
                    | GtKind::ExecuteCommands => {
                        top_ticks = top_ticks.saturating_add(s.ticks);
                    }
                }
                stats.push(s);
            }
        }
        stats.sort_unstable_by_key(|a| std::cmp::Reverse(a.ticks));
        let snap = GtWindowSnapshot {
            wall_ns: now_ns.saturating_sub(self.win_t0),
            frames: self.frames,
            submits: self.submits,
            cbs: self.cbs,
            dropped: self.dropped,
            overflows: self.overflows,
            busy_ticks,
            span_ticks,
            top_ticks,
            draw_ticks,
            stats,
        };
        self.ntab = 0;
        self.intervals.clear();
        self.frames = 0;
        self.submits = 0;
        self.cbs = 0;
        self.dropped = 0;
        self.overflows = 0;
        self.win_t0 = now_ns;
        snap
    }
}

/// Compute the diagnostic `hostvis_to_bar` memory-type remap table (`index + 1`, `0` = unchanged).
pub fn compute_hostvis_to_bar_remap(
    mem_props: &VkPhysicalDeviceMemoryProperties,
) -> [u8; usize_from_u32(VK_MAX_MEMORY_TYPES)] {
    let mut remap = [0u8; usize_from_u32(VK_MAX_MEMORY_TYPES)];
    let count = usize_from_u32(mem_props.memoryTypeCount).min(remap.len());
    let hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    let hc = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    let dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (dst, mem_ty) in remap
        .iter_mut()
        .zip(mem_props.memoryTypes.iter())
        .take(count)
    {
        let f = mem_ty.propertyFlags;
        if (f & hv) == 0 || (f & (hc | dl)) != 0 {
            continue;
        }
        for (j, cand) in mem_props.memoryTypes.iter().enumerate().take(count) {
            if cand.propertyFlags == (f | dl)
                && let Ok(j_u8) = u8::try_from(j + 1)
            {
                *dst = j_u8;
                break;
            }
        }
    }
    remap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_and_interval_union() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(fnv1a_64(b"spirv1"), fnv1a_64(b"spirv2"));

        let mut iv = [(10, 30), (20, 50), (60, 70), (65, 68)];
        assert_eq!(union_busy_span_ticks(&mut iv), (50, 60));
    }

    #[test]
    fn window_aggregates_and_emits_snapshot() {
        let mut win = GtWindow::new(1_000);
        win.note_frame(100);
        win.note_submit();
        let rec = GtRecord {
            qs: 0,
            qe: 1,
            kind: GtKind::Dispatch,
            op: 0,
            w: 4,
            h: 4,
            z: 1,
            draws: 0,
            pipe: 0x42,
            rp: 0,
            ssbo_n: 2,
            ssbo_sys: 1,
            ssbo_type: 3,
        };
        assert!(win.fold_cb(500, &[(rec, 250)], Some((10, 260))).is_none());
        let snap = win
            .fold_cb(1_200, &[(rec, 400)], Some((200, 600)))
            .expect("window elapsed");
        assert_eq!(snap.frames, 1);
        assert_eq!(snap.cbs, 2);
        assert_eq!(snap.busy_ticks, 590);
        assert_eq!(snap.span_ticks, 590);
        assert_eq!(snap.stats.len(), 1);
        assert_eq!(snap.stats[0].ticks, 650);
        assert_eq!(snap.stats[0].count, 2);
        assert_eq!(snap.stats[0].max_ticks, 400);
    }
}
