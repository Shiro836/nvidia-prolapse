// SPDX-License-Identifier: MIT
//! GPU buffer-object allocation, VA heap management, deferred VA release callback,
//! BO recycle cache, contiguous VRAM shader arena, and RM submission helpers.

use core::ffi::{c_int, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::Ordering;
use std::collections::VecDeque;

use nv_rm_abi::{
    NV_RM_PLACEMENT_GART, NV_RM_PLACEMENT_VRAM, NV_RM_PLACEMENT_VRAM_COMPRESSIBLE, NvRmAllocation,
    NvRmContextId, NvRmDevice, NvRmExec, NvRmMappingId, NvRmMemoryId, NvRmToken, nv_rm_alloc,
    nv_rm_bind, nv_rm_check_status, nv_rm_free, nv_rm_map, nv_rm_poll, nv_rm_submit_waits,
    nv_rm_unmap, nv_rm_va_free, nv_rm_wait,
};
use nv_rm_core::conv::usize_from_u32;
use nv_rm_core::units::{ByteSize, PAGE_SIZE};
use nvrm_logic::emit::emit_copy_buffer;
use nvrm_logic::push::SlicePush;
use nvrm_logic::state::{
    BO_CACHE_MAX_B, Domain, SHADER_ARENA_MAX_MEMS, SHADER_PREFETCH_PAD_B, copy_buffer_dw,
    shader_arena_chunk_size,
};
use nvrm_sys::{
    nil_image, util_vma_heap, util_vma_heap_alloc, util_vma_heap_finish, util_vma_heap_free,
    util_vma_heap_init,
};

use crate::diag::{Diag, fatal, log_err};
use crate::screen::NvrmScreen;

/// Safe `Send` wrapper around Mesa's `util_vma_heap` (always guarded by a `Mutex`).
pub(crate) struct VmaHeap {
    inner: util_vma_heap,
    initialized: bool,
}

// SAFETY: `VmaHeap` is always accessed exclusively under a `Mutex`; Mesa's `util_vma_heap`
// carries no thread-local state.
unsafe impl Send for VmaHeap {}

impl VmaHeap {
    pub(crate) fn empty() -> Self {
        // SAFETY: zeroed placeholder; `initialized == false` prevents any Mesa call until `init`.
        let inner = unsafe { MaybeUninit::<util_vma_heap>::zeroed().assume_init() };
        Self {
            inner,
            initialized: false,
        }
    }

    pub(crate) fn init(&mut self, start: u64, size: u64) {
        // SAFETY: `self.inner` is a valid heap struct being initialized once.
        unsafe { util_vma_heap_init(&raw mut self.inner, start, size) };
        self.initialized = true;
    }

    pub(crate) fn alloc(&mut self, size: u64, alignment: u64) -> u64 {
        debug_assert!(self.initialized);
        // SAFETY: initialized heap, exclusive access via `&mut self`.
        unsafe { util_vma_heap_alloc(&raw mut self.inner, size, alignment) }
    }

    pub(crate) fn free(&mut self, offset: u64, size: u64) {
        debug_assert!(self.initialized);
        // SAFETY: initialized heap, exclusive access via `&mut self`.
        unsafe { util_vma_heap_free(&raw mut self.inner, offset, size) };
    }

    pub(crate) fn finish(&mut self) {
        if self.initialized {
            // SAFETY: initialized heap, finishing once on teardown.
            unsafe { util_vma_heap_finish(&raw mut self.inner) };
            self.initialized = false;
        }
    }
}

impl Drop for VmaHeap {
    fn drop(&mut self) {
        self.finish();
    }
}

/// A GPU memory allocation bound into the screen's VA space.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Bo {
    pub(crate) mem: NvRmMemoryId,
    pub(crate) mapping: NvRmMappingId,
    pub(crate) va: u64,
    pub(crate) size: u64,
    pub(crate) map: *mut c_void,
    pub(crate) vram: bool,
}

// SAFETY: `Bo` holds raw GPU/CPU pointers whose lifetime and synchronization are managed
// explicitly via RM tokens and screen mutexes.
unsafe impl Send for Bo {}
// SAFETY: shared reads of BO metadata are immutable once allocated.
unsafe impl Sync for Bo {}

impl Bo {
    #[inline]
    pub(crate) fn is_valid(&self) -> bool {
        self.mem.get() != 0
    }
}

/// Entry in the screen's bounded BO recycle cache (`nvrm_bo_cache_entry`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoCacheEntry {
    pub(crate) bo: Bo,
    pub(crate) domain: Domain,
    pub(crate) token: u64,
}

/// Bounded age-ordered recycle cache for transient GPU buffers.
#[derive(Default)]
pub(crate) struct BoCache {
    pub(crate) entries: VecDeque<BoCacheEntry>,
    pub(crate) bytes: u64,
}

/// Deferred shader-arena VA range waiting for a submission token to retire.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingShaderFree {
    pub(crate) addr: u64,
    pub(crate) size: u64,
    pub(crate) token: u64,
}

/// Contiguous 4 GiB VRAM shader arena backed on demand (`nvk_mem_arena` layout).
pub(crate) struct ShaderArena {
    pub(crate) base: u64,
    pub(crate) committed: u64,
    pub(crate) mems: Vec<Bo>,
    pub(crate) vma: VmaHeap,
    pub(crate) pending: Vec<PendingShaderFree>,
}

impl ShaderArena {
    pub(crate) fn empty() -> Self {
        Self {
            base: 0,
            committed: 0,
            mems: Vec::with_capacity(SHADER_ARENA_MAX_MEMS),
            vma: VmaHeap::empty(),
            pending: Vec::new(),
        }
    }
}

/// RM deferred VA release callback returning a retired VA range to the screen's VMA heap.
extern "C" fn va_release_cb(data: *mut c_void, address: u64, size: u64) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_va_release", || {
        if data.is_null() {
            return;
        }
        // SAFETY: `data` is the live `*mut NvrmScreen` passed to `nv_rm_va_free`; RM invokes
        // all deferred release callbacks before `nv_rm_close` completes.
        let screen = unsafe { &*data.cast::<NvrmScreen>() };
        if let Ok(mut heap) = screen.va_heap.lock() {
            heap.free(address, size);
        }
    });
}

/// Allocates a linear BO in `domain`, optionally binding at caller-owned `fixed_va`.
pub(crate) fn bo_alloc_va(
    screen: &NvrmScreen,
    raw_size: u64,
    domain: Domain,
    fixed_va: u64,
) -> Option<Bo> {
    let size = ByteSize::new(raw_size.max(1))
        .checked_align_up(PAGE_SIZE)?
        .get();
    let placement = match domain {
        Domain::Gart => NV_RM_PLACEMENT_GART,
        Domain::Vram | Domain::VramMapped => NV_RM_PLACEMENT_VRAM,
    };
    let mut alloc = NvRmAllocation::default();
    // SAFETY: `screen.rm` is a live RM device; `alloc` is a writable output struct.
    let status = unsafe { nv_rm_alloc(screen.rm, size, 4096, placement, 0, 0, &raw mut alloc) };
    if status != 0 {
        log_err(format_args!(
            "nv_rm_alloc({size} B, placement {placement}) failed: {status}"
        ));
        return None;
    }

    let va = if fixed_va != 0 {
        fixed_va
    } else {
        let Ok(mut heap) = screen.va_heap.lock() else {
            return None;
        };
        heap.alloc(size, 4096)
    };
    if va == 0 {
        log_err(format_args!("VA heap exhausted for {size} B"));
        // SAFETY: `alloc.id` was just allocated on `screen.rm`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return None;
    }

    let mut mapping = NvRmMappingId::default();
    // SAFETY: `alloc.id` is live and `va..va+size` is exclusively reserved.
    let status = unsafe { nv_rm_bind(screen.rm, alloc.id, 0, size, va, 0, &raw mut mapping) };
    if status != 0 {
        log_err(format_args!("nv_rm_bind(va 0x{va:x}) failed: {status}"));
        if fixed_va == 0
            && let Ok(mut heap) = screen.va_heap.lock()
        {
            heap.free(va, size);
        }
        // SAFETY: `alloc.id` is live and unbound.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return None;
    }

    let mut cpu: usize = 0;
    if domain != Domain::Vram {
        // SAFETY: `alloc.id` is live; `cpu` is a writable output pointer.
        let status = unsafe { nv_rm_map(screen.rm, alloc.id, &raw mut cpu) };
        if status != 0 || cpu == 0 {
            let label = if domain == Domain::Gart {
                "GART"
            } else {
                "VRAM (BAR1)"
            };
            log_err(format_args!(
                "nv_rm_map of {size} B {label} failed: {status}"
            ));
            let mut partial = Bo {
                mem: alloc.id,
                mapping,
                va,
                size,
                map: core::ptr::null_mut(),
                vram: domain != Domain::Gart,
            };
            bo_free(screen, &mut partial);
            return None;
        }
    }

    Some(Bo {
        mem: alloc.id,
        mapping,
        va,
        size,
        map: core::ptr::with_exposed_provenance_mut(cpu),
        vram: domain != Domain::Gart,
    })
}

/// Allocates a linear BO in `domain` with a fresh VA from the screen's heap.
pub(crate) fn bo_alloc(screen: &NvrmScreen, size: u64, domain: Domain) -> Option<Bo> {
    bo_alloc_va(screen, size, domain, 0)
}

/// Allocates a block-linear tiled VRAM image BO bound with `image.pte_kind`.
pub(crate) fn bo_alloc_image(
    screen: &NvrmScreen,
    image: &nil_image,
    compressible: bool,
) -> Option<Bo> {
    let min_align = if compressible {
        1u64 << 16
    } else {
        PAGE_SIZE.get()
    };
    let align = u64::from(image.align_B).max(min_align);
    let size = ByteSize::new(image.size_B.max(1))
        .checked_align_up(ByteSize::new(align))?
        .get();
    let placement = if compressible {
        NV_RM_PLACEMENT_VRAM_COMPRESSIBLE
    } else {
        NV_RM_PLACEMENT_VRAM
    };
    let mut alloc = NvRmAllocation::default();
    // SAFETY: `screen.rm` is a live RM device.
    let status = unsafe { nv_rm_alloc(screen.rm, size, align, placement, 0, 0, &raw mut alloc) };
    if status != 0 {
        log_err(format_args!(
            "nv_rm_alloc(image {size} B, align {align}) failed: {status}"
        ));
        return None;
    }

    let va = {
        let Ok(mut heap) = screen.va_heap.lock() else {
            return None;
        };
        heap.alloc(size, align)
    };
    if va == 0 {
        log_err(format_args!("VA heap exhausted for image {size} B"));
        // SAFETY: `alloc.id` was just allocated on `screen.rm`.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return None;
    }

    let mut mapping = NvRmMappingId::default();
    // SAFETY: `alloc.id` is live; `va..va+size` is exclusively reserved with `align`.
    let status = unsafe {
        nv_rm_bind(
            screen.rm,
            alloc.id,
            0,
            size,
            va,
            u32::from(image.pte_kind),
            &raw mut mapping,
        )
    };
    if status != 0 {
        log_err(format_args!(
            "nv_rm_bind(image va 0x{va:x}, kind 0x{:x}) failed: {status}",
            image.pte_kind
        ));
        if let Ok(mut heap) = screen.va_heap.lock() {
            heap.free(va, size);
        }
        // SAFETY: `alloc.id` is live and unbound.
        let _: i32 = unsafe { nv_rm_free(screen.rm, alloc.id) };
        return None;
    }

    Some(Bo {
        mem: alloc.id,
        mapping,
        va,
        size,
        map: core::ptr::null_mut(),
        vram: true,
    })
}

/// Frees a BO using the exact RM teardown order: unmap CPU, `nv_rm_va_free` (deferred VA
/// release), then `nv_rm_free`.
pub(crate) fn bo_free(screen: &NvrmScreen, bo: &mut Bo) {
    if !bo.is_valid() {
        return;
    }
    if !bo.map.is_null() {
        // SAFETY: `bo.mem` was CPU-mapped via `nv_rm_map`.
        let _: i32 = unsafe { nv_rm_unmap(screen.rm, bo.mem) };
    }
    let mapping = bo.mapping;
    let screen_ptr: *const NvrmScreen = screen;
    // SAFETY: `screen_ptr` stays alive until `nv_rm_close` drains all deferred VA releases.
    let status = unsafe {
        nv_rm_va_free(
            screen.rm,
            &raw const mapping,
            1,
            bo.va,
            bo.size,
            Some(va_release_cb),
            screen_ptr.cast_mut().cast(),
        )
    };
    if status != 0 {
        log_err(format_args!(
            "nv_rm_va_free(0x{:x}) failed: {status} (range stays reserved)",
            bo.va
        ));
    }
    // SAFETY: `bo.mem` is live and unmapped.
    let status = unsafe { nv_rm_free(screen.rm, bo.mem) };
    if status != 0 {
        log_err(format_args!("nv_rm_free failed: {status}"));
    }
    *bo = Bo::default();
}

/// Attempts to reuse a completed cached buffer matching `(size, domain)`.
pub(crate) fn bo_cache_get(screen: &NvrmScreen, size: u64, domain: Domain) -> Option<Bo> {
    let Ok(mut cache) = screen.bo_cache.lock() else {
        return None;
    };
    let pos = cache
        .entries
        .iter()
        .position(|e| e.bo.size == size && e.domain == domain && token_done(screen, e.token))?;
    let entry = cache.entries.remove(pos)?;
    cache.bytes = cache.bytes.saturating_sub(entry.bo.size);
    Some(entry.bo)
}

/// Returns a recyclable buffer BO to the bounded cache, evicting oldest entries past the cap.
pub(crate) fn bo_cache_put(screen: &NvrmScreen, bo: Bo, domain: Domain, token: u64) {
    let mut evicted = Vec::new();
    {
        let Ok(mut cache) = screen.bo_cache.lock() else {
            let mut b = bo;
            bo_free(screen, &mut b);
            return;
        };
        cache.bytes += bo.size;
        cache.entries.push_back(BoCacheEntry { bo, domain, token });
        while cache.bytes > BO_CACHE_MAX_B {
            let Some(old) = cache.entries.pop_front() else {
                break;
            };
            cache.bytes = cache.bytes.saturating_sub(old.bo.size);
            evicted.push(old.bo);
        }
    }
    for mut old in evicted {
        bo_free(screen, &mut old);
    }
}

/// Releases all BOs held in the recycle cache at screen teardown.
pub(crate) fn bo_cache_fini(screen: &NvrmScreen) {
    let entries: Vec<Bo> = if let Ok(mut cache) = screen.bo_cache.lock() {
        cache.bytes = 0;
        cache.entries.drain(..).map(|e| e.bo).collect()
    } else {
        Vec::new()
    };
    for mut bo in entries {
        bo_free(screen, &mut bo);
    }
}

/// Grows the shader arena by one backing chunk (caller holds `screen.shader_arena` lock).
pub(crate) fn shader_arena_grow_locked(screen: &NvrmScreen, arena: &mut ShaderArena) -> bool {
    let idx = arena.mems.len();
    let Some(size) = shader_arena_chunk_size(idx) else {
        return false;
    };
    let start = arena.base + arena.committed;
    let Some(bo) = bo_alloc_va(screen, size, Domain::Vram, start) else {
        return false;
    };
    if idx == 0 {
        arena.vma.free(start, size - SHADER_PREFETCH_PAD_B);
    } else {
        arena.vma.free(start - SHADER_PREFETCH_PAD_B, size);
    }
    arena.committed += size;
    arena.mems.push(bo);
    true
}

/// Uploads shader header and code asynchronously into the VRAM shader arena via copy engine
/// using a single pooled GART staging buffer recycled back into `screen.bo_cache` on completion.
pub(crate) fn shader_heap_upload_pair(
    screen: &NvrmScreen,
    hdr_va: u64,
    hdr_data: &[u8],
    code_va: u64,
    code_data: &[u8],
) {
    if hdr_data.is_empty() && code_data.is_empty() {
        return;
    }
    let hdr_size = u64::try_from(hdr_data.len()).unwrap_or(u64::MAX);
    let code_size = u64::try_from(code_data.len()).unwrap_or(u64::MAX);
    let push_dw = copy_buffer_dw(hdr_size) + copy_buffer_dw(code_size);
    let hdr_off = (u64::from(push_dw) * 4).next_multiple_of(PAGE_SIZE.get());
    let code_off = (hdr_off + hdr_size).next_multiple_of(64);
    let needed = code_off + code_size;
    let alloc_size = needed
        .max(PAGE_SIZE.get())
        .checked_next_power_of_two()
        .unwrap_or(needed.next_multiple_of(PAGE_SIZE.get()));

    let staging = bo_cache_get(screen, alloc_size, Domain::Gart).unwrap_or_else(|| {
        let Some(bo) = bo_alloc(screen, alloc_size, Domain::Gart) else {
            fatal(format_args!(
                "shader upload: {alloc_size} B GART staging allocation failed"
            ));
        };
        bo
    });

    if !hdr_data.is_empty() {
        let hdr_off_u = usize::try_from(hdr_off).unwrap_or(usize::MAX);
        // SAFETY: `staging.map` is a valid persistent GART mapping of `alloc_size >= needed` bytes.
        let dst_ptr = unsafe { staging.map.cast::<u8>().add(hdr_off_u) };
        // SAFETY: `dst_ptr` points to `hdr_data.len()` writable bytes inside `staging.map`.
        let dst_bytes = unsafe { core::slice::from_raw_parts_mut(dst_ptr, hdr_data.len()) };
        dst_bytes.copy_from_slice(hdr_data);
    }
    if !code_data.is_empty() {
        let code_off_u = usize::try_from(code_off).unwrap_or(usize::MAX);
        // SAFETY: `staging.map` is a valid persistent GART mapping of `alloc_size >= needed` bytes.
        let dst_ptr = unsafe { staging.map.cast::<u8>().add(code_off_u) };
        // SAFETY: `dst_ptr` points to `code_data.len()` writable bytes inside `staging.map`.
        let dst_bytes = unsafe { core::slice::from_raw_parts_mut(dst_ptr, code_data.len()) };
        dst_bytes.copy_from_slice(code_data);
    }

    let push_dw_u = usize_from_u32(push_dw);
    // SAFETY: `staging.map` is page-aligned (`u32`-aligned) with at least `push_dw * 4` bytes.
    let push_slice =
        unsafe { core::slice::from_raw_parts_mut(staging.map.cast::<u32>(), push_dw_u) };
    let mut push = SlicePush::new(push_slice);
    if !hdr_data.is_empty() {
        emit_copy_buffer(&mut push, hdr_va, staging.va + hdr_off, hdr_size);
    }
    if !code_data.is_empty() {
        emit_copy_buffer(&mut push, code_va, staging.va + code_off, code_size);
    }
    let size_b = u32::try_from(push.len() * 4).unwrap_or(u32::MAX);
    let exec = NvRmExec {
        address: staging.va,
        size_B: size_b,
        flags: 0,
    };
    let Some(token) = submit_async(screen, &[exec], &[]) else {
        fatal(format_args!(
            "shader upload: async copy-engine submission failed"
        ));
    };
    // Recycle into `screen.bo_cache` tagged with `token`: `bo_cache_get` waits for `token_done`
    // before reuse, and eviction uses `nv_rm_va_free` which defers unbind/free past `token`.
    bo_cache_put(screen, staging, Domain::Gart, token);
}

// ---- RM channel submission & completion -------------------------------------

/// Submits a batch of GPFIFO entries asynchronously, handling `VK_NOT_READY` (1) ring pressure.
pub(crate) fn submit_async(
    screen: &NvrmScreen,
    execs: &[NvRmExec],
    wait_fds: &[c_int],
) -> Option<u64> {
    let exec_count = u32::try_from(execs.len()).ok()?;
    let wait_count = u32::try_from(wait_fds.len()).ok()?;
    let exec_ptr = if execs.is_empty() {
        core::ptr::null()
    } else {
        execs.as_ptr()
    };
    let wait_ptr = if wait_fds.is_empty() {
        core::ptr::null()
    } else {
        wait_fds.as_ptr()
    };

    loop {
        let mut token = NvRmToken::default();
        let status = {
            let Ok(_guard) = screen.submit_lock.lock() else {
                return None;
            };
            // SAFETY: `screen.rm` and `screen.channel` are live; slices match counts.
            let st = unsafe {
                nv_rm_submit_waits(
                    screen.rm,
                    screen.channel,
                    exec_ptr,
                    exec_count,
                    screen.fd,
                    wait_ptr,
                    wait_count,
                    &raw mut token,
                )
            };
            if st == 0 {
                screen.last_token.store(token.get(), Ordering::Release);
            }
            st
        };
        if status == 1 {
            // Ring pressure (`VK_NOT_READY`): wait for oldest token and retry.
            if !wait_token(screen, token.get()) {
                return None;
            }
            continue;
        }
        if status != 0 {
            log_err(format_args!(
                "nv_rm_submit({exec_count} entries) failed: {status}"
            ));
            return None;
        }
        if screen.debug_stats {
            screen.stat_submits.fetch_add(1, Ordering::Relaxed);
        }
        return Some(token.get());
    }
}

/// Non-blocking completion poll for RM token `token`.
pub(crate) fn token_done(screen: &NvrmScreen, token: u64) -> bool {
    if token == 0 {
        return true;
    }
    let mut complete = 0u32;
    // SAFETY: `screen.rm` and `screen.channel` are live.
    let status = unsafe {
        nv_rm_poll(
            screen.rm,
            screen.channel,
            NvRmToken::new(token),
            &raw mut complete,
        )
    };
    if status != 0 {
        fatal(format_args!("nv_rm_poll(token {token}) failed: {status}"));
    }
    complete != 0
}

/// Blocking wait for RM token `token` plus device-lost check.
pub(crate) fn wait_token(screen: &NvrmScreen, token: u64) -> bool {
    if token_done(screen, token) {
        return true;
    }
    if screen.debug_stats {
        screen.stat_cpu_waits.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: `screen.rm` and `screen.channel` are live.
    let status = unsafe { nv_rm_wait(screen.rm, screen.channel, NvRmToken::new(token), u64::MAX) };
    if status != 0 {
        log_err(format_args!("nv_rm_wait(token {token}) failed: {status}"));
        return false;
    }
    // SAFETY: `screen.rm` is live.
    if unsafe { nv_rm_check_status(screen.rm) } != 0 {
        log_err(format_args!("channel error after submission (device lost)"));
        return false;
    }
    true
}

/// Submits a single push range and waits synchronously for completion.
pub(crate) fn submit_wait(screen: &NvrmScreen, va: u64, size_b: u32) -> Option<u64> {
    let exec = NvRmExec {
        address: va,
        size_B: size_b,
        flags: 0,
    };
    let slice = if size_b > 0 {
        core::slice::from_ref(&exec)
    } else {
        &[]
    };
    let token = submit_async(screen, slice, &[])?;
    if !wait_token(screen, token) {
        return None;
    }
    Some(token)
}

/// Convenience helper for checking if an RM handle is non-zero.
#[inline]
pub(crate) fn ctx_id_valid(id: NvRmContextId) -> bool {
    id.get() != 0
}

/// Convenience helper for raw RM device pointer null check.
#[inline]
pub(crate) fn dev_ptr_valid(dev: *mut NvRmDevice) -> bool {
    !dev.is_null()
}
