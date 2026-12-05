// SPDX-License-Identifier: MIT
//! `libgbm_mesa_wrapper.so`: NVIDIA native gralloc backend for minigbm `gbm_mesa`.
//!
//! Exports exactly the four ABI entry points (`libgbm_mesa_wrapper.ver`):
//! - [`get_gbm_ops`] (`gbm_mesa_wrapper.h`)
//! - [`get_gbm_map_flags_ops`] (`gbm_mesa_wrapper_map_flags.h`)
//! - [`get_gbm_layout_ops`] (`gbm_mesa_wrapper_layout.h`)
//! - [`get_gbm_alloc_flags_ops`] (`gbm_mesa_wrapper_alloc_flags.h`)
//!
//! Every `extern "C"` callback runs inside [`nv_ffi::guard`] or [`nv_ffi::guard_or_abort`] so
//! no Rust panic can unwind into C (RUST.md §4). Opaque handles (`gbm_device`, `gbm_bo`,
//! `map_data`) are `Box::into_raw` allocations reclaimed in their matching destroy/free/unmap
//! entry point. The library is linked `-Wl,-z,nodelete` because the process-wide `VkDevice`
//! must stay loaded across minigbm `dlclose` calls.

mod diag;
mod os;
mod process;
mod vk;
mod xfer;

use std::{
    ffi::{c_int, c_void},
    ptr,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

use gralloc_logic::{
    device::DrmRdev,
    flags::{AllocFlags, MapFlags, MapFlagsMask},
    format::gbm_format,
};
use gralloc_sys::{
    DMA_BUF_SYNC_END, DMA_BUF_SYNC_START, EFBIG, EINVAL, EIO, GBM_ALLOC_FLAGS_OPS_VERSION,
    GBM_LAYOUT_OPS_VERSION, GBM_MAP_FLAGS_OPS_VERSION, GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR,
    alloc_args, gbm_alloc_flags_ops, gbm_bo, gbm_device, gbm_layout_ops, gbm_map_flags_ops,
    gbm_ops,
};
use nv_ffi::{FailFlag, Failable, guard, guard_or_abort};

use crate::{
    diag::{GrallocPanicLog, log_err, log_trace},
    os::{
        OwnedFd, const_c_int, dma_buf_sync, dup_fd_cloexec, errno_desc, fstat_chr_rdev,
        lseek_end_size, map_failed, mmap_dmabuf, munmap_dmabuf, set_errno,
    },
    process::ProcessBound,
    xfer::TiledCache,
};

/// Opaque device handle handed to minigbm as `*mut gbm_device`.
#[derive(Debug)]
pub(crate) struct GbmDevice {
    rdev: Option<DrmRdev>,
    bound: ProcessBound,
    failed: FailFlag,
}

impl Failable for GbmDevice {
    fn failed(&self) -> bool {
        self.failed.is_set()
    }
    fn mark_failed(&self) {
        self.failed.set();
    }
}

/// Opaque buffer handle handed to minigbm as `*mut gbm_bo`.
#[derive(Debug)]
pub(crate) struct GbmBo {
    pub(crate) fd: OwnedFd,
    pub(crate) size: u64,
    pub(crate) size_usize: usize,
    pub(crate) modifier: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: u32,
    pub(crate) drm_format: u32,
    pub(crate) rdev: Option<DrmRdev>,
    bound: ProcessBound,
    failed: FailFlag,
    linear_maps: AtomicU32,
    pub(crate) has_tiled: AtomicBool,
    pub(crate) tiled: Mutex<Option<TiledCache>>,
}

impl Failable for GbmBo {
    fn failed(&self) -> bool {
        self.failed.is_set()
    }
    fn mark_failed(&self) {
        self.failed.set();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MapKind {
    Linear,
    Tiled,
}

/// Opaque mapping cookie handed to minigbm as `*mut c_void` (`map_data`).
#[derive(Debug)]
struct GbmMap {
    addr: *mut c_void,
    size: usize,
    kind: MapKind,
    flags: MapFlags,
}

/// Borrow an opaque `*mut gbm_device` handed in from C, returning `None` if null or misaligned.
///
/// # Safety
/// If non-null, `raw` must point to a live `GbmDevice` created by `nvg_dev_create` that has not
/// yet been passed to `nvg_dev_destroy`.
unsafe fn device_from_raw<'a>(raw: *mut gbm_device) -> Option<&'a GbmDevice> {
    let ptr = raw.cast::<GbmDevice>();
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: caller guarantees `raw` is a live `GbmDevice` from `nvg_dev_create`.
    Some(unsafe { &*ptr })
}

/// Borrow an opaque `*mut gbm_bo` handed in from C, returning `None` if null or misaligned.
///
/// # Safety
/// If non-null, `raw` must point to a live `GbmBo` created by `nvg_import` that has not yet
/// been passed to `nvg_free`.
unsafe fn bo_from_raw<'a>(raw: *mut gbm_bo) -> Option<&'a GbmBo> {
    let ptr = raw.cast::<GbmBo>();
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: caller guarantees `raw` is a live `GbmBo` from `nvg_import`.
    Some(unsafe { &*ptr })
}

/// Coerce an optional concrete `Failable` reference to a trait object without `as`.
fn opt_failable<T: Failable>(obj: Option<&T>) -> Option<&dyn Failable> {
    obj.map(|o| {
        let dyn_ref: &dyn Failable = o;
        dyn_ref
    })
}

unsafe extern "C" fn nvg_get_gbm_format(drm_format: u32) -> u32 {
    guard::<GrallocPanicLog, _>("get_gbm_format", None, || 0, || gbm_format(drm_format))
}

unsafe extern "C" fn nvg_dev_create(fd: c_int) -> *mut gbm_device {
    guard::<GrallocPanicLog, _>("dev_create", None, ptr::null_mut, || {
        let bound = match ProcessBound::new() {
            Ok(b) => b,
            Err(e) => {
                log_err!("dev_create: pthread_atfork failed: errno {e}");
                return ptr::null_mut();
            }
        };
        let rdev = fstat_chr_rdev(fd);
        let dev = Box::new(GbmDevice {
            rdev,
            bound,
            failed: FailFlag::default(),
        });
        let raw = Box::into_raw(dev).cast::<gbm_device>();
        let (maj, min) = rdev.map_or((0, 0), |d| (d.major, d.minor));
        log_trace!("dev_create(fd={fd} rdev={maj}:{min}) -> {raw:p}");
        raw
    })
}

unsafe extern "C" fn nvg_dev_destroy(gbm: *mut gbm_device) {
    guard_or_abort::<GrallocPanicLog, _>("dev_destroy", || {
        log_trace!("dev_destroy({gbm:p})");
        let ptr = gbm.cast::<GbmDevice>();
        if ptr.is_null() || !ptr.is_aligned() {
            return;
        }
        // SAFETY: `ptr` was allocated by `Box::into_raw` in `nvg_dev_create` and is freed once here.
        let _dev = unsafe { Box::from_raw(ptr) };
    });
}

fn alloc_entry(args_ptr: *mut alloc_args, raw_flags: u32) -> c_int {
    let einval = -const_c_int(EINVAL);
    if args_ptr.is_null() || !args_ptr.is_aligned() {
        log_err!("alloc: no args/device");
        return einval;
    }
    // SAFETY: `args_ptr` is non-null, aligned, and points to caller-owned `alloc_args` for this call.
    let args = unsafe { &mut *args_ptr };
    // SAFETY: `args.gbm` is checked for null/alignment and lives for the duration of the call.
    let Some(dev) = (unsafe { device_from_raw(args.gbm) }) else {
        log_err!("alloc: no args/device");
        return einval;
    };

    guard::<GrallocPanicLog, _>(
        "alloc",
        Some(dev),
        || -const_c_int(EIO),
        || {
            let flags = match AllocFlags::try_from(raw_flags) {
                Ok(f) => f,
                Err(err) => {
                    log_err!("alloc: {err}");
                    return einval;
                }
            };
            if !dev.bound.is_current() {
                log_err!(
                    "alloc: device created by pid {} used in a forked child",
                    dev.bound.creator_pid()
                );
                return -const_c_int(gralloc_sys::ENODEV);
            }
            match vk::alloc_buffer(dev.rdev, args, flags) {
                Ok(()) => 0,
                Err(neg_errno) => neg_errno,
            }
        },
    )
}

unsafe extern "C" fn nvg_alloc(args: *mut alloc_args) -> c_int {
    alloc_entry(args, 0)
}

unsafe extern "C" fn nvg_alloc_flags(args: *mut alloc_args, flags: u32) -> c_int {
    alloc_entry(args, flags)
}

unsafe extern "C" fn nvg_import(
    gbm: *mut gbm_device,
    buf_fd: c_int,
    width: u32,
    height: u32,
    stride: u32,
    modifier: u64,
    drm_format: u32,
) -> *mut gbm_bo {
    // SAFETY: `gbm` is either null or a live `GbmDevice` from `nvg_dev_create`.
    let dev = unsafe { device_from_raw(gbm) };
    let failable = opt_failable(dev);

    guard::<GrallocPanicLog, _>("import", failable, ptr::null_mut, || {
        let bound = match ProcessBound::new() {
            Ok(b) => b,
            Err(e) => {
                log_err!("import: pthread_atfork failed: errno {e}");
                set_errno(e);
                return ptr::null_mut();
            }
        };
        let size = match lseek_end_size(buf_fd) {
            Ok(s) => s,
            Err((raw, e)) => {
                log_err!(
                    "import fd {buf_fd} ({width}x{height} fmt 0x{drm_format:08x}): lseek(SEEK_END) = {raw} ({}); not a dma-buf?",
                    errno_desc(e)
                );
                return ptr::null_mut();
            }
        };
        let Ok(size_usize) = usize::try_from(size) else {
            log_err!(
                "import fd {buf_fd} ({width}x{height} fmt 0x{drm_format:08x}): {size} bytes exceeds this process's address space"
            );
            set_errno(const_c_int(EFBIG));
            return ptr::null_mut();
        };
        let dup_fd = match dup_fd_cloexec(buf_fd) {
            Ok(fd) => fd,
            Err(e) => {
                log_err!("import fd {buf_fd}: dup: {}", errno_desc(e));
                set_errno(e);
                return ptr::null_mut();
            }
        };
        let dup_raw = dup_fd.as_raw();
        let bo = Box::new(GbmBo {
            fd: dup_fd,
            size,
            size_usize,
            modifier,
            width,
            height,
            stride,
            drm_format,
            rdev: dev.and_then(|d| d.rdev),
            bound,
            failed: FailFlag::default(),
            linear_maps: AtomicU32::new(0),
            has_tiled: AtomicBool::new(false),
            tiled: Mutex::new(None),
        });
        let raw = Box::into_raw(bo).cast::<gbm_bo>();
        log_trace!(
            "import fd {buf_fd} -> bo {raw:p} (fd {dup_raw}) {width}x{height} fmt 0x{drm_format:08x} stride {stride} modifier 0x{modifier:016x} size {size}"
        );
        raw
    })
}

unsafe extern "C" fn nvg_free(gbm_bo: *mut gbm_bo) {
    guard_or_abort::<GrallocPanicLog, _>("free", || {
        let ptr = gbm_bo.cast::<GbmBo>();
        if ptr.is_null() || !ptr.is_aligned() {
            return;
        }
        // SAFETY: `ptr` was allocated by `Box::into_raw` in `nvg_import` and is reclaimed once here.
        let mut bo = unsafe { Box::from_raw(ptr) };
        log_trace!("free bo {gbm_bo:p} (fd {})", bo.fd.as_raw());
        // Relaxed: diagnostic counter only.
        let live = bo.linear_maps.load(Ordering::Relaxed);
        if live != 0 {
            log_err!(
                "free bo {gbm_bo:p}: {live} CPU mapping(s) still live (unmap never called); the dma-buf stays allocated until they are unmapped"
            );
        }
        if bo.bound.is_current() {
            xfer::release_bo_tiled(&mut bo);
        }
    });
}

fn map_entry(
    gbm_bo: *mut gbm_bo,
    w: c_int,
    h: c_int,
    raw_flags: u32,
    addr: *mut *mut c_void,
    map_data: *mut *mut c_void,
) {
    if !addr.is_null() && addr.is_aligned() {
        // SAFETY: `addr` is non-null, aligned, and caller-provided out-parameter.
        unsafe { addr.write(map_failed()) };
    }
    if !map_data.is_null() && map_data.is_aligned() {
        // SAFETY: `map_data` is non-null, aligned, and caller-provided out-parameter.
        unsafe { map_data.write(ptr::null_mut()) };
    }
    if addr.is_null() || !addr.is_aligned() || map_data.is_null() || !map_data.is_aligned() {
        log_err!("map {w}x{h}: null or misaligned out-parameters");
        set_errno(const_c_int(EINVAL));
        return;
    }

    // SAFETY: `gbm_bo` is either null or a live `GbmBo` from `nvg_import`.
    let bo = unsafe { bo_from_raw(gbm_bo) };
    let failable = opt_failable(bo);

    guard::<GrallocPanicLog, _>(
        "map",
        failable,
        || {
            set_errno(const_c_int(EIO));
        },
        || {
            let flags = match MapFlags::try_from(raw_flags) {
                Ok(f) => f,
                Err(err) => {
                    log_err!("map {w}x{h}: {err}: EINVAL");
                    set_errno(const_c_int(EINVAL));
                    return;
                }
            };
            let Some(bo) = bo else {
                log_err!("map {w}x{h}: buffer was never imported (import failed earlier)");
                set_errno(const_c_int(EINVAL));
                return;
            };
            if !bo.bound.is_current() {
                log_err!(
                    "map bo {gbm_bo:p}: buffer imported by pid {} used in a forked child",
                    bo.bound.creator_pid()
                );
                set_errno(const_c_int(gralloc_sys::ENODEV));
                return;
            }

            if bo.modifier != GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR {
                match xfer::map_tiled(bo, flags) {
                    Ok((stg_ptr, stg_size)) => {
                        let cookie = Box::into_raw(Box::new(GbmMap {
                            addr: stg_ptr,
                            size: stg_size,
                            kind: MapKind::Tiled,
                            flags,
                        }))
                        .cast::<c_void>();
                        // SAFETY: `addr` was validated non-null and aligned above.
                        unsafe { addr.write(stg_ptr) };
                        // SAFETY: `map_data` was validated non-null and aligned above.
                        unsafe { map_data.write(cookie) };
                    }
                    Err(e) => set_errno(e),
                }
                return;
            }

            let mapped = match mmap_dmabuf(bo.fd.as_raw(), bo.size_usize) {
                Ok(p) => p,
                Err(e) => {
                    log_err!(
                        "map bo {gbm_bo:p}: mmap(fd {}, {} bytes): {}",
                        bo.fd.as_raw(),
                        bo.size,
                        errno_desc(e)
                    );
                    set_errno(e);
                    return;
                }
            };

            let sync_flags = u64::from(DMA_BUF_SYNC_START) | flags.dma_buf_sync_dir();
            if let Err(e) = dma_buf_sync(bo.fd.as_raw(), sync_flags) {
                log_err!(
                    "map bo {gbm_bo:p}: DMA_BUF_IOCTL_SYNC(START|0x{:x}): {}",
                    flags.raw(),
                    errno_desc(e)
                );
                // SAFETY: `mapped` was just returned by `mmap_dmabuf` with length `bo.size_usize`.
                if let Err(unmap_err) = unsafe { munmap_dmabuf(mapped, bo.size_usize) } {
                    log_err!(
                        "map bo {gbm_bo:p}: cleanup munmap({mapped:p}) failed: {}",
                        errno_desc(unmap_err)
                    );
                }
                set_errno(e);
                return;
            }

            let cookie = Box::into_raw(Box::new(GbmMap {
                addr: mapped,
                size: bo.size_usize,
                kind: MapKind::Linear,
                flags,
            }))
            .cast::<c_void>();
            // Relaxed: diagnostic counter only.
            bo.linear_maps.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `addr` was validated non-null and aligned above.
            unsafe { addr.write(mapped) };
            // SAFETY: `map_data` was validated non-null and aligned above.
            unsafe { map_data.write(cookie) };
            log_trace!("map bo {gbm_bo:p} -> {mapped:p} ({} bytes)", bo.size_usize);
        },
    );
}

fn unmap_entry(gbm_bo: *mut gbm_bo, map_data: *mut c_void, raw_flags: u32) {
    // SAFETY: `gbm_bo` is either null or a live `GbmBo` from `nvg_import`.
    let bo = unsafe { bo_from_raw(gbm_bo) };
    let failable = opt_failable(bo);

    guard::<GrallocPanicLog, _>(
        "unmap",
        failable,
        || (),
        || {
            let (flags_mask, unknown) = MapFlagsMask::split_raw(raw_flags);
            if unknown != 0 {
                log_err!("unmap: unknown access flags 0x{unknown:x} ignored");
            }
            let map_ptr = map_data.cast::<GbmMap>();
            let Some(bo) = bo else {
                log_err!("unmap: bo {gbm_bo:p} map_data {map_data:p}");
                return;
            };
            if map_ptr.is_null() || !map_ptr.is_aligned() {
                log_err!("unmap: bo {gbm_bo:p} map_data {map_data:p}");
                return;
            }
            // SAFETY: `map_ptr` was allocated by `Box::into_raw` in `map_entry` and is reclaimed once here.
            let mapping = unsafe { Box::from_raw(map_ptr) };

            match mapping.kind {
                MapKind::Tiled => {
                    xfer::unmap_tiled(bo, mapping.addr, mapping.flags, flags_mask);
                }
                MapKind::Linear => {
                    let effective = mapping.flags.widen(flags_mask);
                    let sync_flags = u64::from(DMA_BUF_SYNC_END) | effective.dma_buf_sync_dir();
                    if let Err(e) = dma_buf_sync(bo.fd.as_raw(), sync_flags) {
                        log_err!(
                            "unmap bo {gbm_bo:p}: DMA_BUF_IOCTL_SYNC(END|0x{:x}): {}",
                            effective.raw(),
                            errno_desc(e)
                        );
                    }
                    // SAFETY: `mapping.addr..+mapping.size` is a live mapping from `mmap_dmabuf`.
                    match unsafe { munmap_dmabuf(mapping.addr, mapping.size) } {
                        Ok(()) => {
                            // Relaxed: diagnostic counter only.
                            bo.linear_maps.fetch_sub(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            log_err!(
                                "unmap bo {gbm_bo:p}: munmap({:p}): {}",
                                mapping.addr,
                                errno_desc(e)
                            );
                        }
                    }
                    log_trace!("unmap bo {gbm_bo:p} ({:p})", mapping.addr);
                }
            }
        },
    );
}

unsafe extern "C" fn nvg_map(
    gbm_bo: *mut gbm_bo,
    w: c_int,
    h: c_int,
    addr: *mut *mut c_void,
    map_data: *mut *mut c_void,
) {
    map_entry(gbm_bo, w, h, MapFlags::READ_WRITE.raw(), addr, map_data);
}

unsafe extern "C" fn nvg_unmap(gbm_bo: *mut gbm_bo, map_data: *mut c_void) {
    unmap_entry(gbm_bo, map_data, MapFlags::READ_WRITE.raw());
}

unsafe extern "C" fn nvg_map_flags(
    gbm_bo: *mut gbm_bo,
    w: c_int,
    h: c_int,
    flags: u32,
    addr: *mut *mut c_void,
    map_data: *mut *mut c_void,
) {
    map_entry(gbm_bo, w, h, flags, addr, map_data);
}

unsafe extern "C" fn nvg_unmap_flags(gbm_bo: *mut gbm_bo, map_data: *mut c_void, flags: u32) {
    unmap_entry(gbm_bo, map_data, flags);
}

unsafe extern "C" fn nvg_plane_layout(
    gbm: *mut gbm_device,
    drm_format: u32,
    width: u32,
    height: u32,
    num_planes: u32,
    strides: *const u32,
    offsets: *mut u32,
    total_size: *mut u64,
) -> c_int {
    let einval = -const_c_int(EINVAL);
    // SAFETY: `gbm` is checked for null/alignment and lives for the call.
    let dev = unsafe { device_from_raw(gbm) };
    let failable = opt_failable(dev);

    guard::<GrallocPanicLog, _>(
        "plane_layout",
        failable,
        || -const_c_int(EIO),
        || {
            if gralloc_logic::format::MultiPlanarFormat::try_from(drm_format).is_err() {
                log_err!(
                    "plane_layout {width}x{height}: DRM format 0x{drm_format:08x} has no multi-planar Vulkan format here (NV12 and P010 only)"
                );
                return einval;
            }
            let Some(dev) = dev else {
                log_err!(
                    "plane_layout {width}x{height} format 0x{drm_format:08x}: bad arguments ({num_planes} planes)"
                );
                return einval;
            };
            if num_planes != 2
                || width == 0
                || height == 0
                || strides.is_null()
                || !strides.is_aligned()
                || offsets.is_null()
                || !offsets.is_aligned()
                || total_size.is_null()
                || !total_size.is_aligned()
            {
                log_err!(
                    "plane_layout {width}x{height} format 0x{drm_format:08x}: bad arguments ({num_planes} planes)"
                );
                return einval;
            }
            if !dev.bound.is_current() {
                log_err!(
                    "plane_layout: device created by pid {} used in a forked child",
                    dev.bound.creator_pid()
                );
                return -const_c_int(gralloc_sys::ENODEV);
            }

            // SAFETY: caller passed `num_planes == 2` and validated non-null aligned `strides`.
            let strides_slice = unsafe { std::slice::from_raw_parts(strides, 2) };
            // SAFETY: caller passed `num_planes == 2` and validated non-null aligned `offsets`.
            let offsets_slice = unsafe { std::slice::from_raw_parts_mut(offsets, 2) };
            let mut off_arr = [offsets_slice[0], offsets_slice[1]];

            match vk::query_plane_layout(
                dev.rdev,
                drm_format,
                width,
                height,
                [strides_slice[0], strides_slice[1]],
                &mut off_arr,
            ) {
                Ok(total) => {
                    offsets_slice[0] = off_arr[0];
                    offsets_slice[1] = off_arr[1];
                    // SAFETY: `total_size` was validated non-null and aligned above.
                    unsafe { total_size.write(total) };
                    0
                }
                Err(neg_errno) => neg_errno,
            }
        },
    )
}

/// Immutable `gbm_ops` vtable wrapped for `Sync` static storage.
struct SyncGbmOps(gbm_ops);
// SAFETY: contains only plain C function pointers, never mutated after load.
unsafe impl Sync for SyncGbmOps {}

struct SyncMapFlagsOps(gbm_map_flags_ops);
// SAFETY: contains only a constant version and plain C function pointers.
unsafe impl Sync for SyncMapFlagsOps {}

struct SyncLayoutOps(gbm_layout_ops);
// SAFETY: contains only a constant version and plain C function pointers.
unsafe impl Sync for SyncLayoutOps {}

struct SyncAllocFlagsOps(gbm_alloc_flags_ops);
// SAFETY: contains only a constant version and plain C function pointers.
unsafe impl Sync for SyncAllocFlagsOps {}

static GBM_OPS: SyncGbmOps = SyncGbmOps(gbm_ops {
    get_gbm_format: Some(nvg_get_gbm_format),
    dev_create: Some(nvg_dev_create),
    dev_destroy: Some(nvg_dev_destroy),
    alloc: Some(nvg_alloc),
    import: Some(nvg_import),
    free: Some(nvg_free),
    map: Some(nvg_map),
    unmap: Some(nvg_unmap),
});

static MAP_FLAGS_OPS: SyncMapFlagsOps = SyncMapFlagsOps(gbm_map_flags_ops {
    version: GBM_MAP_FLAGS_OPS_VERSION,
    map: Some(nvg_map_flags),
    unmap: Some(nvg_unmap_flags),
});

static LAYOUT_OPS: SyncLayoutOps = SyncLayoutOps(gbm_layout_ops {
    version: GBM_LAYOUT_OPS_VERSION,
    plane_layout: Some(nvg_plane_layout),
});

static ALLOC_FLAGS_OPS: SyncAllocFlagsOps = SyncAllocFlagsOps(gbm_alloc_flags_ops {
    version: GBM_ALLOC_FLAGS_OPS_VERSION,
    alloc: Some(nvg_alloc_flags),
});

/// Return the minigbm `gbm_ops` vtable (`gbm_mesa_wrapper.h`).
///
/// The returned table is statically allocated for the process lifetime and read-only;
/// callers must not free or mutate it. Thread-safe.
#[unsafe(no_mangle)]
pub extern "C" fn get_gbm_ops() -> *mut gbm_ops {
    (&raw const GBM_OPS.0).cast_mut()
}

/// Return the optional lock access-flags extension vtable (`gbm_mesa_wrapper_map_flags.h`).
///
/// Statically allocated for the process lifetime; callers must not free it. Thread-safe.
#[unsafe(no_mangle)]
pub extern "C" fn get_gbm_map_flags_ops() -> *const gbm_map_flags_ops {
    &raw const MAP_FLAGS_OPS.0
}

/// Return the optional multi-planar layout extension vtable (`gbm_mesa_wrapper_layout.h`).
///
/// Statically allocated for the process lifetime; callers must not free it. Thread-safe.
#[unsafe(no_mangle)]
pub extern "C" fn get_gbm_layout_ops() -> *const gbm_layout_ops {
    &raw const LAYOUT_OPS.0
}

/// Return the optional allocation placement-hints extension vtable
/// (`gbm_mesa_wrapper_alloc_flags.h`).
///
/// Statically allocated for the process lifetime; callers must not free it. Thread-safe.
#[unsafe(no_mangle)]
pub extern "C" fn get_gbm_alloc_flags_ops() -> *const gbm_alloc_flags_ops {
    &raw const ALLOC_FLAGS_OPS.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use gralloc_sys::{GRALLOC_SYS_DRM_FORMAT_ABGR8888, GRALLOC_SYS_DRM_FORMAT_NV12};

    #[test]
    fn exported_ops_tables_are_populated_and_versioned() {
        let ops_ptr = get_gbm_ops();
        assert!(!ops_ptr.is_null());
        // SAFETY: `get_gbm_ops` returns a valid static `gbm_ops`.
        let ops = unsafe { &*ops_ptr };
        assert!(ops.get_gbm_format.is_some());
        assert!(ops.dev_create.is_some());
        assert!(ops.dev_destroy.is_some());
        assert!(ops.alloc.is_some());
        assert!(ops.import.is_some());
        assert!(ops.free.is_some());
        assert!(ops.map.is_some());
        assert!(ops.unmap.is_some());

        // SAFETY: static vtables returned by exported entry points.
        let mf = unsafe { &*get_gbm_map_flags_ops() };
        assert_eq!(mf.version, GBM_MAP_FLAGS_OPS_VERSION);
        assert!(mf.map.is_some() && mf.unmap.is_some());

        // SAFETY: static vtable returned by exported entry point.
        let lo = unsafe { &*get_gbm_layout_ops() };
        assert_eq!(lo.version, GBM_LAYOUT_OPS_VERSION);
        assert!(lo.plane_layout.is_some());

        // SAFETY: static vtable returned by exported entry point.
        let af = unsafe { &*get_gbm_alloc_flags_ops() };
        assert_eq!(af.version, GBM_ALLOC_FLAGS_OPS_VERSION);
        assert!(af.alloc.is_some());
    }

    #[test]
    fn format_entry_and_null_guards_behave_safely() {
        // SAFETY: `nvg_get_gbm_format` is a pure function.
        let abgr = unsafe { nvg_get_gbm_format(GRALLOC_SYS_DRM_FORMAT_ABGR8888) };
        assert_eq!(abgr, GRALLOC_SYS_DRM_FORMAT_ABGR8888);
        // SAFETY: `nvg_get_gbm_format` is a pure function.
        let nv12 = unsafe { nvg_get_gbm_format(GRALLOC_SYS_DRM_FORMAT_NV12) };
        assert_eq!(nv12, 0);

        // Null args / null device rejected with -EINVAL.
        // SAFETY: testing null-pointer rejection at FFI boundary.
        let rc_alloc = unsafe { nvg_alloc(ptr::null_mut()) };
        assert_eq!(rc_alloc, -const_c_int(EINVAL));
        // SAFETY: testing null-pointer rejection at FFI boundary.
        let rc_flags = unsafe { nvg_alloc_flags(ptr::null_mut(), 0) };
        assert_eq!(rc_flags, -const_c_int(EINVAL));
        // SAFETY: testing null-pointer rejection at FFI boundary.
        let rc_layout = unsafe {
            nvg_plane_layout(
                ptr::null_mut(),
                GRALLOC_SYS_DRM_FORMAT_NV12,
                1920,
                1080,
                2,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(rc_layout, -const_c_int(EINVAL));

        // Null destroy/free/unmap are safe no-ops.
        // SAFETY: null pointers are explicitly accepted as no-ops.
        unsafe { nvg_dev_destroy(ptr::null_mut()) };
        // SAFETY: null pointers are explicitly accepted as no-ops.
        unsafe { nvg_free(ptr::null_mut()) };
        // SAFETY: null pointers are explicitly accepted as no-ops.
        unsafe { nvg_unmap(ptr::null_mut(), ptr::null_mut()) };
    }

    #[test]
    fn map_flags_validation_sets_errno_and_map_failed() {
        let mut addr = ptr::null_mut();
        let mut md = ptr::without_provenance_mut::<c_void>(0x1000);
        // SAFETY: valid local out-pointers, null bo, invalid flags (0 and 0x4).
        unsafe { nvg_map_flags(ptr::null_mut(), 16, 16, 0, &raw mut addr, &raw mut md) };
        assert_eq!(addr, map_failed());
        assert!(md.is_null());
        assert_eq!(os::last_errno(), const_c_int(EINVAL));

        addr = ptr::null_mut();
        md = ptr::without_provenance_mut::<c_void>(0x1000);
        // SAFETY: valid local out-pointers, null bo, invalid flag 0x4.
        unsafe { nvg_map_flags(ptr::null_mut(), 16, 16, 0x4, &raw mut addr, &raw mut md) };
        assert_eq!(addr, map_failed());
        assert!(md.is_null());
        assert_eq!(os::last_errno(), const_c_int(EINVAL));
    }

    #[test]
    fn dev_create_with_negative_fd_and_unknown_alloc_flag_fail_cleanly() {
        // SAFETY: negative fd is explicitly tolerated by `nvg_dev_create` (rdev = None).
        let dev = unsafe { nvg_dev_create(-1) };
        assert!(!dev.is_null());

        let mut args = alloc_args {
            gbm: dev,
            width: 64,
            height: 64,
            drm_format: GRALLOC_SYS_DRM_FORMAT_ABGR8888,
            use_scanout: false,
            force_linear: true,
            needs_map_stride: true,
            out_fd: 0,
            out_stride: 0,
            out_modifier: 0,
            out_map_stride: 0,
        };
        // Unknown allocation flag bit 0x2 must fail with -EINVAL before touching Vulkan.
        // SAFETY: `args` and `dev` are valid live pointers.
        let rc_bad_flag = unsafe { nvg_alloc_flags(&raw mut args, 0x2) };
        assert_eq!(rc_bad_flag, -const_c_int(EINVAL));

        // Non-whitelisted format and empty extent fail with -EINVAL and reset out_fd to -1.
        args.drm_format = GRALLOC_SYS_DRM_FORMAT_NV12;
        args.out_fd = 99;
        // SAFETY: `args` and `dev` are valid live pointers.
        let rc_bad_fmt = unsafe { nvg_alloc(&raw mut args) };
        assert_eq!(rc_bad_fmt, -const_c_int(EINVAL));
        assert_eq!(args.out_fd, -1);

        args.drm_format = GRALLOC_SYS_DRM_FORMAT_ABGR8888;
        args.width = 0;
        args.out_fd = 99;
        // SAFETY: `args` and `dev` are valid live pointers.
        let rc_empty = unsafe { nvg_alloc(&raw mut args) };
        assert_eq!(rc_empty, -const_c_int(EINVAL));
        assert_eq!(args.out_fd, -1);

        // plane_layout rejects non-YUV format and wrong plane count before touching Vulkan.
        let strides = [64u32, 64u32];
        let mut offsets = [0u32, 4096u32];
        let mut total = 0u64;
        // SAFETY: valid local arrays and live `dev`.
        let rc_pl_fmt = unsafe {
            nvg_plane_layout(
                dev,
                GRALLOC_SYS_DRM_FORMAT_ABGR8888,
                64,
                64,
                2,
                strides.as_ptr(),
                offsets.as_mut_ptr(),
                &raw mut total,
            )
        };
        assert_eq!(rc_pl_fmt, -const_c_int(EINVAL));
        // SAFETY: valid local arrays and live `dev`.
        let rc_pl_cnt = unsafe {
            nvg_plane_layout(
                dev,
                GRALLOC_SYS_DRM_FORMAT_NV12,
                64,
                64,
                3,
                strides.as_ptr(),
                offsets.as_mut_ptr(),
                &raw mut total,
            )
        };
        assert_eq!(rc_pl_cnt, -const_c_int(EINVAL));

        // Failed device rejects subsequent calls immediately through `nv_ffi::guard`.
        // SAFETY: `dev` is a live `GbmDevice`.
        let dev_ref = unsafe { device_from_raw(dev) }.expect("live device");
        dev_ref.mark_failed();
        // SAFETY: `args` and `dev` are valid live pointers.
        let rc_failed = unsafe { nvg_alloc(&raw mut args) };
        assert_eq!(rc_failed, -const_c_int(EIO));

        // SAFETY: `dev` came from `nvg_dev_create` and is freed once here.
        unsafe { nvg_dev_destroy(dev) };
    }
}
