// SPDX-License-Identifier: MIT
//! Safe wrapper around `libgbm_mesa_wrapper.so`'s `gbm_ops`, `gbm_map_flags_ops`, and
//! `gbm_alloc_flags_ops` C ABIs loaded via `dlopen`.

use std::ffi::{c_int, c_void};
use std::os::fd::RawFd;
use std::ptr;

use gralloc_sys::{
    GBM_ALLOC_FLAGS_OPS_VERSION, GBM_MAP_FLAGS_OPS_VERSION, alloc_args, gbm_alloc_flags_ops,
    gbm_bo, gbm_device, gbm_map_flags_ops, gbm_ops,
};
use vk_probes::dl::DynLib;

type GetGbmOpsFn = unsafe extern "C" fn() -> *mut gbm_ops;
type GetMapFlagsOpsFn = unsafe extern "C" fn() -> *const gbm_map_flags_ops;
type GetAllocFlagsOpsFn = unsafe extern "C" fn() -> *const gbm_alloc_flags_ops;

/// Loaded `libgbm_mesa_wrapper.so` handle and its exported vtables.
#[derive(Debug)]
pub struct GbmLib {
    _lib: DynLib,
    ops: *const gbm_ops,
    map_flags_ops: Option<*const gbm_map_flags_ops>,
    alloc_flags_ops: Option<*const gbm_alloc_flags_ops>,
}

// SAFETY: The vtables returned by `libgbm_mesa_wrapper.so` are static immutable function-pointer
// tables safe to share across threads (`alloc-test` exercises concurrent `ops->alloc`).
unsafe impl Send for GbmLib {}
// SAFETY: See `Send` impl above.
unsafe impl Sync for GbmLib {}

impl GbmLib {
    /// Opens `lib_path` via `dlopen` and resolves `get_gbm_ops` plus optional extension tables.
    ///
    /// # Errors
    /// Returns an error string if `dlopen` or `get_gbm_ops` resolution fails.
    pub fn open(lib_path: &str) -> Result<Self, String> {
        let lib = DynLib::open(lib_path)?;
        // SAFETY: `get_gbm_ops` has signature `struct gbm_ops *(*)(void)`.
        let get_ops: GetGbmOpsFn = unsafe { lib.dlsym_fn(c"get_gbm_ops") }
            .ok_or_else(|| "missing symbol get_gbm_ops".to_owned())?;
        // SAFETY: `get_gbm_ops` returns a static pointer to `gbm_ops` or null.
        let ops = unsafe { get_ops() };
        if ops.is_null() {
            return Err("get_gbm_ops returned NULL".to_owned());
        }

        // SAFETY: `get_gbm_map_flags_ops` has signature `const struct gbm_map_flags_ops *(*)(void)`.
        let map_flags_ops = unsafe { lib.dlsym_fn::<GetMapFlagsOpsFn>(c"get_gbm_map_flags_ops") }
            .and_then(|f| {
                // SAFETY: returns a static table pointer or null.
                let p = unsafe { f() };
                (!p.is_null()).then_some(p)
            });

        // SAFETY: `get_gbm_alloc_flags_ops` has signature `const struct gbm_alloc_flags_ops *(*)(void)`.
        let alloc_flags_ops =
            unsafe { lib.dlsym_fn::<GetAllocFlagsOpsFn>(c"get_gbm_alloc_flags_ops") }.and_then(
                |f| {
                    // SAFETY: returns a static table pointer or null.
                    let p = unsafe { f() };
                    (!p.is_null()).then_some(p)
                },
            );

        Ok(Self {
            _lib: lib,
            ops,
            map_flags_ops,
            alloc_flags_ops,
        })
    }

    /// Reference to the core `gbm_ops` vtable.
    pub fn ops(&self) -> &gbm_ops {
        // SAFETY: `self.ops` was verified non-null and remains valid while `self._lib` is loaded.
        unsafe { &*self.ops }
    }

    /// Reference to `gbm_map_flags_ops` if exported with a matching version.
    pub fn map_flags_ops(&self) -> Option<&gbm_map_flags_ops> {
        let p = self.map_flags_ops?;
        // SAFETY: `p` is non-null and lives as long as `self._lib`.
        let t = unsafe { &*p };
        (t.version == GBM_MAP_FLAGS_OPS_VERSION && t.map.is_some() && t.unmap.is_some())
            .then_some(t)
    }

    /// Raw `gbm_map_flags_ops` version (`0` if not exported).
    pub fn map_flags_version(&self) -> u32 {
        self.map_flags_ops.map_or(0, |p| {
            // SAFETY: `p` is non-null and lives as long as `self._lib`.
            unsafe { (*p).version }
        })
    }

    /// Reference to `gbm_alloc_flags_ops` if exported with a matching version.
    pub fn alloc_flags_ops(&self) -> Option<&gbm_alloc_flags_ops> {
        let p = self.alloc_flags_ops?;
        // SAFETY: `p` is non-null and lives as long as `self._lib`.
        let t = unsafe { &*p };
        (t.version == GBM_ALLOC_FLAGS_OPS_VERSION && t.alloc.is_some()).then_some(t)
    }

    /// Raw `gbm_alloc_flags_ops` version (`0` if not exported).
    pub fn alloc_flags_version(&self) -> u32 {
        self.alloc_flags_ops.map_or(0, |p| {
            // SAFETY: `p` is non-null and lives as long as `self._lib`.
            unsafe { (*p).version }
        })
    }

    /// Calls `ops.get_gbm_format(drm_format)`.
    pub fn get_gbm_format(&self, drm_format: u32) -> u32 {
        let Some(f) = self.ops().get_gbm_format else {
            return 0;
        };
        // SAFETY: pure format-table query.
        unsafe { f(drm_format) }
    }

    /// Creates a `gbm_device` bound to open render-node fd `drm_fd`.
    ///
    /// # Errors
    /// Returns an error string if `dev_create` is missing or returns NULL.
    pub fn create_device(&self, drm_fd: RawFd) -> Result<GbmDevice<'_>, String> {
        let dev_create = self
            .ops()
            .dev_create
            .ok_or_else(|| "gbm_ops.dev_create is NULL".to_owned())?;
        // SAFETY: `drm_fd` is an open DRM render node fd.
        let dev = unsafe { dev_create(drm_fd) };
        if dev.is_null() {
            return Err("dev_create returned NULL".to_owned());
        }
        Ok(GbmDevice { lib: self, dev })
    }
}

/// Active `gbm_device` handle destroyed on drop.
#[derive(Debug)]
pub struct GbmDevice<'a> {
    lib: &'a GbmLib,
    dev: *mut gbm_device,
}

// SAFETY: `libgbm_mesa_wrapper.so` serialises device state internally (`alloc-test` race check).
unsafe impl Send for GbmDevice<'_> {}
// SAFETY: See `Send` impl above.
unsafe impl Sync for GbmDevice<'_> {}

impl<'a> GbmDevice<'a> {
    /// Underlying raw `gbm_device` pointer.
    pub const fn as_ptr(&self) -> *mut gbm_device {
        self.dev
    }

    /// Parent [`GbmLib`].
    pub const fn lib(&self) -> &'a GbmLib {
        self.lib
    }

    /// Allocates a buffer using either `gbm_ops.alloc` (when `alloc_flags == 0`) or
    /// `gbm_alloc_flags_ops.alloc`.
    ///
    /// # Errors
    /// Returns the negative errno code returned by `alloc`.
    pub fn alloc(
        &self,
        width: u32,
        height: u32,
        drm_format: u32,
        cpu: bool,
        scanout: bool,
        alloc_flags: u32,
    ) -> Result<alloc_args, c_int> {
        let mut args = alloc_args {
            gbm: self.dev,
            width,
            height,
            drm_format,
            use_scanout: scanout,
            force_linear: cpu,
            needs_map_stride: cpu,
            out_fd: -1,
            out_stride: 0,
            out_modifier: 0,
            out_map_stride: 0,
        };
        let rc = self.alloc_raw(&mut args, alloc_flags);
        if rc == 0 { Ok(args) } else { Err(rc) }
    }

    /// Allocates a SurfaceFlinger-style (`0xb33`) CPU-mappable GPU render target
    /// (`needs_map_stride = true, force_linear = false, use_scanout = true`).
    ///
    /// # Errors
    /// Returns the negative errno code returned by `alloc`.
    pub fn alloc_sw_render(
        &self,
        width: u32,
        height: u32,
        drm_format: u32,
    ) -> Result<alloc_args, c_int> {
        let mut args = alloc_args {
            gbm: self.dev,
            width,
            height,
            drm_format,
            use_scanout: true,
            force_linear: false,
            needs_map_stride: true,
            out_fd: -1,
            out_stride: 0,
            out_modifier: 0,
            out_map_stride: 0,
        };
        let rc = self.alloc_raw(&mut args, 0);
        if rc == 0 { Ok(args) } else { Err(rc) }
    }

    /// Calls `alloc` with caller-prepared `alloc_args` (used by concurrent race test).
    pub fn alloc_raw(&self, args: &mut alloc_args, alloc_flags: u32) -> c_int {
        args.gbm = self.dev;
        if alloc_flags != 0 {
            let Some(af) = self.lib.alloc_flags_ops() else {
                return -libc::ENOSYS;
            };
            let Some(f) = af.alloc else {
                return -libc::ENOSYS;
            };
            // SAFETY: `args` is valid and writable; `args.gbm` is a live `gbm_device`.
            unsafe { f(&raw mut *args, alloc_flags) }
        } else {
            let Some(f) = self.lib.ops().alloc else {
                return -libc::ENOSYS;
            };
            // SAFETY: `args` is valid and writable; `args.gbm` is a live `gbm_device`.
            unsafe { f(&raw mut *args) }
        }
    }

    /// Imports an existing dma-buf as a `gbm_bo` (minigbm mapper path).
    pub fn import_bo(
        &self,
        fd: RawFd,
        width: u32,
        height: u32,
        stride: u32,
        modifier: u64,
        drm_format: u32,
    ) -> Option<GbmBo<'a>> {
        let import_fn = self.lib.ops().import?;
        // SAFETY: `self.dev` is live and `fd` is a valid dma-buf descriptor.
        let bo = unsafe { import_fn(self.dev, fd, width, height, stride, modifier, drm_format) };
        if bo.is_null() {
            None
        } else {
            Some(GbmBo { lib: self.lib, bo })
        }
    }
}

impl Drop for GbmDevice<'_> {
    fn drop(&mut self) {
        if let Some(destroy) = self.lib.ops().dev_destroy {
            // SAFETY: `self.dev` is destroyed exactly once here.
            unsafe { destroy(self.dev) };
        }
    }
}

/// Imported `gbm_bo` freed on drop.
#[derive(Debug)]
pub struct GbmBo<'a> {
    lib: &'a GbmLib,
    bo: *mut gbm_bo,
}

/// Active CPU mapping returned by [`GbmBo::map`] / [`GbmBo::map_flags`].
#[derive(Debug)]
pub struct GbmMapping {
    /// Mapped linear pointer.
    pub addr: *mut u8,
    /// Opaque map-data cookie passed back to unmap.
    pub map_data: *mut c_void,
}

impl GbmBo<'_> {
    /// Maps the buffer via plain `gbm_ops.map`.
    ///
    /// # Errors
    /// Returns the OS `errno` value if `map` returns `MAP_FAILED`.
    pub fn map(&self, width: u32, height: u32) -> Result<GbmMapping, c_int> {
        let map_fn = self.lib.ops().map.ok_or(libc::ENOSYS)?;
        let mut addr: *mut c_void = libc::MAP_FAILED;
        let mut map_data: *mut c_void = ptr::null_mut();
        let w = c_int::try_from(width).unwrap_or(c_int::MAX);
        let h = c_int::try_from(height).unwrap_or(c_int::MAX);
        // SAFETY: `self.bo` is live; `addr` and `map_data` are writable out-pointers.
        unsafe { map_fn(self.bo, w, h, &raw mut addr, &raw mut map_data) };
        if addr == libc::MAP_FAILED || addr.is_null() {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            return Err(err);
        }
        Ok(GbmMapping {
            addr: addr.cast::<u8>(),
            map_data,
        })
    }

    /// Unmaps a mapping obtained from [`Self::map`].
    ///
    /// # Safety
    /// `mapping` must have been returned by [`Self::map`] on `self` and not previously unmapped.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "consumes GbmMapping by value so callers cannot reuse or double-unmap it"
    )]
    pub unsafe fn unmap(&self, mapping: GbmMapping) {
        let GbmMapping { map_data, .. } = mapping;
        if let Some(unmap_fn) = self.lib.ops().unmap {
            // SAFETY: caller guarantees `map_data` is a live cookie for `self.bo`.
            unsafe { unmap_fn(self.bo, map_data) };
        }
    }

    /// Maps the buffer via `gbm_map_flags_ops.map` (when `flags != 0`) or plain `gbm_ops.map`
    /// (when `flags == 0`).
    ///
    /// # Errors
    /// Returns `(errno, map_data_was_null)` on failure.
    pub fn map_flags(
        &self,
        width: u32,
        height: u32,
        flags: u32,
    ) -> Result<GbmMapping, (c_int, bool)> {
        let mut addr: *mut c_void = libc::MAP_FAILED;
        let mut map_data: *mut c_void = ptr::null_mut();
        let w = c_int::try_from(width).unwrap_or(c_int::MAX);
        let h = c_int::try_from(height).unwrap_or(c_int::MAX);
        if flags != 0 {
            let Some(mf) = self.lib.map_flags_ops() else {
                return Err((libc::ENOSYS, true));
            };
            let Some(map_fn) = mf.map else {
                return Err((libc::ENOSYS, true));
            };
            // SAFETY: `self.bo` is live; out-pointers are valid.
            unsafe { map_fn(self.bo, w, h, flags, &raw mut addr, &raw mut map_data) };
        } else {
            let Some(map_fn) = self.lib.ops().map else {
                return Err((libc::ENOSYS, true));
            };
            // SAFETY: `self.bo` is live; out-pointers are valid.
            unsafe { map_fn(self.bo, w, h, &raw mut addr, &raw mut map_data) };
        }
        if addr == libc::MAP_FAILED || addr.is_null() {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            return Err((err, map_data.is_null()));
        }
        Ok(GbmMapping {
            addr: addr.cast::<u8>(),
            map_data,
        })
    }

    /// Unmaps a mapping via `gbm_map_flags_ops.unmap` (when `flags != 0`) or plain `gbm_ops.unmap`.
    ///
    /// # Safety
    /// `mapping` must have been returned by [`Self::map_flags`] on `self` and not previously unmapped.
    pub unsafe fn unmap_flags(&self, mapping: GbmMapping, flags: u32) {
        if flags != 0 {
            if let Some(mf) = self.lib.map_flags_ops()
                && let Some(unmap_fn) = mf.unmap
            {
                // SAFETY: caller guarantees `mapping.map_data` is live for `self.bo`.
                unsafe { unmap_fn(self.bo, mapping.map_data, flags) };
            }
        } else {
            // SAFETY: caller guarantees `mapping` is live for `self.bo`.
            unsafe { self.unmap(mapping) };
        }
    }
}

impl Drop for GbmBo<'_> {
    fn drop(&mut self) {
        if let Some(free_fn) = self.lib.ops().free {
            // SAFETY: `self.bo` is freed once here.
            unsafe { free_fn(self.bo) };
        }
    }
}
