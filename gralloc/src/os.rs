// SPDX-License-Identifier: MIT
//! OS boundary helpers: `errno`, file descriptors (`O_CLOEXEC`), `fstat`, `lseek`, `mmap`/`munmap`,
//! `DMA_BUF_IOCTL_SYNC`, and `dlopen`/`dlsym` symbol loading.
//!
//! All `unsafe` OS calls are isolated here with single-operation blocks and `SAFETY` invariants.
//! Stateless except for thread-local `errno`; callable from any thread.

use std::ffi::{CStr, c_int, c_void};

use gralloc_logic::device::DrmRdev;
use gralloc_sys::{
    EAGAIN, EINTR, F_DUPFD_CLOEXEC, F_GETFD, F_SETFD, FD_CLOEXEC, GRALLOC_SYS_DMA_BUF_IOCTL_SYNC,
    MAP_SHARED, PFN_vkVoidFunction, PROT_READ, PROT_WRITE, RTLD_LOCAL, RTLD_NOW, S_IFCHR, S_IFMT,
    SEEK_END, dma_buf_sync, stat,
};

/// Convert a small non-negative bindgen `u32` POSIX constant to `c_int` at compile time.
#[inline]
pub(crate) const fn const_c_int(v: u32) -> c_int {
    assert!(v <= i32::MAX.cast_unsigned(), "constant does not fit c_int");
    v.cast_signed()
}

/// Sentinel pointer returned by `mmap(2)` and `gbm_ops.map` on failure (`(void *)-1`).
#[inline]
pub(crate) const fn map_failed() -> *mut c_void {
    std::ptr::without_provenance_mut(usize::MAX)
}

/// Set the calling thread's `errno`.
pub(crate) fn set_errno(err: c_int) {
    #[cfg(target_os = "android")]
    let ptr = {
        // SAFETY: bionic's `__errno()` always returns a valid non-null thread-local pointer.
        unsafe { gralloc_sys::__errno() }
    };
    #[cfg(not(target_os = "android"))]
    let ptr = {
        // SAFETY: glibc's `__errno_location()` always returns a valid non-null thread-local pointer.
        unsafe { gralloc_sys::__errno_location() }
    };
    if !ptr.is_null() {
        // SAFETY: `ptr` points to this thread's aligned `c_int` errno slot.
        unsafe { ptr.write(err) };
    }
}

/// Read the calling thread's current `errno` (falling back to `EIO` if unset).
pub(crate) fn last_errno() -> c_int {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or_else(|| const_c_int(gralloc_sys::EIO))
}

/// Format an errno value as a human-readable OS error string.
pub(crate) fn errno_desc(err: c_int) -> std::io::Error {
    std::io::Error::from_raw_os_error(err)
}

/// Owned file descriptor closed on `Drop`.
#[derive(Debug)]
pub(crate) struct OwnedFd {
    fd: Option<c_int>,
}

impl OwnedFd {
    /// Wrap a newly opened/exported non-negative file descriptor.
    pub(crate) fn from_raw(fd: c_int) -> Option<Self> {
        (fd >= 0).then_some(Self { fd: Some(fd) })
    }

    /// Borrow the underlying raw descriptor.
    #[inline]
    pub(crate) fn as_raw(&self) -> c_int {
        self.fd.unwrap_or(-1)
    }

    /// Transfer ownership of the descriptor to the caller without closing it.
    pub(crate) fn into_raw(mut self) -> c_int {
        self.fd.take().unwrap_or(-1)
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if let Some(fd) = self.fd.take()
            && fd >= 0
        {
            // SAFETY: `OwnedFd` exclusively owns this open file descriptor.
            let _: c_int = unsafe { gralloc_sys::close(fd) };
        }
    }
}

/// Inspect `fd` via `fstat(2)` and return its `(major, minor)` if it is a character device.
pub(crate) fn fstat_chr_rdev(fd: c_int) -> Option<DrmRdev> {
    if fd < 0 {
        return None;
    }
    let mut st = std::mem::MaybeUninit::<stat>::zeroed();
    // SAFETY: `st` points to writable aligned storage for `struct stat`.
    let rc = unsafe { gralloc_sys::fstat(fd, st.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `fstat` returned 0 and initialized `st`.
    let st = unsafe { st.assume_init() };
    if (st.st_mode & S_IFMT) != S_IFCHR {
        return None;
    }
    DrmRdev::from_linux_dev_t(st.st_rdev)
}

/// Measure a dma-buf's byte length with `lseek(fd, 0, SEEK_END)`.
pub(crate) fn lseek_end_size(fd: c_int) -> Result<u64, (i64, c_int)> {
    // SAFETY: `lseek` has no memory-safety preconditions; invalid `fd` returns -1/EBADF.
    let size = unsafe { gralloc_sys::lseek(fd, 0, const_c_int(SEEK_END)) };
    if size <= 0 {
        return Err((size, last_errno()));
    }
    Ok(size.cast_unsigned())
}

/// Duplicate `fd` with `F_DUPFD_CLOEXEC` (RUST.md §13: never leak descriptors across `exec`).
pub(crate) fn dup_fd_cloexec(fd: c_int) -> Result<OwnedFd, c_int> {
    let min_fd: c_int = 0;
    // SAFETY: `fcntl(F_DUPFD_CLOEXEC, 0)` takes one integer arg and has no pointer preconditions.
    let dup = unsafe { gralloc_sys::fcntl(fd, const_c_int(F_DUPFD_CLOEXEC), min_fd) };
    OwnedFd::from_raw(dup).ok_or_else(last_errno)
}

/// Ensure `FD_CLOEXEC` is set on an externally created descriptor (e.g. from `vkGetMemoryFdKHR`).
pub(crate) fn ensure_fd_cloexec(fd: c_int) {
    // SAFETY: `fcntl(F_GETFD)` takes no extra arguments.
    let fl = unsafe { gralloc_sys::fcntl(fd, const_c_int(F_GETFD)) };
    let cloexec = const_c_int(FD_CLOEXEC);
    if fl >= 0 && (fl & cloexec) == 0 {
        // SAFETY: `fcntl(F_SETFD, flags)` takes one integer argument.
        let _: c_int = unsafe { gralloc_sys::fcntl(fd, const_c_int(F_SETFD), fl | cloexec) };
    }
}

/// Map a linear dma-buf into the calling process (`PROT_READ | PROT_WRITE`, `MAP_SHARED`).
///
/// The returned pointer belongs to GPU/cross-process memory; callers must never construct a
/// Rust `&T` or `&mut T` over it (RUST.md §3) and must unmap it with [`munmap_dmabuf`].
pub(crate) fn mmap_dmabuf(fd: c_int, size: usize) -> Result<*mut c_void, c_int> {
    let prot = const_c_int(PROT_READ | PROT_WRITE);
    let flags = const_c_int(MAP_SHARED);
    // SAFETY: `addr` is NULL so the kernel chooses the mapping address; `fd` is a live dma-buf.
    let ptr = unsafe { gralloc_sys::mmap(std::ptr::null_mut(), size, prot, flags, fd, 0) };
    if ptr == map_failed() {
        return Err(last_errno());
    }
    Ok(ptr)
}

/// Unmap a dma-buf mapping previously created by [`mmap_dmabuf`].
///
/// # Safety
/// `addr` and `size` must come from a live mapping returned by [`mmap_dmabuf`] that has not yet
/// been unmapped, and no references or pointers into that mapping may be dereferenced afterwards.
pub(crate) unsafe fn munmap_dmabuf(addr: *mut c_void, size: usize) -> Result<(), c_int> {
    // SAFETY: caller guarantees `addr..addr+size` is a live mapping from `mmap_dmabuf`.
    let rc = unsafe { gralloc_sys::munmap(addr, size) };
    if rc != 0 {
        return Err(last_errno());
    }
    Ok(())
}

/// Issue `DMA_BUF_IOCTL_SYNC` on `fd`, retrying on `EINTR` or `EAGAIN`.
pub(crate) fn dma_buf_sync(fd: c_int, flags: u64) -> Result<(), c_int> {
    let mut sync = dma_buf_sync { flags };
    let eintr = const_c_int(EINTR);
    let eagain = const_c_int(EAGAIN);

    #[cfg(target_os = "android")]
    let req: c_int = const_c_int(GRALLOC_SYS_DMA_BUF_IOCTL_SYNC);
    #[cfg(not(target_os = "android"))]
    let req: std::ffi::c_ulong = std::ffi::c_ulong::from(GRALLOC_SYS_DMA_BUF_IOCTL_SYNC);

    loop {
        // SAFETY: `DMA_BUF_IOCTL_SYNC` reads one `struct dma_buf_sync` at `&raw mut sync`.
        let rc = unsafe { gralloc_sys::ioctl(fd, req, &raw mut sync) };
        if rc == 0 {
            return Ok(());
        }
        let err = last_errno();
        if err != eintr && err != eagain {
            return Err(err);
        }
    }
}

/// Process-lifetime handle returned by `dlopen(..., RTLD_NOW | RTLD_LOCAL)`.
///
/// Intentionally never `dlclose`d: the ICD spawns background threads that do not survive unload.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IcdLibrary(*mut c_void);

// SAFETY: a `dlopen` handle is an opaque process-wide dynamic loader token safe to pass across threads.
unsafe impl Send for IcdLibrary {}
// SAFETY: `dlsym` on a loaded library handle is thread-safe per POSIX.
unsafe impl Sync for IcdLibrary {}

impl IcdLibrary {
    /// Load a shared library by SONAME with `RTLD_NOW | RTLD_LOCAL`.
    pub(crate) fn open(soname: &CStr) -> Result<Self, String> {
        let mode = const_c_int(RTLD_NOW | RTLD_LOCAL);
        // SAFETY: `soname` is a valid NUL-terminated C string.
        let handle = unsafe { gralloc_sys::dlopen(soname.as_ptr(), mode) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns either NULL or a NUL-terminated diagnostic string.
            let err_ptr = unsafe { gralloc_sys::dlerror() };
            let msg = if err_ptr.is_null() {
                String::from("unknown dlopen error")
            } else {
                // SAFETY: `err_ptr` is non-null and NUL-terminated per POSIX `dlerror`.
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(msg);
        }
        Ok(Self(handle))
    }

    /// Resolve a symbol from this library to its declared C function-pointer type.
    ///
    /// # Safety
    /// `F` must be a non-null `unsafe extern "C" fn(...)` matching the exact C prototype of
    /// `symbol` in the Vulkan ICD headers (`<vulkan/vk_icd.h>` / `<vulkan/vulkan_core.h>`).
    pub(crate) unsafe fn resolve_fn<F: Copy>(self, symbol: &CStr) -> Option<F> {
        // SAFETY: `self.0` is a valid `dlopen` handle and `symbol` is a NUL-terminated C string.
        let raw = unsafe { gralloc_sys::dlsym(self.0, symbol.as_ptr()) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is non-null and the caller guarantees `F` matches the symbol's C signature.
        Some(unsafe { cast_dynamic_fn_ptr(raw) })
    }
}

/// Convert a non-null Vulkan `PFN_vkVoidFunction` (`vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`)
/// to its declared `unsafe extern "C" fn(...)` type.
///
/// # Safety
/// `F` must be a non-null `unsafe extern "C" fn(...)` matching the exact C prototype of the
/// queried Vulkan command in `<vulkan/vulkan_core.h>`.
pub(crate) unsafe fn cast_vk_proc<F: Copy>(proc: PFN_vkVoidFunction) -> Option<F> {
    let f = proc?;
    // SAFETY: `f` is non-null and the caller guarantees `F` matches the Vulkan command prototype.
    Some(unsafe { cast_dynamic_fn_ptr(f) })
}

/// Single dynamic-symbol function-pointer conversion helper for this crate (RUST.md §2).
///
/// Rust provides no safe cast from a `dlsym` `*mut c_void` or Vulkan `PFN_vkVoidFunction` to a
/// typed `unsafe extern "C" fn(...)`. Both sizes and alignments are asserted equal at compile time.
///
/// # Safety
/// `src` must be a valid non-null function address whose ABI and signature match `Dst` exactly.
unsafe fn cast_dynamic_fn_ptr<Src: Copy, Dst: Copy>(src: Src) -> Dst {
    const {
        assert!(size_of::<Src>() == size_of::<Dst>());
        assert!(align_of::<Src>() == align_of::<Dst>());
    }
    // SAFETY: `Src` and `Dst` have identical size and alignment (asserted above) and the caller
    // guarantees `src` is the exact function address declared for `Dst`.
    unsafe { std::mem::transmute_copy::<Src, Dst>(&src) }
}

/// Convert a C `char` buffer (possibly without trailing NUL) to a lossy Rust `String`.
pub(crate) fn c_buf_to_string(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.cast_unsigned())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Compare a fixed-size C `char` array (NUL-terminated) against a byte string without NUL.
pub(crate) fn c_buf_eq_cstr(buf: &[std::ffi::c_char], target: &CStr) -> bool {
    let target_bytes = target.to_bytes();
    let mut i = 0;
    while i < buf.len() {
        let Some(&c) = buf.get(i) else {
            return false;
        };
        let b = c.cast_unsigned();
        if b == 0 {
            return i == target_bytes.len();
        }
        if target_bytes.get(i).copied() != Some(b) {
            return false;
        }
        i += 1;
    }
    i == target_bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_buf_helpers_handle_nul_and_full_buffers() {
        let mut buf: [std::ffi::c_char; 8] = [0; 8];
        for (dst, &b) in buf.iter_mut().zip(b"VK_EXT".iter()) {
            *dst = b.cast_signed();
        }
        assert!(c_buf_eq_cstr(&buf, c"VK_EXT"));
        assert!(!c_buf_eq_cstr(&buf, c"VK_EX"));
        assert!(!c_buf_eq_cstr(&buf, c"VK_EXT2"));
        assert_eq!(c_buf_to_string(&buf), "VK_EXT");
    }

    #[test]
    fn errno_roundtrip_and_map_failed() {
        let einval = const_c_int(gralloc_sys::EINVAL);
        set_errno(einval);
        assert_eq!(last_errno(), einval);
        assert_eq!(map_failed().addr(), usize::MAX);
    }

    #[test]
    fn cast_dynamic_fn_ptr_roundtrips_fn_pointer() {
        unsafe extern "C" fn add_one(x: i32) -> i32 {
            x + 1
        }
        let fn_item: unsafe extern "C" fn(i32) -> i32 = add_one;
        // SAFETY: converting `add_one` to `PFN_vkVoidFunction`'s non-null payload for round-trip test.
        let erased: unsafe extern "C" fn() = unsafe { cast_dynamic_fn_ptr(fn_item) };
        // SAFETY: `erased` originated from `add_one` with signature `unsafe extern "C" fn(i32) -> i32`.
        let restored: unsafe extern "C" fn(i32) -> i32 =
            unsafe { cast_vk_proc(Some(erased)) }.expect("non-null proc");
        // SAFETY: calling `add_one(41)` has no preconditions.
        let out = unsafe { restored(41) };
        assert_eq!(out, 42);
    }
}
