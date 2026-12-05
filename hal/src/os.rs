// SPDX-License-Identifier: MIT
//! OS boundary helpers: `dlopen`/`dlsym`/`dladdr`, `O_CLOEXEC` file descriptors, `lseek`,
//! `fstat`, `poll`, `mmap`/`munmap`, `clock_gettime`, `mkdir`, SPIR-V file dump, and Android
//! system properties.
//!
//! All raw OS `unsafe` calls and the crate's single dynamic-symbol function-pointer conversion
//! helper (RUST.md §2) live here. Stateless except for OS calls; callable from any thread.

use std::ffi::{CStr, CString, c_int, c_void};

use hal_sys::{
    CLOCK_MONOTONIC, Dl_info, EAGAIN, EEXIST, EINTR, EIO, F_DUPFD_CLOEXEC, MAP_SHARED, O_CLOEXEC,
    O_CREAT, O_EXCL, O_WRONLY, PFN_vkVoidFunction, POLLERR, POLLIN, POLLNVAL, PROT_READ,
    RTLD_LOCAL, RTLD_NOW, SEEK_END, SEEK_SET, pollfd, stat, timespec,
};
use nv_rm_core::conv::usize_from_u32;

/// Convert a small non-negative bindgen `u32` POSIX constant to `c_int` at compile time.
#[inline]
pub(crate) const fn const_c_int(v: u32) -> c_int {
    assert!(v <= i32::MAX.cast_unsigned(), "constant does not fit c_int");
    v.cast_signed()
}

/// Sentinel pointer returned by `mmap(2)` on failure (`(void *)-1`).
#[inline]
pub(crate) const fn map_failed() -> *mut c_void {
    std::ptr::without_provenance_mut(usize::MAX)
}

/// Read the calling thread's current `errno` (falling back to `EIO` if unset).
pub(crate) fn last_errno() -> c_int {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or_else(|| const_c_int(EIO))
}

/// Human-readable description of an `errno` value.
pub(crate) fn errno_desc(err: c_int) -> std::io::Error {
    std::io::Error::from_raw_os_error(err)
}

/// Owned file descriptor closed on `Drop`.
#[derive(Debug)]
pub(crate) struct OwnedFd {
    fd: Option<c_int>,
}

impl OwnedFd {
    /// Wrap a newly opened/duplicated non-negative file descriptor.
    pub(crate) fn from_raw(fd: c_int) -> Option<Self> {
        (fd >= 0).then_some(Self { fd: Some(fd) })
    }

    /// Borrow the underlying raw descriptor.
    #[inline]
    pub(crate) fn as_raw(&self) -> c_int {
        self.fd.unwrap_or(-1)
    }

    /// Transfer ownership to a C callee without closing the fd.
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
            let _: c_int = unsafe { hal_sys::close(fd) };
        }
    }
}

/// Close a raw non-negative file descriptor owned by the caller.
pub(crate) fn close_raw_fd(fd: c_int) {
    if fd >= 0 {
        // SAFETY: caller transfers ownership of `fd` to close.
        let _: c_int = unsafe { hal_sys::close(fd) };
    }
}

/// Duplicate `fd` with `F_DUPFD_CLOEXEC` (RUST.md §13: never leak descriptors across `exec`).
pub(crate) fn dup_fd_cloexec(fd: c_int) -> Result<OwnedFd, c_int> {
    let min_fd: c_int = 0;
    // SAFETY: `fcntl(F_DUPFD_CLOEXEC, 0)` takes one integer arg and has no pointer preconditions.
    let dup = unsafe { hal_sys::fcntl(fd, const_c_int(F_DUPFD_CLOEXEC), min_fd) };
    OwnedFd::from_raw(dup).ok_or_else(last_errno)
}

/// Measure a dma-buf's byte length with `lseek(fd, 0, SEEK_END)` and rewind to `0`.
pub(crate) fn lseek_dmabuf_size(fd: c_int) -> Result<u64, c_int> {
    if fd < 0 {
        return Err(const_c_int(hal_sys::EINVAL));
    }
    // SAFETY: `lseek` has no memory-safety preconditions; invalid `fd` returns -1.
    let end = unsafe { hal_sys::lseek(fd, 0, const_c_int(SEEK_END)) };
    if end < 0 {
        return Err(last_errno());
    }
    // SAFETY: rewinding `fd` to offset 0 has no memory-safety preconditions.
    let back = unsafe { hal_sys::lseek(fd, 0, const_c_int(SEEK_SET)) };
    if back < 0 {
        return Err(last_errno());
    }
    Ok(end.cast_unsigned())
}

/// Read `(st_dev, st_ino)` of an open file descriptor via `fstat(2)`.
pub(crate) fn fstat_dev_ino(fd: c_int) -> Option<(u64, u64)> {
    if fd < 0 {
        return None;
    }
    let mut st = std::mem::MaybeUninit::<stat>::zeroed();
    // SAFETY: `st` points to writable aligned storage for `struct stat`.
    let rc = unsafe { hal_sys::fstat(fd, st.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `fstat` returned 0 and initialised `st`.
    let st = unsafe { st.assume_init() };
    let to_u64 = |v: u64| v;
    Some((to_u64(st.st_dev), to_u64(st.st_ino)))
}

/// Poll a `sync_file` fd for `POLLIN` with an optional timeout in milliseconds (`-1` = infinite).
///
/// Retries automatically on `EINTR` (and `EAGAIN` when `retry_eagain` is set). Returns
/// `Ok(revents)` when `poll` returns `1`, `Err((rc, revents, errno))` otherwise.
pub(crate) fn poll_fd_in(
    fd: c_int,
    timeout_ms: c_int,
    retry_eagain: bool,
) -> Result<i16, (c_int, i16, c_int)> {
    let eintr = const_c_int(EINTR);
    let eagain = const_c_int(EAGAIN);
    let poll_in = i16::try_from(POLLIN).expect("POLLIN fits i16");
    let poll_err = i16::try_from(POLLERR | POLLNVAL).expect("POLLERR|POLLNVAL fits i16");
    let t0_ms = if timeout_ms >= 0 {
        monotonic_now_ms()
    } else {
        0.0
    };
    loop {
        let mut pfd = pollfd {
            fd,
            events: poll_in,
            revents: 0,
        };
        let wait_ms = if timeout_ms < 0 {
            -1
        } else {
            let elapsed = monotonic_now_ms() - t0_ms;
            let rem = f64::from(timeout_ms) - elapsed;
            if rem <= 0.0 {
                0
            } else {
                // Bounded by `timeout_ms` which is already a non-negative `c_int`.
                #[expect(
                    clippy::as_conversions,
                    clippy::cast_possible_truncation,
                    reason = "rem is clamped to (0.0, f64::from(timeout_ms)]"
                )]
                let clamped = rem.min(f64::from(timeout_ms)) as c_int;
                clamped
            }
        };
        // SAFETY: `&raw mut pfd` points to one valid `pollfd` element.
        let rc = unsafe { hal_sys::poll(&raw mut pfd, 1, wait_ms) };
        if rc < 0 {
            let e = last_errno();
            if e == eintr || (retry_eagain && e == eagain) {
                continue;
            }
            return Err((rc, pfd.revents, e));
        }
        if rc == 1 && (pfd.revents & poll_err) == 0 {
            return Ok(pfd.revents);
        }
        return Err((rc, pfd.revents, 0));
    }
}

/// Read a 4-byte little-endian `i32` from offset `offset` of a read-only `MAP_SHARED` mapping
/// (used for minigbm's gralloc4 metadata reserved region).
pub(crate) fn mmap_read_i32(fd: c_int, map_len: usize, offset: usize) -> Result<i32, c_int> {
    if offset.checked_add(4).is_none_or(|end| end > map_len) {
        return Err(const_c_int(hal_sys::EINVAL));
    }
    let prot = const_c_int(PROT_READ);
    let flags = const_c_int(MAP_SHARED);
    // SAFETY: `addr` is NULL so the kernel chooses the address; `fd` is a live metadata fd.
    let ptr = unsafe { hal_sys::mmap(std::ptr::null_mut(), map_len, prot, flags, fd, 0) };
    if ptr == map_failed() {
        return Err(last_errno());
    }
    let byte_ptr = ptr.cast::<u8>();
    // SAFETY: `offset + 4 <= map_len` was checked above; `add(offset)` stays within the mapping.
    let val_ptr = unsafe { byte_ptr.add(offset) };
    // SAFETY: `val_ptr` points to 4 readable bytes within the live read-only mapping.
    let raw_bytes = unsafe { val_ptr.cast::<[u8; 4]>().read_unaligned() };
    let val = i32::from_ne_bytes(raw_bytes);
    // SAFETY: `ptr` and `map_len` came from the `mmap` call above.
    let _: c_int = unsafe { hal_sys::munmap(ptr, map_len) };
    Ok(val)
}

/// Current `CLOCK_MONOTONIC` timestamp in nanoseconds.
pub(crate) fn monotonic_now_ns() -> u64 {
    let mut ts = timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `&raw mut ts` points to valid writable `timespec` storage.
    let _rc = unsafe { hal_sys::clock_gettime(const_c_int(CLOCK_MONOTONIC), &raw mut ts) };
    let sec = u64::try_from(ts.tv_sec).unwrap_or(0);
    let nsec = u64::try_from(ts.tv_nsec).unwrap_or(0);
    sec.saturating_mul(1_000_000_000).saturating_add(nsec)
}

/// Current `CLOCK_MONOTONIC` timestamp in milliseconds (for bounded diagnostics / waits).
pub(crate) fn monotonic_now_ms() -> f64 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "monotonic millisecond delta needs only microsecond-level float precision"
    )]
    let ms = (monotonic_now_ns() as f64) / 1e6;
    ms
}

/// Create a directory (`0755`), succeeding if it already exists.
pub(crate) fn mkdir_if_missing(path: &CStr) -> Result<(), c_int> {
    // SAFETY: `path` is a valid NUL-terminated C string.
    let rc = unsafe { hal_sys::mkdir(path.as_ptr(), 0o755) };
    if rc == 0 {
        return Ok(());
    }
    let e = last_errno();
    if e == const_c_int(EEXIST) {
        Ok(())
    } else {
        Err(e)
    }
}

/// Atomically create a new file (`O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC`, `0644`) and write
/// `data` into it. Silently skips if the file already exists or cannot be opened.
pub(crate) fn write_new_file_cloexec(path: &str, data: &[u8]) {
    let Ok(c_path) = CString::new(path) else {
        return;
    };
    let flags = const_c_int(O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC);
    let mode: std::ffi::c_uint = 0o644;
    // SAFETY: `c_path` is a valid NUL-terminated C string; variadic `open` promotes `mode_t` to `c_uint`.
    let fd = unsafe { hal_sys::open(c_path.as_ptr(), flags, mode) };
    let Some(owned) = OwnedFd::from_raw(fd) else {
        return;
    };
    let mut off = 0usize;
    while off < data.len() {
        let rem = &data[off..];
        // SAFETY: `rem.as_ptr()` is valid for `rem.len()` readable bytes.
        let n = unsafe { hal_sys::write(owned.as_raw(), rem.as_ptr().cast(), rem.len()) };
        let Ok(written) = usize::try_from(n) else {
            break;
        };
        if written == 0 {
            break;
        }
        off += written;
    }
}

/// Read an Android system property (on Android) or environment variable (on host).
pub(crate) fn read_prop_or_env(android_prop: &CStr, host_env: &str) -> String {
    #[cfg(target_os = "android")]
    {
        let _: &str = host_env;
        let mut buf = [0u8; usize_from_u32(hal_sys::PROP_VALUE_MAX)];
        // SAFETY: `android_prop` is NUL-terminated and `buf` has `PROP_VALUE_MAX` bytes.
        let len = unsafe {
            hal_sys::__system_property_get(
                android_prop.as_ptr(),
                buf.as_mut_ptr().cast::<std::ffi::c_char>(),
            )
        };
        if let Ok(n) = usize::try_from(len)
            && n > 0
            && let Some(slice) = buf.get(..n)
        {
            return String::from_utf8_lossy(slice).into_owned();
        }
        String::new()
    }
    #[cfg(not(target_os = "android"))]
    {
        let _: (&CStr, usize) = (android_prop, usize_from_u32(0));
        std::env::var(host_env).unwrap_or_default()
    }
}

/// Shared library handle returned by `dlopen(..., RTLD_NOW | RTLD_LOCAL)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DynLibrary(*mut c_void);

// SAFETY: a POSIX `dlopen` handle is an opaque process-wide dynamic loader token safe across threads.
unsafe impl Send for DynLibrary {}
// SAFETY: POSIX `dlsym` on a loaded library handle is thread-safe.
unsafe impl Sync for DynLibrary {}

impl DynLibrary {
    /// Load a shared library by SONAME or path with `RTLD_NOW | RTLD_LOCAL`.
    pub(crate) fn open(path: &CStr) -> Result<Self, String> {
        // Clear any stale error before `dlopen`.
        // SAFETY: `dlerror` has no preconditions.
        let _: *mut std::ffi::c_char = unsafe { hal_sys::dlerror() };
        let mode = const_c_int(RTLD_NOW | RTLD_LOCAL);
        // SAFETY: `path` is a valid NUL-terminated C string.
        let handle = unsafe { hal_sys::dlopen(path.as_ptr(), mode) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns NULL or a valid NUL-terminated error string.
            let err_ptr = unsafe { hal_sys::dlerror() };
            let msg = if err_ptr.is_null() {
                String::from("(no dlerror)")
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

    /// Close this handle (only used on failed ICD negotiation before the ICD is exposed).
    ///
    /// # Safety
    /// No symbols or objects obtained from this library may be used after closing.
    pub(crate) unsafe fn close(self) {
        // SAFETY: caller guarantees no references into this library remain live.
        let _: c_int = unsafe { hal_sys::dlclose(self.0) };
    }

    /// Resolve a symbol from this library to its declared C function-pointer type.
    ///
    /// # Safety
    /// `F` must be a non-null `unsafe extern "C" fn(...)` matching the exact C prototype of
    /// `symbol` in its declaring header.
    pub(crate) unsafe fn resolve_fn<F: Copy>(self, symbol: &CStr) -> Option<F> {
        // SAFETY: `self.0` is a valid `dlopen` handle and `symbol` is a NUL-terminated C string.
        let raw = unsafe { hal_sys::dlsym(self.0, symbol.as_ptr()) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is non-null and caller guarantees `F` matches `symbol`'s C signature.
        Some(unsafe { cast_dynamic_fn_ptr(raw) })
    }
}

/// Resolve a data symbol from the default process scope (`dlsym(RTLD_DEFAULT, symbol)` on host).
#[cfg(not(target_os = "android"))]
pub(crate) fn dlsym_default_data(symbol: &CStr) -> *const c_void {
    // SAFETY: `RTLD_DEFAULT` is NULL on glibc (verified by `_Static_assert` in `hal-sys/wrapper.h`)
    // and `symbol` is a valid NUL-terminated C string.
    unsafe { hal_sys::dlsym(std::ptr::null_mut(), symbol.as_ptr()) }.cast_const()
}

/// Query the shared-object filename containing `addr` via `dladdr(3)`.
pub(crate) fn dladdr_fname(addr: *const c_void) -> Option<String> {
    let mut info = std::mem::MaybeUninit::<Dl_info>::zeroed();
    // SAFETY: `info` points to writable `Dl_info` storage; `dladdr` accepts any address.
    let ok = unsafe { hal_sys::dladdr(addr, info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `dladdr` returned non-zero and initialised `info`.
    let info = unsafe { info.assume_init() };
    if info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: `dli_fname` is non-null and NUL-terminated per `dladdr(3)`.
    Some(
        unsafe { CStr::from_ptr(info.dli_fname) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Convert a `PFN_vkVoidFunction` (`Option<unsafe extern "C" fn()>`) into any nullable bindgen
/// `PFN_vk*` type (`Option<unsafe extern "C" fn(...)>`), preserving `None`.
///
/// # Safety
/// `Pfn` must be an `Option<unsafe extern "C" fn(...)>` matching the exact C prototype of the
/// queried Vulkan command when `proc` is `Some`.
pub(crate) unsafe fn cast_pfn<Pfn: Copy>(proc: PFN_vkVoidFunction) -> Pfn {
    // SAFETY: `Option<unsafe extern "C" fn(...)>` has identical null-pointer-optimised C function
    // pointer layout across signatures; caller guarantees `Pfn` matches the command prototype.
    unsafe { cast_dynamic_fn_ptr::<PFN_vkVoidFunction, Pfn>(proc) }
}

/// Convert a non-null Vulkan `PFN_vkVoidFunction` to its declared `unsafe extern "C" fn(...)` type.
///
/// # Safety
/// `F` must be a non-null `unsafe extern "C" fn(...)` matching the exact C prototype of the
/// queried Vulkan command in `<vulkan/vulkan_core.h>` or `<vulkan/vk_android_native_buffer.h>`.
#[cfg(test)]
pub(crate) unsafe fn cast_vk_proc<F: Copy>(proc: PFN_vkVoidFunction) -> Option<F> {
    let f = proc?;
    // SAFETY: `f` is non-null and caller guarantees `F` matches the Vulkan command prototype.
    Some(unsafe { cast_dynamic_fn_ptr(f) })
}

/// Erase a typed `unsafe extern "C" fn(...)` into a `PFN_vkVoidFunction` (`Some(fn)`).
///
/// # Safety
/// `src` must be a non-null `unsafe extern "C" fn(...)` function pointer.
#[expect(
    clippy::unnecessary_wraps,
    reason = "PFN_vkVoidFunction is bindgen's Option<unsafe extern \"C\" fn()> typedef"
)]
pub(crate) unsafe fn erase_vk_proc<F: Copy>(src: F) -> PFN_vkVoidFunction {
    // SAFETY: caller guarantees `src` is a non-null C function pointer.
    Some(unsafe { cast_dynamic_fn_ptr::<F, unsafe extern "C" fn()>(src) })
}

/// Single dynamic-symbol function-pointer conversion helper for this crate (RUST.md §2).
///
/// Rust provides no safe cast between a `dlsym` `*mut c_void` / `PFN_vkVoidFunction` and a typed
/// `unsafe extern "C" fn(...)`. Both sizes and alignments are asserted equal at compile time.
///
/// # Safety
/// `src` must be a valid non-null function address whose ABI and signature match `Dst` exactly.
pub(crate) unsafe fn cast_dynamic_fn_ptr<Src: Copy, Dst: Copy>(src: Src) -> Dst {
    const {
        assert!(size_of::<Src>() == size_of::<Dst>());
        assert!(align_of::<Src>() == align_of::<Dst>());
    }
    // SAFETY: `Src` and `Dst` have identical size and alignment (asserted above) and the caller
    // guarantees `src` is the exact function address declared for `Dst`.
    unsafe { std::mem::transmute_copy::<Src, Dst>(&src) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cast_vk_proc_roundtrips() {
        unsafe extern "C" fn inc(v: i32) -> i32 {
            v + 1
        }
        let f: unsafe extern "C" fn(i32) -> i32 = inc;
        // SAFETY: `f` is a non-null C function pointer.
        let erased = unsafe { erase_vk_proc(f) };
        // SAFETY: `erased` originated from `inc` with signature `unsafe extern "C" fn(i32) -> i32`.
        let restored: unsafe extern "C" fn(i32) -> i32 =
            unsafe { cast_vk_proc(erased) }.expect("non-null proc");
        // SAFETY: calling `inc(9)` has no preconditions.
        assert_eq!(unsafe { restored(9) }, 10);
    }
}
