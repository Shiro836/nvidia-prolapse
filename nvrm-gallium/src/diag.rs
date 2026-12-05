// SPDX-License-Identifier: MIT
//! Diagnostics, panic-guard sink, and minimal POSIX/libc FFI helpers for `nvrm-gallium`.

use core::ffi::{CStr, c_char, c_int, c_short, c_void};
use std::ffi::CString;
use std::fmt;

#[cfg(target_os = "android")]
use nvrm_sys::MESA_LOG_WARN;
use nvrm_sys::{MESA_LOG_ERROR, MESA_LOG_INFO, mesa_log, mesa_log_level};

/// Diagnostic tag emitted by `nvrm-gallium`.
pub(crate) const TAG: &CStr = c"nvrm";

/// Panic sink registered with `nv_ffi::guard` / `nv_ffi::guard_or_abort`.
pub(crate) struct Diag;

impl nv_ffi::PanicLog for Diag {
    fn write(message: fmt::Arguments<'_>) {
        nv_ffi::diag::write(TAG, message);
    }
}

/// Logs one formatted line through Mesa's `mesa_log`.
pub(crate) fn log_level(level: mesa_log_level, args: fmt::Arguments<'_>) {
    let text = args.to_string().replace('\0', "\u{fffd}");
    let Ok(cstr) = CString::new(text) else {
        return;
    };
    // SAFETY: `TAG`, `"%s"`, and `cstr` are NUL-terminated strings valid for the call.
    unsafe {
        mesa_log(level, TAG.as_ptr(), c"%s".as_ptr(), cstr.as_ptr());
    }
}

/// Logs an error line prefixed with `"nvrm: "`.
pub(crate) fn log_err(args: fmt::Arguments<'_>) {
    log_level(MESA_LOG_ERROR, format_args!("nvrm: {args}"));
}

/// Logs a warning line prefixed with `"nvrm: "`.
#[cfg(target_os = "android")]
pub(crate) fn log_warn(args: fmt::Arguments<'_>) {
    log_level(MESA_LOG_WARN, format_args!("nvrm: {args}"));
}

/// Logs an info line prefixed with `"nvrm: "`.
pub(crate) fn log_info(args: fmt::Arguments<'_>) {
    log_level(MESA_LOG_INFO, format_args!("nvrm: {args}"));
}

/// Logs multi-line text in 1000-byte chunks (avoiding Android logcat 4 KiB truncation).
pub(crate) fn log_multiline(level: mesa_log_level, text: &str) {
    const PIECE: usize = 1000;
    for line in text.split('\n') {
        if line.is_empty() {
            continue;
        }
        let bytes = line.as_bytes();
        let mut at = 0usize;
        while at < bytes.len() {
            let end = (at + PIECE).min(bytes.len());
            let chunk = String::from_utf8_lossy(&bytes[at..end]);
            log_level(level, format_args!("{chunk}"));
            at = end;
        }
    }
}

/// Logs a fatal error and aborts the process loudly (no silent fallbacks).
pub(crate) fn fatal(args: fmt::Arguments<'_>) -> ! {
    log_err(args);
    std::process::abort();
}

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

const POLLIN: c_short = 1;

unsafe extern "C" {
    fn close(fd: c_int) -> c_int;
    fn free(ptr: *mut c_void);
    fn malloc(size: usize) -> *mut c_void;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
    #[cfg(target_os = "android")]
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
    #[cfg(target_os = "android")]
    fn getuid() -> u32;
}

/// Closes a raw POSIX file descriptor.
pub(crate) fn close_fd(fd: c_int) {
    if fd >= 0 {
        // SAFETY: `fd >= 0` is an owned descriptor passed by the caller.
        let _rc = unsafe { close(fd) };
    }
}

/// Allocates `size` bytes from C `malloc` (for APIs like `disk_cache_put_nocopy` that take
/// ownership of a C-heap buffer).
pub(crate) fn c_malloc(size: usize) -> *mut c_void {
    // SAFETY: standard C `malloc`.
    unsafe { malloc(size.max(1)) }
}

/// Frees a buffer previously allocated by C `malloc` (e.g. `mme_builder_finish` or
/// `disk_cache_get`).
///
/// # Safety
/// `ptr` must be null or a live C-heap allocation that will not be used again.
pub(crate) unsafe fn c_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        // SAFETY: caller guarantees `ptr` came from C `malloc` and is not reused.
        unsafe { free(ptr) };
    }
}

/// Waits on a Linux `sync_file` fd for up to `timeout_ns` nanoseconds (`u64::MAX` = infinite).
/// Returns `Ok(true)` if signaled, `Ok(false)` on timeout, `Err(errno)` on error.
pub(crate) fn sync_wait_fd(fd: c_int, timeout_ns: u64) -> Result<bool, c_int> {
    let ms = if timeout_ns == u64::MAX {
        -1
    } else {
        let rounded = timeout_ns.div_ceil(1_000_000);
        c_int::try_from(rounded).unwrap_or(c_int::MAX)
    };
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    loop {
        // SAFETY: `pfd` is a valid stack `PollFd` of length 1.
        let rc = unsafe { poll(&raw mut pfd, 1, ms) };
        if rc > 0 {
            return Ok(true);
        }
        if rc == 0 {
            return Ok(false);
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err == 4 {
            // EINTR: retry
            continue;
        }
        return Err(err);
    }
}

/// Validates that `dir` is an existing, writable directory owned by the current uid on Android.
#[cfg(target_os = "android")]
pub(crate) fn android_dir_writable_by_self(dir: &str) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::metadata(dir) else {
        return false;
    };
    if !meta.is_dir() {
        return false;
    }
    // SAFETY: `getuid` has no preconditions.
    let uid = unsafe { getuid() };
    if meta.uid() != uid {
        return false;
    }
    let Ok(cdir) = CString::new(dir) else {
        return false;
    };
    // W_OK | X_OK = 2 | 1 = 3
    // SAFETY: `cdir` is a valid NUL-terminated path string.
    unsafe { access(cdir.as_ptr(), 3) == 0 }
}

/// Reads an optional C string pointer safely as a Rust `&str` (empty if null or non-UTF-8).
///
/// # Safety
/// `ptr` must be null or point to a valid NUL-terminated C string.
pub(crate) unsafe fn cstr_to_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: caller guarantees `ptr` points to a valid NUL-terminated string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_string_lossy().into_owned()
}
