// SPDX-License-Identifier: MIT
//! Diagnostics sink for `libgbm_mesa_wrapper.so` under tag `gralloc.nvidia`.
//!
//! On Android, logs go to `__android_log_write` (`liblog.so`) and tracing can be enabled via
//! `NVGRALLOC_TRACE=1` or the Android system property `debug.nvgralloc.trace=1`. On non-Android
//! hosts, logs go to stderr and tracing is enabled by `NVGRALLOC_TRACE=1`.
//!
//! Tracing is resolved once per process and cached in a `OnceLock<bool>` so hot paths pay one
//! load and zero formatting when tracing is off (RUST.md §14). Callable from any thread.

use std::{fmt, sync::OnceLock};

use nv_ffi::PanicLog;

#[cfg(target_os = "android")]
use std::ffi::{CStr, CString, c_char, c_int};

#[cfg(target_os = "android")]
#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(priority: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

/// Severity levels matching the gralloc backend's log convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    Error,
    Info,
    Trace,
}

static TRACE_ON: OnceLock<bool> = OnceLock::new();

/// Whether trace logging (`NVGRALLOC_TRACE=1` or Android `debug.nvgralloc.trace=1`) is enabled.
#[inline]
pub(crate) fn tracing_enabled() -> bool {
    *TRACE_ON.get_or_init(detect_tracing)
}

fn detect_tracing() -> bool {
    if std::env::var_os("NVGRALLOC_TRACE").is_some_and(|v| v == "1") {
        return true;
    }
    #[cfg(target_os = "android")]
    {
        let mut buf = [0u8; 92];
        // SAFETY: both pointers are valid; `buf` holds PROP_VALUE_MAX (92) bytes as required by
        // bionic's `__system_property_get` (`<sys/system_properties.h>`).
        let len = unsafe {
            gralloc_sys::__system_property_get(
                c"debug.nvgralloc.trace".as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
            )
        };
        if let Ok(len) = usize::try_from(len)
            && len > 0
            && let Some(slice) = buf.get(..len)
            && slice == b"1"
        {
            return true;
        }
    }
    false
}

/// Emit one diagnostic line. Callers must gate `Level::Trace` with [`tracing_enabled`] before
/// formatting arguments so disabled trace calls never format or allocate.
#[cold]
pub(crate) fn emit(level: Level, args: fmt::Arguments<'_>) {
    #[cfg(target_os = "android")]
    {
        let prio: c_int = match level {
            Level::Error => 6, // ANDROID_LOG_ERROR
            Level::Info => 4,  // ANDROID_LOG_INFO
            Level::Trace => 3, // ANDROID_LOG_DEBUG
        };
        let text = args.to_string().replace('\0', "\u{fffd}");
        if let Ok(c_text) = CString::new(text) {
            const TAG: &CStr = c"gralloc.nvidia";
            // SAFETY: both pointers are valid NUL-terminated C strings for the call duration.
            let _: c_int = unsafe { __android_log_write(prio, TAG.as_ptr(), c_text.as_ptr()) };
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        use std::io::Write as _;
        let tag = match level {
            Level::Error => "E",
            Level::Info => "I",
            Level::Trace => "T",
        };
        if let Err(err) = writeln!(std::io::stderr().lock(), "gralloc.nvidia: {tag}: {args}") {
            drop(err);
        }
    }
}

/// `nv_ffi::PanicLog` implementation routing caught FFI panics to `gralloc.nvidia`.
pub(crate) struct GrallocPanicLog;

impl PanicLog for GrallocPanicLog {
    fn write(message: fmt::Arguments<'_>) {
        emit(Level::Error, message);
    }
}

macro_rules! log_err {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Error, format_args!($($arg)*))
    };
}

macro_rules! log_info {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Info, format_args!($($arg)*))
    };
}

macro_rules! log_trace {
    ($($arg:tt)*) => {
        if $crate::diag::tracing_enabled() {
            $crate::diag::emit($crate::diag::Level::Trace, format_args!($($arg)*));
        }
    };
}

pub(crate) use {log_err, log_info, log_trace};
