// SPDX-License-Identifier: MIT
//! Diagnostics and FFI panic logging for `libnv_framegen.so` (routes to logcat on Android and
//! stderr on host). Never allocates on fatal panic paths beyond formatting into a stack buffer.

use std::fmt;

use nv_ffi::PanicLog;

/// Panic sink registered with [`nv_ffi::guard`] and [`nv_ffi::guard_or_abort`].
pub(crate) struct FramegenPanicLog;

impl PanicLog for FramegenPanicLog {
    fn write(message: fmt::Arguments<'_>) {
        write_log(LogLevel::Error, message);
    }
}

/// Diagnostic log severity.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LogLevel {
    Error,
    Info,
}

/// Emit one diagnostic line to Android logcat (on Android) or stderr (on host).
pub(crate) fn write_log(level: LogLevel, message: fmt::Arguments<'_>) {
    #[cfg(target_os = "android")]
    {
        use std::ffi::{CString, c_char, c_int};
        unsafe extern "C" {
            fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
        }
        // Standard NDK `<android/log.h>` `android_LogPriority` values (INFO = 4, ERROR = 6).
        let prio: c_int = match level {
            LogLevel::Error => 6,
            LogLevel::Info => 4,
        };
        let formatted = format!("{message}");
        if let Ok(cmsg) = CString::new(formatted) {
            // SAFETY: both tag and message are valid NUL-terminated C strings.
            let _ = unsafe { __android_log_write(prio, c"nv_framegen".as_ptr(), cmsg.as_ptr()) };
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        use std::io::Write as _;
        let tag = match level {
            LogLevel::Error => "nv_framegen[ERR]",
            LogLevel::Info => "nv_framegen[INFO]",
        };
        let mut stderr = std::io::stderr().lock();
        writeln!(stderr, "{tag}: {message}").unwrap_or(());
    }
}

macro_rules! fg_err {
    ($($arg:tt)*) => {
        $crate::diag::write_log($crate::diag::LogLevel::Error, format_args!($($arg)*))
    };
}

macro_rules! fg_info {
    ($($arg:tt)*) => {
        $crate::diag::write_log($crate::diag::LogLevel::Info, format_args!($($arg)*))
    };
}

pub(crate) use fg_err;
pub(crate) use fg_info;
