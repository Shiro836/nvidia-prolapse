// SPDX-License-Identifier: MIT
//! Diagnostics sink for `vulkan.nvidia.so` under tag `vulkan.nvidia`.
//!
//! On Android, messages go to `__android_log_write` (`liblog.so`) and are mirrored to stderr
//! when `NVHAL_TRACE` is active; on host builds they go to stderr. Trace enablement is cached
//! in an `AtomicBool` initialised on `hal_open` so disabled trace paths perform one relaxed load
//! and zero formatting (RUST.md §14). Callable from any thread.

use std::{
    ffi::c_int,
    fmt,
    sync::atomic::{AtomicBool, Ordering},
};

use hal_sys::VkResult;
use nv_ffi::PanicLog;

#[cfg(target_os = "android")]
use std::ffi::{CStr, CString, c_char};

#[cfg(target_os = "android")]
#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(priority: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

/// Log severity levels matching the HAL's log format (`E`, `W`, `I`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    Error,
    Warn,
    Info,
}

static TRACE_ON: AtomicBool = AtomicBool::new(false);

/// Refresh trace enablement from `NVHAL_TRACE` (called from `hal_open`).
pub(crate) fn init_trace() {
    let enabled = std::env::var_os("NVHAL_TRACE").is_some_and(|v| !v.is_empty() && v != "0");
    // Relaxed: diagnostic flag only; does not synchronise any other memory.
    TRACE_ON.store(enabled, Ordering::Relaxed);
}

/// Whether trace logging (`NVHAL_TRACE` non-empty and not `"0"`) is enabled.
#[inline]
pub(crate) fn tracing_enabled() -> bool {
    // Relaxed: diagnostic flag only.
    TRACE_ON.load(Ordering::Relaxed)
}

/// Emit one diagnostic line. `log_trace!` checks [`tracing_enabled`] before formatting.
#[cold]
pub(crate) fn emit(level: Level, args: fmt::Arguments<'_>) {
    let tag_ch = match level {
        Level::Error => "E",
        Level::Warn => "W",
        Level::Info => "I",
    };
    #[cfg(target_os = "android")]
    {
        let prio: c_int = match level {
            Level::Error => 6, // ANDROID_LOG_ERROR
            Level::Warn => 5,  // ANDROID_LOG_WARN
            Level::Info => 4,  // ANDROID_LOG_INFO
        };
        let text = args.to_string().replace('\0', "\u{fffd}");
        if let Ok(c_text) = CString::new(text.as_str()) {
            const TAG: &CStr = c"vulkan.nvidia";
            // SAFETY: both pointers are valid NUL-terminated C strings for the call duration.
            let _: c_int = unsafe { __android_log_write(prio, TAG.as_ptr(), c_text.as_ptr()) };
        }
        if tracing_enabled() {
            use std::io::Write as _;
            if let Err(err) = writeln!(std::io::stderr().lock(), "vulkan.nvidia {tag_ch}: {text}") {
                drop(err);
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        use std::io::Write as _;
        if let Err(err) = writeln!(std::io::stderr().lock(), "vulkan.nvidia {tag_ch}: {args}") {
            drop(err);
        }
    }
}

/// Format a `VkResult` with its symbolic registry name and numeric value.
#[inline]
pub(crate) fn vkr(r: VkResult) -> String {
    hal_logic::registry::format_vk_result(r)
}

/// `nv_ffi::PanicLog` routing caught FFI panics to `vulkan.nvidia`.
pub(crate) struct HalPanicLog;

impl PanicLog for HalPanicLog {
    fn write(message: fmt::Arguments<'_>) {
        emit(Level::Error, message);
    }
}

/// Guard a `VkResult`-returning C entry point against panicking across the FFI boundary.
#[inline]
pub(crate) fn guard_vk(entry: &'static str, body: impl FnOnce() -> VkResult) -> VkResult {
    nv_ffi::guard::<HalPanicLog, _>(
        entry,
        None,
        || hal_sys::VK_ERROR_INITIALIZATION_FAILED,
        body,
    )
}

/// Guard a `PFN_vkVoidFunction`-returning C entry point against panicking across FFI.
#[inline]
pub(crate) fn guard_pfn(
    entry: &'static str,
    body: impl FnOnce() -> hal_sys::PFN_vkVoidFunction,
) -> hal_sys::PFN_vkVoidFunction {
    nv_ffi::guard::<HalPanicLog, _>(entry, None, || None, body)
}

/// Guard a `void`-returning C entry point (aborts on panic since C has no error channel).
#[inline]
pub(crate) fn guard_void(entry: &'static str, body: impl FnOnce()) {
    nv_ffi::guard_or_abort::<HalPanicLog, ()>(entry, body);
}

/// Guard an `int`-returning `hw_module_t` / `hw_device_t` entry point (returns `-EIO` on panic).
#[inline]
pub(crate) fn guard_errno(entry: &'static str, body: impl FnOnce() -> c_int) -> c_int {
    nv_ffi::guard::<HalPanicLog, _>(entry, None, || -crate::os::const_c_int(hal_sys::EIO), body)
}

macro_rules! log_err {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Error, format_args!($($arg)*))
    };
}

macro_rules! log_warn {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Warn, format_args!($($arg)*))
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
            $crate::diag::emit($crate::diag::Level::Info, format_args!($($arg)*));
        }
    };
}

pub(crate) use {log_err, log_info, log_trace, log_warn};
