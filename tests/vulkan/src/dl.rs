// SPDX-License-Identifier: MIT
//! Owning dynamic-library wrapper (`dlopen`/`dlsym`/`dlclose`/`dladdr`) shared by probe and test
//! binaries.
//!
//! Each [`DynLib`] owns one `dlopen` handle and closes it on [`DynLib::close`] or `Drop`.
//! Not `Send`/`Sync`: callers manage any cross-thread synchronisation around shared libraries.

use std::ffi::{CStr, CString, c_void};
use std::fmt;
use std::mem::{size_of, transmute_copy};
use std::ptr::{self, NonNull};

/// Format the last `dlerror()` string if available.
fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either NULL or a NUL-terminated diagnostic string owned by libc.
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        String::from("unknown dlopen error")
    } else {
        // SAFETY: `dlerror` returned a non-null NUL-terminated C string valid until the next dl* call.
        let cstr = unsafe { CStr::from_ptr(err) };
        cstr.to_string_lossy().into_owned()
    }
}

/// Owning handle to a dynamically loaded shared library (`dlopen`).
pub struct DynLib {
    handle: Option<NonNull<c_void>>,
}

impl fmt::Debug for DynLib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynLib")
            .field("loaded", &self.handle.is_some())
            .finish()
    }
}

impl DynLib {
    /// Load a shared library with `RTLD_NOW | RTLD_LOCAL`.
    ///
    /// # Errors
    /// Returns an error string if `path` contains an interior NUL byte or `dlopen` fails.
    pub fn open(path: &str) -> Result<Self, String> {
        Self::open_flags(path, libc::RTLD_NOW | libc::RTLD_LOCAL)
    }

    /// Look up an already-loaded shared library with `RTLD_NOW | RTLD_NOLOAD`.
    pub fn open_noload(path: &str) -> Option<Self> {
        Self::open_flags(path, libc::RTLD_NOW | libc::RTLD_NOLOAD).ok()
    }

    /// Load a shared library with explicit `dlopen` flags.
    ///
    /// # Errors
    /// Returns an error string if `path` contains an interior NUL byte or `dlopen` fails.
    pub fn open_flags(path: &str, flags: libc::c_int) -> Result<Self, String> {
        let cpath =
            CString::new(path).map_err(|err| format!("NUL byte in library path {path}: {err}"))?;
        // SAFETY: `cpath` is a valid NUL-terminated C string; `flags` are valid `dlopen` mode bits.
        let raw = unsafe { libc::dlopen(cpath.as_ptr(), flags) };
        match NonNull::new(raw) {
            Some(handle) => Ok(Self {
                handle: Some(handle),
            }),
            None => Err(last_dlerror()),
        }
    }

    /// Load a library in Android's `sphal` linker namespace via `libvndksupport.so`
    /// (`android_load_sphal_library`), matching AOSP `libvulkan`. On non-Android targets,
    /// falls back to plain [`Self::open`].
    ///
    /// # Errors
    /// Returns an error string if `libvndksupport.so` or the target library fails to load.
    pub fn open_sphal(name: &str) -> Result<Self, String> {
        #[cfg(target_os = "android")]
        {
            type LoadSphal = unsafe extern "C" fn(*const libc::c_char, libc::c_int) -> *mut c_void;
            let vndk = Self::open("libvndksupport.so")
                .map_err(|e| format!("dlopen libvndksupport.so: {e}"))?;
            // SAFETY: `android_load_sphal_library` in `vndksupport/linker.h` has signature
            // `void *(*)(const char *, int)`.
            let load: LoadSphal = unsafe { vndk.dlsym_fn(c"android_load_sphal_library") }
                .ok_or_else(|| {
                    String::from("libvndksupport.so has no android_load_sphal_library")
                })?;
            let cname = CString::new(name)
                .map_err(|err| format!("NUL byte in library name {name}: {err}"))?;
            // SAFETY: `cname` is a valid NUL-terminated C string; `load` is valid while `vndk` lives.
            let raw = unsafe { load(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            // Keep `vndk` open for the sphal library's lifetime, mirroring C test behaviour.
            let _vndk_raw: *mut c_void = vndk.into_raw();
            NonNull::new(raw)
                .map(|handle| Self {
                    handle: Some(handle),
                })
                .ok_or_else(|| format!("android_load_sphal_library({name}): {}", last_dlerror()))
        }
        #[cfg(not(target_os = "android"))]
        {
            Self::open(name)
        }
    }

    /// Raw `dlopen` handle pointer (for populating `hw_module_t::dso`).
    pub fn as_ptr(&self) -> *mut c_void {
        self.handle.map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    /// Release ownership of the handle without calling `dlclose` (for process-lifetime libraries
    /// such as Android's `libcutils.so`).
    pub fn into_raw(mut self) -> *mut c_void {
        self.handle.take().map_or(ptr::null_mut(), NonNull::as_ptr)
    }

    /// Look up a data symbol pointer via `dlsym`.
    ///
    /// # Safety
    /// The caller must treat the returned pointer according to the symbol's C type and lifetime
    /// (valid only while `self` remains loaded).
    pub unsafe fn dlsym_ptr(&self, symbol: &CStr) -> Option<*mut c_void> {
        let handle = self.handle?;
        // SAFETY: `handle` is an open `dlopen` handle and `symbol` is a valid NUL-terminated C string.
        let raw = unsafe { libc::dlsym(handle.as_ptr(), symbol.as_ptr()) };
        if raw.is_null() { None } else { Some(raw) }
    }

    /// Look up a function symbol via `dlsym` and convert it to its declared function-pointer type
    /// `F` (the single `dlsym` function-pointer conversion helper per `RUST.md §2`).
    ///
    /// # Safety
    /// `F` must be a non-null `extern "C" fn(...)` type whose C signature matches the symbol
    /// declared in the library's C header, and the returned pointer must not be called after
    /// `self` is closed.
    pub unsafe fn dlsym_fn<F: Copy>(&self, symbol: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
        // SAFETY: forwarded to `dlsym_ptr`; caller guarantees the symbol matches `F`.
        let raw = unsafe { self.dlsym_ptr(symbol) }?;
        // SAFETY: `dlsym` returned a non-null function address for `symbol`, `size_of::<F>() == size_of::<*mut c_void>()`,
        // and caller guarantees `F` is the symbol's declared C function-pointer type (`RUST.md §2`).
        let func: F = unsafe { transmute_copy(&raw) };
        Some(func)
    }

    /// Explicitly close the library with `dlclose`, returning an error if `dlclose` fails.
    ///
    /// # Errors
    /// Returns the `dlerror()` message if `dlclose` returns non-zero.
    pub fn close(mut self) -> Result<(), String> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        // SAFETY: `handle` was opened by `dlopen` and has not been closed yet.
        let rc = unsafe { libc::dlclose(handle.as_ptr()) };
        if rc == 0 { Ok(()) } else { Err(last_dlerror()) }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: `handle` was opened by `dlopen` and is owned uniquely by `self`.
            let _rc = unsafe { libc::dlclose(handle.as_ptr()) };
        }
    }
}

/// Resolve `addr` via `dladdr` and return `(fname_contains_needle, fname)`.
///
/// # Safety
/// `addr` must be a valid code or data address in the current process (or null, which `dladdr`
/// reports as unresolved).
pub unsafe fn dladdr_contains(addr: *const c_void, needle: &str) -> (bool, String) {
    let mut info = libc::Dl_info {
        dli_fname: ptr::null(),
        dli_fbase: ptr::null_mut(),
        dli_sname: ptr::null(),
        dli_saddr: ptr::null_mut(),
    };
    // SAFETY: `info` is a valid writable `Dl_info` struct and `dladdr` accepts any pointer address.
    let ok = unsafe { libc::dladdr(addr, &raw mut info) };
    if ok == 0 || info.dli_fname.is_null() {
        return (false, String::from("?"));
    }
    // SAFETY: `dladdr` returned non-zero with a non-null NUL-terminated `dli_fname`.
    let fname = unsafe { CStr::from_ptr(info.dli_fname) }
        .to_string_lossy()
        .into_owned();
    let matched = fname.contains(needle);
    (matched, fname)
}
