// SPDX-License-Identifier: MIT
//! Android `hwvulkan` HAL module loader (`HMI` / `open("vk0")`) shared across all HAL test
//! binaries.
//!
//! Owns the `DynLib` and opened `hwvulkan_device_t` handle; single-threaded by design (not
//! `Send`/`Sync`).

use std::ffi::CStr;
use std::fmt;
use std::ptr;

use vk_probes::dl::DynLib;
use vk_probes::vk::VkPfn;
use vk_test_sys::{
    PFN_vkCreateInstance, PFN_vkEnumerateInstanceExtensionProperties, PFN_vkGetInstanceProcAddr,
    VK_TEST_SYS_HWVULKAN_DISPATCH_MAGIC, hw_device_t, hwvulkan_device_t, hwvulkan_module_t,
};

/// Loaded `vulkan.<hw>.so` HAL module with an open `"vk0"` `hwvulkan_device_t`.
pub struct HalSession {
    _lib: DynLib,
    hmi: *mut hwvulkan_module_t,
    dev: *mut hwvulkan_device_t,
    closed: bool,
}

impl fmt::Debug for HalSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HalSession")
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

impl HalSession {
    /// Load `path` (via `sphal` on Android when `sphal` is true), validate `HMI`, and open `"vk0"`.
    ///
    /// # Errors
    /// Returns an error string if `dlopen`, `HMI` validation, or `open("vk0")` fails.
    pub fn open(path: &str, sphal: bool) -> Result<Self, String> {
        let lib = if sphal {
            DynLib::open_sphal(path)?
        } else {
            DynLib::open(path)?
        };
        // SAFETY: `HMI` is the exported `hwvulkan_module_t` symbol per Android `hwvulkan.h`.
        let hmi_raw = unsafe { lib.dlsym_ptr(c"HMI") }.ok_or_else(|| String::from("no HMI"))?;
        let hmi = hmi_raw.cast::<hwvulkan_module_t>();
        // SAFETY: `HMI` points to a static `hwvulkan_module_t` in the loaded HAL library.
        let id_ptr = unsafe { (*hmi).common.id };
        if id_ptr.is_null() {
            return Err(String::from("no HMI / bad id"));
        }
        // SAFETY: `id_ptr` is a static NUL-terminated module ID string.
        let id = unsafe { CStr::from_ptr(id_ptr) };
        if id != c"vulkan" {
            return Err(String::from("no HMI / bad id"));
        }
        // SAFETY: Android's `libvulkan` sets `hmi->common.dso` before calling `methods->open`.
        unsafe {
            (*hmi).common.dso = lib.as_ptr();
        }
        // SAFETY: `hmi` is valid and non-null.
        let methods = unsafe { (*hmi).common.methods };
        if methods.is_null() {
            return Err(String::from("HMI has NULL methods"));
        }
        // SAFETY: `methods` points to the static `hw_module_methods_t`.
        let open_fn =
            unsafe { (*methods).open }.ok_or_else(|| String::from("HMI methods->open is NULL"))?;
        let mut raw_dev: *mut hw_device_t = ptr::null_mut();
        // SAFETY: `hmi` is valid and non-null.
        let common_ptr = unsafe { &raw const (*hmi).common };
        // SAFETY: `open_fn` opens `"vk0"` and writes the allocated `hwvulkan_device_t` into `raw_dev`.
        let rc = unsafe { open_fn(common_ptr, c"vk0".as_ptr(), &raw mut raw_dev) };
        if rc != 0 || raw_dev.is_null() {
            return Err(format!("open(\"vk0\") -> {rc}"));
        }
        Ok(Self {
            _lib: lib,
            hmi,
            dev: raw_dev.cast::<hwvulkan_device_t>(),
            closed: false,
        })
    }

    /// Call `hmi->common.methods->open` with an arbitrary device name (for negative `"vk1"` checks).
    pub fn try_open_id(&self, name: &CStr) -> i32 {
        // SAFETY: `self.hmi` and its `methods` were validated in `Self::open`.
        let methods = unsafe { (*self.hmi).common.methods };
        // SAFETY: `open` was verified non-null in `Self::open`.
        let Some(open_fn) = (unsafe { (*methods).open }) else {
            return -1;
        };
        let mut raw_dev: *mut hw_device_t = ptr::null_mut();
        // SAFETY: `self.hmi` is valid.
        let common_ptr = unsafe { &raw const (*self.hmi).common };
        // SAFETY: `common_ptr` and `name` are valid.
        let rc = unsafe { open_fn(common_ptr, name.as_ptr(), &raw mut raw_dev) };
        if rc == 0 && !raw_dev.is_null() {
            // SAFETY: close any unexpectedly opened device.
            if let Some(close_fn) = unsafe { (*raw_dev).close } {
                // SAFETY: `raw_dev` was just opened by `open_fn`.
                let _close_rc = unsafe { close_fn(raw_dev) };
            }
        }
        rc
    }

    /// Return the HAL's `GetInstanceProcAddr` entry point.
    ///
    /// # Errors
    /// Returns an error if the HAL device left `GetInstanceProcAddr` null.
    pub fn gipa(&self) -> Result<<PFN_vkGetInstanceProcAddr as VkPfn>::Fn, &'static str> {
        // SAFETY: `self.dev` is an open `hwvulkan_device_t`.
        unsafe { (*self.dev).GetInstanceProcAddr }.ok_or("HAL GetInstanceProcAddr is NULL")
    }

    /// Return the HAL's `CreateInstance` entry point.
    ///
    /// # Errors
    /// Returns an error if the HAL device left `CreateInstance` null.
    pub fn create_instance(&self) -> Result<<PFN_vkCreateInstance as VkPfn>::Fn, &'static str> {
        // SAFETY: `self.dev` is an open `hwvulkan_device_t`.
        unsafe { (*self.dev).CreateInstance }.ok_or("HAL CreateInstance is NULL")
    }

    /// Return the HAL's `EnumerateInstanceExtensionProperties` entry point.
    ///
    /// # Errors
    /// Returns an error if the HAL device left `EnumerateInstanceExtensionProperties` null.
    pub fn enum_instance_exts(
        &self,
    ) -> Result<<PFN_vkEnumerateInstanceExtensionProperties as VkPfn>::Fn, &'static str> {
        // SAFETY: `self.dev` is an open `hwvulkan_device_t`.
        unsafe { (*self.dev).EnumerateInstanceExtensionProperties }
            .ok_or("HAL EnumerateInstanceExtensionProperties is NULL")
    }

    /// Explicitly close the `hwvulkan_device_t`, returning the `close()` status code.
    pub fn close(mut self) -> i32 {
        self.close_inner()
    }

    fn close_inner(&mut self) -> i32 {
        if self.closed || self.dev.is_null() {
            return 0;
        }
        self.closed = true;
        // SAFETY: `self.dev` is a live `hwvulkan_device_t` opened by `Self::open`.
        let close_fn = unsafe { (*self.dev).common.close };
        let Some(f) = close_fn else {
            return 0;
        };
        // SAFETY: `self.dev` is valid.
        let common_ptr = unsafe { &raw mut (*self.dev).common };
        // SAFETY: closing `self.dev` once.
        let rc = unsafe { f(common_ptr) };
        self.dev = ptr::null_mut();
        rc
    }
}

impl Drop for HalSession {
    fn drop(&mut self) {
        let _rc = self.close_inner();
    }
}

/// Read the leading pointer-sized dispatch magic word from a dispatchable Vulkan handle
/// (`VkInstance`, `VkDevice`, `VkQueue`, `VkCommandBuffer`) and check it equals
/// `HWVULKAN_DISPATCH_MAGIC`.
///
/// # Safety
/// `handle` must be a valid non-null dispatchable Vulkan handle allocated by the HAL/ICD.
pub unsafe fn has_dispatch_magic<T>(handle: *mut T) -> bool {
    if handle.is_null() {
        return false;
    }
    // SAFETY: every dispatchable Vulkan object starts with a `uintptr_t` loader dispatch word.
    let word = unsafe { handle.cast::<usize>().read() };
    word == nv_rm_core::conv::usize_from_u32(VK_TEST_SYS_HWVULKAN_DISPATCH_MAGIC)
}
