// SPDX-License-Identifier: MIT
//! Vulkan handle helpers (LP64 pointer vs LP32 `u64` non-dispatchable handles), function lookup,
//! and shared ICD / loader / HAL entry helpers.
//!
//! Stateless helpers; Vulkan calls themselves require externally synchronised handles per the
//! Vulkan specification.

use std::ffi::{CStr, c_void};
use std::fs;
use std::mem::{size_of, transmute_copy};
use std::ptr;

use vk_test_sys::{
    PFN_vkVoidFunction, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, VK_SUCCESS, VkDevice, VkInstance,
    VkMemoryPropertyFlags, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDeviceProperties, VkResult, VkShaderModule, VkShaderModuleCreateInfo,
};

use crate::dl::DynLib;
use crate::io_util::{die, validate_spirv};

/// Null value and integer conversion for Vulkan handles across LP64 (`*mut T`) and LP32 (`u64`
/// for non-dispatchable handles).
pub trait VkHandle: Copy {
    /// Return `VK_NULL_HANDLE` for this handle type.
    fn vk_null() -> Self;
    /// Whether this handle equals `VK_NULL_HANDLE`.
    fn is_vk_null(self) -> bool;
    /// Convert this handle into its 64-bit Vulkan object handle representation (`uint64_t` for
    /// `vkSetPrivateData` / `vkGetPrivateData`).
    fn to_u64(self) -> u64;
    /// Construct a handle from a 64-bit integer (e.g. fake swapchain handle `0x5C`).
    fn from_u64(raw: u64) -> Self;
}

impl<T> VkHandle for *mut T {
    #[inline]
    fn vk_null() -> Self {
        ptr::null_mut()
    }
    #[inline]
    fn is_vk_null(self) -> bool {
        self.is_null()
    }
    #[inline]
    fn to_u64(self) -> u64 {
        nv_rm_core::conv::u64_from_usize(self.addr())
    }
    #[inline]
    fn from_u64(raw: u64) -> Self {
        #[cfg(target_pointer_width = "64")]
        let addr = usize::from_ne_bytes(raw.to_ne_bytes());
        #[cfg(target_pointer_width = "32")]
        let addr = {
            let b = raw.to_le_bytes();
            nv_rm_core::conv::usize_from_u32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        ptr::without_provenance_mut(addr)
    }
}

impl VkHandle for u64 {
    #[inline]
    fn vk_null() -> Self {
        0
    }
    #[inline]
    fn is_vk_null(self) -> bool {
        self == 0
    }
    #[inline]
    fn to_u64(self) -> u64 {
        self
    }
    #[inline]
    fn from_u64(raw: u64) -> Self {
        raw
    }
}

/// Return `VK_NULL_HANDLE` for any Vulkan handle type `H`.
#[inline]
pub fn vk_null<H: VkHandle>() -> H {
    H::vk_null()
}

/// Convert a `PFN_vkVoidFunction` returned by `vkGetInstanceProcAddr` or `vkGetDeviceProcAddr`
/// into its declared Vulkan function-pointer type `F` (the single Vulkan proc-addr conversion
/// helper per `RUST.md §2`).
///
/// # Safety
/// `F` must be a non-null `unsafe extern "C" fn(...)` matching the Vulkan command named in the
/// `vkGet*ProcAddr` lookup (`<vulkan/vulkan_core.h>`).
pub unsafe fn cast_vk_fn<F: Copy>(raw: PFN_vkVoidFunction) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<unsafe extern "C" fn()>()) };
    let func = raw?;
    // SAFETY: `func` is a non-null function pointer returned by Vulkan's `vkGet*ProcAddr`,
    // `size_of::<F>() == size_of::<unsafe extern "C" fn()>()`, and the caller guarantees `F`
    // matches the queried Vulkan command's signature (`RUST.md §2`).
    let typed: F = unsafe { transmute_copy(&func) };
    Some(typed)
}

/// Resolve an instance-level Vulkan command via `vkGetInstanceProcAddr`.
///
/// # Safety
/// `F` must match the C signature of `name` in `<vulkan/vulkan_core.h>`, and `gipa`/`instance`
/// must be valid.
pub unsafe fn try_instance_fn<F: Copy>(
    gipa: unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction,
    instance: VkInstance,
    name: &CStr,
) -> Option<F> {
    // SAFETY: caller guarantees `gipa` and `instance` are valid; `name` is NUL-terminated.
    let raw = unsafe { gipa(instance, name.as_ptr()) };
    // SAFETY: caller guarantees `F` matches `name`'s Vulkan C signature.
    unsafe { cast_vk_fn(raw) }
}

/// Resolve an instance-level Vulkan command, returning an error naming the missing symbol.
///
/// # Errors
/// Returns an error string naming `name` if `gipa` returns null.
///
/// # Safety
/// `F` must match the C signature of `name` in `<vulkan/vulkan_core.h>`.
pub unsafe fn instance_fn<F: Copy>(
    gipa: unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction,
    instance: VkInstance,
    name: &CStr,
) -> Result<F, String> {
    // SAFETY: forwarded to `try_instance_fn` with the same preconditions.
    unsafe { try_instance_fn(gipa, instance, name) }
        .ok_or_else(|| format!("missing {}", name.to_string_lossy()))
}

/// Resolve a device-level Vulkan command via `vkGetDeviceProcAddr`.
///
/// # Safety
/// `F` must match the C signature of `name` in `<vulkan/vulkan_core.h>`, and `gdpa`/`device`
/// must be valid.
pub unsafe fn try_device_fn<F: Copy>(
    gdpa: unsafe extern "C" fn(VkDevice, *const libc::c_char) -> PFN_vkVoidFunction,
    device: VkDevice,
    name: &CStr,
) -> Option<F> {
    // SAFETY: caller guarantees `gdpa` and `device` are valid; `name` is NUL-terminated.
    let raw = unsafe { gdpa(device, name.as_ptr()) };
    // SAFETY: caller guarantees `F` matches `name`'s Vulkan C signature.
    unsafe { cast_vk_fn(raw) }
}

/// Resolve a required instance-level Vulkan function typed by its bindgen `PFN_vk*` alias,
/// exiting via [`crate::io_util::die`] if missing.
#[macro_export]
macro_rules! vk_inst_fn {
    ($gipa:expr, $inst:expr, $ty:ty, $name:expr) => {{
        // SAFETY: caller supplies the bindgen `PFN_vk*` alias matching `$name`.
        unsafe { $crate::vk::instance_pfn::<$ty>($gipa, $inst, $name) }
            .unwrap_or_else(|e| $crate::io_util::die(e))
    }};
}

/// Resolve a required device-level Vulkan function typed by its bindgen `PFN_vk*` alias,
/// exiting via [`crate::io_util::die`] if missing.
#[macro_export]
macro_rules! vk_dev_fn {
    ($gdpa:expr, $dev:expr, $ty:ty, $name:expr) => {{
        // SAFETY: caller supplies the bindgen `PFN_vk*` alias matching `$name`.
        unsafe { $crate::vk::device_pfn::<$ty>($gdpa, $dev, $name) }
            .unwrap_or_else(|e| $crate::io_util::die(e))
    }};
}

/// Extract the non-null function-pointer type from a bindgen `Option<unsafe extern "C" fn(...)>`
/// Vulkan `PFN_vk*` alias so callers never wrap or unwrap `Option` around required entry points.
pub trait VkPfn {
    /// Underlying non-null `unsafe extern "C" fn(...)` type.
    type Fn: Copy;
}

impl<F: Copy> VkPfn for Option<F> {
    type Fn = F;
}

/// Resolve an instance-level Vulkan command typed by its bindgen `PFN_vk*` alias.
///
/// # Safety
/// `P` must be the bindgen `PFN_vk*` alias matching `name` in `<vulkan/vulkan_core.h>`, and
/// `gipa`/`instance` must be valid.
pub unsafe fn try_instance_pfn<P: VkPfn>(
    gipa: unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction,
    instance: VkInstance,
    name: &CStr,
) -> Option<P::Fn> {
    // SAFETY: forwarded to `try_instance_fn`; `P::Fn` is the bare `PFN_vk*` signature.
    unsafe { try_instance_fn::<P::Fn>(gipa, instance, name) }
}

/// Resolve a required instance-level Vulkan command typed by its bindgen `PFN_vk*` alias.
///
/// # Errors
/// Returns an error string naming `name` if `gipa` returns null.
///
/// # Safety
/// `P` must be the bindgen `PFN_vk*` alias matching `name` in `<vulkan/vulkan_core.h>`.
pub unsafe fn instance_pfn<P: VkPfn>(
    gipa: unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction,
    instance: VkInstance,
    name: &CStr,
) -> Result<P::Fn, String> {
    // SAFETY: forwarded to `instance_fn`; `P::Fn` is the bare `PFN_vk*` signature.
    unsafe { instance_fn::<P::Fn>(gipa, instance, name) }
}

/// Resolve a device-level Vulkan command typed by its bindgen `PFN_vk*` alias.
///
/// # Safety
/// `P` must be the bindgen `PFN_vk*` alias matching `name` in `<vulkan/vulkan_core.h>`, and
/// `gdpa`/`device` must be valid.
pub unsafe fn try_device_pfn<P: VkPfn>(
    gdpa: unsafe extern "C" fn(VkDevice, *const libc::c_char) -> PFN_vkVoidFunction,
    device: VkDevice,
    name: &CStr,
) -> Option<P::Fn> {
    // SAFETY: forwarded to `try_device_fn`; `P::Fn` is the bare `PFN_vk*` signature.
    unsafe { try_device_fn::<P::Fn>(gdpa, device, name) }
}

/// Resolve a required device-level Vulkan command typed by its bindgen `PFN_vk*` alias.
///
/// # Errors
/// Returns an error string naming `name` if `gdpa` returns null.
///
/// # Safety
/// `P` must be the bindgen `PFN_vk*` alias matching `name` in `<vulkan/vulkan_core.h>`.
pub unsafe fn device_pfn<P: VkPfn>(
    gdpa: unsafe extern "C" fn(VkDevice, *const libc::c_char) -> PFN_vkVoidFunction,
    device: VkDevice,
    name: &CStr,
) -> Result<P::Fn, String> {
    // SAFETY: forwarded to `device_fn`; `P::Fn` is the bare `PFN_vk*` signature.
    unsafe { device_fn::<P::Fn>(gdpa, device, name) }
}

/// Resolve a device-level Vulkan command, returning an error naming the missing symbol.
///
/// # Errors
/// Returns an error string naming `name` if `gdpa` returns null.
///
/// # Safety
/// `F` must match the C signature of `name` in `<vulkan/vulkan_core.h>`.
pub unsafe fn device_fn<F: Copy>(
    gdpa: unsafe extern "C" fn(VkDevice, *const libc::c_char) -> PFN_vkVoidFunction,
    device: VkDevice,
    name: &CStr,
) -> Result<F, String> {
    // SAFETY: forwarded to `try_device_fn` with the same preconditions.
    unsafe { try_device_fn(gdpa, device, name) }
        .ok_or_else(|| format!("missing {}", name.to_string_lossy()))
}

/// Load `vk_icdGetInstanceProcAddr` or `vkGetInstanceProcAddr` from a `DynLib`.
///
/// # Errors
/// Returns an error string if neither allowed entry point is exported by `lib`.
pub fn load_gipa(
    lib: &DynLib,
    prefer_icd: bool,
    fallback_other: bool,
) -> Result<unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction, String> {
    type Gipa = unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction;
    let first = if prefer_icd {
        c"vk_icdGetInstanceProcAddr"
    } else {
        c"vkGetInstanceProcAddr"
    };
    let second = if prefer_icd {
        c"vkGetInstanceProcAddr"
    } else {
        c"vk_icdGetInstanceProcAddr"
    };
    // SAFETY: both symbols have signature `PFN_vkGetInstanceProcAddr` (`<vulkan/vk_icd.h>` / `<vulkan/vulkan_core.h>`).
    if let Some(f) = unsafe { lib.dlsym_fn::<Gipa>(first) } {
        return Ok(f);
    }
    if fallback_other {
        // SAFETY: fallback entry point has the same `PFN_vkGetInstanceProcAddr` signature.
        if let Some(f) = unsafe { lib.dlsym_fn::<Gipa>(second) } {
            return Ok(f);
        }
    }
    Err(format!("library lacks {}", first.to_string_lossy()))
}

/// Negotiate ICD loader interface version 5 if the library exports
/// `vk_icdNegotiateLoaderICDInterfaceVersion`.
///
/// # Errors
/// Returns an error string if the exported negotiation function returns a non-`VK_SUCCESS` code.
pub fn negotiate_icd_version(lib: &DynLib) -> Result<(), String> {
    type Negotiate = unsafe extern "C" fn(*mut u32) -> VkResult;
    // SAFETY: `vk_icdNegotiateLoaderICDInterfaceVersion` in `<vulkan/vk_icd.h>` has signature `VkResult (*)(uint32_t *)`.
    let Some(neg) =
        (unsafe { lib.dlsym_fn::<Negotiate>(c"vk_icdNegotiateLoaderICDInterfaceVersion") })
    else {
        return Ok(());
    };
    let mut ver = 5_u32;
    // SAFETY: `ver` is a valid mutable `u32`.
    let rc = unsafe { neg(&raw mut ver) };
    if rc == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!("ICD interface negotiation returned {rc}"))
    }
}

/// Check a `VkResult` and exit via [`die`] if non-zero.
pub fn vk_check(result: VkResult, operation: &str) {
    if result != VK_SUCCESS {
        die(format!("{operation} returned {result}"));
    }
}

/// Find a memory type index matching `type_bits` with all `want` flags set and no `avoid` flags.
pub fn find_memory_type(
    mp: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    want: VkMemoryPropertyFlags,
    avoid: VkMemoryPropertyFlags,
) -> Option<u32> {
    let count = mp
        .memoryTypeCount
        .min(nv_rm_core::conv::const_u32_from_usize(mp.memoryTypes.len()));
    for i in 0..count {
        let idx = nv_rm_core::conv::usize_from_u32(i);
        let flags = mp.memoryTypes[idx].propertyFlags;
        if (type_bits & (1_u32 << i)) != 0 && (flags & want) == want && (flags & avoid) == 0 {
            return Some(i);
        }
    }
    None
}

/// Find a `HOST_VISIBLE | HOST_COHERENT` memory type index.
pub fn find_host_coherent_type(
    mp: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    find_memory_type(
        mp,
        type_bits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0,
    )
}

/// Select the first NVIDIA physical device (`vendorID == 0x10de`) from `pds`.
///
/// # Safety
/// `get_props` and every handle in `pds` must belong to a live `VkInstance`.
pub unsafe fn select_nvidia_pd(
    pds: &[VkPhysicalDevice],
    get_props: unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties),
) -> Option<(VkPhysicalDevice, VkPhysicalDeviceProperties)> {
    for &pd in pds {
        let mut props: VkPhysicalDeviceProperties = {
            // SAFETY: `VkPhysicalDeviceProperties` is a plain C struct valid when zeroed.
            unsafe { std::mem::zeroed() }
        };
        // SAFETY: `pd` is a valid physical device and `props` is writable.
        unsafe { get_props(pd, &raw mut props) };
        if props.vendorID == 0x10de {
            return Some((pd, props));
        }
    }
    None
}

/// Read a SPIR-V file from disk, validate it, and create a `VkShaderModule`.
///
/// # Errors
/// Returns an error if reading `path`, SPIR-V validation, or `vkCreateShaderModule` fails.
///
/// # Safety
/// `create_shader` and `device` must be valid Vulkan handles.
pub unsafe fn load_spirv_module(
    create_shader: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const vk_test_sys::VkAllocationCallbacks,
        *mut VkShaderModule,
    ) -> VkResult,
    device: VkDevice,
    path: &str,
) -> Result<VkShaderModule, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let words = validate_spirv(&bytes).map_err(str::to_owned)?;
    // SAFETY: forwarded to `create_spirv_module_words` with valid `device` and `words`.
    unsafe { create_spirv_module_words(create_shader, device, &words) }
}

/// Create a `VkShaderModule` from validated SPIR-V `u32` words.
///
/// # Errors
/// Returns an error if the byte size overflows or `vkCreateShaderModule` fails.
///
/// # Safety
/// `create_shader` and `device` must be valid Vulkan handles.
pub unsafe fn create_spirv_module_words(
    create_shader: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const vk_test_sys::VkAllocationCallbacks,
        *mut VkShaderModule,
    ) -> VkResult,
    device: VkDevice,
    words: &[u32],
) -> Result<VkShaderModule, String> {
    let info = VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        codeSize: words.len().checked_mul(4).ok_or("SPIR-V size overflow")?,
        pCode: words.as_ptr(),
    };
    let mut shader: VkShaderModule = vk_null();
    // SAFETY: `device`, `info` (pointing to `words`), and `shader` are valid.
    let rc = unsafe { create_shader(device, &raw const info, ptr::null(), &raw mut shader) };
    if rc == VK_SUCCESS {
        Ok(shader)
    } else {
        Err(format!("vkCreateShaderModule returned {rc}"))
    }
}

/// Resolve `vkCreateInstance` from `vkGetInstanceProcAddr`.
///
/// # Errors
/// Returns an error string if `vkCreateInstance` cannot be resolved.
///
/// # Safety
/// `gipa` must be a valid `vkGetInstanceProcAddr` function pointer.
pub unsafe fn resolve_create_instance(
    gipa: unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction,
) -> Result<
    unsafe extern "C" fn(
        *const vk_test_sys::VkInstanceCreateInfo,
        *const vk_test_sys::VkAllocationCallbacks,
        *mut VkInstance,
    ) -> VkResult,
    String,
> {
    // SAFETY: `vkCreateInstance` matches `PFN_vkCreateInstance` in `<vulkan/vulkan_core.h>`.
    unsafe { instance_fn(gipa, vk_null(), c"vkCreateInstance") }
}

/// Resolve `vkGetDeviceProcAddr` from `vkGetInstanceProcAddr`.
///
/// # Errors
/// Returns an error string if `vkGetDeviceProcAddr` cannot be resolved.
///
/// # Safety
/// `gipa` and `instance` must be valid.
pub unsafe fn resolve_gdpa(
    gipa: unsafe extern "C" fn(VkInstance, *const libc::c_char) -> PFN_vkVoidFunction,
    instance: VkInstance,
) -> Result<unsafe extern "C" fn(VkDevice, *const libc::c_char) -> PFN_vkVoidFunction, String> {
    // SAFETY: `vkGetDeviceProcAddr` matches `PFN_vkGetDeviceProcAddr` in `<vulkan/vulkan_core.h>`.
    unsafe { instance_fn(gipa, instance, c"vkGetDeviceProcAddr") }
}

/// Check `PFN_vkGetInstanceProcAddr` non-null and unwrap to raw function pointer.
///
/// # Errors
/// Returns an error string naming `name` if `pfn` is `None`.
pub fn unwrap_pfn<T: Copy>(pfn: Option<T>, name: &str) -> Result<T, String> {
    pfn.ok_or_else(|| format!("missing {name}"))
}

/// Convert a `PFN_vkVoidFunction` into a raw code address for `dladdr` diagnostics.
pub fn vk_fn_addr(raw: PFN_vkVoidFunction) -> *const c_void {
    #[expect(
        clippy::as_conversions,
        reason = "dladdr takes a raw void pointer to identify the defining shared object"
    )]
    raw.map_or(ptr::null(), |f| f as *const c_void)
}

/// Re-export `c_void` for callers checking `dladdr` addresses.
pub type VoidPtr = *const c_void;

/// Checked accessor over a CPU-mapped GPU or dma-buf byte region (`RUST.md §3`).
///
/// Uses volatile loads/stores and bounds checks every access against `len` so no Rust `&[u8]` or
/// `&mut [u8]` reference ever aliases memory visible to the GPU or another process.
#[derive(Debug, Clone, Copy)]
pub struct MappedMem {
    ptr: *mut u8,
    len: usize,
}

impl MappedMem {
    /// Wrap a non-null mapped base pointer covering `len` readable/writable bytes.
    ///
    /// # Errors
    /// Returns an error string if `ptr` is null.
    ///
    /// # Safety
    /// `ptr` must be non-null and valid for volatile reads and writes over `len` bytes for the
    /// lifetime of the returned [`MappedMem`].
    pub unsafe fn new(ptr: *mut c_void, len: usize) -> Result<Self, &'static str> {
        if ptr.is_null() {
            return Err("mapped memory pointer is NULL");
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }

    /// Mapped length in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the mapped length is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw base pointer (for `munmap` or `vkUnmapMemory` callers).
    #[inline]
    pub const fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    fn ptr_at(&self, off: usize) -> *mut u8 {
        assert!(off <= self.len, "MappedMem pointer offset out of bounds");
        // SAFETY: `off <= self.len` verified above; `self.ptr` covers `self.len` bytes.
        unsafe { self.ptr.add(off) }
    }

    /// Read one byte at byte offset `off`.
    ///
    /// # Panics
    /// Panics if `off >= self.len`.
    #[inline]
    pub fn read_u8(&self, off: usize) -> u8 {
        assert!(off < self.len, "MappedMem::read_u8 out of bounds");
        let p = self.ptr_at(off);
        // SAFETY: `off < self.len` verified above; `p` points to one readable byte.
        unsafe { p.read_volatile() }
    }

    /// Write one byte at byte offset `off`.
    ///
    /// # Panics
    /// Panics if `off >= self.len`.
    #[inline]
    pub fn write_u8(&self, off: usize, val: u8) {
        assert!(off < self.len, "MappedMem::write_u8 out of bounds");
        let p = self.ptr_at(off);
        // SAFETY: `off < self.len` verified above; `p` points to one writable byte.
        unsafe { p.write_volatile(val) };
    }

    /// Read a little-endian `u32` at word index `word_idx` (byte offset `word_idx * 4`).
    ///
    /// # Panics
    /// Panics if `word_idx * 4 + 4 > self.len`.
    #[inline]
    pub fn read_u32(&self, word_idx: usize) -> u32 {
        let off = word_idx
            .checked_mul(4)
            .expect("MappedMem::read_u32 offset overflow");
        let end = off
            .checked_add(4)
            .expect("MappedMem::read_u32 end overflow");
        assert!(end <= self.len, "MappedMem::read_u32 out of bounds");
        let mut bytes = [0_u8; 4];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let p = self.ptr_at(off + i);
            // SAFETY: `off + i < end <= self.len`.
            *slot = unsafe { p.read_volatile() };
        }
        u32::from_le_bytes(bytes)
    }

    /// Write a little-endian `u32` at word index `word_idx` (byte offset `word_idx * 4`).
    ///
    /// # Panics
    /// Panics if `word_idx * 4 + 4 > self.len`.
    #[inline]
    pub fn write_u32(&self, word_idx: usize, val: u32) {
        let off = word_idx
            .checked_mul(4)
            .expect("MappedMem::write_u32 offset overflow");
        let end = off
            .checked_add(4)
            .expect("MappedMem::write_u32 end overflow");
        assert!(end <= self.len, "MappedMem::write_u32 out of bounds");
        for (i, b) in val.to_le_bytes().into_iter().enumerate() {
            let p = self.ptr_at(off + i);
            // SAFETY: `off + i < end <= self.len`.
            unsafe { p.write_volatile(b) };
        }
    }

    /// Read a little-endian `u64` at qword index `qword_idx` (byte offset `qword_idx * 8`).
    ///
    /// # Panics
    /// Panics if `qword_idx * 8 + 8 > self.len`.
    #[inline]
    pub fn read_u64(&self, qword_idx: usize) -> u64 {
        let off = qword_idx
            .checked_mul(8)
            .expect("MappedMem::read_u64 offset overflow");
        let end = off
            .checked_add(8)
            .expect("MappedMem::read_u64 end overflow");
        assert!(end <= self.len, "MappedMem::read_u64 out of bounds");
        let mut bytes = [0_u8; 8];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let p = self.ptr_at(off + i);
            // SAFETY: `off + i < end <= self.len`.
            *slot = unsafe { p.read_volatile() };
        }
        u64::from_le_bytes(bytes)
    }

    /// Read a little-endian `f32` at float index `idx` (byte offset `idx * 4`).
    #[inline]
    pub fn read_f32(&self, idx: usize) -> f32 {
        f32::from_bits(self.read_u32(idx))
    }

    /// Copy `dst.len()` bytes starting at byte offset `off` into `dst`.
    ///
    /// # Panics
    /// Panics if `off + dst.len() > self.len`.
    pub fn read_bytes(&self, off: usize, dst: &mut [u8]) {
        let end = off
            .checked_add(dst.len())
            .expect("MappedMem::read_bytes end overflow");
        assert!(end <= self.len, "MappedMem::read_bytes out of bounds");
        let src = self.ptr_at(off);
        // SAFETY: `src` is valid for `dst.len()` readable bytes and non-overlapping with `dst`.
        unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
    }

    /// Copy `src` bytes into the mapping starting at byte offset `off`.
    ///
    /// # Panics
    /// Panics if `off + src.len() > self.len`.
    pub fn write_bytes(&self, off: usize, src: &[u8]) {
        let end = off
            .checked_add(src.len())
            .expect("MappedMem::write_bytes end overflow");
        assert!(end <= self.len, "MappedMem::write_bytes out of bounds");
        let dst = self.ptr_at(off);
        // SAFETY: `dst` is valid for `src.len()` writable bytes and non-overlapping with `src`.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    }

    /// Fill the entire mapped region with `byte`.
    pub fn fill_u8(&self, byte: u8) {
        // SAFETY: `self.ptr` is valid for `self.len` writable bytes.
        unsafe { ptr::write_bytes(self.ptr, byte, self.len) };
    }

    /// Fill `self.len / 4` little-endian `u32` words with `val`.
    pub fn fill_u32(&self, val: u32) {
        let words = self.len / 4;
        for i in 0..words {
            self.write_u32(i, val);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MappedMem, VkHandle, find_memory_type};
    use std::ffi::c_void;
    use vk_test_sys::{
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VkMemoryHeap, VkMemoryType,
        VkPhysicalDeviceMemoryProperties,
    };

    #[test]
    fn mapped_mem_reads_writes_and_copies() {
        let mut backing = vec![0_u8; 32];
        // SAFETY: `backing` stays alive for the test and is exclusively accessed through `mem`.
        let mem = unsafe { MappedMem::new(backing.as_mut_ptr().cast::<c_void>(), backing.len()) }
            .expect("non-null");
        mem.fill_u32(0xa55a_f00d);
        assert_eq!(mem.read_u32(0), 0xa55a_f00d);
        assert_eq!(mem.read_u32(7), 0xa55a_f00d);
        mem.write_bytes(4, &[1, 2, 3, 4]);
        let mut out = [0_u8; 4];
        mem.read_bytes(4, &mut out);
        assert_eq!(out, [1, 2, 3, 4]);
        mem.write_u8(0, 0x7f);
        assert_eq!(mem.read_u8(0), 0x7f);
        assert_eq!(mem.len(), 32);
        assert!(!mem.is_empty());
        // SAFETY: null pointer must be rejected.
        assert!(unsafe { MappedMem::new(std::ptr::null_mut(), 8) }.is_err());
    }

    #[test]
    fn handle_null_and_roundtrip() {
        let p: *mut u8 = VkHandle::vk_null();
        assert!(p.is_vk_null());
        let fake: *mut u8 = VkHandle::from_u64(0x5c);
        assert_eq!(fake.to_u64(), 0x5c);
        assert!(0_u64.is_vk_null());
        assert_eq!(u64::from_u64(0x5c).to_u64(), 0x5c);
    }

    #[test]
    fn find_memory_type_respects_bits_want_and_avoid() {
        let mut mp = VkPhysicalDeviceMemoryProperties {
            memoryTypeCount: 3,
            memoryTypes: [VkMemoryType {
                propertyFlags: 0,
                heapIndex: 0,
            }; 32],
            memoryHeapCount: 0,
            memoryHeaps: [VkMemoryHeap { size: 0, flags: 0 }; 16],
        };
        mp.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        mp.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mp.memoryTypes[2].propertyFlags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        assert_eq!(
            find_memory_type(&mp, 0b111, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0),
            Some(1)
        );
        assert_eq!(
            find_memory_type(
                &mp,
                0b111,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            ),
            Some(2)
        );
        assert_eq!(
            find_memory_type(&mp, 0b001, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0),
            None
        );
    }
}
