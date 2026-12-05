// SPDX-License-Identifier: MIT
//! Non-dispatchable handle ABI conversion (LP64 pointers vs LP32 `u64`), dispatchable-object
//! loader-magic validation, and C string buffer utilities.
//!
//! Stateless helpers; usable from any thread.

use std::ffi::{CStr, c_char, c_void};

use hal_sys::HAL_SYS_HWVULKAN_DISPATCH_MAGIC;
use nv_rm_core::conv::usize_from_u32;

use crate::diag::{log_err, log_trace};

/// Lossless conversion between a Vulkan non-dispatchable handle and its 64-bit key across both
/// LP64 (`*mut T`) and LP32 (`u64`) targets.
pub(crate) trait NdHandleRepr: Copy {
    /// Convert this handle into its lossless 64-bit key (`0` for `VK_NULL_HANDLE`).
    fn to_u64(self) -> u64;
    /// Reconstruct a handle from its 64-bit key.
    fn from_u64(v: u64) -> Self;
    /// Null handle (`VK_NULL_HANDLE`).
    fn null_handle() -> Self {
        Self::from_u64(0)
    }
    /// True when this handle is `VK_NULL_HANDLE`.
    fn is_null_handle(self) -> bool {
        self.to_u64() == 0
    }
}

#[cfg(target_pointer_width = "64")]
impl<T> NdHandleRepr for *mut T {
    #[inline]
    fn to_u64(self) -> u64 {
        nv_rm_core::conv::u64_from_usize(self.addr())
    }

    #[inline]
    fn from_u64(v: u64) -> Self {
        let addr = usize::try_from(v).expect("64-bit target holds every u64 address");
        std::ptr::without_provenance_mut(addr)
    }
}

#[cfg(target_pointer_width = "32")]
impl NdHandleRepr for u64 {
    #[inline]
    fn to_u64(self) -> u64 {
        self
    }

    #[inline]
    fn from_u64(v: u64) -> Self {
        v
    }
}

/// Convert any non-dispatchable handle to its 64-bit key.
#[inline]
pub(crate) fn nd_to_u64<H: NdHandleRepr>(h: H) -> u64 {
    h.to_u64()
}

/// Reconstruct any non-dispatchable handle from its 64-bit key.
#[inline]
pub(crate) fn u64_to_nd<H: NdHandleRepr>(v: u64) -> H {
    H::from_u64(v)
}

/// Null non-dispatchable handle (`VK_NULL_HANDLE`).
#[inline]
pub(crate) fn nd_null<H: NdHandleRepr>() -> H {
    H::null_handle()
}

/// True when a non-dispatchable handle is `VK_NULL_HANDLE`.
#[inline]
pub(crate) fn nd_is_null<H: NdHandleRepr>(h: H) -> bool {
    h.is_null_handle()
}

/// Validate and repair the loader dispatch magic word at the start of an ICD-allocated
/// dispatchable handle (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`,
/// `VkCommandBuffer`).
///
/// # Safety
/// `obj` must point to a valid, word-aligned dispatchable Vulkan object returned by the ICD.
/// If `parent` is non-null, it must point to the valid parent dispatchable object whose leading
/// word may already hold the loader's dispatch pointer.
pub(crate) unsafe fn dispatch_check(obj: *mut c_void, parent: *const c_void, what: &str) {
    if obj.is_null() {
        return;
    }
    let word_ptr = obj.cast::<usize>();
    // SAFETY: caller guarantees `obj` is a valid aligned dispatchable Vulkan handle.
    let v = unsafe { word_ptr.read() };
    let magic = usize_from_u32(HAL_SYS_HWVULKAN_DISPATCH_MAGIC);
    if v == magic {
        log_trace!(
            "dispatch word: {what} {obj:p} = 0x{v:x} (ICD_LOADER_MAGIC already set by the ICD)"
        );
        return;
    }
    if !parent.is_null() {
        // SAFETY: caller guarantees `parent` is a valid aligned parent dispatchable Vulkan handle.
        let parent_word = unsafe { parent.cast::<usize>().read() };
        if v == parent_word {
            log_trace!("dispatch word: {what} {obj:p} = 0x{v:x} (already tagged by the loader)");
            return;
        }
    }
    if (v & usize_from_u32(u32::MAX)) == magic {
        log_err!(
            "dispatch word: {what} {obj:p} = 0x{v:x}: the ICD set only the low 32 bits of \
             ICD_LOADER_MAGIC; the Android loader compares the whole word, writing 0x{magic:x}"
        );
    } else {
        log_err!(
            "dispatch word: {what} {obj:p} = 0x{v:x} is not ICD_LOADER_MAGIC (the ICD did not \
             initialise the word the Khronos ICD contract reserves for the loader); writing 0x{magic:x}"
        );
    }
    // SAFETY: `word_ptr` is the loader-reserved dispatch slot at offset 0 of `obj`.
    unsafe { word_ptr.write(magic) };
}

/// Decode a NUL-terminated `char` array into a Rust `String` (lossy for non-UTF-8).
pub(crate) fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.cast_unsigned())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Borrow a NUL-terminated C string pointer as a lossy UTF-8 string (`"(null)"` if null).
///
/// # Safety
/// If `ptr` is non-null, it must point to a valid NUL-terminated C string for the call duration.
pub(crate) unsafe fn c_ptr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::from("(null)");
    }
    // SAFETY: caller guarantees `ptr` is a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Copy an ASCII/UTF-8 extension name into a fixed-size `c_char` array with NUL termination.
pub(crate) fn write_c_str_buf(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    let max_len = dst.len().saturating_sub(1);
    for (slot, &b) in dst.iter_mut().zip(src.as_bytes().iter()).take(max_len) {
        *slot = b.cast_signed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_check_accepts_and_repairs_magic() {
        let mut obj: usize = usize_from_u32(HAL_SYS_HWVULKAN_DISPATCH_MAGIC);
        // SAFETY: `&raw mut obj` is aligned `usize` storage matching `hwvulkan_dispatch_t`.
        unsafe { dispatch_check((&raw mut obj).cast(), std::ptr::null(), "test") };
        assert_eq!(obj, usize_from_u32(HAL_SYS_HWVULKAN_DISPATCH_MAGIC));

        let mut broken: usize = 0xdead_beef;
        // SAFETY: `&raw mut broken` is aligned `usize` storage.
        unsafe { dispatch_check((&raw mut broken).cast(), std::ptr::null(), "broken") };
        assert_eq!(broken, usize_from_u32(HAL_SYS_HWVULKAN_DISPATCH_MAGIC));

        let parent: usize = 0x1122_3344;
        let mut child: usize = parent;
        // SAFETY: both `child` and `parent` are valid aligned `usize` words.
        unsafe { dispatch_check((&raw mut child).cast(), (&raw const parent).cast(), "child") };
        assert_eq!(child, parent);
    }

    #[test]
    fn nd_handle_roundtrips() {
        let null_img: hal_sys::VkImage = nd_null();
        assert!(nd_is_null(null_img));
        let h: hal_sys::VkImage = u64_to_nd(0x0000_0000_1234_5678);
        assert_eq!(nd_to_u64(h), 0x0000_0000_1234_5678);
    }
}
