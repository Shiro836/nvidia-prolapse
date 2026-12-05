// SPDX-License-Identifier: MIT
//! Non-dispatchable handle keys and Vulkan API version helpers.
//!
//! Non-dispatchable Vulkan handles (`VkImage`, `VkDeviceMemory`, `VkCommandPool`,
//! `VkPrivateDataSlot`, `VkSwapchainKHR`, ...) are pointers on LP64 (`VK_USE_64_BIT_PTR_DEFINES == 1`)
//! and `u64` on LP32 (`VK_USE_64_BIT_PTR_DEFINES == 0`). Keying maps by a `u64` [`NdHandle`]
//! preserves all 64 bits on both ABIs without truncation.
//!
//! Pure value types and functions; stateless, usable from any thread.

/// Lossless 64-bit key for any Vulkan non-dispatchable handle on LP64 and LP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NdHandle(u64);

impl NdHandle {
    /// Null handle (`VK_NULL_HANDLE`).
    pub const NULL: Self = Self(0);

    /// Wrap a raw 64-bit handle key.
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Underlying 64-bit key value.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// True when this handle is `VK_NULL_HANDLE` (`0`).
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// Extract the Vulkan API major version (`VK_API_VERSION_MAJOR`).
#[inline]
pub const fn vk_api_major(v: u32) -> u32 {
    (v >> 22) & 0x7f
}

/// Extract the Vulkan API minor version (`VK_API_VERSION_MINOR`).
#[inline]
pub const fn vk_api_minor(v: u32) -> u32 {
    (v >> 12) & 0x3ff
}

/// Extract the Vulkan API patch version (`VK_API_VERSION_PATCH`).
#[inline]
pub const fn vk_api_patch(v: u32) -> u32 {
    v & 0xfff
}

/// Construct a packed Vulkan API version word (`VK_MAKE_API_VERSION`).
#[inline]
pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

/// True when `v`'s `(major, minor)` is at least `want`'s `(major, minor)`.
#[inline]
pub const fn api_minor_ge(v: u32, want: u32) -> bool {
    let vmaj = vk_api_major(v);
    let wmaj = vk_api_major(want);
    vmaj > wmaj || (vmaj == wmaj && vk_api_minor(v) >= vk_api_minor(want))
}

/// Lower of two Vulkan API versions truncated to `(major, minor, 0)`.
#[inline]
pub const fn api_min(a: u32, b: u32) -> u32 {
    let ma = vk_make_api_version(0, vk_api_major(a), vk_api_minor(a), 0);
    let mb = vk_make_api_version(0, vk_api_major(b), vk_api_minor(b), 0);
    if ma < mb { ma } else { mb }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hal_sys::{
        HAL_SYS_VK_API_VERSION_1_0, HAL_SYS_VK_API_VERSION_1_1, HAL_SYS_VK_API_VERSION_1_3,
        HAL_SYS_VK_API_VERSION_1_4,
    };

    #[test]
    fn api_version_unpack_and_compare() {
        let v13 = vk_make_api_version(0, 1, 3, 275);
        assert_eq!(
            (vk_api_major(v13), vk_api_minor(v13), vk_api_patch(v13)),
            (1, 3, 275)
        );
        assert!(api_minor_ge(v13, HAL_SYS_VK_API_VERSION_1_1));
        assert!(api_minor_ge(v13, HAL_SYS_VK_API_VERSION_1_3));
        assert!(!api_minor_ge(v13, HAL_SYS_VK_API_VERSION_1_4));
        assert_eq!(
            api_min(v13, HAL_SYS_VK_API_VERSION_1_1),
            HAL_SYS_VK_API_VERSION_1_1
        );
        assert_eq!(
            api_min(HAL_SYS_VK_API_VERSION_1_0, v13),
            HAL_SYS_VK_API_VERSION_1_0
        );
    }

    #[test]
    fn nd_handle_null_and_roundtrip() {
        assert!(NdHandle::NULL.is_null());
        let h = NdHandle::new(0x0123_4567_89ab_cdef);
        assert!(!h.is_null());
        assert_eq!(h.raw(), 0x0123_4567_89ab_cdef);
    }
}
