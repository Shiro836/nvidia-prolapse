// SPDX-License-Identifier: MIT
//! `VK_ANDROID_native_buffer` format tables, gralloc0/gralloc1 swapchain usage translation,
//! minigbm `cros_gralloc_handle` header validation, and memory-type selection.
//!
//! Pure functions and static tables; stateless, usable from any thread.

use hal_sys::{
    CROS_GRALLOC_MAGIC, DRV_MAX_FDS, GRALLOC_USAGE_HW_COMPOSER, GRALLOC_USAGE_HW_RENDER,
    GRALLOC_USAGE_HW_TEXTURE, HAL_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL,
    HAL_SYS_DRM_FORMAT_ABGR8888, HAL_SYS_DRM_FORMAT_ABGR2101010, HAL_SYS_DRM_FORMAT_ABGR16161616F,
    HAL_SYS_DRM_FORMAT_ARGB8888, HAL_SYS_DRM_FORMAT_R8, HAL_SYS_DRM_FORMAT_RGB565,
    HAL_SYS_DRM_FORMAT_XBGR8888, HAL_SYS_DRM_FORMAT_XBGR2101010, HAL_SYS_DRM_FORMAT_XBGR16161616F,
    HAL_SYS_DRM_FORMAT_XRGB8888, HAL_SYS_GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE,
    HAL_SYS_GRALLOC1_CONSUMER_USAGE_HWCOMPOSER, HAL_SYS_GRALLOC1_PRODUCER_USAGE_GPU_RENDER_TARGET,
    HAL_SYS_NATIVE_HANDLE_T_SIZE, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R5G6B5_UNORM_PACK16, VK_FORMAT_R8_UNORM,
    VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID, VkFormat, VkImageUsageFlags,
    VkPhysicalDeviceMemoryProperties, VkSwapchainImageUsageFlagsANDROID,
};
use nv_rm_core::conv::usize_from_u32;

/// One `VkFormat` to acceptable DRM fourcc pair mapping for swapchain buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnbFormatEntry {
    /// Vulkan swapchain image format.
    pub vk: VkFormat,
    /// Two DRM fourcc values minigbm may allocate for `vk` (e.g. alpha and X variants).
    pub fourcc: [u32; 2],
}

/// Swapchain image formats offered by the Android 13 Vulkan loader (`swapchain.cpp:764-821`).
pub const ANB_FORMATS: &[AnbFormatEntry] = &[
    AnbFormatEntry {
        vk: VK_FORMAT_R8G8B8A8_UNORM,
        fourcc: [HAL_SYS_DRM_FORMAT_ABGR8888, HAL_SYS_DRM_FORMAT_XBGR8888],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_R8G8B8A8_SRGB,
        fourcc: [HAL_SYS_DRM_FORMAT_ABGR8888, HAL_SYS_DRM_FORMAT_XBGR8888],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_B8G8R8A8_UNORM,
        fourcc: [HAL_SYS_DRM_FORMAT_ARGB8888, HAL_SYS_DRM_FORMAT_XRGB8888],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_B8G8R8A8_SRGB,
        fourcc: [HAL_SYS_DRM_FORMAT_ARGB8888, HAL_SYS_DRM_FORMAT_XRGB8888],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_R5G6B5_UNORM_PACK16,
        fourcc: [HAL_SYS_DRM_FORMAT_RGB565, HAL_SYS_DRM_FORMAT_RGB565],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_R16G16B16A16_SFLOAT,
        fourcc: [
            HAL_SYS_DRM_FORMAT_ABGR16161616F,
            HAL_SYS_DRM_FORMAT_XBGR16161616F,
        ],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        fourcc: [
            HAL_SYS_DRM_FORMAT_ABGR2101010,
            HAL_SYS_DRM_FORMAT_XBGR2101010,
        ],
    },
    AnbFormatEntry {
        vk: VK_FORMAT_R8_UNORM,
        fourcc: [HAL_SYS_DRM_FORMAT_R8, HAL_SYS_DRM_FORMAT_R8],
    },
];

/// Vulkan usages mapped to gralloc render-target usage.
pub const RENDER_USAGE: VkImageUsageFlags =
    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

/// Vulkan usages mapped to gralloc texture usage.
pub const TEXTURE_USAGE: VkImageUsageFlags = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
    | VK_IMAGE_USAGE_SAMPLED_BIT
    | VK_IMAGE_USAGE_STORAGE_BIT
    | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

/// Whether `format` is mapped to DRM fourcc(s) for `VK_ANDROID_native_buffer`.
pub fn anb_format_known(format: VkFormat) -> bool {
    ANB_FORMATS.iter().any(|e| e.vk == format)
}

/// Whether `fourcc` is an acceptable minigbm DRM format for swapchain `format`.
pub fn anb_format_matches_fourcc(format: VkFormat, fourcc: u32) -> bool {
    ANB_FORMATS
        .iter()
        .find(|e| e.vk == format)
        .is_some_and(|e| e.fourcc[0] == fourcc || e.fourcc[1] == fourcc)
}

/// Format a 32-bit DRM fourcc into four printable ASCII characters (`'?'` for non-printable bytes).
pub fn fourcc_to_string(fourcc: u32) -> String {
    let mut s = String::with_capacity(4);
    for b in fourcc.to_le_bytes() {
        let ch = if (32..127).contains(&b) {
            char::from(b)
        } else {
            '?'
        };
        s.push(ch);
    }
    s
}

/// Error returned when swapchain gralloc usage cannot be derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SwapchainUsageError {
    /// `VkFormat` has no gralloc/DRM mapping in this HAL.
    #[error("VkFormat {0} has no gralloc/DRM mapping in this HAL")]
    UnknownFormat(VkFormat),
    /// Image usage bits are empty or contain bits outside `RENDER_USAGE | TEXTURE_USAGE`.
    #[error(
        "image usage 0x{usage:x} cannot be expressed as gralloc usage (allowed: 0x{allowed:x})"
    )]
    UnsupportedUsage {
        /// Usage mask supplied by the caller.
        usage: VkImageUsageFlags,
        /// Allowed usage mask.
        allowed: VkImageUsageFlags,
    },
    /// Shared presentable (front-buffer) swapchain image requested.
    #[error(
        "shared presentable image requested, but this HAL does not support front-buffer rendering"
    )]
    SharedImageUnsupported,
}

fn check_swapchain_usage(
    format: VkFormat,
    usage: VkImageUsageFlags,
) -> Result<(), SwapchainUsageError> {
    if !anb_format_known(format) {
        return Err(SwapchainUsageError::UnknownFormat(format));
    }
    let allowed = RENDER_USAGE | TEXTURE_USAGE;
    if (usage & !allowed) != 0 || (usage & allowed) == 0 {
        return Err(SwapchainUsageError::UnsupportedUsage { usage, allowed });
    }
    Ok(())
}

/// Compute legacy gralloc0 usage flags for `vkGetSwapchainGrallocUsageANDROID`.
///
/// # Errors
/// Returns [`SwapchainUsageError`] if the format or image usage has no gralloc mapping.
pub fn swapchain_gralloc_usage(
    format: VkFormat,
    image_usage: VkImageUsageFlags,
) -> Result<i32, SwapchainUsageError> {
    check_swapchain_usage(format, image_usage)?;
    let mut u = GRALLOC_USAGE_HW_COMPOSER;
    if (image_usage & RENDER_USAGE) != 0 {
        u |= GRALLOC_USAGE_HW_RENDER;
    }
    if (image_usage & TEXTURE_USAGE) != 0 {
        u |= GRALLOC_USAGE_HW_TEXTURE;
    }
    Ok(u.cast_signed())
}

/// Compute gralloc1 `(consumer, producer)` usage flags for `vkGetSwapchainGrallocUsage2ANDROID`.
///
/// # Errors
/// Returns [`SwapchainUsageError`] for shared presentable images or unsupported format/usage.
pub fn swapchain_gralloc_usage2(
    format: VkFormat,
    image_usage: VkImageUsageFlags,
    swapchain_usage: VkSwapchainImageUsageFlagsANDROID,
) -> Result<(u64, u64), SwapchainUsageError> {
    if (swapchain_usage & VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID) != 0 {
        return Err(SwapchainUsageError::SharedImageUnsupported);
    }
    check_swapchain_usage(format, image_usage)?;
    let mut consumer = HAL_SYS_GRALLOC1_CONSUMER_USAGE_HWCOMPOSER;
    let mut producer = 0u64;
    if (image_usage & RENDER_USAGE) != 0 {
        producer |= HAL_SYS_GRALLOC1_PRODUCER_USAGE_GPU_RENDER_TARGET;
    }
    if (image_usage & TEXTURE_USAGE) != 0 {
        consumer |= HAL_SYS_GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE;
    }
    Ok((consumer, producer))
}

/// Result of validating the `native_handle_t` header before reading `cros_gralloc_handle` fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CrosHandleError {
    /// `native_handle_t` version, `numFds`, or `numInts` does not match `cros_gralloc_handle`.
    #[error(
        "not a minigbm cros_gralloc_handle (version {version}, numFds {num_fds}, numInts {num_ints}; \
         expected version {expected_version}, 1..{max_fds} fds, fds+ints == {expected_total})"
    )]
    HeaderMismatch {
        /// Observed `native_handle_t::version`.
        version: i32,
        /// Observed `native_handle_t::numFds`.
        num_fds: i32,
        /// Observed `native_handle_t::numInts`.
        num_ints: i32,
        /// Expected `sizeof(native_handle_t)`.
        expected_version: u32,
        /// Maximum allowed fds (`DRV_MAX_FDS`).
        max_fds: u32,
        /// Expected `numFds + numInts`.
        expected_total: u32,
    },
    /// `cros_gralloc_handle::magic` does not equal `CROS_GRALLOC_MAGIC`.
    #[error("magic 0x{actual:08x}, expected 0x{expected:08x} (not a minigbm buffer)")]
    BadMagic {
        /// Observed magic field.
        actual: u32,
        /// Expected `CROS_GRALLOC_MAGIC`.
        expected: u32,
    },
}

/// Validate `native_handle_t` header fields before dereferencing the full `cros_gralloc_handle`.
///
/// # Errors
/// Returns [`CrosHandleError::HeaderMismatch`] if version, fd count, or int count differ.
pub fn validate_cros_handle_header(
    version: i32,
    num_fds: i32,
    num_ints: i32,
) -> Result<(), CrosHandleError> {
    let expected_version = HAL_SYS_NATIVE_HANDLE_T_SIZE;
    let max_fds = DRV_MAX_FDS;
    let expected_total = HAL_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL;
    let total = u32::try_from(num_fds)
        .ok()
        .zip(u32::try_from(num_ints).ok())
        .and_then(|(f, i)| f.checked_add(i));
    let version_ok = u32::try_from(version).ok() == Some(expected_version);
    let fds_ok = u32::try_from(num_fds).is_ok_and(|f| (1..=max_fds).contains(&f));
    if !version_ok || !fds_ok || total != Some(expected_total) {
        return Err(CrosHandleError::HeaderMismatch {
            version,
            num_fds,
            num_ints,
            expected_version,
            max_fds,
            expected_total,
        });
    }
    Ok(())
}

/// Validate the `cros_gralloc_handle::magic` field.
///
/// # Errors
/// Returns [`CrosHandleError::BadMagic`] if `magic != CROS_GRALLOC_MAGIC`.
pub fn validate_cros_handle_magic(magic: u32) -> Result<(), CrosHandleError> {
    if magic != CROS_GRALLOC_MAGIC {
        return Err(CrosHandleError::BadMagic {
            actual: magic,
            expected: CROS_GRALLOC_MAGIC,
        });
    }
    Ok(())
}

/// Choose a memory type index allowed by `allowed_bits`, preferring `DEVICE_LOCAL` when available.
pub fn pick_memory_type(
    allowed_bits: u32,
    mem_props: &VkPhysicalDeviceMemoryProperties,
) -> Option<u32> {
    let count = mem_props
        .memoryTypeCount
        .min(u32::try_from(mem_props.memoryTypes.len()).unwrap_or(0));
    for i in 0..count {
        let bit = 1u32.checked_shl(i).unwrap_or(0);
        if (allowed_bits & bit) != 0
            && (mem_props.memoryTypes[usize_from_u32(i)].propertyFlags
                & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                != 0
        {
            return Some(i);
        }
    }
    for i in 0..count {
        let bit = 1u32.checked_shl(i).unwrap_or(0);
        if (allowed_bits & bit) != 0 {
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_formatting_and_format_matching() {
        assert_eq!(fourcc_to_string(HAL_SYS_DRM_FORMAT_ABGR8888), "AB24");
        assert_eq!(fourcc_to_string(0x0001_4142), "BA??");
        assert!(anb_format_matches_fourcc(
            VK_FORMAT_R8G8B8A8_SRGB,
            HAL_SYS_DRM_FORMAT_XBGR8888
        ));
        assert!(!anb_format_matches_fourcc(
            VK_FORMAT_R8G8B8A8_SRGB,
            HAL_SYS_DRM_FORMAT_RGB565
        ));
    }

    #[test]
    fn swapchain_usage_mappings() {
        let u0 = swapchain_gralloc_usage(
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )
        .expect("valid usage");
        assert_eq!(
            u0.cast_unsigned(),
            GRALLOC_USAGE_HW_COMPOSER | GRALLOC_USAGE_HW_RENDER | GRALLOC_USAGE_HW_TEXTURE
        );

        let (cons, prod) =
            swapchain_gralloc_usage2(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0)
                .expect("valid usage2");
        assert_eq!(cons, HAL_SYS_GRALLOC1_CONSUMER_USAGE_HWCOMPOSER);
        assert_eq!(prod, HAL_SYS_GRALLOC1_PRODUCER_USAGE_GPU_RENDER_TARGET);

        assert_eq!(
            swapchain_gralloc_usage2(
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID
            ),
            Err(SwapchainUsageError::SharedImageUnsupported)
        );
    }

    #[test]
    fn cros_handle_validation() {
        assert!(validate_cros_handle_header(12, 1, 34).is_ok());
        assert!(validate_cros_handle_header(12, 2, 33).is_ok());
        assert!(validate_cros_handle_header(12, 0, 35).is_err());
        assert!(validate_cros_handle_header(16, 1, 34).is_err());
        assert!(validate_cros_handle_header(12, 1, 35).is_err());
        assert!(validate_cros_handle_magic(CROS_GRALLOC_MAGIC).is_ok());
        assert!(validate_cros_handle_magic(0x1234_5678).is_err());
    }
}
