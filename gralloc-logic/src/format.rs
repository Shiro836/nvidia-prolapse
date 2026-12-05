// SPDX-License-Identifier: MIT
//! DRM fourcc to Vulkan format tables and `VkResult` display names.
//!
//! Stateless pure functions; callable from any thread.

use gralloc_sys::{
    GRALLOC_SYS_DRM_FORMAT_ABGR8888, GRALLOC_SYS_DRM_FORMAT_ABGR2101010,
    GRALLOC_SYS_DRM_FORMAT_ABGR16161616F, GRALLOC_SYS_DRM_FORMAT_ARGB8888,
    GRALLOC_SYS_DRM_FORMAT_NV12, GRALLOC_SYS_DRM_FORMAT_P010, GRALLOC_SYS_DRM_FORMAT_R8,
    GRALLOC_SYS_DRM_FORMAT_RGB565, GRALLOC_SYS_DRM_FORMAT_XBGR8888,
    GRALLOC_SYS_DRM_FORMAT_XRGB8888, VK_ERROR_DEVICE_LOST, VK_ERROR_EXTENSION_NOT_PRESENT,
    VK_ERROR_FEATURE_NOT_PRESENT, VK_ERROR_FORMAT_NOT_SUPPORTED, VK_ERROR_INCOMPATIBLE_DRIVER,
    VK_ERROR_INITIALIZATION_FAILED, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
    VK_ERROR_INVALID_EXTERNAL_HANDLE, VK_ERROR_LAYER_NOT_PRESENT, VK_ERROR_MEMORY_MAP_FAILED,
    VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_TOO_MANY_OBJECTS,
    VK_ERROR_UNKNOWN, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, VK_FORMAT_R5G6B5_UNORM_PACK16,
    VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_INCOMPLETE, VK_SUCCESS, VkFormat, VkResult,
};
use thiserror::Error;

/// Failure to map a DRM fourcc to a supported Vulkan format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum FormatError {
    /// The DRM format is outside the single-plane allocation whitelist.
    #[error(
        "DRM format 0x{drm_format:08x} is not in the whitelist; minigbm only passes formats get_gbm_format accepted"
    )]
    UnsupportedSinglePlane {
        /// Raw DRM fourcc supplied by the caller.
        drm_format: u32,
    },
    /// The DRM format is outside the multi-planar `plane_layout` set (NV12 and P010 only).
    #[error(
        "DRM format 0x{drm_format:08x} has no multi-planar Vulkan format here (NV12 and P010 only)"
    )]
    UnsupportedMultiPlanar {
        /// Raw DRM fourcc supplied by the caller.
        drm_format: u32,
    },
}

/// Single-plane pixel formats allocated directly by this backend.
///
/// Formats outside this set return `0` from [`gbm_format`], telling minigbm to lay them
/// out on a linear `R8` carrier (`gbm_mesa_internals.cpp:326, 342-364`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// 8-bit single-channel linear carrier or alpha/luminance buffer.
    R8,
    /// 16-bit 5-6-5 RGB.
    Rgb565,
    /// 32-bit xRGB8888 (little-endian BGRA byte order).
    Xrgb8888,
    /// 32-bit ARGB8888 (little-endian BGRA byte order).
    Argb8888,
    /// 32-bit xBGR8888 (little-endian RGBA byte order).
    Xbgr8888,
    /// 32-bit ABGR8888 (little-endian RGBA byte order).
    Abgr8888,
    /// 32-bit 2-10-10-10 ABGR.
    Abgr2101010,
    /// 64-bit IEEE half-float ABGR16F.
    Abgr16161616F,
}

impl TryFrom<u32> for PixelFormat {
    type Error = FormatError;

    fn try_from(drm_format: u32) -> Result<Self, Self::Error> {
        match drm_format {
            GRALLOC_SYS_DRM_FORMAT_R8 => Ok(Self::R8),
            GRALLOC_SYS_DRM_FORMAT_RGB565 => Ok(Self::Rgb565),
            GRALLOC_SYS_DRM_FORMAT_XRGB8888 => Ok(Self::Xrgb8888),
            GRALLOC_SYS_DRM_FORMAT_ARGB8888 => Ok(Self::Argb8888),
            GRALLOC_SYS_DRM_FORMAT_XBGR8888 => Ok(Self::Xbgr8888),
            GRALLOC_SYS_DRM_FORMAT_ABGR8888 => Ok(Self::Abgr8888),
            GRALLOC_SYS_DRM_FORMAT_ABGR2101010 => Ok(Self::Abgr2101010),
            GRALLOC_SYS_DRM_FORMAT_ABGR16161616F => Ok(Self::Abgr16161616F),
            _ => Err(FormatError::UnsupportedSinglePlane { drm_format }),
        }
    }
}

impl PixelFormat {
    /// DRM fourcc identifying this format.
    pub const fn drm_format(self) -> u32 {
        match self {
            Self::R8 => GRALLOC_SYS_DRM_FORMAT_R8,
            Self::Rgb565 => GRALLOC_SYS_DRM_FORMAT_RGB565,
            Self::Xrgb8888 => GRALLOC_SYS_DRM_FORMAT_XRGB8888,
            Self::Argb8888 => GRALLOC_SYS_DRM_FORMAT_ARGB8888,
            Self::Xbgr8888 => GRALLOC_SYS_DRM_FORMAT_XBGR8888,
            Self::Abgr8888 => GRALLOC_SYS_DRM_FORMAT_ABGR8888,
            Self::Abgr2101010 => GRALLOC_SYS_DRM_FORMAT_ABGR2101010,
            Self::Abgr16161616F => GRALLOC_SYS_DRM_FORMAT_ABGR16161616F,
        }
    }

    /// Primary Vulkan format used to create and import the backing `VkImage`.
    pub const fn vk_format(self) -> VkFormat {
        match self {
            Self::R8 => VK_FORMAT_R8_UNORM,
            Self::Rgb565 => VK_FORMAT_R5G6B5_UNORM_PACK16,
            Self::Xrgb8888 | Self::Argb8888 => VK_FORMAT_B8G8R8A8_UNORM,
            Self::Xbgr8888 | Self::Abgr8888 => VK_FORMAT_R8G8B8A8_UNORM,
            Self::Abgr2101010 => VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            Self::Abgr16161616F => VK_FORMAT_R16G16B16A16_SFLOAT,
        }
    }

    /// Compatible sRGB view format when importers (ANGLE, Vulkan HAL) may create sRGB views.
    pub const fn srgb_vk_format(self) -> Option<VkFormat> {
        match self {
            Self::Xrgb8888 | Self::Argb8888 => Some(VK_FORMAT_B8G8R8A8_SRGB),
            Self::Xbgr8888 | Self::Abgr8888 => Some(VK_FORMAT_R8G8B8A8_SRGB),
            Self::R8 | Self::Rgb565 | Self::Abgr2101010 | Self::Abgr16161616F => None,
        }
    }

    /// Bytes per pixel (non-zero for all whitelisted formats).
    pub const fn bpp(self) -> u32 {
        match self {
            Self::R8 => 1,
            Self::Rgb565 => 2,
            Self::Xrgb8888
            | Self::Argb8888
            | Self::Xbgr8888
            | Self::Abgr8888
            | Self::Abgr2101010 => 4,
            Self::Abgr16161616F => 8,
        }
    }

    /// Short human-readable DRM format name for diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::R8 => "R8",
            Self::Rgb565 => "RGB565",
            Self::Xrgb8888 => "XRGB8888",
            Self::Argb8888 => "ARGB8888",
            Self::Xbgr8888 => "XBGR8888",
            Self::Abgr8888 => "ABGR8888",
            Self::Abgr2101010 => "ABGR2101010",
            Self::Abgr16161616F => "ABGR16161616F",
        }
    }
}

/// Minigbm `gbm_ops.get_gbm_format` contract: returns `drm_format` when allocated directly
/// by this backend, or `0` when minigbm should fall back to its linear `R8` carrier.
pub fn gbm_format(drm_format: u32) -> u32 {
    if PixelFormat::try_from(drm_format).is_ok() {
        drm_format
    } else {
        0
    }
}

/// Two-plane YUV formats whose per-plane linear layout is queried through `plane_layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MultiPlanarFormat {
    /// 8-bit 4:2:0 semi-planar Y + interleaved `CbCr`.
    Nv12,
    /// 10-bit (MSB-aligned in 16-bit) 4:2:0 semi-planar Y + interleaved `CbCr`.
    P010,
}

impl TryFrom<u32> for MultiPlanarFormat {
    type Error = FormatError;

    fn try_from(drm_format: u32) -> Result<Self, Self::Error> {
        match drm_format {
            GRALLOC_SYS_DRM_FORMAT_NV12 => Ok(Self::Nv12),
            GRALLOC_SYS_DRM_FORMAT_P010 => Ok(Self::P010),
            _ => Err(FormatError::UnsupportedMultiPlanar { drm_format }),
        }
    }
}

impl MultiPlanarFormat {
    /// Vulkan multi-planar format matching this DRM fourcc.
    pub const fn vk_format(self) -> VkFormat {
        match self {
            Self::Nv12 => VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            Self::P010 => VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        }
    }

    /// Short human-readable DRM format name for diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nv12 => "NV12",
            Self::P010 => "P010",
        }
    }
}

/// Symbolic name of a `VkResult` code for diagnostic logs.
pub const fn vk_result_name(r: VkResult) -> &'static str {
    match r {
        VK_SUCCESS => "VK_SUCCESS",
        VK_INCOMPLETE => "VK_INCOMPLETE",
        VK_ERROR_OUT_OF_HOST_MEMORY => "VK_ERROR_OUT_OF_HOST_MEMORY",
        VK_ERROR_OUT_OF_DEVICE_MEMORY => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        VK_ERROR_INITIALIZATION_FAILED => "VK_ERROR_INITIALIZATION_FAILED",
        VK_ERROR_DEVICE_LOST => "VK_ERROR_DEVICE_LOST",
        VK_ERROR_MEMORY_MAP_FAILED => "VK_ERROR_MEMORY_MAP_FAILED",
        VK_ERROR_LAYER_NOT_PRESENT => "VK_ERROR_LAYER_NOT_PRESENT",
        VK_ERROR_EXTENSION_NOT_PRESENT => "VK_ERROR_EXTENSION_NOT_PRESENT",
        VK_ERROR_FEATURE_NOT_PRESENT => "VK_ERROR_FEATURE_NOT_PRESENT",
        VK_ERROR_INCOMPATIBLE_DRIVER => "VK_ERROR_INCOMPATIBLE_DRIVER",
        VK_ERROR_TOO_MANY_OBJECTS => "VK_ERROR_TOO_MANY_OBJECTS",
        VK_ERROR_FORMAT_NOT_SUPPORTED => "VK_ERROR_FORMAT_NOT_SUPPORTED",
        VK_ERROR_INVALID_EXTERNAL_HANDLE => "VK_ERROR_INVALID_EXTERNAL_HANDLE",
        VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT => {
            "VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT"
        }
        VK_ERROR_UNKNOWN => "VK_ERROR_UNKNOWN",
        _ => "VkResult(?)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitelisted_formats_round_trip() {
        let all = [
            PixelFormat::R8,
            PixelFormat::Rgb565,
            PixelFormat::Xrgb8888,
            PixelFormat::Argb8888,
            PixelFormat::Xbgr8888,
            PixelFormat::Abgr8888,
            PixelFormat::Abgr2101010,
            PixelFormat::Abgr16161616F,
        ];
        for f in all {
            assert_eq!(PixelFormat::try_from(f.drm_format()), Ok(f));
            assert_eq!(gbm_format(f.drm_format()), f.drm_format());
            assert!(f.bpp() > 0);
            assert_ne!(f.name(), "");
        }
    }

    #[test]
    fn non_whitelisted_formats_return_zero_from_gbm_format() {
        for drm in [
            GRALLOC_SYS_DRM_FORMAT_NV12,
            GRALLOC_SYS_DRM_FORMAT_P010,
            0,
            0xdead_beef,
        ] {
            assert_eq!(
                PixelFormat::try_from(drm),
                Err(FormatError::UnsupportedSinglePlane { drm_format: drm })
            );
            assert_eq!(gbm_format(drm), 0);
        }
    }

    #[test]
    fn srgb_twins_match_8888_formats_only() {
        assert_eq!(
            PixelFormat::Xrgb8888.srgb_vk_format(),
            Some(VK_FORMAT_B8G8R8A8_SRGB)
        );
        assert_eq!(
            PixelFormat::Argb8888.srgb_vk_format(),
            Some(VK_FORMAT_B8G8R8A8_SRGB)
        );
        assert_eq!(
            PixelFormat::Xbgr8888.srgb_vk_format(),
            Some(VK_FORMAT_R8G8B8A8_SRGB)
        );
        assert_eq!(
            PixelFormat::Abgr8888.srgb_vk_format(),
            Some(VK_FORMAT_R8G8B8A8_SRGB)
        );
        assert_eq!(PixelFormat::R8.srgb_vk_format(), None);
        assert_eq!(PixelFormat::Rgb565.srgb_vk_format(), None);
        assert_eq!(PixelFormat::Abgr2101010.srgb_vk_format(), None);
        assert_eq!(PixelFormat::Abgr16161616F.srgb_vk_format(), None);
    }

    #[test]
    fn multi_planar_formats_accept_only_nv12_and_p010() {
        assert_eq!(
            MultiPlanarFormat::try_from(GRALLOC_SYS_DRM_FORMAT_NV12),
            Ok(MultiPlanarFormat::Nv12)
        );
        assert_eq!(
            MultiPlanarFormat::try_from(GRALLOC_SYS_DRM_FORMAT_P010),
            Ok(MultiPlanarFormat::P010)
        );
        assert!(MultiPlanarFormat::try_from(GRALLOC_SYS_DRM_FORMAT_ABGR8888).is_err());
        assert_eq!(
            MultiPlanarFormat::Nv12.vk_format(),
            VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        );
        assert_eq!(
            MultiPlanarFormat::P010.vk_format(),
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        );
    }

    #[test]
    fn vk_result_names_cover_known_and_unknown() {
        assert_eq!(vk_result_name(VK_SUCCESS), "VK_SUCCESS");
        assert_eq!(
            vk_result_name(VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT),
            "VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT"
        );
        assert_eq!(vk_result_name(-999), "VkResult(?)");
    }
}
