// SPDX-License-Identifier: MIT
//! `VK_ANDROID_external_memory_android_hardware_buffer` format equivalence, usage mapping,
//! gralloc4 dataspace -> YCbCr conversion suggestion, multi-plane NV12/P010 layout validation,
//! and loader-owned object private-data storage.
//!
//! Pure functions and data structures; no OS calls, usable from any thread (callers provide
//! synchronisation around [`LoaderPrivateDataStore`]).

use hal_sys::{
    AHARDWAREBUFFER_FORMAT_D16_UNORM, AHARDWAREBUFFER_FORMAT_D24_UNORM,
    AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT, AHARDWAREBUFFER_FORMAT_D32_FLOAT,
    AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT, AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM,
    AHARDWAREBUFFER_FORMAT_R8_UNORM, AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM,
    AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM,
    AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM, AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT,
    AHARDWAREBUFFER_FORMAT_S8_UINT, AHARDWAREBUFFER_USAGE_GPU_CUBE_MAP,
    AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER, AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER,
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT,
    HAL_SYS_DRM_FORMAT_ABGR8888, HAL_SYS_DRM_FORMAT_ABGR2101010, HAL_SYS_DRM_FORMAT_ABGR16161616F,
    HAL_SYS_DRM_FORMAT_ARGB8888, HAL_SYS_DRM_FORMAT_NV12, HAL_SYS_DRM_FORMAT_P010,
    HAL_SYS_DRM_FORMAT_R8, HAL_SYS_DRM_FORMAT_RGB565, HAL_SYS_DRM_FORMAT_XBGR8888,
    HAL_SYS_DRM_FORMAT_XRGB8888, NVHAL_AHB_FORMAT_B8G8R8A8_UNORM, VK_CHROMA_LOCATION_MIDPOINT,
    VK_COMPONENT_SWIZZLE_IDENTITY, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_D16_UNORM, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, VK_FORMAT_R5G6B5_UNORM_PACK16,
    VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_S8_UINT, VK_FORMAT_UNDEFINED,
    VK_FORMAT_X8_D24_UNORM_PACK32, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_PROTECTED_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT, VK_OBJECT_TYPE_SURFACE_KHR,
    VK_OBJECT_TYPE_SWAPCHAIN_KHR, VK_SAMPLE_COUNT_1_BIT,
    VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
    VK_SAMPLER_YCBCR_RANGE_ITU_FULL, VK_SAMPLER_YCBCR_RANGE_ITU_NARROW, VkChromaLocation,
    VkComponentMapping, VkExtent3D, VkFormat, VkImageAspectFlags, VkImageCreateFlags,
    VkImageFormatProperties, VkImageUsageFlags, VkObjectType, VkSamplerYcbcrModelConversion,
    VkSamplerYcbcrRange,
};

/// Offset of `CrosGralloc4Metadata::dataspace` (`int32`) inside minigbm's reserved metadata region.
pub const CROS_MD_DATASPACE_OFFSET: usize = 1028;

/// Gralloc format table entry linking DRM fourcc, `VkFormat`, and `AHardwareBuffer` format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrallocFormatEntry {
    /// DRM fourcc written by minigbm.
    pub fourcc: u32,
    /// Equivalent Vulkan format.
    pub vk: VkFormat,
    /// `AHardwareBuffer_Format` value allocated for exports.
    pub ahb: u32,
}

/// Single-plane formats our minigbm gralloc backend allocates.
pub const GRALLOC_FORMATS: &[GrallocFormatEntry] = &[
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_ABGR8888,
        vk: VK_FORMAT_R8G8B8A8_UNORM,
        ahb: AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_XBGR8888,
        vk: VK_FORMAT_R8G8B8A8_UNORM,
        ahb: AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_ARGB8888,
        vk: VK_FORMAT_B8G8R8A8_UNORM,
        ahb: NVHAL_AHB_FORMAT_B8G8R8A8_UNORM,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_XRGB8888,
        vk: VK_FORMAT_B8G8R8A8_UNORM,
        ahb: NVHAL_AHB_FORMAT_B8G8R8A8_UNORM,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_RGB565,
        vk: VK_FORMAT_R5G6B5_UNORM_PACK16,
        ahb: AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_ABGR2101010,
        vk: VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        ahb: AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_ABGR16161616F,
        vk: VK_FORMAT_R16G16B16A16_SFLOAT,
        ahb: AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT,
    },
    GrallocFormatEntry {
        fourcc: HAL_SYS_DRM_FORMAT_R8,
        vk: VK_FORMAT_R8_UNORM,
        ahb: AHARDWAREBUFFER_FORMAT_R8_UNORM,
    },
];

/// Bi-planar LINEAR YUV formats imported from decoder output (`DRM_FORMAT_NV12`, `DRM_FORMAT_P010`).
pub const YUV_FORMATS: &[(u32, VkFormat)] = &[
    (HAL_SYS_DRM_FORMAT_NV12, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM),
    (
        HAL_SYS_DRM_FORMAT_P010,
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
    ),
];

/// Map an `AHardwareBuffer_Format` (plus `HAL_PIXEL_FORMAT_BGRA_8888`) to its Vulkan spec
/// equivalent (`VK_FORMAT_UNDEFINED` if unmapped).
pub const fn ahb_format_to_vk(format: u32) -> VkFormat {
    match format {
        AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM | AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM => {
            VK_FORMAT_R8G8B8A8_UNORM
        }
        AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM => VK_FORMAT_R8G8B8_UNORM,
        AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM => VK_FORMAT_R5G6B5_UNORM_PACK16,
        AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT => VK_FORMAT_R16G16B16A16_SFLOAT,
        AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM => VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        AHARDWAREBUFFER_FORMAT_D16_UNORM => VK_FORMAT_D16_UNORM,
        AHARDWAREBUFFER_FORMAT_D24_UNORM => VK_FORMAT_X8_D24_UNORM_PACK32,
        AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT => VK_FORMAT_D24_UNORM_S8_UINT,
        AHARDWAREBUFFER_FORMAT_D32_FLOAT => VK_FORMAT_D32_SFLOAT,
        AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT => VK_FORMAT_D32_SFLOAT_S8_UINT,
        AHARDWAREBUFFER_FORMAT_S8_UINT => VK_FORMAT_S8_UINT,
        AHARDWAREBUFFER_FORMAT_R8_UNORM => VK_FORMAT_R8_UNORM,
        NVHAL_AHB_FORMAT_B8G8R8A8_UNORM => VK_FORMAT_B8G8R8A8_UNORM,
        _ => VK_FORMAT_UNDEFINED,
    }
}

/// Map a single-plane gralloc DRM fourcc to its Vulkan format (`VK_FORMAT_UNDEFINED` if unmapped).
pub fn fourcc_to_vk(fourcc: u32) -> VkFormat {
    GRALLOC_FORMATS
        .iter()
        .find(|e| e.fourcc == fourcc)
        .map_or(VK_FORMAT_UNDEFINED, |e| e.vk)
}

/// Map a bi-planar YUV DRM fourcc (`NV12` / `P010`) to its Vulkan format.
pub fn yuv_fourcc_to_vk(fourcc: u32) -> VkFormat {
    YUV_FORMATS
        .iter()
        .find(|&&(f, _)| f == fourcc)
        .map_or(VK_FORMAT_UNDEFINED, |&(_, vk)| vk)
}

/// True when `format` is one of the importable bi-planar YUV formats.
pub fn is_yuv_vk_format(format: VkFormat) -> bool {
    YUV_FORMATS.iter().any(|&(_, vk)| vk == format)
}

/// Map a Vulkan format to the `AHardwareBuffer_Format` allocated for AHB export (`0` if unmapped).
pub fn vk_to_ahb_format(format: VkFormat) -> u32 {
    GRALLOC_FORMATS
        .iter()
        .find(|e| e.vk == format)
        .map_or(0, |e| e.ahb)
}

/// True when `format` is a valid `externalFormat` value handed out by this HAL.
pub fn external_format_ok(format: VkFormat) -> bool {
    vk_to_ahb_format(format) != 0 || is_yuv_vk_format(format)
}

/// Widen an `AHardwareBuffer_UsageFlags` enum constant (`u32` on host headers, `u64` on NDK).
#[inline]
fn ahb_bit(v: impl Into<u64>) -> u64 {
    v.into()
}

/// Map Vulkan image create flags and usage to `AHardwareBuffer` usage bits
/// (Vulkan spec "`AHardwareBuffer` Usage Equivalence").
pub fn vk_to_ahb_usage(flags: VkImageCreateFlags, usage: VkImageUsageFlags) -> u64 {
    let mut u = 0u64;
    if (usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0 {
        u |= ahb_bit(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE);
    }
    if (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        != 0
    {
        u |= ahb_bit(AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER);
    }
    if (usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 {
        u |= ahb_bit(AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER);
    }
    if (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0 {
        u |= ahb_bit(AHARDWAREBUFFER_USAGE_GPU_CUBE_MAP);
    }
    if (flags & VK_IMAGE_CREATE_PROTECTED_BIT) != 0 {
        u |= ahb_bit(AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT);
    }
    if u == 0 {
        u = ahb_bit(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE);
    }
    u
}

/// Default identity YCbCr conversion parameters for non-YUV AHB buffers.
pub const fn ycbcr_identity() -> (
    VkComponentMapping,
    VkSamplerYcbcrModelConversion,
    VkSamplerYcbcrRange,
    VkChromaLocation,
    VkChromaLocation,
) {
    (
        VkComponentMapping {
            r: VK_COMPONENT_SWIZZLE_IDENTITY,
            g: VK_COMPONENT_SWIZZLE_IDENTITY,
            b: VK_COMPONENT_SWIZZLE_IDENTITY,
            a: VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
        VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
        VK_CHROMA_LOCATION_MIDPOINT,
        VK_CHROMA_LOCATION_MIDPOINT,
    )
}

/// Translate an Android gralloc4 `Dataspace` (`int32`) to suggested Vulkan YCbCr model and range.
///
/// Matches Mesa's `mapper4_get_buffer_color_info` plus legacy `HAL_DATASPACE_{JFIF,BT601_*,BT709}`.
/// Unknown/unset dataspaces default to BT.709 narrow (HD decoder output).
pub const fn dataspace_to_ycbcr(
    dataspace: i32,
) -> (VkSamplerYcbcrModelConversion, VkSamplerYcbcrRange) {
    let mut model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
    let mut range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
    let u = dataspace.cast_unsigned();
    match u {
        0x101 => {
            model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
            range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
        }
        0x102 | 0x103 => {
            model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
        }
        0x104 => {}
        _ => {
            let standard = u & (63u32 << 16);
            let rng = u & (7u32 << 27);
            match standard {
                0x0001_0000 => model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                0x0002_0000 | 0x0003_0000 | 0x0004_0000 | 0x0005_0000 => {
                    model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
                }
                0x0006_0000 | 0x0007_0000 => {
                    model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020;
                }
                _ => {}
            }
            if rng == (1u32 << 27) {
                range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
            }
        }
    }
    (model, range)
}

/// Verify that a bi-planar 4:2:0 YUV buffer's two planes fit inside `dmabuf_size`.
///
/// # Errors
/// Returns `Err((plane_index, rows))` on the first plane with zero stride or bounds exceeding
/// `dmabuf_size`.
pub fn validate_yuv_plane_bounds(
    height: u32,
    strides: [u32; 2],
    offsets: [u32; 2],
    dmabuf_size: u64,
) -> Result<(), (usize, u64)> {
    let rows = [u64::from(height), u64::from(height).div_ceil(2)];
    for p in 0..2 {
        let stride = u64::from(strides[p]);
        let off = u64::from(offsets[p]);
        let end = stride
            .checked_mul(rows[p])
            .and_then(|bytes| off.checked_add(bytes));
        if stride == 0 || end.is_none_or(|e| e > dmabuf_size) {
            return Err((p, rows[p]));
        }
    }
    Ok(())
}

/// Verify that each YUV plane's offset and ICD per-plane requirement fit cleanly in order inside
/// `dmabuf_size` without overlap or misalignment.
///
/// # Errors
/// Returns `Err((plane_index, prev_end))` on the first plane that violates alignment, ordering,
/// or buffer bounds.
pub fn validate_yuv_plane_requirements(
    offsets: [u32; 2],
    req_sizes: [u64; 2],
    req_aligns: [u64; 2],
    dmabuf_size: u64,
) -> Result<(), (usize, u64)> {
    let mut prev_end = 0u64;
    for p in 0..2 {
        let off = u64::from(offsets[p]);
        let align = req_aligns[p];
        let Some(end) = off.checked_add(req_sizes[p]) else {
            return Err((p, prev_end));
        };
        if align == 0 || (off % align) != 0 || end > dmabuf_size || off < prev_end {
            return Err((p, prev_end));
        }
        prev_end = end;
    }
    Ok(())
}

/// Intersection accumulator for `VkImageFormatProperties` across candidate DRM modifiers.
#[derive(Debug, Clone, Copy)]
pub struct ImageFormatPropsAccumulator {
    acc: VkImageFormatProperties,
}

impl Default for ImageFormatPropsAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageFormatPropsAccumulator {
    /// Initialise with identity maxima for min-intersection.
    pub const fn new() -> Self {
        Self {
            acc: VkImageFormatProperties {
                maxExtent: VkExtent3D {
                    width: u32::MAX,
                    height: u32::MAX,
                    depth: u32::MAX,
                },
                maxMipLevels: u32::MAX,
                maxArrayLayers: u32::MAX,
                sampleCounts: u32::MAX,
                maxResourceSize: u64::MAX,
            },
        }
    }

    /// Fold one modifier's properties into the intersection.
    pub fn intersect(&mut self, props: &VkImageFormatProperties) {
        self.acc.maxExtent.width = self.acc.maxExtent.width.min(props.maxExtent.width);
        self.acc.maxExtent.height = self.acc.maxExtent.height.min(props.maxExtent.height);
        self.acc.maxExtent.depth = self.acc.maxExtent.depth.min(props.maxExtent.depth);
        self.acc.sampleCounts &= props.sampleCounts;
        self.acc.maxResourceSize = self.acc.maxResourceSize.min(props.maxResourceSize);
    }

    /// Finalise for single-level, single-layer, single-sample gralloc buffers.
    pub const fn finish_ahb(mut self) -> VkImageFormatProperties {
        self.acc.maxMipLevels = 1;
        self.acc.maxArrayLayers = 1;
        self.acc.sampleCounts &= VK_SAMPLE_COUNT_1_BIT;
        self.acc
    }
}

/// Map `VK_IMAGE_ASPECT_COLOR_BIT` to `VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT` for DRM-modifier
/// subresource layout queries on wrapper images.
#[inline]
pub const fn plane_aspect_for_modifier(aspect_mask: VkImageAspectFlags) -> VkImageAspectFlags {
    if aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT {
        VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT
    } else {
        aspect_mask
    }
}

/// True for Vulkan object types owned by Android's loader rather than the ICD
/// (`VkSwapchainKHR`, `VkSurfaceKHR`).
#[inline]
pub const fn is_loader_owned_object_type(object_type: VkObjectType) -> bool {
    object_type == VK_OBJECT_TYPE_SWAPCHAIN_KHR || object_type == VK_OBJECT_TYPE_SURFACE_KHR
}

/// Per-device storage for private data attached to loader-owned objects (`VkSwapchainKHR`,
/// `VkSurfaceKHR`).
#[derive(Debug, Default)]
pub struct LoaderPrivateDataStore {
    entries: Vec<(VkObjectType, u64, u64, u64)>,
}

impl LoaderPrivateDataStore {
    /// Create an empty store.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Set private data `value` for `(object_type, handle, slot)`.
    pub fn set(&mut self, object_type: VkObjectType, handle: u64, slot: u64, value: u64) {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.0 == object_type && e.1 == handle && e.2 == slot)
        {
            entry.3 = value;
        } else {
            self.entries.push((object_type, handle, slot, value));
        }
    }

    /// Get private data for `(object_type, handle, slot)`, or `0` if unset (per spec).
    pub fn get(&self, object_type: VkObjectType, handle: u64, slot: u64) -> u64 {
        self.entries
            .iter()
            .find(|e| e.0 == object_type && e.1 == handle && e.2 == slot)
            .map_or(0, |e| e.3)
    }

    /// Remove every value associated with a destroyed private-data `slot`.
    pub fn forget_slot(&mut self, slot: u64) {
        self.entries.retain(|e| e.2 != slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ahb_and_yuv_format_tables() {
        assert_eq!(
            ahb_format_to_vk(AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM),
            VK_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            ahb_format_to_vk(NVHAL_AHB_FORMAT_B8G8R8A8_UNORM),
            VK_FORMAT_B8G8R8A8_UNORM
        );
        assert_eq!(
            yuv_fourcc_to_vk(HAL_SYS_DRM_FORMAT_NV12),
            VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        );
        assert!(external_format_ok(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM));
        assert_eq!(vk_to_ahb_format(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM), 0);
        assert_eq!(
            vk_to_ahb_format(VK_FORMAT_R8G8B8A8_UNORM),
            AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM
        );
    }

    #[test]
    fn dataspace_mapping_covers_legacy_and_gralloc4() {
        assert_eq!(
            dataspace_to_ycbcr(0),
            (
                VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                VK_SAMPLER_YCBCR_RANGE_ITU_NARROW
            )
        );
        assert_eq!(
            dataspace_to_ycbcr(0x101),
            (
                VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                VK_SAMPLER_YCBCR_RANGE_ITU_FULL
            )
        );
        assert_eq!(
            dataspace_to_ycbcr(((6u32 << 16) | (1u32 << 27)).cast_signed()),
            (
                VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
                VK_SAMPLER_YCBCR_RANGE_ITU_FULL
            )
        );
    }

    #[test]
    fn yuv_plane_validation() {
        // 854x480 NV12: stride 1024, Y 491520, CbCr at 524288 (64 KiB aligned), total 786432
        assert!(validate_yuv_plane_bounds(480, [1024, 1024], [0, 524_288], 786_432).is_ok());
        assert!(
            validate_yuv_plane_requirements(
                [0, 524_288],
                [524_288, 262_144],
                [65_536, 65_536],
                786_432
            )
            .is_ok()
        );
        // Misaligned CbCr offset rejected
        assert_eq!(
            validate_yuv_plane_requirements(
                [0, 491_520],
                [524_288, 262_144],
                [65_536, 65_536],
                786_432
            ),
            Err((1, 524_288))
        );
    }

    #[test]
    fn loader_private_data_distinguishes_types_and_drops_slots() {
        let mut store = LoaderPrivateDataStore::new();
        assert_eq!(store.get(VK_OBJECT_TYPE_SWAPCHAIN_KHR, 0x5c, 1), 0);
        store.set(VK_OBJECT_TYPE_SWAPCHAIN_KHR, 0x5c, 1, 0xaaaa);
        store.set(VK_OBJECT_TYPE_SURFACE_KHR, 0x5c, 1, 0xbbbb);
        assert_eq!(store.get(VK_OBJECT_TYPE_SWAPCHAIN_KHR, 0x5c, 1), 0xaaaa);
        assert_eq!(store.get(VK_OBJECT_TYPE_SURFACE_KHR, 0x5c, 1), 0xbbbb);
        store.forget_slot(1);
        assert_eq!(store.get(VK_OBJECT_TYPE_SWAPCHAIN_KHR, 0x5c, 1), 0);
        assert_eq!(store.get(VK_OBJECT_TYPE_SURFACE_KHR, 0x5c, 1), 0);
    }
}
