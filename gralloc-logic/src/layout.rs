// SPDX-License-Identifier: MIT
//! Modifier selection, plane-0 layout validation, tiled staging geometry, and multi-planar
//! offset/size calculation.
//!
//! Stateless pure functions; callable from any thread.

use std::fmt::Write as _;

use gralloc_sys::{
    DRM_FORMAT_MOD_VENDOR_NVIDIA, GRALLOC_SYS_DRM_FORMAT_MOD_INVALID,
    GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT,
    VK_FORMAT_FEATURE_2_DISJOINT_BIT, VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT,
    VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT, VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT,
    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VkImageCreateFlags,
    VkImageUsageFlags,
};
use nv_rm_core::conv::{low_u32, usize_from_u32};
use thiserror::Error;

use crate::{flags::AllocFlags, format::PixelFormat};

/// Upper bound on DRM format modifiers queried from the ICD in a single stack buffer.
pub const MAX_MODIFIERS: usize = 64;

/// Which Vulkan ICD backend this library is built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverFlavor {
    /// NVIDIA proprietary ICD (`libEGL_nvidia.so.0`): strict block-linear rule for render targets.
    ProprietaryIcd,
    /// Source-built Mesa NVK over Rust RM (`libvulkan_nouveau.so`): permits explicit LINEAR
    /// when a format has no block-linear modifier and LINEAR advertises attachment support.
    SourceRm,
}

/// Resolved layout class for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    /// CPU-mappable LINEAR buffer.
    CpuLinear,
    /// CPU-mappable render target allocated block-linear and mapped through a staging copy.
    GpuCpuBlockLinear,
    /// GPU-only block-linear buffer.
    GpuBlockLinear,
    /// Source-RM fallback to LINEAR for a format lacking block-linear modifiers (e.g. R8/RGB565).
    GpuLinearFallback,
}

impl LayoutKind {
    /// Human-readable label for logs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CpuLinear => "CPU/LINEAR",
            Self::GpuCpuBlockLinear => "GPU+CPU/block-linear",
            Self::GpuBlockLinear => "GPU/block-linear",
            Self::GpuLinearFallback => "GPU/LINEAR (queried attachment support)",
        }
    }
}

/// Errors in layout validation, modifier selection, or multi-planar offset computation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LayoutError {
    /// Zero width or height.
    #[error("empty extent {width}x{height}")]
    EmptyExtent {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// No modifier reported by the device satisfied the layout and feature requirements.
    #[error(
        "the device lists no single-plane {layout} modifier with {features}SAMPLED|TRANSFER_SRC|TRANSFER_DST (device modifiers: {device_modifiers}); not substituting another layout",
        layout = if *.linear { "LINEAR" } else { "non-LINEAR" },
        features = if *.linear { "" } else { "COLOR_ATTACHMENT|" },
    )]
    NoMatchingModifier {
        /// Whether LINEAR was required.
        linear: bool,
        /// Formatted list of all modifiers the device reported.
        device_modifiers: String,
    },
    /// Plane-0 subresource layout returned by the ICD cannot be described in minigbm's ABI.
    #[error(
        "unusable plane-0 layout offset {offset} rowPitch {row_pitch} (modifier 0x{modifier:016x})"
    )]
    UnusablePlane0Layout {
        /// Reported plane-0 byte offset (must be 0).
        offset: u64,
        /// Reported plane-0 row pitch in bytes.
        row_pitch: u64,
        /// Modifier chosen by the ICD.
        modifier: u64,
    },
    /// Imported block-linear buffer has invalid geometry for a linear staging copy.
    #[error(
        "not a mappable block-linear buffer of this backend ({width}x{height} {format_name}, stride {stride} must be whole pixels >= width*bpp and fit address space)"
    )]
    InvalidTiledLayout {
        /// Buffer width in pixels.
        width: u32,
        /// Buffer height in pixels.
        height: u32,
        /// Buffer row stride in bytes.
        stride: u32,
        /// Whitelisted format name.
        format_name: &'static str,
    },
    /// Driver did not advertise 2-plane LINEAR with `VK_FORMAT_FEATURE_2_DISJOINT_BIT`.
    #[error(
        "the driver lists no 2-plane LINEAR modifier with DISJOINT (features 0x{features:x}); its per-plane requirements are unknown"
    )]
    NoTwoPlaneLinearDisjoint {
        /// Observed tiling features on the 2-plane LINEAR modifier (or 0 if absent).
        features: u64,
    },
    /// Computed plane offset or total size overflowed arithmetic or 32-bit minigbm offsets.
    #[error("plane {plane} offset/size overflow ({value})")]
    PlaneOffsetOverflow {
        /// Plane index (`0` or `1`).
        plane: usize,
        /// Overflowing byte value (or `u64::MAX` on checked addition/multiplication overflow).
        value: u64,
    },
}

/// Validated allocation request parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocIntent {
    /// Image width in pixels (always > 0).
    pub width: u32,
    /// Image height in pixels (always > 0).
    pub height: u32,
    /// Whitelisted pixel format.
    pub format: PixelFormat,
    /// True when minigbm requires `DRM_FORMAT_MOD_LINEAR`.
    pub force_linear: bool,
    /// True when the buffer has CPU usage (minigbm consults `out_map_stride`).
    pub needs_map_stride: bool,
    /// True when the buffer may be scanned out.
    pub use_scanout: bool,
    /// Placement hints from `gbm_alloc_flags_ops`.
    pub alloc_flags: AllocFlags,
}

impl AllocIntent {
    /// Validate allocation parameters, rejecting empty extents.
    ///
    /// # Errors
    /// Returns [`LayoutError::EmptyExtent`] if `width == 0` or `height == 0`.
    pub fn new(
        width: u32,
        height: u32,
        format: PixelFormat,
        force_linear: bool,
        needs_map_stride: bool,
        use_scanout: bool,
        alloc_flags: AllocFlags,
    ) -> Result<Self, LayoutError> {
        if width == 0 || height == 0 {
            return Err(LayoutError::EmptyExtent { width, height });
        }
        Ok(Self {
            width,
            height,
            format,
            force_linear,
            needs_map_stride,
            use_scanout,
            alloc_flags,
        })
    }

    /// True if any CPU mapping is expected on this buffer.
    pub const fn mappable(&self) -> bool {
        self.force_linear || self.needs_map_stride
    }

    /// Initial layout kind before any `SourceRm` linear fallback.
    pub const fn initial_kind(&self) -> LayoutKind {
        if self.force_linear {
            LayoutKind::CpuLinear
        } else if self.mappable() {
            LayoutKind::GpuCpuBlockLinear
        } else {
            LayoutKind::GpuBlockLinear
        }
    }

    /// Whether the buffer requires CPU-cached coherent system memory.
    pub const fn requires_cpu_cached(&self, resolved_linear: bool) -> bool {
        resolved_linear && self.alloc_flags.cpu_read_often()
    }
}

/// One DRM format modifier entry reported by `vkGetPhysicalDeviceFormatProperties2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModifierCandidate {
    /// DRM format modifier value.
    pub modifier: u64,
    /// Number of memory planes for this modifier.
    pub plane_count: u32,
    /// `VkFormatFeatureFlags2` advertised for this modifier.
    pub tiling_features: u64,
}

/// Stack-resident list of up to [`MAX_MODIFIERS`] modifier values (no heap allocation on `alloc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModifierList {
    items: [u64; MAX_MODIFIERS],
    len: usize,
}

impl ModifierList {
    /// Empty modifier list.
    pub const fn new() -> Self {
        Self {
            items: [0; MAX_MODIFIERS],
            len: 0,
        }
    }

    /// Push a modifier if capacity remains.
    pub fn push(&mut self, modifier: u64) {
        if let Some(slot) = self.items.get_mut(self.len) {
            *slot = modifier;
            self.len += 1;
        }
    }

    /// Slice of stored modifiers.
    pub fn as_slice(&self) -> &[u64] {
        self.items.get(..self.len).unwrap_or(&[])
    }

    /// Number of stored modifiers.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// True when no modifiers are stored.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for ModifierList {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of filtering the device's DRM format modifiers for one allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectedModifiers {
    /// Candidate modifiers to validate against `vkGetPhysicalDeviceImageFormatProperties2`.
    pub candidates: ModifierList,
    /// Modifiers skipped solely because their block height exceeded the image's height (for trace logs).
    pub skipped_for_height: ModifierList,
    /// Resolved linearity (`true` for `DRM_FORMAT_MOD_LINEAR`).
    pub linear: bool,
    /// Resolved layout class for diagnostics.
    pub kind: LayoutKind,
    /// Vulkan image usage flags supported by every candidate modifier.
    pub usage: VkImageUsageFlags,
    /// Vulkan image create flags (`MUTABLE_FORMAT` when an sRGB view twin exists).
    pub create_flags: VkImageCreateFlags,
}

/// Whether an NVIDIA Fermi/Turing block-linear modifier's GOB block height fits `height`.
///
/// Fermi/Turing GOBs are 8 rows tall. NIL clamps the backing block height to
/// `ceil(log2(ceil(height / 8)))`, so advertising a taller modifier would disagree with
/// importers that validate the full block footprint. LINEAR and other generations pass.
pub fn modifier_fits_height(modifier: u64, height: u32) -> bool {
    let vendor = modifier >> 56;
    let gob_generation = low_u32((modifier >> 20) & 3);
    if vendor != u64::from(DRM_FORMAT_MOD_VENDOR_NVIDIA)
        || (modifier & 0x10) == 0
        || (gob_generation != 0 && gob_generation != 2)
    {
        return true;
    }
    let mut gob_rows = height.div_ceil(8);
    let mut max_log2: u32 = 0;
    while gob_rows > 1 {
        gob_rows = gob_rows.div_ceil(2);
        max_log2 += 1;
    }
    (modifier & 0xf) <= u64::from(max_log2)
}

/// Filter the device's modifier list according to the layout rule and compute the image usage
/// and create flags supported across all selected candidates.
///
/// # Errors
/// Returns [`LayoutError::NoMatchingModifier`] when no modifier reported by the device meets
/// the requested layout and feature requirements.
pub fn select_modifier_candidates(
    flavor: DriverFlavor,
    intent: &AllocIntent,
    device_mods: &[ModifierCandidate],
) -> Result<SelectedModifiers, LayoutError> {
    let mut linear = intent.force_linear;
    let mut kind = intent.initial_kind();
    let base_need = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
    let need = if linear {
        base_need
    } else {
        base_need | VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT
    };

    let mut candidates = ModifierList::new();
    let mut skipped_for_height = ModifierList::new();
    let mut storage = true;
    let mut color = true;

    for cand in device_mods.iter().take(MAX_MODIFIERS) {
        let is_linear = cand.modifier == GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR;
        if cand.modifier == GRALLOC_SYS_DRM_FORMAT_MOD_INVALID
            || is_linear != linear
            || cand.plane_count != 1
            || (cand.tiling_features & need) != need
        {
            continue;
        }
        if !modifier_fits_height(cand.modifier, intent.height) {
            skipped_for_height.push(cand.modifier);
            continue;
        }
        storage = storage && (cand.tiling_features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) != 0;
        color = color && (cand.tiling_features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) != 0;
        candidates.push(cand.modifier);
    }

    // NVK can render LINEAR images when the queried format features advertise COLOR_ATTACHMENT.
    // Formats lacking a defined DRM GOB modifier (Blackwell R8/RGB565) use explicit LINEAR only
    // when it meets the same rendering requirements; proprietary mode keeps block-linear strict.
    if candidates.is_empty() && !linear && matches!(flavor, DriverFlavor::SourceRm) {
        for cand in device_mods.iter().take(MAX_MODIFIERS) {
            if cand.modifier != GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR
                || cand.plane_count != 1
                || (cand.tiling_features & need) != need
            {
                continue;
            }
            candidates.push(GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR);
            storage = (cand.tiling_features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) != 0;
            color = true;
            linear = true;
            kind = LayoutKind::GpuLinearFallback;
            break;
        }
    }

    if candidates.is_empty() {
        let mut all = ModifierList::new();
        for cand in device_mods.iter().take(MAX_MODIFIERS) {
            all.push(cand.modifier);
        }
        return Err(LayoutError::NoMatchingModifier {
            linear,
            device_modifiers: format_modifier_list(all.as_slice()),
        });
    }

    let mut usage: VkImageUsageFlags = VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if color {
        usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if storage {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    let create_flags: VkImageCreateFlags = if intent.format.srgb_vk_format().is_some() {
        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
    } else {
        0
    };

    Ok(SelectedModifiers {
        candidates,
        skipped_for_height,
        linear,
        kind,
        usage,
        create_flags,
    })
}

/// Validated stride and map-stride values returned to minigbm in `alloc_args`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedAllocLayout {
    /// Plane-0 row stride in bytes.
    pub out_stride: u32,
    /// CPU map stride (`out_stride` for mappable block-linear, `0` otherwise).
    pub out_map_stride: u32,
}

/// Validate the plane-0 subresource layout reported by the ICD after `vkBindImageMemory`.
///
/// # Errors
/// Returns [`LayoutError::UnusablePlane0Layout`] when the offset is non-zero, the pitch is zero
/// or exceeds `u32::MAX`, or a mappable buffer's pitch is not whole pixels `>= width * bpp`.
pub fn validate_plane0_layout(
    width: u32,
    format: PixelFormat,
    linear: bool,
    mappable: bool,
    offset: u64,
    row_pitch: u64,
    modifier: u64,
) -> Result<ValidatedAllocLayout, LayoutError> {
    let bad = || LayoutError::UnusablePlane0Layout {
        offset,
        row_pitch,
        modifier,
    };
    if offset != 0 || row_pitch == 0 {
        return Err(bad());
    }
    let stride = u32::try_from(row_pitch).map_err(|_range| bad())?;
    let bpp = u64::from(format.bpp());
    let min_pitch = u64::from(width).checked_mul(bpp).ok_or_else(bad)?;
    if mappable && (!row_pitch.is_multiple_of(bpp) || row_pitch < min_pitch) {
        return Err(bad());
    }
    let out_map_stride = if !linear && mappable { stride } else { 0 };
    Ok(ValidatedAllocLayout {
        out_stride: stride,
        out_map_stride,
    })
}

/// Validated staging buffer geometry for CPU locking a block-linear buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledStagingLayout {
    /// Total staging buffer byte size (`stride * height`), verified to fit `usize`.
    pub staging_size_bytes: u64,
    /// Same size as `usize` for CPU pointer bookkeeping.
    pub staging_size_usize: usize,
    /// `VkBufferImageCopy::bufferRowLength` in texels (`stride / bpp`).
    pub buffer_row_length: u32,
}

/// Validate an imported block-linear buffer's geometry and compute its staging buffer layout.
///
/// # Errors
/// Returns [`LayoutError::InvalidTiledLayout`] when dimensions are empty, the stride is not a
/// whole number of pixels `>= width * bpp`, or `stride * height` overflows `usize`.
pub fn validate_tiled_bo_layout(
    width: u32,
    height: u32,
    stride: u32,
    format: PixelFormat,
) -> Result<TiledStagingLayout, LayoutError> {
    let bad = || LayoutError::InvalidTiledLayout {
        width,
        height,
        stride,
        format_name: format.name(),
    };
    if width == 0 || height == 0 {
        return Err(bad());
    }
    let bpp = format.bpp();
    let min_stride = u64::from(width)
        .checked_mul(u64::from(bpp))
        .ok_or_else(bad)?;
    if !stride.is_multiple_of(bpp) || u64::from(stride) < min_stride {
        return Err(bad());
    }
    let staging_size_bytes = u64::from(stride)
        .checked_mul(u64::from(height))
        .ok_or_else(bad)?;
    let staging_size_usize = usize::try_from(staging_size_bytes).map_err(|_range| bad())?;
    Ok(TiledStagingLayout {
        staging_size_bytes,
        staging_size_usize,
        buffer_row_length: stride / bpp,
    })
}

/// Memory requirement (size + alignment) reported for one plane of a `DISJOINT` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneMemReq {
    /// Minimum byte size of the plane binding.
    pub size: u64,
    /// Required byte alignment of the plane offset (`0` treated as `1`).
    pub alignment: u64,
}

/// Computed plane offsets and minimum buffer end from per-plane `DISJOINT` requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputedPlaneOffsets {
    /// Final 32-bit plane offsets for `[plane 0, plane 1]`.
    pub offsets: [u32; 2],
    /// Minimum buffer size covering both planes with their required sizes.
    pub planes_end: u64,
}

/// Verify that the device advertises a 2-plane LINEAR modifier with `DISJOINT` support.
///
/// # Errors
/// Returns [`LayoutError::NoTwoPlaneLinearDisjoint`] if no 2-plane LINEAR modifier carries
/// `VK_FORMAT_FEATURE_2_DISJOINT_BIT`.
pub fn check_two_plane_linear_disjoint(
    device_mods: &[ModifierCandidate],
) -> Result<(), LayoutError> {
    let mut feat: u64 = 0;
    for cand in device_mods.iter().take(MAX_MODIFIERS) {
        if cand.modifier == GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR && cand.plane_count == 2 {
            feat = cand.tiling_features;
        }
    }
    if (feat & VK_FORMAT_FEATURE_2_DISJOINT_BIT) == 0 {
        return Err(LayoutError::NoTwoPlaneLinearDisjoint { features: feat });
    }
    Ok(())
}

/// Round `value` up to the next multiple of `align` (`align >= 1`), returning `None` on overflow.
fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    let add = align.checked_sub(1)?;
    let rounded = value.checked_add(add)?;
    (rounded / align).checked_mul(align)
}

/// Place two planes at or past `in_offsets`, each aligned to its `DISJOINT` requirement and
/// past the previous plane's required size.
///
/// # Errors
/// Returns [`LayoutError::PlaneOffsetOverflow`] if any aligned offset exceeds `u32::MAX` or
/// size arithmetic overflows `u64`.
pub fn compute_two_plane_offsets(
    in_offsets: [u32; 2],
    plane_reqs: [PlaneMemReq; 2],
) -> Result<ComputedPlaneOffsets, LayoutError> {
    let mut out_offsets = [0u32; 2];
    let mut end: u64 = 0;

    for (plane, (&in_off, &req)) in in_offsets.iter().zip(plane_reqs.iter()).enumerate() {
        let align = if req.alignment == 0 { 1 } else { req.alignment };
        let start = u64::from(in_off).max(end);
        let aligned = align_up_checked(start, align).ok_or(LayoutError::PlaneOffsetOverflow {
            plane,
            value: u64::MAX,
        })?;
        let off_u32 =
            u32::try_from(aligned).map_err(|_range| LayoutError::PlaneOffsetOverflow {
                plane,
                value: aligned,
            })?;
        if let Some(slot) = out_offsets.get_mut(plane) {
            *slot = off_u32;
        }
        end = aligned
            .checked_add(req.size)
            .ok_or(LayoutError::PlaneOffsetOverflow {
                plane,
                value: u64::MAX,
            })?;
    }

    Ok(ComputedPlaneOffsets {
        offsets: out_offsets,
        planes_end: end,
    })
}

/// Final total buffer size: at least the end of the last plane and at least the whole image's
/// `VkMemoryRequirements::size`.
pub const fn finalize_plane_total_size(planes_end: u64, whole_image_size: u64) -> u64 {
    if whole_image_size > planes_end {
        whole_image_size
    } else {
        planes_end
    }
}

/// Format a modifier slice as comma-separated `0x%016x` values, or `"(none)"` when empty.
///
/// Allocates; intended for error and trace logging paths only.
pub fn format_modifier_list(mods: &[u64]) -> String {
    if mods.is_empty() {
        return String::from("(none)");
    }
    let mut out = String::with_capacity(mods.len().saturating_mul(19));
    for (i, m) in mods.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if write!(out, "0x{m:016x}").is_err() {
            break;
        }
    }
    out
}

/// Convert a validated `u32` count (clamped to [`MAX_MODIFIERS`]) to `usize`.
pub const fn clamp_modifier_count(raw: u32) -> usize {
    let n = usize_from_u32(raw);
    if n > MAX_MODIFIERS { MAX_MODIFIERS } else { n }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NV_BL_GEN2_H0: u64 = 0x0300_0000_0020_0010;
    const NV_BL_GEN2_H1: u64 = 0x0300_0000_0020_0011;
    const NV_BL_GEN2_H4: u64 = 0x0300_0000_0020_0014;
    const NV_BL_GEN2_H5: u64 = 0x0300_0000_0020_0015;
    const FULL_FEATS: u64 = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT
        | VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT
        | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
    const LINEAR_NO_COLOR_FEATS: u64 = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

    #[test]
    fn modifier_height_clamping_matches_gob_geometry() {
        // Height 1..=8: 1 GOB row -> max_log2 = 0 -> only h=0 fits.
        assert!(modifier_fits_height(NV_BL_GEN2_H0, 1));
        assert!(modifier_fits_height(NV_BL_GEN2_H0, 8));
        assert!(!modifier_fits_height(NV_BL_GEN2_H1, 8));
        // Height 9..=16: 2 GOB rows -> max_log2 = 1 -> h=1 fits, h=4 does not.
        assert!(modifier_fits_height(NV_BL_GEN2_H1, 9));
        assert!(modifier_fits_height(NV_BL_GEN2_H1, 16));
        assert!(!modifier_fits_height(NV_BL_GEN2_H4, 16));
        // Height 128: 16 GOB rows -> max_log2 = 4 -> h=4 fits, h=5 does not.
        assert!(modifier_fits_height(NV_BL_GEN2_H4, 128));
        assert!(!modifier_fits_height(NV_BL_GEN2_H5, 128));
        // Height 129: 17 GOB rows -> max_log2 = 5 -> h=5 fits.
        assert!(modifier_fits_height(NV_BL_GEN2_H5, 129));
        // LINEAR and non-NVIDIA modifiers always pass.
        assert!(modifier_fits_height(GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR, 1));
        assert!(modifier_fits_height(0x0100_0000_0000_0015, 1));
    }

    #[test]
    fn select_modifiers_proprietary_vs_source_rm() {
        let intent = AllocIntent::new(
            128,
            128,
            PixelFormat::Rgb565,
            false,
            false,
            true,
            AllocFlags::NONE,
        )
        .unwrap();
        let linear_only = [ModifierCandidate {
            modifier: GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR,
            plane_count: 1,
            tiling_features: FULL_FEATS,
        }];
        // Proprietary mode refuses LINEAR for non-force_linear buffers.
        assert!(
            select_modifier_candidates(DriverFlavor::ProprietaryIcd, &intent, &linear_only)
                .is_err()
        );
        // Source-RM mode accepts explicit LINEAR when it supports COLOR_ATTACHMENT.
        let sel = select_modifier_candidates(DriverFlavor::SourceRm, &intent, &linear_only)
            .expect("source-rm linear fallback");
        assert!(sel.linear);
        assert_eq!(sel.kind, LayoutKind::GpuLinearFallback);
        assert_eq!(
            sel.candidates.as_slice(),
            &[GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR]
        );
        assert_ne!(sel.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0);
        assert_ne!(sel.usage & VK_IMAGE_USAGE_STORAGE_BIT, 0);
        assert_eq!(sel.create_flags, 0);
    }

    #[test]
    fn select_modifiers_tracks_skipped_block_heights_and_srgb_mutable() {
        let intent = AllocIntent::new(
            64,
            8,
            PixelFormat::Abgr8888,
            false,
            true,
            true,
            AllocFlags::NONE,
        )
        .unwrap();
        let mods = [
            ModifierCandidate {
                modifier: NV_BL_GEN2_H4,
                plane_count: 1,
                tiling_features: FULL_FEATS,
            },
            ModifierCandidate {
                modifier: NV_BL_GEN2_H0,
                plane_count: 1,
                tiling_features: FULL_FEATS & !VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT,
            },
        ];
        let sel = select_modifier_candidates(DriverFlavor::ProprietaryIcd, &intent, &mods).unwrap();
        assert!(!sel.linear);
        assert_eq!(sel.kind, LayoutKind::GpuCpuBlockLinear);
        assert_eq!(sel.candidates.as_slice(), &[NV_BL_GEN2_H0]);
        assert_eq!(sel.skipped_for_height.as_slice(), &[NV_BL_GEN2_H4]);
        assert_eq!(sel.usage & VK_IMAGE_USAGE_STORAGE_BIT, 0);
        assert_ne!(sel.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0);
        assert_eq!(sel.create_flags, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    }

    #[test]
    fn select_modifiers_linear_without_color_attachment() {
        let intent = AllocIntent::new(
            1001,
            37,
            PixelFormat::Abgr8888,
            true,
            true,
            false,
            AllocFlags::NONE,
        )
        .unwrap();
        let mods = [ModifierCandidate {
            modifier: GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR,
            plane_count: 1,
            tiling_features: LINEAR_NO_COLOR_FEATS,
        }];
        let sel = select_modifier_candidates(DriverFlavor::ProprietaryIcd, &intent, &mods).unwrap();
        assert!(sel.linear);
        assert_eq!(sel.kind, LayoutKind::CpuLinear);
        assert_eq!(sel.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0);
        assert_eq!(sel.usage & VK_IMAGE_USAGE_STORAGE_BIT, 0);
    }

    #[test]
    fn validate_plane0_layout_checks_stride_and_map_stride() {
        // LINEAR mappable: out_map_stride must be 0.
        let lin = validate_plane0_layout(
            1001,
            PixelFormat::Abgr8888,
            true,
            true,
            0,
            4096,
            GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR,
        )
        .unwrap();
        assert_eq!(lin.out_stride, 4096);
        assert_eq!(lin.out_map_stride, 0);

        // Block-linear mappable: out_map_stride == out_stride.
        let tiled_mappable = validate_plane0_layout(
            1001,
            PixelFormat::Abgr8888,
            false,
            true,
            0,
            4032,
            NV_BL_GEN2_H4,
        )
        .unwrap();
        assert_eq!(tiled_mappable.out_stride, 4032);
        assert_eq!(tiled_mappable.out_map_stride, 4032);

        // Block-linear GPU-only: out_map_stride == 0.
        let tiled_gpu_only = validate_plane0_layout(
            1001,
            PixelFormat::Abgr8888,
            false,
            false,
            0,
            4032,
            NV_BL_GEN2_H4,
        )
        .unwrap();
        assert_eq!(tiled_gpu_only.out_map_stride, 0);

        // Non-zero offset, non-multiple of bpp, or too small pitch rejected.
        assert!(
            validate_plane0_layout(
                100,
                PixelFormat::Abgr8888,
                false,
                true,
                64,
                400,
                NV_BL_GEN2_H4
            )
            .is_err()
        );
        assert!(
            validate_plane0_layout(
                100,
                PixelFormat::Abgr8888,
                false,
                true,
                0,
                402,
                NV_BL_GEN2_H4
            )
            .is_err()
        );
        assert!(
            validate_plane0_layout(
                100,
                PixelFormat::Abgr8888,
                false,
                true,
                0,
                396,
                NV_BL_GEN2_H4
            )
            .is_err()
        );
        assert!(
            validate_plane0_layout(
                100,
                PixelFormat::Abgr8888,
                false,
                false,
                0,
                u64::from(u32::MAX) + 1,
                NV_BL_GEN2_H4
            )
            .is_err()
        );
    }

    #[test]
    fn validate_tiled_bo_layout_computes_staging_and_rejects_bad_stride() {
        let stg = validate_tiled_bo_layout(1001, 37, 4032, PixelFormat::Abgr8888).unwrap();
        assert_eq!(stg.staging_size_bytes, 4032 * 37);
        assert_eq!(stg.buffer_row_length, 1008);

        assert!(validate_tiled_bo_layout(0, 37, 4032, PixelFormat::Abgr8888).is_err());
        assert!(validate_tiled_bo_layout(1001, 37, 4002, PixelFormat::Abgr8888).is_err());
        assert!(validate_tiled_bo_layout(1001, 37, 4000, PixelFormat::Abgr8888).is_err());
    }

    #[test]
    fn two_plane_offsets_align_64k_and_pack_nvk_32b() {
        // NVIDIA 615 style: 64 KiB alignment and 64 KiB-rounded plane sizes.
        let res = compute_two_plane_offsets(
            [0, 1920 * 1080],
            [
                PlaneMemReq {
                    size: 2_097_152,
                    alignment: 65_536,
                },
                PlaneMemReq {
                    size: 1_048_576,
                    alignment: 65_536,
                },
            ],
        )
        .unwrap();
        assert_eq!(res.offsets, [0, 2_097_152]);
        assert_eq!(res.planes_end, 3_145_728);
        assert_eq!(
            finalize_plane_total_size(res.planes_end, 3_200_000),
            3_200_000
        );
        assert_eq!(
            finalize_plane_total_size(res.planes_end, 2_000_000),
            3_145_728
        );

        // NVK style: 32-byte alignment, exact plane sizes keep minigbm's packed offsets.
        let nvk = compute_two_plane_offsets(
            [0, 1920 * 1080],
            [
                PlaneMemReq {
                    size: 1920 * 1080,
                    alignment: 32,
                },
                PlaneMemReq {
                    size: 1920 * 540,
                    alignment: 32,
                },
            ],
        )
        .unwrap();
        assert_eq!(nvk.offsets, [0, 1920 * 1080]);
        assert_eq!(nvk.planes_end, 1920 * 1620);

        // Overflow past 32-bit offset rejected.
        assert!(
            compute_two_plane_offsets(
                [0, u32::MAX],
                [
                    PlaneMemReq {
                        size: 65_536,
                        alignment: 65_536,
                    },
                    PlaneMemReq {
                        size: 65_536,
                        alignment: 65_536,
                    },
                ],
            )
            .is_err()
        );
    }

    #[test]
    fn format_modifier_list_formats_empty_and_multiple() {
        assert_eq!(format_modifier_list(&[]), "(none)");
        assert_eq!(
            format_modifier_list(&[0, 0x0300_0000_0020_0014]),
            "0x0000000000000000,0x0300000000200014"
        );
    }
}
