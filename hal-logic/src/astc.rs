// SPDX-License-Identifier: MIT
//! Compressed-format emulation policy and math for ASTC LDR (28 2D formats) and ETC2/EAC
//! (10 formats).
//!
//! Covers format classification, feature masks, image-format-properties validation, combined
//! memory requirements (regular and sparse), opaque sparse-bind splitting, block-coordinate
//! region transforms, decode push-constant and dispatch-grid sizing, and LUT buffer layout.
//!
//! Pure functions and value types; stateless, usable from any thread.

use hal_sys::{
    HAL_SYS_VK_REMAINING_ARRAY_LAYERS, HAL_SYS_VK_REMAINING_MIP_LEVELS,
    VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
    VK_FORMAT_EAC_R11G11_SNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
    VK_FORMAT_FEATURE_BLIT_SRC_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT, VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UINT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_UNORM,
    VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R32G32_UINT,
    VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
    VK_IMAGE_CREATE_SPARSE_ALIASED_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
    VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VkBufferImageCopy,
    VkDeviceSize, VkExtent3D, VkFormat, VkFormatFeatureFlags, VkImageCreateFlags, VkImageTiling,
    VkImageType, VkImageUsageFlags, VkMemoryRequirements, VkOffset3D, VkSparseMemoryBindFlags,
};
use nv_rm_core::conv::usize_from_u32;

/// Number of ASTC base LUTs (bindings 2..6 in Mesa's `astc_decoder.glsl`).
pub const ASTC_NUM_LUTS: usize = 5;

/// Number of ASTC 2D block-size partition tables (binding 7).
pub const ASTC_NUM_PARTITION_TABLES: usize = 14;

/// Number of ETC2/EAC decoder specialization variants.
pub const ETC2_NUM_VARIANTS: usize = 7;

/// Maximum mip levels supported per emulated compressed image.
pub const MAX_MIPS: usize = 16;

/// Push-constant byte size of Mesa's `astc_decoder.glsl` (`ivec2 start, ivec2 end, bool is_3D`).
pub const ASTC_PUSH_SIZE: u32 = 20;

/// Push-constant byte size of `etc2_decoder.comp` (`ivec2 start, ivec2 end`).
pub const ETC2_PUSH_SIZE: u32 = 16;

/// Optimal-tiling features advertised for emulated compressed formats (bounded by decoded format).
pub const EMULATED_FEATURES: VkFormatFeatureFlags = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
    | VK_FORMAT_FEATURE_BLIT_SRC_BIT
    | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
    | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
    | VK_FORMAT_FEATURE_TRANSFER_DST_BIT
    | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;

/// Mandatory optimal-tiling features required by `textureCompressionASTC_LDR` / `ETC2`.
pub const EMULATED_FEATURES_REQUIRED: VkFormatFeatureFlags = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
    | VK_FORMAT_FEATURE_BLIT_SRC_BIT
    | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

/// Image usages accepted for emulated compressed formats.
pub const EMULATED_USAGE: VkImageUsageFlags =
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

/// Base image create flags accepted for emulated compressed formats.
pub const EMULATED_BASE_FLAGS: VkImageCreateFlags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
    | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT
    | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;

/// Sparse flags forwarded to block images when the physical device supports sparse binding.
pub const SPARSE_FLAGS: VkImageCreateFlags =
    VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;

/// Extra create flags added to the backing decoded RGBA8/R16/R16G16 image.
pub const DECODED_EXTRA_FLAGS: VkImageCreateFlags =
    VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;

/// Image usage flags of each per-mip block image.
pub const BLOCK_USAGE: VkImageUsageFlags =
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

/// ASTC 2D block dimensions `(width, height)` in `VkFormat` / `get_partition_table_index()` order.
pub const ASTC_BLOCK_DIMS: [[u8; 2]; ASTC_NUM_PARTITION_TABLES] = [
    [4, 4],
    [5, 4],
    [5, 5],
    [6, 5],
    [6, 6],
    [8, 5],
    [8, 6],
    [8, 8],
    [10, 5],
    [10, 6],
    [10, 8],
    [10, 10],
    [12, 10],
    [12, 12],
];

/// ETC2/EAC specialization `(KIND, SIGNED)` pairs matching `hal/src/etc2_decoder.comp`.
pub const ETC2_SPECS: [[u32; 2]; ETC2_NUM_VARIANTS] =
    [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [4, 0], [4, 1]];

/// Human-readable names of the 7 ETC2/EAC decoder variants for diagnostics.
pub const ETC2_VARIANT_NAMES: [&str; ETC2_NUM_VARIANTS] = [
    "RGB8",
    "RGB8A1",
    "RGBA8",
    "R11",
    "signed R11",
    "RG11",
    "signed RG11",
];

/// Emulated compressed texture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionFamily {
    /// 2D LDR ASTC (`VK_FORMAT_ASTC_4x4_UNORM_BLOCK..=VK_FORMAT_ASTC_12x12_SRGB_BLOCK`).
    Astc,
    /// ETC2 / EAC (`VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK..=VK_FORMAT_EAC_R11G11_SNORM_BLOCK`).
    Etc2,
}

impl CompressionFamily {
    /// Short family name for log messages.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Astc => "ASTC",
            Self::Etc2 => "ETC2/EAC",
        }
    }

    /// Diagnostic tag suffix for refused or unavailable paths.
    pub const fn gap_tag(self) -> &'static str {
        match self {
            Self::Astc => "(ASTC gap, R8)",
            Self::Etc2 => "(ETC2 gap)",
        }
    }
}

/// Physical-device emulation availability state for one compressed family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmulationState {
    /// ICD lacks native support and the probe passed; HAL emulates this family.
    Emulate,
    /// ICD supports this family natively; HAL passes through untouched.
    Native,
    /// ICD lacks native support and a decoder prerequisite is missing; formats are refused.
    Unavailable,
}

/// Decoded description of one emulated compressed `VkFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmulatedFormat {
    /// ASTC or ETC2/EAC family.
    pub family: CompressionFamily,
    /// Compressed block width in texels.
    pub bw: u8,
    /// Compressed block height in texels.
    pub bh: u8,
    /// Decode compatibility class: `0..14` for ASTC block sizes, `14..21` for ETC2 variants.
    pub decode_class: u8,
    /// ETC2 decoder variant (`0..7`), or `0` for ASTC.
    pub variant: u8,
    /// True for the SRGB (ASTC / ETC2 colour) or SNORM (EAC) twin of a format pair.
    pub is_twin: bool,
    /// Backing decoded `VkFormat` of the app-visible image.
    pub decoded: VkFormat,
    /// Unsigned-integer storage view format written by the compute decoder.
    pub store: VkFormat,
    /// Per-mip block-image format (one texel per compressed block).
    pub block: VkFormat,
}

const ETC2_FORMAT_TABLE: [(u8, VkFormat, VkFormat, VkFormat); 10] = [
    (
        0,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R32G32_UINT,
    ),
    (
        0,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R32G32_UINT,
    ),
    (
        1,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R32G32_UINT,
    ),
    (
        1,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R32G32_UINT,
    ),
    (
        2,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R32G32B32A32_UINT,
    ),
    (
        2,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R32G32B32A32_UINT,
    ),
    (
        3,
        VK_FORMAT_R16_UNORM,
        VK_FORMAT_R16_UINT,
        VK_FORMAT_R32G32_UINT,
    ),
    (
        4,
        VK_FORMAT_R16_SNORM,
        VK_FORMAT_R16_UINT,
        VK_FORMAT_R32G32_UINT,
    ),
    (
        5,
        VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R32G32B32A32_UINT,
    ),
    (
        6,
        VK_FORMAT_R16G16_SNORM,
        VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R32G32B32A32_UINT,
    ),
];

/// Decode `format` into its [`EmulatedFormat`] metadata, or `None` if not an emulated format.
pub const fn emulated_format(format: VkFormat) -> Option<EmulatedFormat> {
    if format >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK {
        let idx = format - VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        let table = idx / 2;
        let srgb = (idx & 1) != 0;
        let dims = ASTC_BLOCK_DIMS[usize_from_u32(table)];
        return Some(EmulatedFormat {
            family: CompressionFamily::Astc,
            bw: dims[0],
            bh: dims[1],
            decode_class: table.to_le_bytes()[0],
            variant: 0,
            is_twin: srgb,
            decoded: if srgb {
                VK_FORMAT_R8G8B8A8_SRGB
            } else {
                VK_FORMAT_R8G8B8A8_UNORM
            },
            store: VK_FORMAT_R8G8B8A8_UINT,
            block: VK_FORMAT_R32G32B32A32_UINT,
        });
    }
    if format >= VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK && format <= VK_FORMAT_EAC_R11G11_SNORM_BLOCK {
        let idx = format - VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
        let entry = ETC2_FORMAT_TABLE[usize_from_u32(idx)];
        return Some(EmulatedFormat {
            family: CompressionFamily::Etc2,
            bw: 4,
            bh: 4,
            decode_class: 14 + entry.0,
            variant: entry.0,
            is_twin: (idx & 1) != 0,
            decoded: entry.1,
            store: entry.2,
            block: entry.3,
        });
    }
    None
}

/// True when `format` is one of the 28 2D LDR ASTC or 10 ETC2/EAC formats.
#[inline]
pub const fn is_emulated_format(format: VkFormat) -> bool {
    emulated_format(format).is_some()
}

/// Return the `(plain, twin)` decoded `VkFormat` pair for an emulated format (adjacent enum pair).
pub const fn decoded_pair(format: VkFormat) -> Option<(VkFormat, VkFormat)> {
    let Some(e) = emulated_format(format) else {
        return None;
    };
    let plain_fmt = if e.is_twin { format - 1 } else { format };
    let twin_fmt = if e.is_twin { format } else { format + 1 };
    let (Some(pe), Some(te)) = (emulated_format(plain_fmt), emulated_format(twin_fmt)) else {
        return None;
    };
    Some((pe.decoded, te.decoded))
}

/// Ceiling division `ceil(a / b)` for positive `b`.
#[inline]
pub const fn div_up(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Mip dimension `max(1, d >> mip)`.
#[inline]
pub const fn mip_dim(d: u32, mip: u32) -> u32 {
    if mip >= 32 {
        return 1;
    }
    let s = d >> mip;
    if s > 0 { s } else { 1 }
}

/// Round `v` up to a multiple of `align` (returns `None` on overflow or zero alignment).
#[inline]
pub const fn align_up(v: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return None;
    }
    let rem = v % align;
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(align - rem)
    }
}

/// Validate image parameters against what compressed-format emulation supports.
///
/// # Errors
/// Returns a static diagnostic reason string when any parameter lies outside the emulated subset.
pub const fn ifp_check(
    accepted_usage: VkImageUsageFlags,
    accepted_flags: VkImageCreateFlags,
    img_type: VkImageType,
    tiling: VkImageTiling,
    usage: VkImageUsageFlags,
    flags: VkImageCreateFlags,
) -> Result<(), &'static str> {
    if img_type != VK_IMAGE_TYPE_2D {
        return Err("only 2D images of an emulated compressed format are emulated");
    }
    if tiling != VK_IMAGE_TILING_OPTIMAL {
        return Err(
            "only OPTIMAL tiling is emulated (the texels live decoded in an image of the \
             decoded format; a LINEAR/modifier compressed memory layout cannot be provided)",
        );
    }
    if (usage & !accepted_usage) != 0 {
        return Err("usage beyond SAMPLED|TRANSFER_SRC|TRANSFER_DST");
    }
    if (flags & !accepted_flags) != 0 {
        return Err(
            "create flags beyond MUTABLE_FORMAT|CUBE_COMPATIBLE|EXTENDED_USAGE|SPARSE_BINDING|\
             SPARSE_ALIASED (sparse residency, alias, protected, disjoint and block-texel-view \
             images are not emulated)",
        );
    }
    if (flags & VK_IMAGE_CREATE_SPARSE_ALIASED_BIT) != 0
        && (flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0
    {
        return Err("SPARSE_ALIASED without SPARSE_BINDING");
    }
    Ok(())
}

/// Lay out the backing decoded image and per-mip block images sequentially in one allocation.
///
/// For sparse images every part starts on the maximum alignment (sparse block size) and total
/// size is rounded up to it. Returns `None` if no memory type fits all parts or on overflow.
pub fn combine_memory_requirements(
    parts: &[VkMemoryRequirements],
    sparse: bool,
) -> Option<(Vec<VkDeviceSize>, VkMemoryRequirements)> {
    let mut align: VkDeviceSize = 1;
    for p in parts {
        if p.alignment > align {
            align = p.alignment;
        }
    }
    let mut offsets = Vec::with_capacity(parts.len());
    let mut end: VkDeviceSize = 0;
    let mut bits: u32 = u32::MAX;
    for p in parts {
        let a = if sparse {
            align
        } else if p.alignment != 0 {
            p.alignment
        } else {
            1
        };
        end = align_up(end, a)?;
        offsets.push(end);
        end = end.checked_add(p.size)?;
        if a > align {
            align = a;
        }
        bits &= p.memoryTypeBits;
    }
    let total_size = if sparse { align_up(end, align)? } else { end };
    if bits == 0 {
        return None;
    }
    Some((
        offsets,
        VkMemoryRequirements {
            size: total_size,
            alignment: align,
            memoryTypeBits: bits,
        },
    ))
}

/// Compute `(first_mip, mip_count)` covered by a subresource range on an image with `total_mips`.
#[inline]
pub const fn range_mips(total_mips: u32, base_mip: u32, level_count: u32) -> (u32, u32) {
    if base_mip >= total_mips {
        return (base_mip, 0);
    }
    let avail = total_mips - base_mip;
    let n = if level_count == HAL_SYS_VK_REMAINING_MIP_LEVELS || level_count > avail {
        avail
    } else {
        level_count
    };
    (base_mip, n)
}

/// Resolve `VK_REMAINING_ARRAY_LAYERS` against `total_layers`.
#[inline]
pub const fn layers_of(total_layers: u32, base_layer: u32, layer_count: u32) -> u32 {
    if layer_count != HAL_SYS_VK_REMAINING_ARRAY_LAYERS {
        return layer_count;
    }
    total_layers.saturating_sub(base_layer)
}

/// Convert a texel-space `VkBufferImageCopy` region of an emulated image to block coordinates
/// for its per-mip block image.
pub fn buffer_image_copy_to_blocks(
    bw: u8,
    bh: u8,
    region: &VkBufferImageCopy,
) -> VkBufferImageCopy {
    let block_w = u32::from(bw);
    let block_h = u32::from(bh);
    let mut b = *region;
    b.bufferRowLength = div_up(region.bufferRowLength, block_w);
    b.bufferImageHeight = div_up(region.bufferImageHeight, block_h);
    b.imageSubresource.mipLevel = 0;
    b.imageOffset = VkOffset3D {
        x: region.imageOffset.x / i32::from(bw),
        y: region.imageOffset.y / i32::from(bh),
        z: 0,
    };
    b.imageExtent = VkExtent3D {
        width: div_up(region.imageExtent.width, block_w),
        height: div_up(region.imageExtent.height, block_h),
        depth: 1,
    };
    b
}

/// Compute push constants `[blk_x, blk_y, end_x, end_y, is_3d=0]` for Mesa's `astc_decoder.glsl`.
pub fn astc_push_constants(bw: u8, bh: u8, x: i32, y: i32, w: u32, h: u32) -> [u32; 5] {
    let xu = x.cast_unsigned();
    let yu = y.cast_unsigned();
    [
        xu / u32::from(bw),
        yu / u32::from(bh),
        xu.wrapping_add(w),
        yu.wrapping_add(h),
        0,
    ]
}

/// Compute workgroup dispatch grid `(gx, gy, gz)` for Mesa's `astc_decoder.glsl` (2x2 blocks/wg).
pub fn astc_dispatch_groups(bw: u8, bh: u8, w: u32, h: u32, layers: u32) -> [u32; 3] {
    [
        div_up(div_up(w, u32::from(bw)), 2),
        div_up(div_up(h, u32::from(bh)), 2),
        layers,
    ]
}

/// Compute push constants `[start_x, start_y, end_x, end_y]` for `etc2_decoder.comp`.
pub fn etc2_push_constants(x: i32, y: i32, w: u32, h: u32) -> [i32; 4] {
    [
        x,
        y,
        x.wrapping_add(w.cast_signed()),
        y.wrapping_add(h.cast_signed()),
    ]
}

/// Compute workgroup dispatch grid `(gx, gy, gz)` for `etc2_decoder.comp` (8x8 texels/wg).
pub fn etc2_dispatch_groups(w: u32, h: u32, layers: u32) -> [u32; 3] {
    [div_up(w, 8), div_up(h, 8), layers]
}

/// Compute aligned byte offsets and total buffer size for concatenating LUT byte slices.
pub fn compute_lut_layout(sizes: &[u64], texel_align: u64) -> Option<(Vec<u64>, u64)> {
    let align = if texel_align == 0 { 1 } else { texel_align };
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut total = 0u64;
    for &sz in sizes {
        total = align_up(total, align)?;
        offsets.push(total);
        total = total.checked_add(sz)?;
    }
    Some((offsets, total))
}

/// Representation of one `VkSparseMemoryBind` independent of `VkDeviceMemory` pointer/u64 ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseBindRange {
    /// Byte offset inside the combined/part image resource.
    pub resource_offset: VkDeviceSize,
    /// Byte size of the bind range.
    pub size: VkDeviceSize,
    /// Non-dispatchable memory handle key (`0` = unbind).
    pub memory: u64,
    /// Byte offset inside `memory`.
    pub memory_offset: VkDeviceSize,
    /// Sparse bind flags.
    pub flags: VkSparseMemoryBindFlags,
}

/// Clip and shift opaque sparse memory binds to a single part `[part_offset, part_offset + part_size)`.
pub fn split_sparse_opaque_binds(
    part_offset: VkDeviceSize,
    part_size: VkDeviceSize,
    binds: &[SparseBindRange],
) -> Vec<SparseBindRange> {
    let ps = part_offset;
    let pe = ps.saturating_add(part_size);
    let mut out = Vec::new();
    for b in binds {
        let s0 = b.resource_offset.max(ps);
        let e0 = b.resource_offset.saturating_add(b.size).min(pe);
        if s0 >= e0 {
            continue;
        }
        let mem_off = if b.memory != 0 {
            b.memory_offset.saturating_add(s0 - b.resource_offset)
        } else {
            0
        };
        out.push(SparseBindRange {
            resource_offset: s0 - ps,
            size: e0 - s0,
            memory: b.memory,
            memory_offset: mem_off,
            flags: b.flags,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use hal_sys::{
        VK_FORMAT_ASTC_4x4_SRGB_BLOCK, VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
        VK_FORMAT_EAC_R11_SNORM_BLOCK, VK_FORMAT_EAC_R11_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK, VK_FORMAT_R8G8B8A8_UNORM,
    };

    #[test]
    fn format_classification_matches_mesa_tables() {
        let a = emulated_format(VK_FORMAT_ASTC_4x4_SRGB_BLOCK).expect("ASTC 4x4 SRGB");
        assert_eq!(a.family, CompressionFamily::Astc);
        assert_eq!((a.bw, a.bh, a.decode_class), (4, 4, 0));
        assert!(a.is_twin);
        assert_eq!(a.decoded, VK_FORMAT_R8G8B8A8_SRGB);
        assert_eq!(a.block, VK_FORMAT_R32G32B32A32_UINT);

        let a12 = emulated_format(VK_FORMAT_ASTC_12x12_UNORM_BLOCK).expect("ASTC 12x12");
        assert_eq!((a12.bw, a12.bh, a12.decode_class), (12, 12, 13));

        let e_rgba = emulated_format(VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK).expect("ETC2 RGBA8 SRGB");
        assert_eq!(e_rgba.family, CompressionFamily::Etc2);
        assert_eq!(e_rgba.variant, 2);
        assert_eq!(e_rgba.block, VK_FORMAT_R32G32B32A32_UINT);

        // EAC UNORM and SNORM have distinct decode classes (cannot alias views)
        let unsigned_r11 = emulated_format(VK_FORMAT_EAC_R11_UNORM_BLOCK).expect("EAC R11 UNORM");
        let signed_r11 = emulated_format(VK_FORMAT_EAC_R11_SNORM_BLOCK).expect("EAC R11 SNORM");
        assert_ne!(unsigned_r11.decode_class, signed_r11.decode_class);
        assert!(emulated_format(VK_FORMAT_R8G8B8A8_UNORM).is_none());
    }

    #[test]
    fn combine_requirements_and_sparse_split() {
        let parts = [
            VkMemoryRequirements {
                size: 1000,
                alignment: 256,
                memoryTypeBits: 0b111,
            },
            VkMemoryRequirements {
                size: 300,
                alignment: 512,
                memoryTypeBits: 0b011,
            },
        ];
        let (off, req) = combine_memory_requirements(&parts, false).expect("non-sparse");
        assert_eq!(off, vec![0, 1024]);
        assert_eq!(req.size, 1324);
        assert_eq!(req.alignment, 512);
        assert_eq!(req.memoryTypeBits, 0b011);

        let (soff, sreq) = combine_memory_requirements(&parts, true).expect("sparse");
        assert_eq!(soff, vec![0, 1024]);
        assert_eq!(sreq.size, 1536);

        let binds = [SparseBindRange {
            resource_offset: 0,
            size: 1536,
            memory: 0x100,
            memory_offset: 4096,
            flags: 0,
        }];
        let p0 = split_sparse_opaque_binds(soff[0], parts[0].size, &binds);
        assert_eq!(p0.len(), 1);
        assert_eq!(
            (p0[0].resource_offset, p0[0].size, p0[0].memory_offset),
            (0, 1000, 4096)
        );
        let p1 = split_sparse_opaque_binds(soff[1], parts[1].size, &binds);
        assert_eq!(p1.len(), 1);
        assert_eq!(
            (p1[0].resource_offset, p1[0].size, p1[0].memory_offset),
            (0, 300, 4096 + 1024)
        );
    }

    #[test]
    fn push_constants_and_dispatch_grid() {
        assert_eq!(astc_push_constants(4, 4, 8, 12, 16, 20), [2, 3, 24, 32, 0]);
        assert_eq!(astc_dispatch_groups(4, 4, 17, 9, 2), [3, 2, 2]);
        assert_eq!(etc2_push_constants(4, 8, 16, 12), [4, 8, 20, 20]);
        assert_eq!(etc2_dispatch_groups(17, 9, 3), [3, 2, 3]);
    }
}
