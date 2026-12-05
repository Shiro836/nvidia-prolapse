// SPDX-License-Identifier: MIT
//! Pure state constants, translation tables, layout math, texture slot deduplication,
//! driver constant-buffer diffing, and shader cache blob codec for `nvrm`.

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use nvrm_sys::{
    MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, NIL_GOB_TYPE_BLACKWELL_Z24, NIL_GOB_TYPE_BLACKWELL8_BIT,
    NIL_GOB_TYPE_BLACKWELL16_BIT, NIL_GOB_TYPE_TURING_COLOR2_D, NIL_IMAGE_DIM_1D, NIL_IMAGE_DIM_2D,
    NIL_IMAGE_DIM_3D, NIL_SAMPLE_LAYOUT_1X1, NIL_SAMPLE_LAYOUT_2X1, NIL_SAMPLE_LAYOUT_2X1_D3D,
    NIL_SAMPLE_LAYOUT_2X2, NIL_SAMPLE_LAYOUT_4X2, NIL_SAMPLE_LAYOUT_4X2_D3D, NIL_SAMPLE_LAYOUT_4X4,
    PIPE_BIND_SHARED, PIPE_BLEND_ADD, PIPE_BLEND_MAX, PIPE_BLEND_MIN, PIPE_BLEND_REVERSE_SUBTRACT,
    PIPE_BLEND_SUBTRACT, PIPE_BLENDFACTOR_CONST_ALPHA, PIPE_BLENDFACTOR_CONST_COLOR,
    PIPE_BLENDFACTOR_DST_ALPHA, PIPE_BLENDFACTOR_DST_COLOR, PIPE_BLENDFACTOR_INV_CONST_ALPHA,
    PIPE_BLENDFACTOR_INV_CONST_COLOR, PIPE_BLENDFACTOR_INV_DST_ALPHA,
    PIPE_BLENDFACTOR_INV_DST_COLOR, PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_COLOR,
    PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
    PIPE_BLENDFACTOR_SRC_COLOR, PIPE_BLENDFACTOR_ZERO, PIPE_FORMAT_B10G10R10A2_SINT,
    PIPE_FORMAT_B10G10R10A2_SNORM, PIPE_FORMAT_B10G10R10A2_SSCALED, PIPE_FORMAT_B10G10R10A2_UINT,
    PIPE_FORMAT_B10G10R10A2_UNORM, PIPE_FORMAT_B10G10R10A2_USCALED, PIPE_FORMAT_R10G10B10A2_SINT,
    PIPE_FORMAT_R10G10B10A2_SNORM, PIPE_FORMAT_R10G10B10A2_SSCALED, PIPE_FORMAT_R10G10B10A2_UINT,
    PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_FORMAT_R10G10B10A2_USCALED, PIPE_FORMAT_R32G32B32_FLOAT,
    PIPE_FORMAT_R32G32B32_SINT, PIPE_FORMAT_R32G32B32_UINT, PIPE_RESOURCE_FLAG_MAP_COHERENT,
    PIPE_RESOURCE_FLAG_MAP_PERSISTENT, PIPE_STENCIL_OP_DECR, PIPE_STENCIL_OP_DECR_WRAP,
    PIPE_STENCIL_OP_INCR, PIPE_STENCIL_OP_INCR_WRAP, PIPE_STENCIL_OP_INVERT, PIPE_STENCIL_OP_KEEP,
    PIPE_STENCIL_OP_REPLACE, PIPE_STENCIL_OP_ZERO, PIPE_SWIZZLE_W, PIPE_TEX_COMPARE_NONE,
    PIPE_TEX_COMPARE_R_TO_TEXTURE, PIPE_TEX_FILTER_LINEAR, PIPE_TEX_FILTER_NEAREST,
    PIPE_TEX_MIPFILTER_LINEAR, PIPE_TEX_MIPFILTER_NEAREST, PIPE_TEX_MIPFILTER_NONE,
    PIPE_TEX_REDUCTION_MAX, PIPE_TEX_REDUCTION_MIN, PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE,
    PIPE_TEX_WRAP_CLAMP, PIPE_TEX_WRAP_CLAMP_TO_BORDER, PIPE_TEX_WRAP_CLAMP_TO_EDGE,
    PIPE_TEX_WRAP_MIRROR_CLAMP, PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER,
    PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE, PIPE_TEX_WRAP_MIRROR_REPEAT, PIPE_TEX_WRAP_REPEAT,
    PIPE_TEXTURE_1D, PIPE_TEXTURE_1D_ARRAY, PIPE_TEXTURE_3D, PIPE_USAGE_STAGING, PIPE_USAGE_STREAM,
    UTIL_FORMAT_LAYOUT_PLAIN, UTIL_FORMAT_TYPE_FLOAT, UTIL_FORMAT_TYPE_SIGNED,
    UTIL_FORMAT_TYPE_UNSIGNED, mesa_prim, nil_gob_type, nil_image_dim, nil_sample_layout,
    pipe_format, pipe_texture_target, util_format_layout, util_format_type,
};

use crate::mthd::{class, copy, g3d, tex};
use crate::push::{
    PUSH_MAX_COUNT, bitmask_u32, bitpack_sfixed_clamp, bitpack_u32, bitpack_ufixed_clamp,
};

// ---- Driver architectural limits & constants --------------------------------

/// Maximum constant buffer slots per stage.
pub const MAX_CBUFS: usize = 16;
/// Maximum simultaneous color render targets.
pub const MAX_RTS: usize = 8;
/// Maximum GL texture units per shader stage.
pub const MAX_TEX_UNITS: usize = 16;
/// Hardware constant buffer slot holding graphics texture/image handles.
pub const TEX_CBUF_SLOT: u32 = 15;
/// Entries in each per-batch TIC and TSC pool.
pub const TEX_POOL_SLOTS: u32 = 4096;
/// Hash table bucket count for per-batch TIC/TSC deduplication (power of two).
pub const TEX_SLOT_HASH: usize = 8192;

/// Maximum shader storage buffer bindings per stage (SSBOs + atomic counters).
pub const MAX_SSBOS: usize = 32;
/// Maximum uniform buffer bindings per stage.
pub const MAX_UBOS: usize = 16;
/// Graphics constant buffer slot holding the SSBO/UBO descriptor table.
pub const DESC_CBUF_SLOT: u32 = 14;
/// Compute QMD constant buffer slot holding the descriptor table.
pub const CS_DESC_CBUF: u32 = 1;
/// Compute QMD constant buffer slot holding texture/image handles.
pub const CS_TEX_CBUF: u32 = 2;
/// Byte offset of SSBO entries within [`DescTable`].
pub const DESC_SSBO_OFFSET: u32 = 0;
/// Byte offset of UBO entries within [`DescTable`].
pub const DESC_UBO_OFFSET: u32 = 512;
/// Byte offset of `gl_NumWorkGroups` within [`DescTable`].
pub const DESC_NUM_WG_OFFSET: u32 = 768;
/// Total size of [`DescTable`] in bytes (multiple of 256-byte cbuf granule).
pub const DESC_SIZE: usize = 1024;
/// Maximum compute shared memory per workgroup (`NVK_MAX_SHARED_SIZE`).
pub const MAX_SHARED_SIZE: u32 = 48 * 1024;
/// Maximum shader image units per stage.
pub const MAX_IMAGES: usize = 32;
/// Maximum transform-feedback stream-output targets.
pub const MAX_SO: usize = 4;

/// Number of graphics shader stages with driver constant buffers (VS, GS, FS).
pub const GFX_STAGES: usize = 3;
/// Default uniform block window size in bytes per graphics stage.
pub const DRV_CB_UNIFORM_B: u32 = 65536;
/// Texture/image handle window size in bytes per graphics stage.
pub const DRV_CB_HANDLES_B: u32 = 256;
/// Total driver constant buffer stride per graphics stage.
pub const DRV_CB_STAGE_B: u32 = DRV_CB_UNIFORM_B + DRV_CB_HANDLES_B;

/// Minimum shader arena chunk size log2 (64 KiB).
pub const SHADER_ARENA_MIN_SIZE_LOG2: u32 = 16;
/// Maximum shader arena virtual reservation size log2 (4 GiB).
pub const SHADER_ARENA_MAX_SIZE_LOG2: u32 = 32;
/// Maximum number of backing chunks in the shader arena.
pub const SHADER_ARENA_MAX_MEMS: usize = 17;
/// Unallocated tail padding reserved at the end of the shader arena for I-cache prefetch.
pub const SHADER_PREFETCH_PAD_B: u64 = 2048;

/// Pre-Turing shader program header size in bytes (`GF100_SHADER_HEADER_SIZE`).
pub const GF100_SHADER_HEADER_SIZE: u32 = 20 * 4;
/// Turing+ shader program header size in bytes (`TU102_SHADER_HEADER_SIZE`).
pub const TU102_SHADER_HEADER_SIZE: u32 = 32 * 4;
/// Required byte alignment for uploaded shader instructions.
pub const SHADER_CODE_ALIGN: u32 = 0x80;

/// Maximum Gallium shader stages (`MESA_SHADER_KERNEL + 1`).
pub const NUM_SHADER_STAGES: usize = 15;

/// Push-buffer chunk size in bytes.
pub const PUSH_SIZE_B: u32 = 256 * 1024;
/// Maximum total push-buffer memory retained per context.
pub const PUSH_MEM_MAX_B: u64 = 16 * 1024 * 1024;
/// Maximum chunks one open batch may fill before flushing (`PUSH_MEM_MAX_B / PUSH_SIZE_B / 2`).
pub const PUSH_BATCH_MAX_CHUNKS: usize = 32;
/// Maximum GPFIFO entries per submission batch.
pub const MAX_EXECS: usize = 1000;
/// GPFIFO entry headroom reserved before a command forces a flush.
pub const EXEC_HEADROOM: usize = 64;

/// Batch ring depth for per-batch texture pools.
pub const BATCH_RING: usize = 4;
/// Sequence-to-token ring depth for recent flushes.
pub const SEQ_RING: usize = 64;

/// Minimum recyclable transient buffer size rounded to power of two.
pub const BO_CACHE_MIN_B: u64 = 64 * 1024;
/// Maximum total bytes held in the screen BO recycle cache.
pub const BO_CACHE_MAX_B: u64 = 128 * 1024 * 1024;

/// Version tag embedded in serialized shader disk-cache blobs.
pub const SHADER_CACHE_VALUE_VERSION: u32 = 1;

/// Compute QMD allocation padding beyond `nak_qmd_size_B` (`nvk_cmd_dispatch.c`):
/// SKED hardware prefetches past the QMD end; zeroed tail prevents fault Xid 31.
pub const QMD_TAIL_PAD_B: usize = 256;

// ---- Dirty & cache-invalidation bitmasks ------------------------------------

/// Per-context dirty-state bitflags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Dirty(u32);

impl Dirty {
    /// No dirty groups.
    pub const EMPTY: Self = Self(0);
    /// Framebuffer targets and sample layout.
    pub const FB: Self = Self(1 << 0);
    /// Viewport and scissor state.
    pub const VIEWPORT: Self = Self(1 << 1);
    /// Rasterizer state and sample mask.
    pub const RAST: Self = Self(1 << 2);
    /// Depth/stencil/alpha and blend state.
    pub const DSA_BLEND: Self = Self(1 << 3);
    /// Bound graphics shaders.
    pub const SHADERS: Self = Self(1 << 4);
    /// Constant buffer bindings.
    pub const CBUFS: Self = Self(1 << 5);
    /// Vertex elements and vertex buffer streams.
    pub const VERTEX: Self = Self(1 << 6);
    /// Bound sampler views, samplers, and shader images.
    pub const TEXTURES: Self = Self(1 << 7);
    /// TIC/TSC pools and SLM binding.
    pub const POOLS: Self = Self(1 << 8);
    /// Transform-feedback stream-output targets.
    pub const SO: Self = Self(1 << 9);
    /// Conditional render state.
    pub const COND: Self = Self(1 << 10);
    /// Shader storage buffer descriptor tables.
    pub const SSBO: Self = Self(1 << 11);
    /// Start of a new submission batch.
    pub const BATCH: Self = Self(1 << 12);
    /// All dirty bits set.
    pub const ALL: Self = Self(0x1fff);

    /// Returns true if every bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns true if any bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union of two flag sets.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Removes bits in `other` from `self`.
    #[inline]
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Inserts all bits of `other` into `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Clears all bits of `other` from `self`.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Raw bitmask representation.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Pending 3D cache invalidations accumulated per event and flushed once before the next draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inval(u32);

impl Inval {
    /// No pending invalidations.
    pub const EMPTY: Self = Self(0);
    /// New submission batch (CPU wrote memory since previous submit).
    pub const BATCH: Self = Self(1 << 0);
    /// Constant buffer backing memory modified via GPU copy.
    pub const CONSTANT: Self = Self(1 << 1);
    /// Global/SSBO backing memory modified via GPU copy.
    pub const GLOBAL: Self = Self(1 << 2);
    /// New shader instructions uploaded to the shader arena.
    pub const INSTR: Self = Self(1 << 3);
    /// New TIC/TSC entries written to the texture pools.
    pub const HEADER: Self = Self(1 << 4);
    /// Texel contents modified by copy or render target writes.
    pub const TEX_DATA: Self = Self(1 << 5);
    /// All invalidation bits set.
    pub const ALL: Self = Self(0x3f);

    /// Returns true if no invalidations are pending.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns true if any bit in `other` is set.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union of two invalidation masks.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Inserts bits of `other` into `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Raw bitmask representation.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

// ---- Placement, sizing & layout math ----------------------------------------

/// Buffer/image placement domain matching NVK's memory types (`nvk_physical_device.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// Host-visible system memory (push buffers, staging, queries, exported buffers).
    Gart,
    /// Device-local VRAM without CPU mapping (tiled images, SLM, shader arena, small-BAR buffers).
    Vram,
    /// Device-local VRAM mapped through BAR1 (resizable BAR host-visible VRAM).
    VramMapped,
}

/// Selects buffer placement domain from BAR1 visibility and Gallium template flags.
#[inline]
#[must_use]
pub const fn buffer_domain(bar_full: bool, usage: u32, bind: u32, flags: u32) -> Domain {
    if usage == PIPE_USAGE_STAGING || (bind & PIPE_BIND_SHARED) != 0 {
        return Domain::Gart;
    }
    if bar_full {
        return Domain::VramMapped;
    }
    if (flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT)) != 0 {
        return Domain::Gart;
    }
    if usage == PIPE_USAGE_STREAM {
        Domain::Gart
    } else {
        Domain::Vram
    }
}

/// Rounds a transient recyclable buffer allocation size for the BO cache.
#[inline]
#[must_use]
pub const fn recyclable_buffer_size(raw_size: u64, usage: u32) -> u64 {
    let mut size = raw_size;
    if (usage == PIPE_USAGE_STREAM || usage == PIPE_USAGE_STAGING) && size >= BO_CACHE_MIN_B {
        size = size.next_power_of_two();
    }
    let min_one = if size == 0 { 1 } else { size };
    align_up_u64(min_one, 4096)
}

/// Aligns `val` up to power-of-two `align`.
#[inline]
#[must_use]
pub const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

/// Aligns `val` up to power-of-two `align`.
#[inline]
#[must_use]
pub const fn align_up_u32(val: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

/// Constant-buffer selector size rounded to the hardware 256-byte granule and clamped to 64 KiB.
#[inline]
#[must_use]
pub const fn cbuf_size(size_b: u32) -> u32 {
    let aligned = align_up_u32(size_b, 256);
    if aligned == 0 {
        256
    } else if aligned > 65536 {
        65536
    } else {
        aligned
    }
}

/// Returns the backing chunk size in bytes for shader arena slot `index` (`nvk_mem_arena`).
#[inline]
#[must_use]
pub const fn shader_arena_chunk_size(index: usize) -> Option<u64> {
    if index >= SHADER_ARENA_MAX_MEMS {
        return None;
    }
    let min_size = 1u64 << SHADER_ARENA_MIN_SIZE_LOG2;
    if index == 0 {
        Some(min_size)
    } else {
        Some((min_size >> 1) << index)
    }
}

/// Shader upload layout in the shader arena (`nvk_shader_upload`, `nvk_shader.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderUploadLayout {
    /// Shader program header size in bytes (0 for compute).
    pub hdr_size: u32,
    /// Byte offset of the header from the arena allocation base.
    pub hdr_offset: u32,
    /// Byte offset of instructions from the arena allocation base (`0x80`-aligned).
    pub code_offset: u32,
    /// Unaligned total size (`code_offset + code_size`).
    pub total_bytes: u32,
    /// `0x80`-aligned size reserved from the shader VMA heap.
    pub heap_size: u64,
}

/// Computes the header offset, code offset, and aligned arena size for one shader upload.
#[inline]
#[must_use]
pub fn shader_upload_layout(
    cls_eng3d: u16,
    is_compute: bool,
    code_size: u32,
) -> ShaderUploadLayout {
    let hdr_size = if is_compute {
        0
    } else if cls_eng3d >= class::TURING_A {
        TU102_SHADER_HEADER_SIZE
    } else {
        GF100_SHADER_HEADER_SIZE
    };
    let hdr_offset = if cls_eng3d < class::TURING_A && hdr_size > 0 {
        SHADER_CODE_ALIGN - hdr_size
    } else {
        0
    };
    let code_offset = hdr_offset + hdr_size;
    let total_bytes = code_offset + code_size;
    let heap_size = align_up_u64(u64::from(total_bytes), u64::from(SHADER_CODE_ALIGN));
    ShaderUploadLayout {
        hdr_size,
        hdr_offset,
        code_offset,
        total_bytes,
        heap_size,
    }
}

/// Shader local memory (SLM) sizing result (`nvk_slm_area_ensure`, `nvk_device.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlmLayout {
    /// Aligned local memory bytes per warp.
    pub per_warp: u64,
    /// Aligned local memory bytes per TPC.
    pub per_tpc: u64,
    /// Total VRAM allocation size across all TPCs.
    pub total_size: u64,
}

/// Computes SLM allocation sizes from lane/CRS demand and device topology.
#[inline]
#[must_use]
pub fn slm_layout(
    bytes_per_lane: u32,
    crs_per_warp: u32,
    max_warps_per_mp: u8,
    mp_per_tpc: u8,
    tpc_count: u16,
) -> SlmLayout {
    let per_warp = align_up_u64(
        u64::from(bytes_per_lane) * 32 + u64::from(crs_per_warp),
        0x200,
    );
    let per_tpc = align_up_u64(
        per_warp * u64::from(max_warps_per_mp) * u64::from(mp_per_tpc),
        0x8000,
    );
    let total_size = align_up_u64(per_tpc * u64::from(tpc_count), 0x20000);
    SlmLayout {
        per_warp,
        per_tpc,
        total_size,
    }
}

/// Graphics stage index (`0 = VS`, `1 = GS`, `2 = FS`) matching `DRV_CB` and shader slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum GfxStage {
    /// Vertex shader stage.
    Vertex = 0,
    /// Geometry shader stage.
    Geometry = 1,
    /// Fragment shader stage.
    Fragment = 2,
}

impl GfxStage {
    /// Zero-based driver constant buffer index (`0..3`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Vertex => 0,
            Self::Geometry => 1,
            Self::Fragment => 2,
        }
    }

    /// Bind group index for `BIND_GROUP_CONSTANT_BUFFER(group)` (`cl9097.h`).
    #[inline]
    #[must_use]
    pub const fn bind_group(self) -> u32 {
        match self {
            Self::Vertex => 0,
            Self::Geometry => 3,
            Self::Fragment => 4,
        }
    }

    /// Pipeline shader slot for `SET_PIPELINE_SHADER(slot)` (`cl9097.h`).
    #[inline]
    #[must_use]
    pub const fn pipeline_slot(self) -> u32 {
        match self {
            Self::Vertex => 1,
            Self::Geometry => 4,
            Self::Fragment => 5,
        }
    }
}

// ---- Hardware translation tables --------------------------------------------

/// Decoded vertex attribute format for `SET_VERTEX_ATTRIBUTE_A` (`cl9097.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaFormat {
    /// `NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_*`.
    pub widths: u32,
    /// `NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_*`.
    pub num_type: u32,
    /// `NV9097_SET_VERTEX_ATTRIBUTE_A_SWAP_R_AND_B`.
    pub swap_rb: bool,
}

/// Plain-array channel metadata extracted from `util_format_description`.
#[derive(Debug, Clone, Copy)]
pub struct FormatChannelMeta {
    /// `util_format_description::layout`.
    pub layout: util_format_layout,
    /// `util_format_description::is_array`.
    pub is_array: bool,
    /// Channel count (`1..=4`).
    pub nr_channels: u32,
    /// Four-component format swizzle.
    pub swizzle: [u8; 4],
    /// Channel numerical representation (`UTIL_FORMAT_TYPE_*`).
    pub ch_type: util_format_type,
    /// Channel bit width (`8`, `16`, or `32`).
    pub ch_size: u32,
    /// Normalized integer flag.
    pub ch_normalized: bool,
    /// Pure integer flag.
    pub ch_pure_integer: bool,
}

/// Translates a `pipe_format` and its channel metadata into `SET_VERTEX_ATTRIBUTE_A` fields
/// (`nvk_vf_formats`, `nvk_format.c`).
#[must_use]
pub fn va_format(format: pipe_format, meta: &FormatChannelMeta) -> Option<VaFormat> {
    const W_A2B10G10R10: u32 = 0x30;
    const T_SNORM: u32 = 0x1;
    const T_UNORM: u32 = 0x2;
    const T_SINT: u32 = 0x3;
    const T_UINT: u32 = 0x4;
    const T_USCALED: u32 = 0x5;
    const T_SSCALED: u32 = 0x6;
    const T_FLOAT: u32 = 0x7;
    // `NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_*` (`cl9097.h`).
    const W32: [u32; 4] = [0x12, 0x04, 0x02, 0x01];
    const W16: [u32; 4] = [0x1B, 0x0F, 0x05, 0x03];
    const W8: [u32; 4] = [0x1D, 0x18, 0x13, 0x0A];

    let packed: Option<(u32, bool)> = match format {
        PIPE_FORMAT_R10G10B10A2_UNORM => Some((T_UNORM, false)),
        PIPE_FORMAT_R10G10B10A2_SNORM => Some((T_SNORM, false)),
        PIPE_FORMAT_R10G10B10A2_USCALED => Some((T_USCALED, false)),
        PIPE_FORMAT_R10G10B10A2_SSCALED => Some((T_SSCALED, false)),
        PIPE_FORMAT_R10G10B10A2_UINT => Some((T_UINT, false)),
        PIPE_FORMAT_R10G10B10A2_SINT => Some((T_SINT, false)),
        PIPE_FORMAT_B10G10R10A2_UNORM => Some((T_UNORM, true)),
        PIPE_FORMAT_B10G10R10A2_SNORM => Some((T_SNORM, true)),
        PIPE_FORMAT_B10G10R10A2_USCALED => Some((T_USCALED, true)),
        PIPE_FORMAT_B10G10R10A2_SSCALED => Some((T_SSCALED, true)),
        PIPE_FORMAT_B10G10R10A2_UINT => Some((T_UINT, true)),
        PIPE_FORMAT_B10G10R10A2_SINT => Some((T_SINT, true)),
        _ => None,
    };
    if let Some((num_type, swap_rb)) = packed {
        return Some(VaFormat {
            widths: W_A2B10G10R10,
            num_type,
            swap_rb,
        });
    }

    if meta.layout != UTIL_FORMAT_LAYOUT_PLAIN || !meta.is_array {
        return None;
    }
    if meta.nr_channels == 0 || meta.nr_channels > 4 {
        return None;
    }
    for (i, &swz) in meta.swizzle.iter().enumerate() {
        if u32::from(swz) <= PIPE_SWIZZLE_W && usize::from(swz) != i {
            return None;
        }
    }
    let idx = usize_from_u32(meta.nr_channels - 1);
    let widths = match meta.ch_size {
        32 => W32[idx],
        16 => W16[idx],
        8 => W8[idx],
        _ => return None,
    };
    let num_type = match meta.ch_type {
        UTIL_FORMAT_TYPE_FLOAT => T_FLOAT,
        UTIL_FORMAT_TYPE_UNSIGNED => {
            if meta.ch_normalized {
                T_UNORM
            } else if meta.ch_pure_integer {
                T_UINT
            } else {
                T_USCALED
            }
        }
        UTIL_FORMAT_TYPE_SIGNED => {
            if meta.ch_normalized {
                T_SNORM
            } else if meta.ch_pure_integer {
                T_SINT
            } else {
                T_SSCALED
            }
        }
        _ => return None,
    };
    Some(VaFormat {
        widths,
        num_type,
        swap_rb: false,
    })
}

/// `PIPE_BLENDFACTOR_*` -> OGL blend coefficient encoding (`cl9097.h`).
#[inline]
#[must_use]
pub const fn blend_factor(f: u32) -> Option<u32> {
    match f {
        PIPE_BLENDFACTOR_ONE => Some(0x4001),
        PIPE_BLENDFACTOR_SRC_COLOR => Some(0x4300),
        PIPE_BLENDFACTOR_SRC_ALPHA => Some(0x4302),
        PIPE_BLENDFACTOR_DST_ALPHA => Some(0x4304),
        PIPE_BLENDFACTOR_DST_COLOR => Some(0x4306),
        PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE => Some(0x4308),
        PIPE_BLENDFACTOR_CONST_COLOR => Some(0xC001),
        PIPE_BLENDFACTOR_CONST_ALPHA => Some(0xC003),
        PIPE_BLENDFACTOR_ZERO => Some(0x4000),
        PIPE_BLENDFACTOR_INV_SRC_COLOR => Some(0x4301),
        PIPE_BLENDFACTOR_INV_SRC_ALPHA => Some(0x4303),
        PIPE_BLENDFACTOR_INV_DST_ALPHA => Some(0x4305),
        PIPE_BLENDFACTOR_INV_DST_COLOR => Some(0x4307),
        PIPE_BLENDFACTOR_INV_CONST_COLOR => Some(0xC002),
        PIPE_BLENDFACTOR_INV_CONST_ALPHA => Some(0xC004),
        _ => None,
    }
}

/// `PIPE_BLEND_*` -> OGL blend op encoding (`cl9097.h`).
#[inline]
#[must_use]
pub const fn blend_op(op: u32) -> Option<u32> {
    match op {
        PIPE_BLEND_ADD => Some(0x8006),
        PIPE_BLEND_SUBTRACT => Some(0x800A),
        PIPE_BLEND_REVERSE_SUBTRACT => Some(0x800B),
        PIPE_BLEND_MIN => Some(0x8007),
        PIPE_BLEND_MAX => Some(0x8008),
        _ => None,
    }
}

/// `PIPE_STENCIL_OP_*` -> OGL stencil op encoding (`cl9097.h`).
#[inline]
#[must_use]
pub const fn stencil_op(op: u32) -> Option<u32> {
    match op {
        PIPE_STENCIL_OP_KEEP => Some(0x1E00),
        PIPE_STENCIL_OP_ZERO => Some(0x0000),
        PIPE_STENCIL_OP_REPLACE => Some(0x1E01),
        PIPE_STENCIL_OP_INCR => Some(0x1E02),
        PIPE_STENCIL_OP_DECR => Some(0x1E03),
        PIPE_STENCIL_OP_INCR_WRAP => Some(0x8507),
        PIPE_STENCIL_OP_DECR_WRAP => Some(0x8508),
        PIPE_STENCIL_OP_INVERT => Some(0x150A),
        _ => None,
    }
}

/// `mesa_prim` -> `NV9097_BEGIN_OP_*` (`cl9097.h`).
#[inline]
#[must_use]
pub fn prim_op(mode: mesa_prim) -> Option<u32> {
    if mode <= MESA_PRIM_TRIANGLE_STRIP_ADJACENCY {
        Some(u32::from(mode))
    } else {
        None
    }
}

/// `PIPE_POLYGON_MODE_*` (`0 = FILL`, `1 = LINE`, `2 = POINT`) -> `NV9097_SET_*_POLYGON_MODE`.
#[inline]
#[must_use]
pub const fn polygon_mode(mode: u32) -> u32 {
    match mode {
        2 => g3d::POLY_MODE_POINT,
        1 => g3d::POLY_MODE_LINE,
        _ => g3d::POLY_MODE_FILL,
    }
}

/// `nil_gob_type` -> `NVCAB5_SET_*_BLOCK_SIZE_KIND_BPP_*` (`clcab5.h`).
#[inline]
#[must_use]
pub const fn cab5_gob_kind(gob_type: nil_gob_type) -> Option<u32> {
    match gob_type {
        NIL_GOB_TYPE_TURING_COLOR2_D => Some(copy::KIND_BPP_BL_32),
        NIL_GOB_TYPE_BLACKWELL8_BIT => Some(copy::KIND_BPP_BL_8),
        NIL_GOB_TYPE_BLACKWELL16_BIT => Some(copy::KIND_BPP_BL_16),
        NIL_GOB_TYPE_BLACKWELL_Z24 => Some(copy::KIND_BPP_BL_24),
        _ => None,
    }
}

/// `nil_sample_layout` -> `NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_*` (`cl9097.h`).
#[inline]
#[must_use]
pub const fn anti_alias_mode(layout: nil_sample_layout) -> Option<u32> {
    match layout {
        NIL_SAMPLE_LAYOUT_1X1 => Some(0x0),
        NIL_SAMPLE_LAYOUT_2X1 => Some(0x1),
        NIL_SAMPLE_LAYOUT_2X1_D3D => Some(0x5),
        NIL_SAMPLE_LAYOUT_2X2 => Some(0x2),
        NIL_SAMPLE_LAYOUT_4X2 => Some(0x3),
        NIL_SAMPLE_LAYOUT_4X2_D3D => Some(0x4),
        NIL_SAMPLE_LAYOUT_4X4 => Some(0x6),
        _ => None,
    }
}

/// Standard MSAA sample positions in 1/16 pixel units packed into the 4 dwords of
/// `NVB197_SET_ANTI_ALIAS_SAMPLE_POSITIONS(0..3)` (`vk_standard_sample_locations.c` / NVK).
#[must_use]
pub fn standard_sample_positions_words(samples: u32) -> Option<[u32; 4]> {
    const STD_1: &[[u8; 2]] = &[[8, 8]];
    const STD_2: &[[u8; 2]] = &[[12, 12], [4, 4]];
    const STD_4: &[[u8; 2]] = &[[6, 2], [14, 6], [2, 10], [10, 14]];
    const STD_8: &[[u8; 2]] = &[
        [9, 5],
        [7, 11],
        [13, 9],
        [5, 3],
        [3, 13],
        [1, 7],
        [11, 15],
        [15, 1],
    ];
    let table = match samples {
        1 => STD_1,
        2 => STD_2,
        4 => STD_4,
        8 => STD_8,
        _ => return None,
    };
    let s = usize_from_u32(samples);
    let mut loc = [[0u8; 2]; 16];
    for (n, dst) in loc.iter_mut().enumerate() {
        *dst = table[n % s];
    }
    let mut words = [0u32; 4];
    for (i, w) in words.iter_mut().enumerate() {
        let b = i * 4;
        *w = bitpack_u32(u32::from(loc[b][0]), 0, 3)
            | bitpack_u32(u32::from(loc[b][1]), 4, 7)
            | bitpack_u32(u32::from(loc[b + 1][0]), 8, 11)
            | bitpack_u32(u32::from(loc[b + 1][1]), 12, 15)
            | bitpack_u32(u32::from(loc[b + 2][0]), 16, 19)
            | bitpack_u32(u32::from(loc[b + 2][1]), 20, 23)
            | bitpack_u32(u32::from(loc[b + 3][0]), 24, 27)
            | bitpack_u32(u32::from(loc[b + 3][1]), 28, 31);
    }
    Some(words)
}

/// Gallium `pipe_texture_target` -> `nil_image_dim` (`nvrm_resource.c`).
#[inline]
#[must_use]
pub const fn image_dim_for_target(target: pipe_texture_target) -> nil_image_dim {
    match target {
        PIPE_TEXTURE_1D | PIPE_TEXTURE_1D_ARRAY => NIL_IMAGE_DIM_1D,
        PIPE_TEXTURE_3D => NIL_IMAGE_DIM_3D,
        _ => NIL_IMAGE_DIM_2D,
    }
}

/// Returns true if a texture format is rejected for textures (96-bit RGB32 formats have no NIL
/// texture/render support; only vertex buffers allow them).
#[inline]
#[must_use]
pub const fn is_rejected_96bit_texture_format(format: pipe_format) -> bool {
    matches!(
        format,
        PIPE_FORMAT_R32G32B32_FLOAT | PIPE_FORMAT_R32G32B32_SINT | PIPE_FORMAT_R32G32B32_UINT
    )
}

/// `PIPE_TEX_WRAP_*` -> `NV9097_TEXSAMP0_ADDRESS_*` (`cl9097tex.h`).
#[inline]
#[must_use]
pub const fn tex_wrap(wrap: u32) -> Option<u32> {
    match wrap {
        PIPE_TEX_WRAP_REPEAT => Some(tex::WRAP_REPEAT),
        PIPE_TEX_WRAP_MIRROR_REPEAT => Some(tex::WRAP_MIRROR),
        PIPE_TEX_WRAP_CLAMP_TO_EDGE => Some(tex::WRAP_CLAMP_TO_EDGE),
        PIPE_TEX_WRAP_CLAMP_TO_BORDER => Some(tex::WRAP_BORDER),
        PIPE_TEX_WRAP_CLAMP => Some(tex::WRAP_CLAMP_OGL),
        PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE => Some(tex::WRAP_MIRROR_ONCE_CLAMP_TO_EDGE),
        PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER => Some(tex::WRAP_MIRROR_ONCE_BORDER),
        PIPE_TEX_WRAP_MIRROR_CLAMP => Some(tex::WRAP_MIRROR_ONCE_CLAMP_OGL),
        _ => None,
    }
}

/// Exact float-to-unorm8 conversion matching Mesa `_mesa_float_to_unorm(x, 8)` (round ties to even).
#[inline]
#[must_use]
pub fn float_to_unorm8(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    if x >= 1.0 {
        return 255;
    }
    let scaled = (x * 255.0).round_ties_even();
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "x is in (0.0, 1.0), so scaled is in [0.0, 255.0]"
    )]
    let out = scaled as u8;
    out
}

/// Linear float to 8-bit sRGB conversion matching Mesa `util_format_linear_float_to_srgb_8unorm`.
#[inline]
#[must_use]
pub fn linear_float_to_srgb_8unorm(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    if x >= 1.0 {
        return 255;
    }
    let srgb = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    float_to_unorm8(srgb)
}

/// Pure input parameters for packing a 32-byte NVIDIA Texture Sampler Control (TSC) descriptor.
#[derive(Debug, Clone, Copy)]
pub struct SamplerDesc {
    /// Wrap mode along S (`PIPE_TEX_WRAP_*`).
    pub wrap_s: u32,
    /// Wrap mode along T (`PIPE_TEX_WRAP_*`).
    pub wrap_t: u32,
    /// Wrap mode along R (`PIPE_TEX_WRAP_*`).
    pub wrap_r: u32,
    /// Minification filter (`PIPE_TEX_FILTER_*`).
    pub min_img_filter: u32,
    /// Magnification filter (`PIPE_TEX_FILTER_*`).
    pub mag_img_filter: u32,
    /// Mipmap filter (`PIPE_TEX_MIPFILTER_*`).
    pub min_mip_filter: u32,
    /// Depth compare mode (`PIPE_TEX_COMPARE_*`).
    pub compare_mode: u32,
    /// Depth compare function (`PIPE_FUNC_*`).
    pub compare_func: u32,
    /// Maximum anisotropy (`0..=16`).
    pub max_anisotropy: u32,
    /// Seamless cubemap filtering enabled.
    pub seamless_cube_map: bool,
    /// Reduction mode (`PIPE_TEX_REDUCTION_*`).
    pub reduction_mode: u32,
    /// Force unnormalized texture coordinates.
    pub unnormalized_coords: bool,
    /// Mipmap LOD bias.
    pub lod_bias: f32,
    /// Minimum LOD clamp.
    pub min_lod: f32,
    /// Maximum LOD clamp.
    pub max_lod: f32,
    /// Swizzled border color as floats.
    pub border_color_f: [f32; 4],
    /// Swizzled border color raw 32-bit words.
    pub border_color_u: [u32; 4],
}

/// Packed TSC plus its three sRGB-alpha-channel border variants (`nvrm_create_sampler_state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedSampler {
    /// Base 8-dword TSC descriptor.
    pub tsc: [u32; 8],
    /// Per-channel variants for sRGB views whose swizzle reads alpha into R/G/B.
    pub tsc_srgb_alpha: [[u32; 8]; 3],
}

/// Packs an NVIDIA TSC descriptor from Gallium sampler parameters (`nvk_sampler_get_header`).
#[must_use]
pub fn pack_tsc(cls_eng3d: u16, s: &SamplerDesc) -> Option<[u32; 8]> {
    let mut out = [0u32; 8];
    let wrap_u = tex_wrap(s.wrap_s)?;
    let wrap_v = tex_wrap(s.wrap_t)?;
    let wrap_p = tex_wrap(s.wrap_r)?;
    out[0] |= bitpack_u32(wrap_u, 0, 2);
    out[0] |= bitpack_u32(wrap_v, 3, 5);
    out[0] |= bitpack_u32(wrap_p, 6, 8);
    if s.compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE {
        out[0] |= bitpack_u32(1, 9, 9);
        out[0] |= bitpack_u32(s.compare_func, 10, 12);
    }
    // S_R_G_B_CONVERSION = 1, FONT_FILTER_WIDTH = SIZE_2 (1), FONT_FILTER_HEIGHT = SIZE_2 (1)
    out[0] |= bitpack_u32(1, 13, 13);
    out[0] |= bitpack_u32(1, 14, 16);
    out[0] |= bitpack_u32(1, 17, 19);

    let aniso = s.max_anisotropy > 1;
    if aniso {
        let a = if s.max_anisotropy >= 16 {
            7
        } else if s.max_anisotropy >= 12 {
            6
        } else {
            s.max_anisotropy >> 1
        };
        out[0] |= bitpack_u32(a, 20, 22);
    }

    let mag = if s.mag_img_filter == PIPE_TEX_FILTER_LINEAR {
        tex::MAG_LINEAR
    } else {
        tex::MAG_POINT
    };
    out[1] |= bitpack_u32(mag, 0, 2);

    let min = if s.min_img_filter == PIPE_TEX_FILTER_LINEAR {
        if aniso {
            3 // MIN_ANISO
        } else {
            tex::MIN_LINEAR
        }
    } else {
        tex::MIN_POINT
    };
    out[1] |= bitpack_u32(min, 4, 5);

    let mip = match s.min_mip_filter {
        PIPE_TEX_MIPFILTER_NEAREST => tex::MIP_POINT,
        PIPE_TEX_MIPFILTER_LINEAR => tex::MIP_LINEAR,
        _ => tex::MIP_NONE,
    };
    out[1] |= bitpack_u32(mip, 6, 7);

    if s.seamless_cube_map {
        out[1] |= bitpack_u32(tex::CUBEMAP_AUTO_SPAN_SEAM, 8, 9);
    }

    if cls_eng3d >= class::MAXWELL_B {
        let red = match s.reduction_mode {
            PIPE_TEX_REDUCTION_MIN => 1,
            PIPE_TEX_REDUCTION_MAX => 2,
            _ => 0,
        };
        out[1] |= bitpack_u32(red, 10, 11);
    }

    out[1] |= bitpack_sfixed_clamp(s.lod_bias, 12, 24, 8);
    if s.unnormalized_coords {
        out[1] |= bitpack_u32(tex::FLOAT_COORD_FORCE_UNNORMALIZED, 25, 25);
    }
    let trilin = if s.max_anisotropy >= 12 {
        0
    } else if s.max_anisotropy >= 4 {
        6
    } else if s.max_anisotropy >= 2 {
        4
    } else {
        0
    };
    out[1] |= bitpack_u32(trilin, 26, 30);

    out[2] |= bitpack_ufixed_clamp(s.min_lod, 0, 11, 8);
    out[2] |= bitpack_ufixed_clamp(s.max_lod, 12, 23, 8);
    out[2] |= bitpack_u32(
        u32::from(linear_float_to_srgb_8unorm(s.border_color_f[0])),
        24,
        31,
    );
    out[3] |= bitpack_u32(
        u32::from(linear_float_to_srgb_8unorm(s.border_color_f[1])),
        12,
        19,
    );
    out[3] |= bitpack_u32(
        u32::from(linear_float_to_srgb_8unorm(s.border_color_f[2])),
        20,
        27,
    );
    out[4] = s.border_color_u[0];
    out[5] = s.border_color_u[1];
    out[6] = s.border_color_u[2];
    out[7] = s.border_color_u[3];
    Some(out)
}

/// Packs a TSC together with its per-channel sRGB-alpha border color variants.
#[must_use]
pub fn pack_sampler(cls_eng3d: u16, s: &SamplerDesc) -> Option<PackedSampler> {
    let tsc = pack_tsc(cls_eng3d, s)?;
    let mut tsc_srgb_alpha = [tsc; 3];
    for c in 0..3 {
        let raw = u32::from(float_to_unorm8(s.border_color_f[c]));
        match c {
            0 => {
                tsc_srgb_alpha[0][2] &= !bitmask_u32(24, 31);
                tsc_srgb_alpha[0][2] |= bitpack_u32(raw, 24, 31);
            }
            1 => {
                tsc_srgb_alpha[1][3] &= !bitmask_u32(12, 19);
                tsc_srgb_alpha[1][3] |= bitpack_u32(raw, 12, 19);
            }
            _ => {
                tsc_srgb_alpha[2][3] &= !bitmask_u32(20, 27);
                tsc_srgb_alpha[2][3] |= bitpack_u32(raw, 20, 27);
            }
        }
    }
    Some(PackedSampler {
        tsc,
        tsc_srgb_alpha,
    })
}

/// Selects the TSC words for a sampler paired with a view (handling sRGB views whose swizzle
/// sources alpha into R/G/B).
#[must_use]
pub fn tsc_for_view(samp: &PackedSampler, is_srgb: bool, swizzle_rgb: [u8; 3]) -> [u32; 8] {
    let mut out = samp.tsc;
    if !is_srgb {
        return out;
    }
    for (c, &swz) in swizzle_rgb.iter().enumerate() {
        if u32::from(swz) != PIPE_SWIZZLE_W {
            continue;
        }
        match c {
            0 => out[2] = samp.tsc_srgb_alpha[0][2],
            1 => {
                let m = bitmask_u32(12, 19);
                out[3] = (out[3] & !m) | (samp.tsc_srgb_alpha[1][3] & m);
            }
            _ => {
                let m = bitmask_u32(20, 27);
                out[3] = (out[3] & !m) | (samp.tsc_srgb_alpha[2][3] & m);
            }
        }
    }
    out
}

/// Default nearest clamp-to-edge sampler used for storage images and sampler-less fetches.
#[must_use]
pub fn default_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        wrap_s: PIPE_TEX_WRAP_CLAMP_TO_EDGE,
        wrap_t: PIPE_TEX_WRAP_CLAMP_TO_EDGE,
        wrap_r: PIPE_TEX_WRAP_CLAMP_TO_EDGE,
        min_img_filter: PIPE_TEX_FILTER_NEAREST,
        mag_img_filter: PIPE_TEX_FILTER_NEAREST,
        min_mip_filter: PIPE_TEX_MIPFILTER_NONE,
        compare_mode: PIPE_TEX_COMPARE_NONE,
        compare_func: 0,
        max_anisotropy: 0,
        seamless_cube_map: false,
        reduction_mode: PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE,
        unnormalized_coords: false,
        lod_bias: 0.0,
        min_lod: 0.0,
        max_lod: 0.0,
        border_color_f: [0.0; 4],
        border_color_u: [0; 4],
    }
}

// ---- Per-batch TIC/TSC deduplicating slot table -----------------------------

#[derive(Debug, Clone, Copy, Default)]
struct TexSlotEntry {
    words: [u32; 16],
    slot: u32,
    generation: u32,
}

/// Per-batch deduplicating allocator for paired `(TIC, TSC)` entries in the texture pools.
///
/// Mirrors `nvrm_tex_slot` / `nvrm_tex_pool_write` in `nvrm_texture.c`: FNV-1a open-addressed
/// hash table cleared by generation bump whenever the batch ring rotates.
#[derive(Debug)]
pub struct TexSlotTable {
    entries: Vec<TexSlotEntry>,
    shadow: Vec<[u32; 16]>,
    generation: u32,
    next: u32,
    written: u32,
}

impl Default for TexSlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TexSlotTable {
    /// Creates an empty slot table sized for [`TEX_POOL_SLOTS`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: vec![TexSlotEntry::default(); TEX_SLOT_HASH],
            shadow: vec![[0u32; 16]; usize_from_u32(TEX_POOL_SLOTS)],
            generation: 1,
            next: 0,
            written: 0,
        }
    }

    /// Resets allocation cursors on batch ring rotation.
    #[inline]
    pub fn reset_batch(&mut self) {
        self.next = 0;
        self.written = 0;
    }

    /// Number of allocated slots in the active batch.
    #[inline]
    #[must_use]
    pub const fn allocated(&self) -> u32 {
        self.next
    }

    /// Number of slots already flushed to GPU pools via I2M.
    #[inline]
    #[must_use]
    pub const fn written(&self) -> u32 {
        self.written
    }

    /// Returns `(slot, newly_allocated)` for `(tic, tsc)`.
    ///
    /// # Panics
    ///
    /// Panics if more than [`TEX_POOL_SLOTS`] unique entries are interned in a single batch
    /// without calling [`Self::reset_batch`].
    pub fn intern(&mut self, tic: &[u32; 8], tsc: &[u32; 8]) -> (u32, bool) {
        if self.next == 0 {
            self.generation = self.generation.wrapping_add(1);
            if self.generation == 0 {
                for e in &mut self.entries {
                    e.generation = 0;
                }
                self.generation = 1;
            }
        }
        let mut words = [0u32; 16];
        words[..8].copy_from_slice(tic);
        words[8..].copy_from_slice(tsc);

        let mut h = 2_166_136_261u32;
        for &w in &words {
            h = (h ^ w).wrapping_mul(16_777_619);
        }
        let mask = TEX_SLOT_HASH - 1;
        let mut free_idx: Option<usize> = None;
        for probe in 0..32u32 {
            let idx = usize_from_u32(h.wrapping_add(probe)) & mask;
            let e = &self.entries[idx];
            if e.generation != self.generation {
                free_idx = Some(idx);
                break;
            }
            if e.words == words {
                return (e.slot, false);
            }
        }
        let slot = self.next;
        assert!(slot < TEX_POOL_SLOTS, "texture pool exhausted");
        self.next += 1;
        self.shadow[usize_from_u32(slot)] = words;
        if let Some(idx) = free_idx {
            self.entries[idx] = TexSlotEntry {
                words,
                slot,
                generation: self.generation,
            };
        }
        (slot, true)
    }

    /// Returns the newly allocated slots `(first_slot, slice)` and advances `written`.
    pub fn take_unwritten(&mut self) -> (u32, &[[u32; 16]]) {
        let first = self.written;
        let end = self.next;
        self.written = end;
        (
            first,
            &self.shadow[usize_from_u32(first)..usize_from_u32(end)],
        )
    }
}

/// Push-buffer dword requirement for flushing `slots` new TIC/TSC entries via I2M.
#[inline]
#[must_use]
pub const fn tex_pool_write_dw(slots: u32) -> u32 {
    if slots == 0 { 0 } else { 2 * (8 + 8 * slots) }
}

// ---- Driver constant-buffer diffing -----------------------------------------

/// Maximum push-buffer dwords needed by `emit_drv_cb_load` for `size_b` bytes.
#[inline]
#[must_use]
pub const fn drv_cb_load_dw(size_b: u32) -> u32 {
    if size_b == 0 {
        0
    } else {
        let dws = size_b / 4;
        let max_chunk = PUSH_MAX_COUNT - 1;
        4 + 2 + dws * 2 + 2 * (dws / max_chunk + 1)
    }
}

/// A contiguous run of modified dwords in the driver constant buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbDiffRun {
    /// Starting dword offset relative to the loaded buffer base.
    pub dword_offset: u32,
    /// Number of consecutive dwords to upload.
    pub dword_len: u32,
}

/// Computes changed dword runs between `new_words` and `shadow[..valid_dwords]`, merging gaps
/// shorter than 3 unchanged dwords (`nvrm_drv_cb_load`), updates `shadow`, and advances
/// `valid_dwords`.
pub fn drv_cb_diff_runs(
    shadow: &mut [u32],
    valid_dwords: &mut u32,
    new_words: &[u32],
    out_runs: &mut Vec<CbDiffRun>,
) {
    out_runs.clear();
    let n = const_u32_from_usize(new_words.len());
    let known = usize_from_u32((*valid_dwords).min(n));
    let total = new_words.len();
    let mut i = 0usize;
    while i < total {
        if i < known && shadow[i] == new_words[i] {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        let mut same = 0u32;
        let mut j = i + 1;
        while j < total {
            if j < known && shadow[j] == new_words[j] {
                same += 1;
                if same >= 3 {
                    break;
                }
            } else {
                same = 0;
                end = j + 1;
            }
            j += 1;
        }
        shadow[i..end].copy_from_slice(&new_words[i..end]);
        out_runs.push(CbDiffRun {
            dword_offset: const_u32_from_usize(i),
            dword_len: const_u32_from_usize(end - i),
        });
        i = end;
    }
    if n > *valid_dwords {
        *valid_dwords = n;
    }
}

// ---- Submission sequence-to-token ring --------------------------------------

/// Maps recent `flush_seq` values to their RM submission tokens (`NVRM_SEQ_RING`).
#[derive(Debug, Clone)]
pub struct SeqTokenRing {
    entries: [(u64, u64); SEQ_RING],
}

impl Default for SeqTokenRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SeqTokenRing {
    /// Creates an empty sequence-to-token ring.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: [(0, 0); SEQ_RING],
        }
    }

    /// Records the RM submission `token` for `flush_seq`.
    #[inline]
    pub fn record(&mut self, flush_seq: u64, token: u64) {
        const RING_U64: u64 = 64;
        let idx = usize::try_from(flush_seq % RING_U64).unwrap_or(0);
        self.entries[idx] = (flush_seq, token);
    }

    /// Returns the token for `seq`, clamping evicted sequences to the oldest live slot
    /// (matching `nvrm_seq_token` in `nvrm_context.c`).
    #[inline]
    #[must_use]
    pub fn lookup(&self, current_flush_seq: u64, mut seq: u64) -> u64 {
        const RING_U64: u64 = 64;
        debug_assert!(seq < current_flush_seq);
        if seq + RING_U64 < current_flush_seq {
            seq = current_flush_seq - RING_U64;
        }
        let idx = usize::try_from(seq % RING_U64).unwrap_or(0);
        debug_assert_eq!(self.entries[idx].0, seq);
        self.entries[idx].1
    }
}

// ---- Descriptor table layout (SSBOs, UBOs, gl_NumWorkGroups) ----------------

/// 1024-byte driver descriptor table laid out identically to `nvrm_priv.h` `NVRM_DESC_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescTable {
    words: [u32; DESC_SIZE / 4],
}

impl Default for DescTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DescTable {
    /// Creates a zero-initialized descriptor table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: [0; DESC_SIZE / 4],
        }
    }

    /// Writes SSBO descriptor `index` (`0..MAX_SSBOS`).
    #[inline]
    pub fn set_ssbo(&mut self, index: usize, addr: u64, size: u32) {
        debug_assert!(index < MAX_SSBOS);
        let base = usize_from_u32(DESC_SSBO_OFFSET) / 4 + index * 4;
        self.words[base] = nv_rm_core::conv::low_u32(addr);
        self.words[base + 1] = nv_rm_core::conv::high_u32(addr);
        self.words[base + 2] = size;
        self.words[base + 3] = 0;
    }

    /// Writes UBO descriptor `index` (`0..MAX_UBOS`).
    #[inline]
    pub fn set_ubo(&mut self, index: usize, addr: u64, size: u32) {
        debug_assert!(index < MAX_UBOS);
        let base = usize_from_u32(DESC_UBO_OFFSET) / 4 + index * 4;
        self.words[base] = nv_rm_core::conv::low_u32(addr);
        self.words[base + 1] = nv_rm_core::conv::high_u32(addr);
        self.words[base + 2] = size;
        self.words[base + 3] = 0;
    }

    /// Writes `gl_NumWorkGroups` (`x, y, z`) for compute shaders.
    #[inline]
    pub fn set_num_workgroups(&mut self, grid: [u32; 3]) {
        let base = usize_from_u32(DESC_NUM_WG_OFFSET) / 4;
        self.words[base] = grid[0];
        self.words[base + 1] = grid[1];
        self.words[base + 2] = grid[2];
    }

    /// Returns the raw 256-dword table for upload.
    #[inline]
    #[must_use]
    pub const fn as_words(&self) -> &[u32; DESC_SIZE / 4] {
        &self.words
    }
}

// ---- Shader cache value v1 codec & Android code_cache path ------------------

/// `disk_cache` driver flags (`nvrm_shader_cache_driver_flags`, `nvrm_shader_cache.c`).
#[inline]
#[must_use]
pub fn shader_cache_driver_flags(
    cls_eng3d: u16,
    sm: u8,
    max_warps_per_mp: u8,
    nak_flags: u16,
) -> u64 {
    u64::from(cls_eng3d)
        | (u64::from(sm) << 16)
        | (u64::from(max_warps_per_mp) << 24)
        | (u64::from(nak_flags) << 48)
}

/// Computes the candidate Android application `code_cache` directory from `TMPDIR`, returning
/// `None` if `TMPDIR` is unset, relative, or directly under `/`.
#[must_use]
pub fn android_code_cache_dir(tmpdir: &str) -> Option<String> {
    let bytes = tmpdir.as_bytes();
    if bytes.first() != Some(&b'/') {
        return None;
    }
    let mut len = bytes.len();
    while len > 1 && bytes[len - 1] == b'/' {
        len -= 1;
    }
    while len > 0 && bytes[len - 1] != b'/' {
        len -= 1;
    }
    while len > 1 && bytes[len - 1] == b'/' {
        len -= 1;
    }
    if len <= 1 {
        return None;
    }
    let parent = &tmpdir[..len];
    Some(format!("{parent}/code_cache"))
}

/// Serialized shader binary payload stored in Mesa's `disk_cache` (v1 layout).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderCacheBlob {
    /// Raw bytes of `nak_shader_info`.
    pub info_bytes: Vec<u8>,
    /// Compiled SASS machine code bytes.
    pub code: Vec<u8>,
    /// Number of texture units read by the shader.
    pub tex_units: u32,
    /// Number of shader image units accessed by the shader.
    pub image_units: u32,
    /// Bitmask of hardware constant buffer slots read by `load_ubo`.
    pub cbuf_mask: u32,
    /// Whether the shader accesses the descriptor table cbuf.
    pub uses_desc: bool,
}

impl ShaderCacheBlob {
    /// Encodes the v1 shader cache value matching `nvrm_shader_bin_write`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let cap = 4 + self.info_bytes.len() + 4 + self.code.len() + 4 + 4 + 4 + 1;
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&SHADER_CACHE_VALUE_VERSION.to_ne_bytes());
        out.extend_from_slice(&self.info_bytes);
        out.extend_from_slice(&const_u32_from_usize(self.code.len()).to_ne_bytes());
        out.extend_from_slice(&self.code);
        out.extend_from_slice(&self.tex_units.to_ne_bytes());
        out.extend_from_slice(&self.image_units.to_ne_bytes());
        out.extend_from_slice(&self.cbuf_mask.to_ne_bytes());
        out.push(u8::from(self.uses_desc));
        out
    }

    /// Strictly decodes a v1 shader cache value (`nvrm_shader_bin_read`), rejecting version
    /// mismatches, truncation, trailing bytes, or empty code.
    #[must_use]
    pub fn decode(data: &[u8], expected_info_len: usize) -> Option<Self> {
        let mut cursor = data;
        let read_u32 = |buf: &mut &[u8]| -> Option<u32> {
            let (head, tail) = buf.split_at_checked(4)?;
            *buf = tail;
            Some(u32::from_ne_bytes(head.try_into().ok()?))
        };
        let version = read_u32(&mut cursor)?;
        if version != SHADER_CACHE_VALUE_VERSION {
            return None;
        }
        let (info_slice, rest) = cursor.split_at_checked(expected_info_len)?;
        cursor = rest;
        let code_size = read_u32(&mut cursor)?;
        if code_size == 0 {
            return None;
        }
        let (code_slice, rest) = cursor.split_at_checked(usize_from_u32(code_size))?;
        cursor = rest;
        let tex_units = read_u32(&mut cursor)?;
        let image_units = read_u32(&mut cursor)?;
        let cbuf_mask = read_u32(&mut cursor)?;
        let (&uses_desc_byte, rest) = cursor.split_first()?;
        if !rest.is_empty() || uses_desc_byte > 1 {
            return None;
        }
        Some(Self {
            info_bytes: info_slice.to_vec(),
            code: code_slice.to_vec(),
            tex_units,
            image_units,
            cbuf_mask,
            uses_desc: uses_desc_byte != 0,
        })
    }
}

// ---- Copy-engine geometry & remap math --------------------------------------

/// Copy-engine component remap configuration for `NV90B5_SET_REMAP_COMPONENTS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRemap {
    /// Bytes per remapped component (`1..=4`).
    pub comp_size: u8,
    /// Number of source components (`1..=4`).
    pub src_comps: u8,
    /// Number of destination components (`1..=4`).
    pub dst_comps: u8,
    /// Source selector for destination X component.
    pub dst_x: u8,
    /// Source selector for destination Y component.
    pub dst_y: u8,
    /// Source selector for destination Z component.
    pub dst_z: u8,
    /// Source selector for destination W component.
    pub dst_w: u8,
}

impl CopyRemap {
    /// Identity remap for `bpp` bytes per element (`nvrm_copy_remap_format`, `nvrm_copy.c`).
    #[must_use]
    pub fn for_format_bpp(src_bpp: u32, dst_bpp: u32, format_bpp: u32) -> Option<Self> {
        let comp_size = if format_bpp.is_multiple_of(3) {
            format_bpp / 3
        } else {
            format_bpp.min(4)
        };
        if comp_size == 0 || !comp_size.is_power_of_two() || comp_size > 4 {
            return None;
        }
        if !src_bpp.is_multiple_of(comp_size) || !dst_bpp.is_multiple_of(comp_size) {
            return None;
        }
        let src_comps = src_bpp / comp_size;
        let dst_comps = dst_bpp / comp_size;
        if src_comps == 0 || src_comps > 4 || dst_comps == 0 || dst_comps > 4 {
            return None;
        }
        Some(Self {
            comp_size: u8::try_from(comp_size).ok()?,
            src_comps: u8::try_from(src_comps).ok()?,
            dst_comps: u8::try_from(dst_comps).ok()?,
            dst_x: u8::try_from(copy::REMAP_SRC_X).ok()?,
            dst_y: u8::try_from(copy::REMAP_SRC_Y).ok()?,
            dst_z: u8::try_from(copy::REMAP_SRC_Z).ok()?,
            dst_w: u8::try_from(copy::REMAP_SRC_W).ok()?,
        })
    }

    /// Encodes `NV90B5_SET_REMAP_COMPONENTS` (`cl90b5.h`).
    #[inline]
    #[must_use]
    pub fn encode(self) -> u32 {
        bitpack_u32(u32::from(self.dst_x), 0, 2)
            | bitpack_u32(u32::from(self.dst_y), 4, 6)
            | bitpack_u32(u32::from(self.dst_z), 8, 10)
            | bitpack_u32(u32::from(self.dst_w), 12, 14)
            | bitpack_u32(u32::from(self.comp_size - 1), 16, 17)
            | bitpack_u32(u32::from(self.src_comps - 1), 20, 21)
            | bitpack_u32(u32::from(self.dst_comps - 1), 24, 25)
    }
}

/// Push-buffer dwords needed for `emit_copy_buffer(size_b)`.
#[inline]
#[must_use]
pub fn copy_buffer_dw(size_b: u64) -> u32 {
    if size_b == 0 {
        return 0;
    }
    let chunk = 1u64 << 17;
    let chunks = size_b.div_ceil(chunk);
    u32::try_from(chunks.saturating_mul(10)).unwrap_or(u32::MAX)
}

/// Computes `(dst_stride_b, dst_size_b)` for a 2D linear texture (`nvrm_resource.c`).
#[inline]
#[must_use]
pub fn linear_2d_layout(width: u32, height: u32, bpp: u32) -> (u32, u64) {
    let stride = align_up_u32(width * bpp, 256);
    let size = u64::from(stride) * u64::from(height);
    (stride, size)
}

#[cfg(test)]
mod tests {
    use nvrm_sys::PIPE_USAGE_DEFAULT;

    use super::*;

    #[test]
    fn buffer_domain_policy_matches_full_and_small_bar() {
        assert_eq!(
            buffer_domain(true, PIPE_USAGE_DEFAULT, 0, 0),
            Domain::VramMapped
        );
        assert_eq!(buffer_domain(true, PIPE_USAGE_STAGING, 0, 0), Domain::Gart);
        assert_eq!(
            buffer_domain(true, PIPE_USAGE_DEFAULT, PIPE_BIND_SHARED, 0),
            Domain::Gart
        );
        assert_eq!(buffer_domain(false, PIPE_USAGE_DEFAULT, 0, 0), Domain::Vram);
        assert_eq!(buffer_domain(false, PIPE_USAGE_STREAM, 0, 0), Domain::Gart);
        assert_eq!(
            buffer_domain(
                false,
                PIPE_USAGE_DEFAULT,
                0,
                PIPE_RESOURCE_FLAG_MAP_PERSISTENT
            ),
            Domain::Gart
        );
    }

    #[test]
    fn shader_arena_chunk_sizes_follow_nvk_progression() {
        assert_eq!(shader_arena_chunk_size(0), Some(64 * 1024));
        assert_eq!(shader_arena_chunk_size(1), Some(64 * 1024));
        assert_eq!(shader_arena_chunk_size(2), Some(128 * 1024));
        assert_eq!(shader_arena_chunk_size(3), Some(256 * 1024));
        assert_eq!(shader_arena_chunk_size(SHADER_ARENA_MAX_MEMS), None);
    }

    #[test]
    fn shader_upload_layout_pre_and_post_turing() {
        let volta = shader_upload_layout(class::VOLTA_A, false, 64);
        assert_eq!(volta.hdr_size, 80);
        assert_eq!(volta.hdr_offset, 48);
        assert_eq!(volta.code_offset, 128);
        assert_eq!(volta.heap_size, 256);

        let turing = shader_upload_layout(class::TURING_A, false, 64);
        assert_eq!(turing.hdr_size, 128);
        assert_eq!(turing.hdr_offset, 0);
        assert_eq!(turing.code_offset, 128);
        assert_eq!(turing.heap_size, 256);

        let compute = shader_upload_layout(class::BLACKWELL_A, true, 128);
        assert_eq!(compute.hdr_size, 0);
        assert_eq!(compute.code_offset, 0);
        assert_eq!(compute.heap_size, 128);
    }

    #[test]
    fn tex_slot_table_dedups_and_rotates() {
        let mut tab = TexSlotTable::new();
        let header_a = [1, 2, 3, 4, 5, 6, 7, 8];
        let sampler_a = [9, 10, 11, 12, 13, 14, 15, 16];
        let header_b = [1, 2, 3, 4, 5, 6, 7, 99];

        assert_eq!(tab.intern(&header_a, &sampler_a), (0, true));
        assert_eq!(tab.intern(&header_a, &sampler_a), (0, false));
        assert_eq!(tab.intern(&header_b, &sampler_a), (1, true));
        let (first, slice) = tab.take_unwritten();
        assert_eq!(first, 0);
        assert_eq!(slice.len(), 2);
        assert_eq!(tab.take_unwritten().1.len(), 0);

        tab.reset_batch();
        assert_eq!(tab.intern(&header_b, &sampler_a), (0, true));
    }

    #[test]
    fn drv_cb_diff_runs_merges_small_gaps_and_splits_large() {
        let mut shadow = [0u32; 8];
        let mut valid = 0u32;
        let mut runs = Vec::new();

        drv_cb_diff_runs(&mut shadow, &mut valid, &[1, 2, 3, 4, 5], &mut runs);
        assert_eq!(valid, 5);
        assert_eq!(
            runs,
            vec![CbDiffRun {
                dword_offset: 0,
                dword_len: 5
            }]
        );

        drv_cb_diff_runs(&mut shadow, &mut valid, &[1, 9, 3, 4, 8], &mut runs);
        assert_eq!(
            runs,
            vec![CbDiffRun {
                dword_offset: 1,
                dword_len: 4
            }]
        );

        drv_cb_diff_runs(&mut shadow, &mut valid, &[7, 9, 3, 4, 6], &mut runs);
        assert_eq!(
            runs,
            vec![
                CbDiffRun {
                    dword_offset: 0,
                    dword_len: 1
                },
                CbDiffRun {
                    dword_offset: 4,
                    dword_len: 1
                },
            ]
        );

        drv_cb_diff_runs(&mut shadow, &mut valid, &[7, 9, 3, 4, 6], &mut runs);
        assert_eq!(runs, Vec::new());
    }

    #[test]
    fn shader_cache_blob_roundtrip_and_rejects_malformed() {
        let blob = ShaderCacheBlob {
            info_bytes: vec![0xAA; 48],
            code: vec![0x11, 0x22, 0x33, 0x44],
            tex_units: 3,
            image_units: 1,
            cbuf_mask: 0x5,
            uses_desc: true,
        };
        let encoded = blob.encode();
        assert_eq!(ShaderCacheBlob::decode(&encoded, 48), Some(blob.clone()));

        let mut bad_ver = encoded.clone();
        bad_ver[0] = 2;
        assert_eq!(ShaderCacheBlob::decode(&bad_ver, 48), None);

        assert_eq!(
            ShaderCacheBlob::decode(&encoded[..encoded.len() - 1], 48),
            None
        );

        let mut extra = encoded.clone();
        extra.push(0);
        assert_eq!(ShaderCacheBlob::decode(&extra, 48), None);

        let mut bad_bool = encoded;
        *bad_bool.last_mut().unwrap() = 2;
        assert_eq!(ShaderCacheBlob::decode(&bad_bool, 48), None);
    }

    #[test]
    fn android_code_cache_dir_resolves_sibling() {
        assert_eq!(
            android_code_cache_dir("/data/user/0/com.example.app/cache"),
            Some("/data/user/0/com.example.app/code_cache".to_string())
        );
        assert_eq!(
            android_code_cache_dir("/data/user/0/com.example.app/cache///"),
            Some("/data/user/0/com.example.app/code_cache".to_string())
        );
        assert_eq!(android_code_cache_dir("/tmp"), None);
        assert_eq!(android_code_cache_dir("/"), None);
        assert_eq!(android_code_cache_dir("relative/cache"), None);
    }

    #[test]
    fn pack_tsc_and_srgb_alpha_variant() {
        let mut desc = default_sampler_desc();
        desc.border_color_f = [0.5, 0.25, 0.0, 1.0];
        desc.border_color_u = [
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ];
        let packed = pack_sampler(class::BLACKWELL_A, &desc).unwrap();
        assert_eq!((packed.tsc[2] >> 24) & 0xff, 188);
        let swz_w = u8::try_from(PIPE_SWIZZLE_W).unwrap();
        let swz = tsc_for_view(&packed, true, [swz_w, 1, 2]);
        assert_eq!((swz[2] >> 24) & 0xff, 128);
        assert_eq!(swz[3], packed.tsc[3]);
    }

    #[test]
    fn standard_sample_positions_match_vk_tables() {
        let w1 = standard_sample_positions_words(1).unwrap();
        assert_eq!(w1, [0x8888_8888; 4]);
        let w2 = standard_sample_positions_words(2).unwrap();
        assert_eq!(w2, [0x44cc_44cc; 4]);
        assert_eq!(standard_sample_positions_words(3), None);
    }
}
