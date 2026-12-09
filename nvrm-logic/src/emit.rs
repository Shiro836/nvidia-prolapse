// SPDX-License-Identifier: MIT
//! Pure GPU push-buffer emitters for `nvrm`: channel initialization, 3D/compute/copy
//! state emission, barriers, invalidates, clears, draws, and dispatches.

use nv_rm_core::conv::{const_u32_from_usize, high_u32, low_u32, usize_from_u32};
use nvrm_sys::{
    NIL_GOB_TYPE_LINEAR, PIPE_MASK_A, PIPE_MASK_B, PIPE_MASK_G, PIPE_MASK_R, nil_gob_type,
};

use crate::mme::{MmeMacro, emit_mme_upload};
use crate::mthd::{class, compute, copy, g3d, host};
use crate::push::{PUSH_MAX_COUNT, PushSink, SUBC_3D, SUBC_COMPUTE, SUBC_COPY, bitpack_u32};
use crate::state::{
    CbDiffRun, CopyRemap, DRV_CB_HANDLES_B, DRV_CB_STAGE_B, DRV_CB_UNIFORM_B, GfxStage, Inval,
    MAX_RTS, TEX_POOL_SLOTS, blend_factor, blend_op, cab5_gob_kind, drv_cb_diff_runs, polygon_mode,
    standard_sample_positions_words, stencil_op,
};
use crate::zcull::{ZcullRegion, ZcullZFormat};

/// Hardware topology and class parameters required by channel initialization.
#[derive(Debug, Clone, Copy)]
pub struct ChannelInitInfo {
    /// 3D graphics engine class ID.
    pub cls_eng3d: u16,
    /// Compute engine class ID.
    pub cls_compute: u16,
    /// Copy engine class ID.
    pub cls_copy: u16,
    /// Maximum warps per multiprocessor.
    pub max_warps_per_mp: u8,
    /// Multiprocessors per TPC.
    pub mp_per_tpc: u8,
    /// Base GPU VA of the shader arena reservation.
    pub shader_base: u64,
    /// GPU VA of the 4 KiB VRAM zero page.
    pub zero_page_va: u64,
}

/// Emits the I2M zeroing sequence for the 4 KiB VRAM zero page.
pub fn emit_zero_page_i2m(p: &mut impl PushSink, zero_page_va: u64) {
    p.mthd(
        SUBC_3D,
        g3d::LINE_LENGTH_IN,
        &[4096, 1, high_u32(zero_page_va), low_u32(zero_page_va)],
    );
    // `DST_MEMORY_LAYOUT_PITCH (bit 0) | COMPLETION_TYPE_FLUSH_ONLY (1 << 4)`
    p.mthd(SUBC_3D, g3d::LAUNCH_DMA, &[0x11]);
    p.non_inc_repeat(SUBC_3D, g3d::LOAD_INLINE_DATA, 0, 4096 / 4);
}

/// Emits compute subchannel initialization (`nvk_push_dispatch_state_init`).
pub fn emit_compute_init(p: &mut impl PushSink, info: &ChannelInitInfo) {
    p.mthd(
        SUBC_COMPUTE,
        compute::SET_OBJECT,
        &[u32::from(info.cls_compute)],
    );
    if info.cls_compute == class::MAXWELL_COMPUTE_A {
        p.immd(SUBC_COMPUTE, compute::SET_SELECT_MAXWELL_TEXTURE_HEADERS, 1);
    }
    if info.cls_compute < class::VOLTA_COMPUTE_A {
        p.mthd_addr64(
            SUBC_COMPUTE,
            compute::SET_PROGRAM_REGION_A,
            info.shader_base,
        );
    }
    if info.cls_compute >= class::VOLTA_COMPUTE_A {
        let shared_win: u64 = if info.cls_compute >= class::HOPPER_COMPUTE_A {
            1u64 << 32
        } else {
            0xfe_u64 << 24
        };
        p.mthd_addr64(
            SUBC_COMPUTE,
            compute::SET_SHADER_SHARED_MEMORY_WINDOW_A,
            shared_win,
        );
        let local_win: u64 = 0xff_u64 << 24;
        p.mthd_addr64(
            SUBC_COMPUTE,
            compute::SET_SHADER_LOCAL_MEMORY_WINDOW_A,
            local_win,
        );
    } else {
        p.mthd(
            SUBC_COMPUTE,
            compute::SET_SHADER_LOCAL_MEMORY_WINDOW,
            &[0xffu32 << 24],
        );
        p.mthd(
            SUBC_COMPUTE,
            compute::SET_SHADER_SHARED_MEMORY_WINDOW,
            &[0xfeu32 << 24],
        );
    }
}

fn emit_3d_init_core_state(p: &mut impl PushSink, info: &ChannelInitInfo) {
    p.immd(SUBC_3D, g3d::SET_TESSELLATION_PARAMETERS, 0);
    p.immd(SUBC_3D, g3d::SET_RENDER_ENABLE_C, g3d::RENDER_ENABLE_TRUE);
    p.immd(SUBC_3D, g3d::SET_Z_COMPRESSION, 1);
    p.mthd(SUBC_3D, g3d::set_color_compression(0), &[1; 8]);
    p.immd(SUBC_3D, g3d::SET_CT_SELECT, 1);
    p.immd(SUBC_3D, g3d::SET_ALIASED_LINE_WIDTH_ENABLE, 1);
    p.immd(SUBC_3D, g3d::SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY, 0);
    p.immd(SUBC_3D, g3d::SET_BLEND_SEPARATE_FOR_ALPHA, 1);
    p.immd(SUBC_3D, g3d::SET_SINGLE_CT_WRITE_CONTROL, 1);
    p.immd(SUBC_3D, g3d::SET_SINGLE_ROP_CONTROL, 0);
    p.immd(SUBC_3D, g3d::SET_TWO_SIDED_STENCIL_TEST, 1);
    p.immd(SUBC_3D, g3d::SET_SHADE_MODE, 0x1D01);
    p.immd(SUBC_3D, g3d::SET_API_VISIBLE_CALL_LIMIT, 0x8);
    p.immd(SUBC_3D, g3d::SET_ZCULL_STATS, 1);
    p.immd(
        SUBC_3D,
        g3d::SET_L1_CONFIGURATION,
        g3d::L1_DIRECTLY_ADDRESSABLE_48KB,
    );

    p.immd(SUBC_3D, g3d::SET_REDUCE_COLOR_THRESHOLDS_ENABLE, 0);
    p.immd(SUBC_3D, g3d::SET_REDUCE_COLOR_THRESHOLDS_UNORM8, 0xff);
    p.mthd(
        SUBC_3D,
        g3d::SET_REDUCE_COLOR_THRESHOLDS_UNORM10,
        &[0xff, 0xff, 0x3f, 0xff, 0xff],
    );

    if info.cls_eng3d < class::VOLTA_A {
        p.immd(SUBC_3D, g3d::SET_ALPHA_FRACTION, 0x3f);
    }

    p.immd(SUBC_3D, g3d::CHECK_SPH_VERSION, (3 << 16) | 3);
    p.immd(SUBC_3D, g3d::CHECK_AAM_VERSION, (2 << 16) | 2);

    let rop_l2 = if info.cls_eng3d == class::ADA_A || info.cls_eng3d >= class::BLACKWELL_A {
        g3d::L2_ROP_EVICT_NORMAL_VOLATILE
    } else {
        g3d::L2_POLICY_EVICT_NORMAL
    };
    p.immd(SUBC_3D, g3d::SET_L2_CACHE_CTRL_ROP_PREFETCH_READ, rop_l2);
    p.immd(
        SUBC_3D,
        g3d::SET_L2_CACHE_CTRL_ROP_NONINTERLOCKED_READ,
        rop_l2,
    );
    p.immd(SUBC_3D, g3d::SET_L2_CACHE_CTRL_ROP_INTERLOCKED_READ, rop_l2);
    p.immd(
        SUBC_3D,
        g3d::SET_L2_CACHE_CTRL_ROP_NONINTERLOCKED_WRITE,
        rop_l2,
    );
    p.immd(
        SUBC_3D,
        g3d::SET_L2_CACHE_CTRL_ROP_INTERLOCKED_WRITE,
        rop_l2,
    );
    p.immd(
        SUBC_3D,
        g3d::SET_COMPRESSION_THRESHOLD,
        g3d::COMPRESSION_THRESHOLD_SAMPLES_16,
    );

    p.immd(SUBC_3D, g3d::SET_BLEND_PER_FORMAT_ENABLE, 1 << 4);
    p.immd(SUBC_3D, g3d::SET_ATTRIBUTE_DEFAULT, 0x0E);
    p.immd(SUBC_3D, g3d::SET_DA_OUTPUT, 1 << 12);
    p.immd(SUBC_3D, g3d::SET_RENDER_ENABLE_CONTROL, 0);
    p.immd(SUBC_3D, g3d::SET_PS_OUTPUT_SAMPLE_MASK_USAGE, 0x3);

    if info.cls_eng3d < class::VOLTA_A {
        p.immd(SUBC_3D, g3d::SET_PRIM_CIRCULAR_BUFFER_THROTTLE, 0x3f_ffff);
    }

    p.immd(SUBC_3D, g3d::SET_BLEND_OPT_CONTROL, 1);
    p.immd(SUBC_3D, g3d::SET_BLEND_FLOAT_OPTION, 1);
    p.immd(SUBC_3D, g3d::SET_BLEND_STATE_PER_TARGET, 1);
    p.immd(SUBC_3D, g3d::SET_ALPHA_TEST, 0);
    p.immd(SUBC_3D, g3d::SET_TWO_SIDED_LIGHT, 0);
    p.immd(SUBC_3D, g3d::SET_COLOR_CLAMP, 1);
    p.immd(SUBC_3D, g3d::SET_PS_SATURATE, 0);
}

fn emit_3d_init_tail_state(p: &mut impl PushSink, info: &ChannelInitInfo) {
    p.immd(SUBC_3D, g3d::SET_POINT_SIZE, 1.0f32.to_bits());
    p.immd(SUBC_3D, g3d::SET_ATTRIBUTE_POINT_SIZE, 1);
    p.immd(SUBC_3D, g3d::SET_POINT_SPRITE, 1);
    p.immd(SUBC_3D, g3d::SET_POINT_SPRITE_SELECT, 1 << 2);
    p.immd(SUBC_3D, g3d::SET_ANTI_ALIASED_POINT, 0);
    if info.cls_eng3d >= class::MAXWELL_B {
        p.immd(
            SUBC_3D,
            g3d::SET_FILL_VIA_TRIANGLE,
            g3d::FILL_VIA_TRIANGLE_DISABLED,
        );
    }
    p.immd(SUBC_3D, g3d::SET_POLY_SMOOTH, 0);
    p.immd(SUBC_3D, g3d::SET_VIEWPORT_PIXEL, 0);
    p.immd(SUBC_3D, g3d::SET_ANTI_ALIAS_ENABLE, 1);
    if info.cls_eng3d >= class::MAXWELL_B {
        p.immd(SUBC_3D, g3d::SET_POST_PS_INITIAL_COVERAGE, 1);
        p.immd(SUBC_3D, g3d::SET_OFFSET_RENDER_TARGET_INDEX, 0);
    }

    p.immd(SUBC_3D, g3d::SET_WINDOW_ORIGIN, 0);
    p.mthd(SUBC_3D, g3d::SET_WINDOW_OFFSET_X, &[0, 0]);
    p.immd(SUBC_3D, g3d::SET_ZCULL_BOUNDS, 0);
    p.immd(SUBC_3D, g3d::SET_ZCULL, 1);
    p.immd(SUBC_3D, g3d::SET_ACTIVE_ZCULL_REGION, 0x3f);
    p.immd(SUBC_3D, g3d::SET_WINDOW_CLIP_ENABLE, 0);
    p.immd(SUBC_3D, g3d::SET_CLIP_ID_TEST, 0);
    p.immd(SUBC_3D, g3d::SET_VIEWPORT_SCALE_OFFSET, 1);
    p.immd(SUBC_3D, g3d::SET_VIEWPORT_CLIP_CONTROL, 0x18);
    for i in 0..16u32 {
        p.immd(SUBC_3D, g3d::set_scissor_enable(i), 0);
    }
    p.immd(SUBC_3D, g3d::SET_CT_MRT_ENABLE, 1);

    if info.cls_eng3d >= class::TURING_A {
        p.mthd(
            SUBC_3D,
            g3d::set_vpr_sample_order(0),
            &[
                0xa23e_b139,
                0xfb72_ea61,
                0xd950_c843,
                0x88fa_c4e5,
                0x1ab3_e1b6,
                0xa98f_edc2,
                0x2107_654b,
                0xe053_9773,
                0x698b_adcf,
                0x7103_2547,
                0xdef0_5397,
                0x5678_9abc,
                0x1234,
            ],
        );
    }

    if info.cls_eng3d < class::VOLTA_A {
        p.mthd_addr64(SUBC_3D, g3d::SET_PROGRAM_REGION_A, info.shader_base);
    }
    p.immd(SUBC_3D, g3d::SET_SHADER_LOCAL_MEMORY_WINDOW, 0xffu32 << 24);

    for group in 0..5u32 {
        for slot in 0..16u32 {
            p.immd(SUBC_3D, g3d::bind_group_cb(group), bitpack_u32(slot, 4, 8));
        }
    }

    p.immd(SUBC_3D, g3d::SET_RT_LAYER, 0);
    p.immd(SUBC_3D, g3d::SET_POINT_CENTER_MODE, 0);
    p.immd(SUBC_3D, g3d::SET_EDGE_FLAG, 1);
    p.immd(SUBC_3D, g3d::SET_SAMPLER_BINDING, 1);
    p.mthd_addr64(
        SUBC_3D,
        g3d::SET_VERTEX_STREAM_SUBSTITUTE_A,
        info.zero_page_va,
    );

    if info.cls_eng3d >= class::VOLTA_A {
        let high = u32::from(info.max_warps_per_mp) * u32::from(info.mp_per_tpc);
        p.immd(
            SUBC_3D,
            g3d::SET_PS_WARP_WATERMARKS,
            bitpack_u32(0x8, 0, 15) | bitpack_u32(high, 16, 31),
        );
        p.immd(
            SUBC_3D,
            g3d::SET_PS_REGISTER_WATERMARKS,
            bitpack_u32(0x80, 0, 15) | bitpack_u32(0x1000, 16, 31),
        );
    }

    for b in 0..32u32 {
        p.immd(SUBC_3D, g3d::set_vs_format(b), 0);
    }

    if info.cls_eng3d == class::MAXWELL_A {
        p.immd(SUBC_3D, g3d::SET_SELECT_MAXWELL_TEXTURE_HEADERS, 1);
    }
    if info.cls_eng3d >= class::HOPPER_A {
        p.immd(SUBC_3D, g3d::SET_TEXTURE_HEADER_VERSION, 1);
    }
    p.immd(SUBC_3D, g3d::SET_GLOBAL_BASE_INSTANCE_INDEX, 0);
}

/// Emits 3D, copy, compute, and MME channel initialization.
pub fn emit_3d_init(p: &mut impl PushSink, info: &ChannelInitInfo, mme_macros: [&[u32]; 6]) {
    p.mthd(SUBC_3D, g3d::SET_OBJECT, &[u32::from(info.cls_eng3d)]);
    p.mthd(SUBC_COPY, copy::SET_OBJECT, &[u32::from(info.cls_copy)]);

    emit_compute_init(p, info);
    emit_mme_upload(p, info.cls_eng3d, mme_macros);

    if info.cls_eng3d >= class::TURING_A && info.cls_eng3d < class::BLACKWELL_A {
        p.immd(
            SUBC_3D,
            g3d::SET_MME_DATA_FIFO_CONFIG,
            g3d::MME_FIFO_SIZE_4KB,
        );
    }
    emit_3d_init_core_state(p, info);
    emit_3d_init_tail_state(p, info);
}

// ---- PASCAL_A clear bracket -------------------------------------------------

/// Dwords needed for [`emit_pascal_a_clear_begin`].
#[inline]
#[must_use]
pub const fn pascal_a_clear_begin_dw(cls_eng3d: u16) -> u32 {
    if cls_eng3d == class::PASCAL_A { 2 } else { 0 }
}

/// Dwords needed for [`emit_pascal_a_clear_end`].
#[inline]
#[must_use]
pub const fn pascal_a_clear_end_dw(cls_eng3d: u16) -> u32 {
    if cls_eng3d == class::PASCAL_A { 1 } else { 0 }
}

/// `PASCAL_A` (GP100) clear-surface pre-bracket (`0x800103d8`, `0x800103e0`).
pub fn emit_pascal_a_clear_begin(p: &mut impl PushSink, cls_eng3d: u16) {
    if cls_eng3d == class::PASCAL_A {
        p.immd_word(SUBC_3D, g3d::PASCAL_A_CLEAR_BRACKET_A, 1);
        p.immd_word(SUBC_3D, g3d::PASCAL_A_CLEAR_BRACKET_B, 1);
    }
}

/// `PASCAL_A` (GP100) clear-surface post-bracket (`0x800003d8`).
pub fn emit_pascal_a_clear_end(p: &mut impl PushSink, cls_eng3d: u16) {
    if cls_eng3d == class::PASCAL_A {
        p.immd_word(SUBC_3D, g3d::PASCAL_A_CLEAR_BRACKET_A, 0);
    }
}

// ---- Copy engine & I2M ------------------------------------------------------

/// Emits a pitch-to-pitch copy-engine transfer in chunks of up to 128 KiB (`nvrm_emit_copy_buffer`).
pub fn emit_copy_buffer(p: &mut impl PushSink, mut dst: u64, mut src: u64, mut size_b: u64) {
    let launch = copy::XFER_NON_PIPELINED
        | copy::FLUSH_TRUE
        | copy::SRC_LAYOUT_PITCH
        | copy::DST_LAYOUT_PITCH
        | copy::MULTI_LINE_TRUE;
    while size_b > 0 {
        let bytes = u32::try_from(size_b.min(1u64 << 17)).unwrap_or(1u32 << 17);
        p.mthd(
            SUBC_COPY,
            copy::OFFSET_IN_UPPER,
            &[high_u32(src), low_u32(src), high_u32(dst), low_u32(dst)],
        );
        p.mthd(SUBC_COPY, copy::LINE_LENGTH_IN, &[bytes, 1]);
        p.immd(SUBC_COPY, copy::LAUNCH_DMA, launch);
        src += u64::from(bytes);
        dst += u64::from(bytes);
        size_b -= u64::from(bytes);
    }
}

/// One side (source or destination) of a copy-engine rectangle transfer (`nouveau_copy_buffer`).
#[derive(Debug, Clone, Copy)]
pub struct CopySide {
    /// Base GPU VA of the level or linear image.
    pub base_addr: u64,
    /// True if 3D volume (slice index in `z`); false if 2D/array (slice index in `a`).
    pub is_3d: bool,
    /// X offset in elements.
    pub off_x_el: u32,
    /// Y offset in elements.
    pub off_y_el: u32,
    /// Z offset (3D slice).
    pub off_z: u32,
    /// Array layer offset.
    pub off_a: u32,
    /// Full level width in elements.
    pub ext_w_el: u32,
    /// Full level height in elements.
    pub ext_h_el: u32,
    /// Full level depth (3D).
    pub ext_d: u32,
    /// Bytes per element (format block size).
    pub bpp: u32,
    /// Row stride in bytes.
    pub row_stride: u32,
    /// Array layer stride in bytes.
    pub array_stride: u64,
    /// NIL GOB tiling type (`NIL_GOB_TYPE_LINEAR` for pitch).
    pub gob_type: nil_gob_type,
    /// Log2 block height in GOBs.
    pub tile_y_log2: u8,
    /// Log2 block depth in GOBs.
    pub tile_z_log2: u8,
}

impl CopySide {
    /// True if this side uses linear (pitch) memory layout.
    #[inline]
    #[must_use]
    pub const fn is_linear(&self) -> bool {
        self.gob_type == NIL_GOB_TYPE_LINEAR
    }
}

/// Parameters for one layer of [`emit_copy_rect_layer`].
#[derive(Debug, Clone, Copy)]
pub struct CopyRectLayer<'a> {
    /// Copy engine class ID.
    pub cls_copy: u16,
    /// Source surface description.
    pub src: &'a CopySide,
    /// Destination surface description.
    pub dst: &'a CopySide,
    /// Copy width in elements.
    pub width_el: u32,
    /// Copy height in elements.
    pub height_el: u32,
    /// Zero-based layer/slice index within the copy box.
    pub layer: u32,
    /// Optional component remap (`None` for raw byte copy).
    pub remap: Option<CopyRemap>,
}

fn encode_copy_block_size(
    cls_copy: u16,
    y_log2: u8,
    z_log2: u8,
    gob_type: nil_gob_type,
) -> Option<u32> {
    let mut w = bitpack_u32(u32::from(y_log2), 4, 7)
        | bitpack_u32(u32::from(z_log2), 8, 11)
        | bitpack_u32(copy::GOB_HEIGHT_FERMI_8, 12, 15);
    if cls_copy >= class::BLACKWELL_DMA_COPY_B {
        w |= bitpack_u32(cab5_gob_kind(gob_type)?, 16, 17);
    }
    Some(w)
}

fn emit_copy_tiled_side(
    p: &mut impl PushSink,
    cls_copy: u16,
    side: &CopySide,
    is_dst: bool,
    unit_scale: u32,
    has_remap: bool,
    layer: u32,
) -> Option<()> {
    let bs = encode_copy_block_size(cls_copy, side.tile_y_log2, side.tile_z_log2, side.gob_type)?;
    let dim_w = if has_remap {
        side.row_stride / side.bpp
    } else {
        side.row_stride
    };
    let (bs_mthd, orig_x_mthd, orig_packed_mthd) = if is_dst {
        (
            copy::SET_DST_BLOCK_SIZE,
            copy::DST_ORIGIN_X,
            copy::SET_DST_ORIGIN,
        )
    } else {
        (
            copy::SET_SRC_BLOCK_SIZE,
            copy::SRC_ORIGIN_X,
            copy::SET_SRC_ORIGIN,
        )
    };
    p.mthd(
        SUBC_COPY,
        bs_mthd,
        &[
            bs,
            dim_w,
            side.ext_h_el,
            if side.is_3d { side.ext_d } else { 1 },
            if side.is_3d { side.off_z + layer } else { 0 },
        ],
    );
    if cls_copy >= class::PASCAL_DMA_COPY_B {
        p.mthd(
            SUBC_COPY,
            orig_x_mthd,
            &[side.off_x_el * unit_scale, side.off_y_el],
        );
    } else {
        p.mthd(
            SUBC_COPY,
            orig_packed_mthd,
            &[bitpack_u32(side.off_x_el * unit_scale, 0, 15) | bitpack_u32(side.off_y_el, 16, 31)],
        );
    }
    Some(())
}

/// Emits one layer/slice of a copy-engine rectangle (`nouveau_copy_rect`).
pub fn emit_copy_rect_layer(p: &mut impl PushSink, req: &CopyRectLayer<'_>) -> Option<()> {
    let has_remap = req.remap.is_some();
    let (src_scale, dst_scale) = if has_remap {
        (1, 1)
    } else {
        (req.src.bpp, req.dst.bpp)
    };
    let mut src_addr = req.src.base_addr;
    if !req.src.is_3d {
        src_addr += u64::from(req.src.off_a + req.layer) * req.src.array_stride;
    }
    if req.src.is_linear() {
        src_addr += u64::from(req.src.off_y_el) * u64::from(req.src.row_stride)
            + u64::from(req.src.off_x_el) * u64::from(req.src.bpp);
    }
    let mut dst_addr = req.dst.base_addr;
    if !req.dst.is_3d {
        dst_addr += u64::from(req.dst.off_a + req.layer) * req.dst.array_stride;
    }
    if req.dst.is_linear() {
        dst_addr += u64::from(req.dst.off_y_el) * u64::from(req.dst.row_stride)
            + u64::from(req.dst.off_x_el) * u64::from(req.dst.bpp);
    }

    p.mthd(
        SUBC_COPY,
        copy::OFFSET_IN_UPPER,
        &[
            high_u32(src_addr),
            low_u32(src_addr),
            high_u32(dst_addr),
            low_u32(dst_addr),
            req.src.row_stride,
            req.dst.row_stride,
            req.width_el * src_scale,
            req.height_el,
        ],
    );

    if !req.src.is_linear() {
        emit_copy_tiled_side(
            p,
            req.cls_copy,
            req.src,
            false,
            src_scale,
            has_remap,
            req.layer,
        )?;
    }
    if !req.dst.is_linear() {
        emit_copy_tiled_side(
            p,
            req.cls_copy,
            req.dst,
            true,
            dst_scale,
            has_remap,
            req.layer,
        )?;
    }

    let mut launch = copy::XFER_NON_PIPELINED | copy::FLUSH_TRUE | copy::MULTI_LINE_TRUE;
    if req.src.is_linear() {
        launch |= copy::SRC_LAYOUT_PITCH;
    }
    if req.dst.is_linear() {
        launch |= copy::DST_LAYOUT_PITCH;
    }
    if has_remap {
        launch |= copy::REMAP_TRUE;
    }
    p.immd(SUBC_COPY, copy::LAUNCH_DMA, launch);
    Some(())
}

/// Emits `NV90B5_SET_REMAP_COMPONENTS`.
pub fn emit_copy_remap(p: &mut impl PushSink, remap: CopyRemap) {
    p.immd(SUBC_COPY, copy::SET_REMAP_COMPONENTS, remap.encode());
}

/// Emits an inline-to-memory (I2M) header on either 3D or compute subchannel (`nvrm_i2m_begin`).
pub fn emit_i2m_header(p: &mut impl PushSink, is_compute: bool, addr: u64, size_b: u32) {
    let subc = if is_compute { SUBC_COMPUTE } else { SUBC_3D };
    p.mthd(
        subc,
        g3d::LINE_LENGTH_IN,
        &[size_b, 1, high_u32(addr), low_u32(addr)],
    );
    // `DST_MEMORY_LAYOUT_PITCH (1<<0) | COMPLETION_TYPE_FLUSH_DISABLE (0<<4) |
    //  SEMAPHORE_STRUCT_SIZE_ONE_WORD (1<<12)` = 0x1001
    p.mthd(subc, g3d::LAUNCH_DMA, &[0x1001]);
}

/// Emits newly allocated TIC/TSC pool entries via I2M (`nvrm_tex_pool_write`).
pub fn emit_tex_pool_write(
    p: &mut impl PushSink,
    is_compute: bool,
    tex_pool_va: u64,
    first_slot: u32,
    entries: &[[u32; 16]],
) {
    if entries.is_empty() {
        return;
    }
    let count = const_u32_from_usize(entries.len());
    let subc = if is_compute { SUBC_COMPUTE } else { SUBC_3D };
    for half in 0..2u64 {
        let base = tex_pool_va + half * u64::from(TEX_POOL_SLOTS) * 32;
        emit_i2m_header(p, is_compute, base + u64::from(first_slot) * 32, count * 32);
        p.non_inc(subc, g3d::LOAD_INLINE_DATA, &[]);
        let word_off = usize::try_from(half * 8).unwrap_or(0);
        for slot_words in entries {
            p.inline_array(&slot_words[word_off..word_off + 8]);
        }
    }
}

// ---- Pools, SLM, barriers & invalidates -------------------------------------

/// Binds TIC and TSC pools on the 3D engine and invalidates both caches (`nvrm_emit_tex_pools`).
pub fn emit_tex_pools_3d(p: &mut impl PushSink, tex_pool_va: u64) {
    let tic = tex_pool_va;
    let tsc = tex_pool_va + u64::from(TEX_POOL_SLOTS) * 32;
    p.mthd(
        SUBC_3D,
        g3d::SET_TEX_HEADER_POOL_A,
        &[high_u32(tic), low_u32(tic), TEX_POOL_SLOTS - 1],
    );
    p.immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0);
    p.mthd(
        SUBC_3D,
        g3d::SET_TEX_SAMPLER_POOL_A,
        &[high_u32(tsc), low_u32(tsc), TEX_POOL_SLOTS - 1],
    );
    p.immd(SUBC_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
}

/// Binds TIC and TSC pools on the compute engine (`nvrm_launch_grid`).
pub fn emit_tex_pools_compute(p: &mut impl PushSink, tex_pool_va: u64) {
    let tic = tex_pool_va;
    let tsc = tex_pool_va + u64::from(TEX_POOL_SLOTS) * 32;
    p.mthd(
        SUBC_COMPUTE,
        compute::SET_TEX_HEADER_POOL_A,
        &[high_u32(tic), low_u32(tic), TEX_POOL_SLOTS - 1],
    );
    p.mthd(
        SUBC_COMPUTE,
        compute::SET_TEX_SAMPLER_POOL_A,
        &[high_u32(tsc), low_u32(tsc), TEX_POOL_SLOTS - 1],
    );
}

/// Invalidates compute TIC & TSC caches.
pub fn emit_inval_tex_pools_compute(p: &mut impl PushSink) {
    p.immd(
        SUBC_COMPUTE,
        compute::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI,
        0,
    );
    p.immd(SUBC_COMPUTE, compute::INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
}

/// Emits 3D shader local memory configuration (`nvrm_emit_slm`).
pub fn emit_slm_3d(p: &mut impl PushSink, slm_va: u64, slm_size: u64, per_warp: u64) {
    p.mthd(
        SUBC_3D,
        g3d::SET_SHADER_LOCAL_MEMORY_A,
        &[
            high_u32(slm_va),
            low_u32(slm_va),
            high_u32(slm_size),
            low_u32(slm_size),
            low_u32(per_warp),
        ],
    );
}

/// Emits compute shader local memory configuration (`nvrm_launch_grid`).
pub fn emit_slm_compute(p: &mut impl PushSink, cls_compute: u16, slm_va: u64, per_tpc: u64) {
    p.mthd_addr64(SUBC_COMPUTE, compute::SET_SHADER_LOCAL_MEMORY_A, slm_va);
    p.mthd(
        SUBC_COMPUTE,
        compute::SET_SLM_NON_THROTTLED_A,
        &[high_u32(per_tpc), low_u32(per_tpc), 0xff],
    );
    if cls_compute < class::VOLTA_COMPUTE_A {
        p.mthd(
            SUBC_COMPUTE,
            compute::SET_SLM_THROTTLED_A,
            &[high_u32(per_tpc), low_u32(per_tpc), 0xff],
        );
    }
}

/// Emits a 3D `WAIT_FOR_IDLE` (`nvrm_push_render_wfi`).
#[inline]
pub fn emit_render_wfi(p: &mut impl PushSink) {
    p.immd(SUBC_3D, g3d::WAIT_FOR_IDLE, 0);
}

/// Source side of NVK's shader-write barrier (`nvrm_emit_flush_shader_data`).
pub fn emit_flush_shader_data(p: &mut impl PushSink) {
    // `DATA_TRUE (1<<4) | FLUSH_DATA_TRUE (1<<2) = 0x14`
    p.immd(SUBC_3D, g3d::INVALIDATE_SHADER_CACHES, 0x14);
    p.immd(SUBC_COMPUTE, compute::INVALIDATE_SHADER_CACHES, 0x14);
}

/// Invalidates the compute SKED QMD cache on `MAXWELL_COMPUTE_B`+.
pub fn emit_inval_sked_caches(p: &mut impl PushSink, cls_compute: u16) {
    if cls_compute >= class::MAXWELL_COMPUTE_B {
        p.immd(SUBC_COMPUTE, compute::INVALIDATE_SKED_CACHES, 0);
    }
}

/// Destination side of NVK's shader-write barrier (`nvrm_emit_invalidate_shader_data`).
pub fn emit_invalidate_shader_data(p: &mut impl PushSink, cls_compute: u16) {
    p.immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
    // `INSTRUCTION (1<<0) | GLOBAL_DATA (1<<4) | CONSTANT (1<<12) = 0x1011`
    p.immd(SUBC_3D, g3d::INVALIDATE_SHADER_CACHES_NO_WFI, 0x1011);
    emit_inval_sked_caches(p, cls_compute);
}

/// MME DMA indirect-buffer visibility barrier (`nvrm_emit_invalidate_mme_data`).
pub fn emit_invalidate_mme_data(p: &mut impl PushSink, cls_eng3d: u16) {
    if cls_eng3d >= class::HOPPER_A {
        p.immd(SUBC_3D, host::WFI, 0);
        p.mthd(
            SUBC_3D,
            host::MEM_OP_A,
            &[0, 0, host::MEM_OP_C_MEMBAR_SYS, host::MEM_OP_D_OP_MEMBAR],
        );
    } else {
        p.immd_word(SUBC_3D, host::SET_REFERENCE, 0);
        if cls_eng3d >= class::TURING_A {
            p.immd(SUBC_3D, g3d::MME_DMA_SYSMEMBAR, 0);
        }
    }
}

/// Emits pending 3D cache invalidates (`nvrm_emit_invalidates`).
pub fn emit_invalidates(p: &mut impl PushSink, inval: Inval) {
    if inval.is_empty() {
        return;
    }
    if inval.intersects(Inval::BATCH.union(Inval::HEADER)) {
        p.immd(SUBC_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
        p.immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0);
    }
    if inval.intersects(Inval::BATCH.union(Inval::TEX_DATA)) {
        p.immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
    }
    if inval.intersects(
        Inval::BATCH
            .union(Inval::CONSTANT)
            .union(Inval::GLOBAL)
            .union(Inval::INSTR),
    ) {
        let mut v = 0u32;
        if inval.intersects(Inval::INSTR) {
            v |= 1 << 0;
        }
        if inval.intersects(Inval::BATCH.union(Inval::GLOBAL)) {
            v |= 1 << 4;
        }
        if inval.intersects(Inval::BATCH.union(Inval::CONSTANT)) {
            v |= 1 << 12;
        }
        p.immd(SUBC_3D, g3d::INVALIDATE_SHADER_CACHES_NO_WFI, v);
    }
}

/// Emits a `glTextureBarrier` (render WFI + texture data cache invalidate).
pub fn emit_texture_barrier(p: &mut impl PushSink) {
    p.immd(SUBC_3D, g3d::WAIT_FOR_IDLE, 0);
    p.immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
}

// ---- Driver constant buffer loads & CB binds --------------------------------

/// Destination window for [`emit_drv_cb_load`].
#[derive(Debug, Clone, Copy)]
pub struct DrvCbTarget {
    /// Base GPU VA of the context's driver constant buffer BO.
    pub drv_cb_va: u64,
    /// Target graphics stage.
    pub stage: GfxStage,
    /// Byte offset inside the stage's driver cbuf (`0` for uniforms, `DRV_CB_UNIFORM_B` for handles).
    pub base_b: u32,
}

/// Emits `LOAD_CONSTANT_BUFFER` for changed dword runs in a graphics stage's driver cbuf
/// Emits differential inline loads into a stage's driver constant buffer.
pub fn emit_drv_cb_load(
    p: &mut impl PushSink,
    target: DrvCbTarget,
    shadow: &mut [u32],
    valid_dwords: &mut u32,
    data: &[u32],
    scratch_runs: &mut Vec<CbDiffRun>,
) {
    drv_cb_diff_runs(shadow, valid_dwords, data, scratch_runs);
    if scratch_runs.is_empty() {
        return;
    }
    let is_handles = target.base_b >= DRV_CB_UNIFORM_B;
    let window = if is_handles {
        DRV_CB_HANDLES_B
    } else {
        DRV_CB_UNIFORM_B
    };
    let stage_off =
        u64::from(const_u32_from_usize(target.stage.index())) * u64::from(DRV_CB_STAGE_B);
    let addr = target.drv_cb_va
        + stage_off
        + if is_handles {
            u64::from(DRV_CB_UNIFORM_B)
        } else {
            0
        };
    p.mthd(
        SUBC_3D,
        g3d::SET_CB_SELECTOR_A,
        &[window, high_u32(addr), low_u32(addr)],
    );
    let rel_base = if is_handles {
        target.base_b - DRV_CB_UNIFORM_B
    } else {
        target.base_b
    };
    let max_chunk = PUSH_MAX_COUNT - 1;
    for run in scratch_runs.iter() {
        let mut at = run.dword_offset;
        let end = run.dword_offset + run.dword_len;
        while at < end {
            let cnt = (end - at).min(max_chunk);
            let off_b = rel_base + at * 4;
            let s_idx = usize_from_u32(at);
            let e_idx = usize_from_u32(at + cnt);
            p.begin_one_inc(SUBC_3D, g3d::LOAD_CB_OFFSET);
            p.inline_data(off_b);
            p.inline_array(&data[s_idx..e_idx]);
            at += cnt;
        }
    }
}

/// Binds (or unbinds when `addr_size` is `None`) a constant buffer slot on graphics stage `group`.
pub fn emit_cbuf_bind(p: &mut impl PushSink, group: u32, slot: u32, addr_size: Option<(u64, u32)>) {
    if let Some((addr, size)) = addr_size {
        p.mthd(
            SUBC_3D,
            g3d::SET_CB_SELECTOR_A,
            &[size, high_u32(addr), low_u32(addr)],
        );
        p.immd(
            SUBC_3D,
            g3d::bind_group_cb(group),
            1 | bitpack_u32(slot, 4, 8),
        );
    } else {
        p.immd(SUBC_3D, g3d::bind_group_cb(group), bitpack_u32(slot, 4, 8));
    }
}

// ---- Reports, conditional render & stream-out -------------------------------

/// Emits a `SET_REPORT_SEMAPHORE` report-only write.
pub fn emit_report_semaphore(
    p: &mut impl PushSink,
    addr: u64,
    location: u32,
    report: u32,
    sub_report: u32,
    one_word: bool,
) {
    let d = bitpack_u32(g3d::REPORT_OP_REPORT_ONLY, 0, 1)
        | bitpack_u32(1, 2, 2) // FLUSH_DISABLE_TRUE
        | bitpack_u32(sub_report, 5, 7)
        | bitpack_u32(location, 12, 15)
        | bitpack_u32(report, 23, 27)
        | bitpack_u32(
            if one_word {
                g3d::REPORT_STRUCT_ONE_WORD
            } else {
                g3d::REPORT_STRUCT_FOUR_WORDS
            },
            28,
            28,
        );
    p.mthd(
        SUBC_3D,
        g3d::SET_REPORT_SEMAPHORE_A,
        &[high_u32(addr), low_u32(addr), 0, d],
    );
}

/// Emits `SET_RENDER_ENABLE_{A,B,C}` (`nvrm_emit_render_enable`).
pub fn emit_render_enable(p: &mut impl PushSink, cond_addr: Option<(u64, bool)>) {
    if let Some((addr, inverted)) = cond_addr {
        let mode = if inverted {
            g3d::RENDER_ENABLE_IF_EQUAL
        } else {
            g3d::RENDER_ENABLE_IF_NOT_EQUAL
        };
        p.immd(SUBC_3D, g3d::WAIT_FOR_IDLE, 0);
        p.mthd(
            SUBC_3D,
            g3d::SET_RENDER_ENABLE_A,
            &[high_u32(addr), low_u32(addr), mode],
        );
    } else {
        p.immd(SUBC_3D, g3d::SET_RENDER_ENABLE_C, g3d::RENDER_ENABLE_TRUE);
    }
}

/// Emits `SET_ZPASS_PIXEL_COUNT` enable/disable (`nvrm_set_active_query_state`).
pub fn emit_zpass_enable(p: &mut impl PushSink, enable: bool) {
    p.immd(SUBC_3D, g3d::SET_ZPASS_PIXEL_COUNT, u32::from(enable));
}

/// Emits begin/end query semaphore report (`nvrm_query_report`).
pub fn emit_query_report(
    p: &mut impl PushSink,
    qtype: u32,
    index: u32,
    addr: u64,
    zpass_enable: bool,
) {
    match qtype {
        nvrm_sys::PIPE_QUERY_OCCLUSION_COUNTER
        | nvrm_sys::PIPE_QUERY_OCCLUSION_PREDICATE
        | nvrm_sys::PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE => {
            p.immd(SUBC_3D, g3d::SET_ZPASS_PIXEL_COUNT, u32::from(zpass_enable));
            emit_report_semaphore(
                p,
                addr,
                g3d::REPORT_LOC_ALL,
                g3d::REPORT_TYPE_ZPASS_PIXEL_CNT64,
                0,
                false,
            );
        }
        nvrm_sys::PIPE_QUERY_PRIMITIVES_GENERATED => {
            emit_report_semaphore(
                p,
                addr,
                g3d::REPORT_LOC_STREAMING_OUTPUT,
                g3d::REPORT_TYPE_VTG_PRIMITIVES_OUT,
                0,
                false,
            );
        }
        nvrm_sys::PIPE_QUERY_PRIMITIVES_EMITTED => {
            emit_report_semaphore(
                p,
                addr,
                g3d::REPORT_LOC_STREAMING_OUTPUT,
                g3d::REPORT_TYPE_STREAMING_PRIMITIVES_SUCCEEDED,
                index,
                false,
            );
        }
        _ => {}
    }
}

/// Disables stream output (`SET_STREAM_OUTPUT = 0`).
pub fn emit_so_disable(p: &mut impl PushSink) {
    p.immd(SUBC_3D, g3d::SET_STREAM_OUTPUT, 0);
}

/// Enables stream output (`SET_STREAM_OUTPUT = 1`).
pub fn emit_so_enable(p: &mut impl PushSink) {
    p.immd(SUBC_3D, g3d::SET_STREAM_OUTPUT, 1);
}

/// Emits one `STREAMING_BYTE_COUNT` counter report during stream-output pause.
pub fn emit_so_pause_report(p: &mut impl PushSink, counter_va: u64, index: u32) {
    emit_report_semaphore(
        p,
        counter_va,
        g3d::REPORT_LOC_STREAMING_OUTPUT,
        g3d::REPORT_TYPE_STREAMING_BYTE_COUNT,
        index,
        true,
    );
}

/// Emits trailing WFI and shader cache invalidation after stream-output pause.
pub fn emit_so_pause_end(p: &mut impl PushSink) {
    p.immd(SUBC_3D, g3d::WAIT_FOR_IDLE, 0);
    p.immd(
        SUBC_3D,
        g3d::INVALIDATE_SHADER_CACHES_NO_WFI,
        0x1010, // global_data (bit 4) | constant (bit 12)
    );
}

/// Emits one stream-output buffer binding (or disables slot `i` when `binding` is `None`).
pub fn emit_so_buffer(p: &mut impl PushSink, i: u32, binding: Option<(u64, u32, u32)>) {
    if let Some((addr, size, load_wptr)) = binding {
        p.mthd(
            SUBC_3D,
            g3d::set_so_buffer_enable(i),
            &[1, high_u32(addr), low_u32(addr), size, load_wptr],
        );
    } else {
        p.immd(SUBC_3D, g3d::set_so_buffer_enable(i), 0);
    }
}

// ---- Render targets & clears ------------------------------------------------

/// One color target's hardware programming parameters.
#[derive(Debug, Clone, Copy)]
pub enum ColorTargetDesc {
    /// Slot disabled (`V_DISABLED`).
    Disabled,
    /// Block-linear tiled color target.
    Tiled {
        /// Base GPU VA of the selected level/first layer.
        addr: u64,
        /// Row stride in format elements.
        width_el: u32,
        /// Level height in samples.
        height_sa: u32,
        /// `NV9097_SET_COLOR_TARGET_FORMAT_V_*`.
        ct_format: u32,
        /// Log2 GOB block height.
        y_log2: u8,
        /// Log2 GOB block depth.
        z_log2: u8,
        /// True for 3D volume targets.
        is_3d: bool,
        /// Number of bound layers/slices.
        layers: u32,
        /// Array layer stride in bytes.
        array_stride_b: u64,
        /// True when the backing VRAM allocation uses a compressible PTE kind.
        compressed: bool,
    },
    /// Pitch (linear) single-layer 2D color target.
    Linear {
        /// Base GPU VA.
        addr: u64,
        /// Row stride in bytes.
        stride_b: u32,
        /// Height in pixels.
        height: u32,
        /// `NV9097_SET_COLOR_TARGET_FORMAT_V_*`.
        ct_format: u32,
    },
}

/// Emits `SET_COLOR_TARGET_*` for target index `i` (`nvrm_emit_one_color_target`).
pub fn emit_color_target(p: &mut impl PushSink, i: u32, desc: ColorTargetDesc) {
    match desc {
        ColorTargetDesc::Disabled => {
            p.mthd(SUBC_3D, g3d::set_ct_a(i), &[0, 0, 64, 0, 0, 0, 1, 0, 0]);
        }
        ColorTargetDesc::Tiled {
            addr,
            width_el,
            height_sa,
            ct_format,
            y_log2,
            z_log2,
            is_3d,
            layers,
            array_stride_b,
            compressed,
        } => {
            let mem = bitpack_u32(u32::from(y_log2), 4, 7)
                | bitpack_u32(u32::from(z_log2), 8, 11)
                | bitpack_u32(u32::from(is_3d), 16, 16);
            p.mthd(
                SUBC_3D,
                g3d::set_ct_a(i),
                &[
                    high_u32(addr),
                    low_u32(addr),
                    width_el,
                    height_sa,
                    ct_format,
                    mem,
                    layers,
                    low_u32(array_stride_b >> 2),
                    0,
                ],
            );
            p.immd(
                SUBC_3D,
                g3d::set_color_compression(i),
                u32::from(compressed),
            );
        }
        ColorTargetDesc::Linear {
            addr,
            stride_b,
            height,
            ct_format,
        } => {
            let mem = bitpack_u32(1, 12, 12); // LAYOUT_PITCH
            p.mthd(
                SUBC_3D,
                g3d::set_ct_a(i),
                &[
                    high_u32(addr),
                    low_u32(addr),
                    stride_b,
                    height,
                    ct_format,
                    mem,
                    1,
                    0,
                    0,
                ],
            );
            p.immd(SUBC_3D, g3d::set_color_compression(i), 0);
        }
    }
}

/// Emits surface clip rectangle (`SET_SURFACE_CLIP_{HORIZONTAL,VERTICAL}`).
pub fn emit_surface_clip(p: &mut impl PushSink, width: u32, height: u32) {
    p.mthd(
        SUBC_3D,
        g3d::SET_SURFACE_CLIP_HORIZONTAL,
        &[bitpack_u32(width, 16, 31), bitpack_u32(height, 16, 31)],
    );
}

/// Emits `SET_CT_SELECT` with identity slot mapping `0..7` and `target_count`.
pub fn emit_ct_select(p: &mut impl PushSink, target_count: u32) {
    let mut v = bitpack_u32(target_count, 0, 3);
    for i in 0..8u32 {
        v |= bitpack_u32(i, 4 + i * 3, 6 + i * 3);
    }
    p.immd(SUBC_3D, g3d::SET_CT_SELECT, v);
}

/// Separate stencil target parameters (Blackwell `SET_ST_*`).
#[derive(Debug, Clone, Copy)]
pub struct StencilTargetDesc {
    /// Base GPU VA of the stencil plane level.
    pub addr: u64,
    /// Log2 GOB block height.
    pub y_log2: u8,
    /// Array layer stride in bytes.
    pub array_stride_b: u64,
    /// Row stride in stencil elements.
    pub width_el: u32,
    /// Level height in samples.
    pub height_sa: u32,
}

/// Depth/stencil target parameters (`nvrm_emit_zs_target`).
#[derive(Debug, Clone, Copy)]
pub struct ZsTargetDesc {
    /// Base GPU VA of the depth/stencil level.
    pub addr: u64,
    /// `NV9097_SET_ZT_FORMAT_V_*`.
    pub zs_format: u8,
    /// True when stencil lives in a separate Blackwell surface.
    pub separate_zs: bool,
    /// Log2 GOB block height.
    pub y_log2: u8,
    /// Array layer stride in bytes.
    pub array_stride_b: u64,
    /// Row stride in format elements.
    pub width_el: u32,
    /// Level height in samples.
    pub height_sa: u32,
    /// First bound array layer.
    pub first_layer: u32,
    /// Number of bound array layers.
    pub layers: u32,
    /// Separate stencil target parameters for Blackwell.
    pub stencil: Option<StencilTargetDesc>,
    /// True when the backing depth VRAM allocation uses a compressible PTE kind.
    pub compressed: bool,
}

/// Emits `SET_ZT_*` (and Blackwell `SET_ST_*`) for depth/stencil target.
pub fn emit_zs_target(p: &mut impl PushSink, cls_eng3d: u16, desc: Option<&ZsTargetDesc>) {
    let Some(zs) = desc else {
        p.immd(SUBC_3D, g3d::SET_ZT_SELECT, 0);
        return;
    };
    let fmt = if cls_eng3d >= class::BLACKWELL_A {
        u32::from(zs.zs_format)
            | if zs.separate_zs {
                g3d::ZT_FORMAT_STENCIL_IS_SEPARATE
            } else {
                0
            }
    } else {
        u32::from(zs.zs_format)
    };
    p.mthd(
        SUBC_3D,
        g3d::SET_ZT_A,
        &[
            high_u32(zs.addr),
            low_u32(zs.addr),
            fmt,
            bitpack_u32(u32::from(zs.y_log2), 4, 7),
            low_u32(zs.array_stride_b >> 2),
        ],
    );
    p.immd(SUBC_3D, g3d::SET_ZT_SELECT, 1);
    p.mthd(
        SUBC_3D,
        g3d::SET_ZT_SIZE_A,
        &[zs.width_el, zs.height_sa, zs.first_layer + zs.layers],
    );
    p.immd(SUBC_3D, g3d::SET_ZT_LAYER, zs.first_layer);
    p.immd(SUBC_3D, g3d::SET_Z_COMPRESSION, u32::from(zs.compressed));
    if cls_eng3d >= class::MAXWELL_B {
        p.immd(SUBC_3D, g3d::SET_ZT_SPARSE, 0);
    }
    if cls_eng3d >= class::BLACKWELL_A
        && let Some(st) = zs.stencil
    {
        p.mthd_addr64(SUBC_3D, g3d::SET_ST_A, st.addr);
        p.mthd(
            SUBC_3D,
            g3d::SET_ST_BLOCK_SIZE,
            &[
                bitpack_u32(u32::from(st.y_log2), 4, 7),
                low_u32(st.array_stride_b >> 2),
            ],
        );
        p.mthd(SUBC_3D, g3d::SET_ST_SIZE_A, &[st.width_el, st.height_sa]);
    }
}

/// Emits `SET_ANTI_ALIAS`, `SET_HYBRID_ANTI_ALIAS_CONTROL`, and `MAXWELL_B`+ standard sample
/// positions (`nvrm_emit_sample_layout`).
pub fn emit_sample_layout(
    p: &mut impl PushSink,
    cls_eng3d: u16,
    aa_mode: u32,
    samples: u32,
) -> Option<()> {
    p.immd(SUBC_3D, g3d::SET_ANTI_ALIAS, aa_mode);
    p.immd(SUBC_3D, g3d::SET_HYBRID_ANTI_ALIAS_CONTROL, 1);
    let words = standard_sample_positions_words(samples)?;
    if cls_eng3d >= class::MAXWELL_B {
        p.mthd(SUBC_3D, g3d::set_aa_sample_positions(0), &words);
    }
    Some(())
}

/// Parameters for [`emit_clear_surfaces`].
#[derive(Debug, Clone, Copy)]
pub struct ClearSurfacesParams {
    /// Clear color raw 32-bit components.
    pub color_ui: [u32; 4],
    /// Depth clear value.
    pub depth_f32: f32,
    /// Stencil clear value (`0..=255`).
    pub stencil: u32,
    /// Clear rectangle `[xmin, ymin, xmax, ymax]`.
    pub rect: [u32; 4],
    /// Layer count to clear for each color attachment (`0` = skip attachment).
    pub color_layers: [u32; MAX_RTS],
    /// Clear depth buffer flag.
    pub clear_z: bool,
    /// Clear stencil buffer flag.
    pub clear_s: bool,
    /// Layer count to clear for depth/stencil attachment.
    pub zs_layers: u32,
}

/// Emits clear setup and `CLEAR_SURFACE` methods (`nvrm_clear`).
pub fn emit_clear_surfaces(p: &mut impl PushSink, cls_eng3d: u16, c: &ClearSurfacesParams) {
    if c.clear_z {
        p.immd(SUBC_3D, g3d::SET_Z_CLEAR_VALUE, c.depth_f32.to_bits());
    }
    if c.clear_s {
        p.immd(SUBC_3D, g3d::SET_STENCIL_CLEAR_VALUE, c.stencil & 0xff);
    }
    emit_pascal_a_clear_begin(p, cls_eng3d);
    p.immd(SUBC_3D, g3d::SET_CLEAR_SURFACE_CONTROL, 1 << 4);
    p.mthd(SUBC_3D, g3d::SET_COLOR_CLEAR_VALUE_BASE, &c.color_ui);
    p.mthd(
        SUBC_3D,
        g3d::SET_CLEAR_RECT_HORIZONTAL,
        &[
            bitpack_u32(c.rect[0], 0, 15) | bitpack_u32(c.rect[2], 16, 31),
            bitpack_u32(c.rect[1], 0, 15) | bitpack_u32(c.rect[3], 16, 31),
        ],
    );
    for (i, &layers) in c.color_layers.iter().enumerate() {
        let mrt = const_u32_from_usize(i);
        for l in 0..layers {
            let v = 0x3c | bitpack_u32(mrt, 6, 9) | bitpack_u32(l, 10, 25);
            p.immd(SUBC_3D, g3d::CLEAR_SURFACE, v);
        }
    }
    if c.clear_z || c.clear_s {
        let base = u32::from(c.clear_z) | (u32::from(c.clear_s) << 1);
        for l in 0..c.zs_layers {
            p.immd(SUBC_3D, g3d::CLEAR_SURFACE, base | bitpack_u32(l, 10, 25));
        }
    }
    emit_pascal_a_clear_end(p, cls_eng3d);
}

/// Configures transient ZCULL region 0 for a freshly cleared single-layer depth target
/// (matching NVK's `nvk_CmdBeginRendering` ZCULL setup in `nvk_cmd_draw.c:1524-1586`).
pub fn emit_zcull_setup(p: &mut impl PushSink, zc: &ZcullRegion, zformat: ZcullZFormat) {
    p.immd(SUBC_3D, g3d::SET_ACTIVE_ZCULL_REGION, 0);
    // `SET_ZCULL_REGION_LOCATION` (start=0, count=aliquot_count) + `SET_ZCULL_REGION_ALIQUOTS`.
    p.mthd(
        SUBC_3D,
        g3d::SET_ZCULL_REGION_LOCATION,
        &[bitpack_u32(zc.aliquot_count, 16, 31), zc.aliquot_count],
    );
    // Transient region with no backing storage (`SET_ZCULL_STORAGE_A..D = 0`).
    p.mthd(SUBC_3D, g3d::SET_ZCULL_STORAGE_A, &[0, 0, 0, 0]);
    // `TYPE_Z_4X4 = 0`
    p.immd(SUBC_3D, g3d::SET_ZCULL_REGION_FORMAT, 0);
    // `SET_ZCULL_REGION_SIZE_{A,B,C}` + `SET_ZCULL_REGION_PIXEL_OFFSET_C`
    p.mthd(
        SUBC_3D,
        g3d::SET_ZCULL_REGION_SIZE_A,
        &[zc.width, zc.height, 1, 0],
    );
    // `SET_ZCULL_REGION_PIXEL_OFFSET_{A,B}`
    p.mthd(SUBC_3D, g3d::SET_ZCULL_REGION_PIXEL_OFFSET_A, &[zc.x, zc.y]);
    p.immd(
        SUBC_3D,
        g3d::SET_ZCULL_SUBREGION,
        1 | bitpack_u32(zc.normalized_aliquots, 4, 27),
    );
    // `SFUNC_NEVER`, `no_invalidate=false`, `force_match=false`, `sref=0`, `smask=0`
    p.immd(SUBC_3D, g3d::SET_ZCULL_CRITERION, 0);
    // `ZDIR_LESS (0)` | `zformat << 16`
    p.immd(
        SUBC_3D,
        g3d::SET_ZCULL_DIR_FORMAT,
        bitpack_u32(zformat.bits(), 16, 31),
    );
    let sr_n = usize_from_u32(zc.subregion_count).min(zc.subregions.len());
    p.non_inc(
        SUBC_3D,
        g3d::SET_ZCULL_SUBREGION_ALLOCATION,
        &zc.subregions[..sr_n],
    );
    p.immd(
        SUBC_3D,
        g3d::ASSIGN_ZCULL_SUBREGIONS,
        zc.subregion_algorithm,
    );
    // `ENABLE_TRUE (1) | TYPE_DEPTH_TEST (0 << 4)`
    p.immd(SUBC_3D, g3d::SET_ZCULL_SUBREGION_REPORT_TYPE, 1);
}

/// Conservatively clears the active ZCULL region for a full depth clear
/// (`nvk_cmd_draw.c:1692-1698`).
pub fn emit_zcull_clear(p: &mut impl PushSink) {
    p.immd(
        SUBC_3D,
        g3d::CLEAR_ZCULL_REGION,
        g3d::CLEAR_ZCULL_Z_CONSERVATIVE,
    );
}

/// Disables the active ZCULL region (`SET_ACTIVE_ZCULL_REGION = 0x3f`).
pub fn emit_zcull_disable(p: &mut impl PushSink) {
    p.immd(SUBC_3D, g3d::SET_ACTIVE_ZCULL_REGION, 0x3f);
}

// ---- Viewport, rasterizer, DSA & blend --------------------------------------

/// Viewport + scissor parameters (`nvrm_emit_viewport`).
#[derive(Debug, Clone, Copy)]
pub struct ViewportParams {
    /// Viewport scale `(x, y, z)`.
    pub scale: [f32; 3],
    /// Viewport translate `(x, y, z)`.
    pub translate: [f32; 3],
    /// True for `[0, 1]` clip Z (`clip_halfz`).
    pub clip_halfz: bool,
    /// True when both near and far depth clipping are enabled (`!z_clamp`).
    pub z_clip_both: bool,
    /// Active scissor box `[minx, miny, maxx, maxy]` when scissor test is enabled.
    pub scissor: Option<[u16; 4]>,
}

#[inline]
fn f32_to_u16_clamped(v: f32) -> u32 {
    let c = v.clamp(0.0, 65535.0);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [0.0, 65535.0]"
    )]
    let u = c as u32;
    u
}

/// Emits viewport scale/offset, clip box, Z-clip, and scissor (`nvrm_emit_viewport`).
pub fn emit_viewport(p: &mut impl PushSink, cls_eng3d: u16, vp: &ViewportParams) {
    p.mthd(
        SUBC_3D,
        g3d::set_vp_scale_x(0),
        &[
            vp.scale[0].to_bits(),
            vp.scale[1].to_bits(),
            vp.scale[2].to_bits(),
            vp.translate[0].to_bits(),
            vp.translate[1].to_bits(),
            vp.translate[2].to_bits(),
        ],
    );
    let xmin = (vp.translate[0] - vp.scale[0].abs()).clamp(0.0, 65535.0);
    let xmax = (vp.translate[0] + vp.scale[0].abs()).clamp(0.0, 65535.0);
    let ymin = (vp.translate[1] - vp.scale[1].abs()).clamp(0.0, 65535.0);
    let ymax = (vp.translate[1] + vp.scale[1].abs()).clamp(0.0, 65535.0);
    let zlo = if vp.clip_halfz {
        vp.translate[2]
    } else {
        vp.translate[2] - vp.scale[2]
    };
    let zhi = vp.translate[2] + vp.scale[2];
    let mut zmin = zlo.min(zhi).clamp(0.0, 1.0);
    let mut zmax = zlo.max(zhi).clamp(0.0, 1.0);
    if cls_eng3d < class::VOLTA_A && vp.z_clip_both {
        zmin = f32::NEG_INFINITY;
        zmax = f32::INFINITY;
    }
    p.mthd(
        SUBC_3D,
        g3d::set_vp_clip_horiz(0),
        &[
            bitpack_u32(f32_to_u16_clamped(xmin), 0, 15)
                | bitpack_u32(f32_to_u16_clamped(xmax - xmin), 16, 31),
            bitpack_u32(f32_to_u16_clamped(ymin), 0, 15)
                | bitpack_u32(f32_to_u16_clamped(ymax - ymin), 16, 31),
            zmin.to_bits(),
            zmax.to_bits(),
        ],
    );
    if cls_eng3d >= class::MAXWELL_B {
        let swz = bitpack_u32(0, 0, 2)
            | bitpack_u32(2, 4, 6)
            | bitpack_u32(4, 8, 10)
            | bitpack_u32(6, 12, 14);
        p.immd(SUBC_3D, g3d::set_vp_coord_swizzle(0), swz);
    }
    p.immd(SUBC_3D, g3d::SET_VIEWPORT_Z_CLIP, u32::from(vp.clip_halfz));
    if let Some(s) = vp.scissor {
        p.mthd(
            SUBC_3D,
            g3d::set_scissor_enable(0),
            &[
                1,
                bitpack_u32(u32::from(s[0]), 0, 15) | bitpack_u32(u32::from(s[2]), 16, 31),
                bitpack_u32(u32::from(s[1]), 0, 15) | bitpack_u32(u32::from(s[3]), 16, 31),
            ],
        );
    } else {
        p.immd(SUBC_3D, g3d::set_scissor_enable(0), 0);
    }
}

/// Bitflags for [`RasterizerParams`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RasterFlags(u32);

impl RasterFlags {
    /// `GL_MULTISAMPLE` enable.
    pub const MULTISAMPLE: u32 = 1 << 0;
    /// `GL_RASTERIZER_DISCARD` enable.
    pub const DISCARD: u32 = 1 << 1;
    /// Near depth clip enable.
    pub const DEPTH_CLIP_NEAR: u32 = 1 << 2;
    /// Far depth clip enable.
    pub const DEPTH_CLIP_FAR: u32 = 1 << 3;
    /// Flat shading enable.
    pub const FLATSHADE: u32 = 1 << 4;
    /// Counter-clockwise front face.
    pub const FRONT_CCW: u32 = 1 << 5;
    /// Polygon offset for points.
    pub const OFFSET_POINT: u32 = 1 << 6;
    /// Polygon offset for lines.
    pub const OFFSET_LINE: u32 = 1 << 7;
    /// Polygon offset for filled triangles.
    pub const OFFSET_TRI: u32 = 1 << 8;
    /// Polygon offset units already scaled.
    pub const OFFSET_UNSCALED: u32 = 1 << 9;
    /// First-vertex provoking convention.
    pub const FLATSHADE_FIRST: u32 = 1 << 10;
    /// Smooth (anti-aliased) lines.
    pub const LINE_SMOOTH: u32 = 1 << 11;
    /// Rectangular line rasterization.
    pub const LINE_RECTANGULAR: u32 = 1 << 12;

    /// Builds flags from a raw bitmask.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns true if `bit` is set.
    #[inline]
    #[must_use]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }
}

/// Rasterizer parameters (`nvrm_emit_rasterizer`).
#[derive(Debug, Clone, Copy)]
pub struct RasterizerParams {
    /// Boolean rasterizer switches.
    pub flags: RasterFlags,
    /// Front polygon fill mode (`PIPE_POLYGON_MODE_*`).
    pub fill_front: u32,
    /// Back polygon fill mode (`PIPE_POLYGON_MODE_*`).
    pub fill_back: u32,
    /// Cull face (`0 = none`, `1 = front`, `2 = back`, `3 = front_and_back`).
    pub cull_face: u32,
    /// Polygon offset slope scale.
    pub offset_scale: f32,
    /// Polygon offset constant units.
    pub offset_units: f32,
    /// Polygon offset clamp.
    pub offset_clamp: f32,
    /// Line width in pixels.
    pub line_width: f32,
    /// Point size in pixels.
    pub point_size: f32,
    /// Sample coverage mask (`low 16 bits`).
    pub sample_mask: u32,
}

/// Emits rasterizer state (`nvrm_emit_rasterizer`).
pub fn emit_rasterizer(p: &mut impl PushSink, cls_eng3d: u16, rs: &RasterizerParams) {
    let f = rs.flags;
    p.immd(
        SUBC_3D,
        g3d::SET_ANTI_ALIAS_ENABLE,
        u32::from(f.has(RasterFlags::MULTISAMPLE)),
    );
    p.immd(
        SUBC_3D,
        g3d::SET_RASTER_ENABLE,
        u32::from(!f.has(RasterFlags::DISCARD)),
    );

    let near = f.has(RasterFlags::DEPTH_CLIP_NEAR);
    let far = f.has(RasterFlags::DEPTH_CLIP_FAR);
    let z_clamp = !near || !far;
    let z_clip = near && far;
    let mut vcc = bitpack_u32(u32::from(!z_clamp), 0, 0)
        | bitpack_u32(if z_clip { 2 } else { 1 }, 1, 2)
        | bitpack_u32(1, 3, 3)
        | bitpack_u32(1, 4, 4)
        | bitpack_u32(if z_clip { 3 } else { 2 }, 11, 13);
    if cls_eng3d >= class::VOLTA_A && z_clamp {
        vcc |= bitpack_u32(1, 16, 17);
    }
    p.immd(SUBC_3D, g3d::SET_VIEWPORT_CLIP_CONTROL, vcc);
    p.immd(
        SUBC_3D,
        g3d::SET_SHADE_MODE,
        if f.has(RasterFlags::FLATSHADE) {
            0x1D00
        } else {
            0x1D01
        },
    );
    p.mthd(
        SUBC_3D,
        g3d::SET_FRONT_POLYGON_MODE,
        &[polygon_mode(rs.fill_front), polygon_mode(rs.fill_back)],
    );
    p.immd(SUBC_3D, g3d::OGL_SET_CULL, u32::from(rs.cull_face != 0));
    if rs.cull_face != 0 {
        let cf = match rs.cull_face {
            1 => g3d::CULL_FACE_FRONT,
            2 => g3d::CULL_FACE_BACK,
            _ => g3d::CULL_FACE_FRONT_AND_BACK,
        };
        p.immd(SUBC_3D, g3d::OGL_SET_CULL_FACE, cf);
    }
    p.immd(
        SUBC_3D,
        g3d::OGL_SET_FRONT_FACE,
        if f.has(RasterFlags::FRONT_CCW) {
            g3d::FRONT_FACE_CCW
        } else {
            g3d::FRONT_FACE_CW
        },
    );
    let off_pt = f.has(RasterFlags::OFFSET_POINT);
    let off_ln = f.has(RasterFlags::OFFSET_LINE);
    let off_tr = f.has(RasterFlags::OFFSET_TRI);
    p.mthd(
        SUBC_3D,
        g3d::SET_POLY_OFFSET_POINT,
        &[u32::from(off_pt), u32::from(off_ln), u32::from(off_tr)],
    );
    if off_tr || off_ln || off_pt {
        let bias = if f.has(RasterFlags::OFFSET_UNSCALED) {
            rs.offset_units
        } else {
            rs.offset_units * 2.0
        };
        p.immd(SUBC_3D, g3d::SET_DEPTH_BIAS_CONTROL, 1);
        p.immd(
            SUBC_3D,
            g3d::SET_SLOPE_SCALE_DEPTH_BIAS,
            rs.offset_scale.to_bits(),
        );
        p.immd(SUBC_3D, g3d::SET_DEPTH_BIAS, bias.to_bits());
        p.immd(
            SUBC_3D,
            g3d::SET_DEPTH_BIAS_CLAMP,
            rs.offset_clamp.to_bits(),
        );
    }
    emit_rasterizer_lines_and_mask(p, rs);
}

fn emit_rasterizer_lines_and_mask(p: &mut impl PushSink, rs: &RasterizerParams) {
    let f = rs.flags;
    p.immd(
        SUBC_3D,
        g3d::SET_PROVOKING_VERTEX,
        u32::from(!f.has(RasterFlags::FLATSHADE_FIRST)),
    );
    let line_smooth = f.has(RasterFlags::LINE_SMOOTH);
    p.immd(
        SUBC_3D,
        g3d::SET_LINE_MULTISAMPLE_OVERRIDE,
        u32::from(line_smooth || !f.has(RasterFlags::LINE_RECTANGULAR)),
    );
    p.immd(SUBC_3D, g3d::SET_ANTI_ALIASED_LINE, u32::from(line_smooth));
    p.immd(SUBC_3D, g3d::SET_LINE_WIDTH_FLOAT, rs.line_width.to_bits());
    p.immd(
        SUBC_3D,
        g3d::SET_ALIASED_LINE_WIDTH_FLOAT,
        rs.line_width.to_bits(),
    );
    p.immd(SUBC_3D, g3d::SET_POINT_SIZE, rs.point_size.to_bits());
    let sm = rs.sample_mask & 0xffff;
    p.mthd(SUBC_3D, g3d::SET_SAMPLE_MASK_X0_Y0, &[sm, sm, sm, sm]);
}

/// Stencil side parameters.
#[derive(Debug, Clone, Copy)]
pub struct StencilSideParams {
    /// Operation on stencil fail (`PIPE_STENCIL_OP_*`).
    pub fail_op: u32,
    /// Operation on depth fail (`PIPE_STENCIL_OP_*`).
    pub zfail_op: u32,
    /// Operation on depth pass (`PIPE_STENCIL_OP_*`).
    pub zpass_op: u32,
    /// Comparison function (`PIPE_FUNC_*`).
    pub func: u32,
    /// Stencil reference value.
    pub ref_val: u8,
    /// Stencil compare read mask.
    pub valuemask: u8,
    /// Stencil write mask.
    pub writemask: u8,
}

/// Per-target blend parameters.
#[derive(Debug, Clone, Copy)]
pub struct RtBlendParams {
    /// Blend enabled for this render target (already cleared for integer formats).
    pub enable: bool,
    /// RGB blend equation (`PIPE_BLEND_*`).
    pub rgb_func: u32,
    /// RGB source factor (`PIPE_BLENDFACTOR_*`).
    pub rgb_src_factor: u32,
    /// RGB destination factor (`PIPE_BLENDFACTOR_*`).
    pub rgb_dst_factor: u32,
    /// Alpha blend equation (`PIPE_BLEND_*`).
    pub alpha_func: u32,
    /// Alpha source factor (`PIPE_BLENDFACTOR_*`).
    pub alpha_src_factor: u32,
    /// Alpha destination factor (`PIPE_BLENDFACTOR_*`).
    pub alpha_dst_factor: u32,
    /// Color write mask (`PIPE_MASK_*`).
    pub colormask: u8,
}

/// Bitflags for [`DsaBlendParams`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DsaBlendFlags(u32);

impl DsaBlendFlags {
    /// Depth test enabled.
    pub const DEPTH_ENABLE: u32 = 1 << 0;
    /// Depth write enabled.
    pub const DEPTH_WRITE: u32 = 1 << 1;
    /// Stencil test enabled.
    pub const STENCIL_ENABLE: u32 = 1 << 2;
    /// Alpha-to-coverage enabled.
    pub const ALPHA_TO_COVERAGE: u32 = 1 << 3;
    /// Alpha-to-one enabled.
    pub const ALPHA_TO_ONE: u32 = 1 << 4;

    /// Builds flags from a raw bitmask.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns true if `bit` is set.
    #[inline]
    #[must_use]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }
}

/// Depth/stencil/blend parameters (`nvrm_emit_dsa_blend`).
#[derive(Debug, Clone, Copy)]
pub struct DsaBlendParams {
    /// Depth, stencil, and MSAA alpha-control switches.
    pub flags: DsaBlendFlags,
    /// Depth comparison function (`PIPE_FUNC_*`).
    pub depth_func: u32,
    /// Front-face stencil state.
    pub stencil_front: StencilSideParams,
    /// Back-face stencil state.
    pub stencil_back: StencilSideParams,
    /// Per-target blend and write-mask state.
    pub rt: [RtBlendParams; MAX_RTS],
    /// Constant blend color `(r, g, b, a)`.
    pub blend_color: [f32; 4],
}

/// Emits depth/stencil/blend state (`nvrm_emit_dsa_blend`).
pub fn emit_dsa_blend(p: &mut impl PushSink, s: &DsaBlendParams) -> Option<()> {
    let depth_en = s.flags.has(DsaBlendFlags::DEPTH_ENABLE);
    let depth_wr = s.flags.has(DsaBlendFlags::DEPTH_WRITE);
    let stencil_en = s.flags.has(DsaBlendFlags::STENCIL_ENABLE);

    p.immd(SUBC_3D, g3d::SET_DEPTH_TEST, u32::from(depth_en));
    p.immd(
        SUBC_3D,
        g3d::SET_DEPTH_WRITE,
        u32::from(depth_en && depth_wr),
    );
    if depth_en {
        p.immd(SUBC_3D, g3d::SET_DEPTH_FUNC, 0x200 + s.depth_func);
    }
    p.immd(SUBC_3D, g3d::SET_DEPTH_BOUNDS_TEST, 0);
    p.immd(SUBC_3D, g3d::SET_STENCIL_TEST, u32::from(stencil_en));
    if stencil_en {
        let front = &s.stencil_front;
        let back = &s.stencil_back;
        p.mthd(
            SUBC_3D,
            g3d::SET_STENCIL_OP_FAIL,
            &[
                stencil_op(front.fail_op)?,
                stencil_op(front.zfail_op)?,
                stencil_op(front.zpass_op)?,
                0x200 + front.func,
                u32::from(front.ref_val),
                u32::from(front.valuemask),
                u32::from(front.writemask),
            ],
        );
        p.mthd(
            SUBC_3D,
            g3d::SET_BACK_STENCIL_OP_FAIL,
            &[
                stencil_op(back.fail_op)?,
                stencil_op(back.zfail_op)?,
                stencil_op(back.zpass_op)?,
                0x200 + back.func,
            ],
        );
        p.mthd(
            SUBC_3D,
            g3d::SET_BACK_STENCIL_FUNC_REF,
            &[
                u32::from(back.ref_val),
                u32::from(back.writemask),
                u32::from(back.valuemask),
            ],
        );
    }

    p.immd(
        SUBC_3D,
        g3d::SET_ANTI_ALIAS_ALPHA_CONTROL,
        u32::from(s.flags.has(DsaBlendFlags::ALPHA_TO_COVERAGE))
            | (u32::from(s.flags.has(DsaBlendFlags::ALPHA_TO_ONE)) << 4),
    );
    let common_mask = s.rt[1..].iter().all(|r| r.colormask == s.rt[0].colormask);
    p.immd(
        SUBC_3D,
        g3d::SET_SINGLE_CT_WRITE_CONTROL,
        u32::from(common_mask),
    );
    for (i, rt) in s.rt.iter().enumerate() {
        let idx = const_u32_from_usize(i);
        p.immd(SUBC_3D, g3d::set_blend(idx), u32::from(rt.enable));
        if rt.enable {
            p.mthd(
                SUBC_3D,
                g3d::set_blend_per_target_sep_alpha(idx),
                &[
                    1,
                    blend_op(rt.rgb_func)?,
                    blend_factor(rt.rgb_src_factor)?,
                    blend_factor(rt.rgb_dst_factor)?,
                    blend_op(rt.alpha_func)?,
                    blend_factor(rt.alpha_src_factor)?,
                    blend_factor(rt.alpha_dst_factor)?,
                ],
            );
        }
        let m = u32::from(rt.colormask);
        let cw = u32::from((m & PIPE_MASK_R) != 0)
            | (u32::from((m & PIPE_MASK_G) != 0) << 4)
            | (u32::from((m & PIPE_MASK_B) != 0) << 8)
            | (u32::from((m & PIPE_MASK_A) != 0) << 12);
        p.immd(SUBC_3D, g3d::set_ct_write(idx), cw);
    }
    p.mthd(
        SUBC_3D,
        g3d::SET_BLEND_CONST_RED,
        &[
            s.blend_color[0].to_bits(),
            s.blend_color[1].to_bits(),
            s.blend_color[2].to_bits(),
            s.blend_color[3].to_bits(),
        ],
    );
    Some(())
}

// ---- Shaders ----------------------------------------------------------------

/// Disables unused graphics pipeline stages (`nvrm_emit_shaders`).
pub fn emit_unused_shaders_off(p: &mut impl PushSink, has_gs: bool) {
    for &st in &[0u32, 2, 3, 4] {
        if st == 4 && has_gs {
            continue;
        }
        p.immd(SUBC_3D, g3d::set_pipeline_shader(st), bitpack_u32(st, 4, 7));
    }
}

/// Bitflags for [`ShaderEmitParams`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ShaderEmitFlags(u32);

impl ShaderEmitFlags {
    /// True if this is the final active VTG stage (VS when no GS, or GS).
    pub const LAST_VTG: u32 = 1 << 0;
    /// Fragment shader mandates early fragment tests.
    pub const EARLY_FRAGMENT_TESTS: u32 = 1 << 1;
    /// Fragment shader uses post-depth coverage.
    pub const POST_DEPTH_COVERAGE: u32 = 1 << 2;
    /// Fragment shader writes `gl_FragDepth`.
    pub const WRITES_DEPTH: u32 = 1 << 3;
    /// VTG shader writes `gl_Layer`.
    pub const WRITES_LAYER: u32 = 1 << 4;
    /// VTG shader writes VPRS table index.
    pub const WRITES_VPRS: u32 = 1 << 5;

    /// Builds flags from a raw bitmask.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns true if `bit` is set.
    #[inline]
    #[must_use]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }
}

/// Parameters for emitting one bound graphics pipeline shader (`nvrm_emit_shader`).
#[derive(Debug, Clone, Copy)]
pub struct ShaderEmitParams<'a> {
    /// Graphics pipeline stage.
    pub stage: GfxStage,
    /// Shader program header GPU address (or heap-relative offset pre-Volta).
    pub hdr_addr: u64,
    /// Hardware GPR count from NAK.
    pub num_gprs: u8,
    /// Boolean stage properties.
    pub flags: ShaderEmitFlags,
    /// Enabled clip plane bitmask.
    pub clip_enable: u8,
    /// Enabled cull plane bitmask.
    pub cull_enable: u8,
    /// Transform-feedback stream select per buffer.
    pub xfb_stream: [u8; 4],
    /// Transform-feedback varying component count per buffer.
    pub xfb_attr_count: [u8; 4],
    /// Transform-feedback vertex stride in bytes per buffer.
    pub xfb_stride: [u16; 4],
    /// Packed transform-feedback varying layout dwords per buffer.
    pub xfb_attr_words: [&'a [u32]; 4],
}

/// Emits one graphics pipeline stage (`nvrm_emit_shader`).
pub fn emit_shader(p: &mut impl PushSink, cls_eng3d: u16, s: &ShaderEmitParams<'_>) {
    let idx = s.stage.pipeline_slot();
    p.immd(
        SUBC_3D,
        g3d::set_pipeline_shader(idx),
        1 | bitpack_u32(idx, 4, 7),
    );
    if cls_eng3d >= class::VOLTA_A {
        p.mthd_addr64(SUBC_3D, g3d::set_pipeline_program_addr_a(idx), s.hdr_addr);
    } else {
        p.immd(SUBC_3D, g3d::set_pipeline_program(idx), low_u32(s.hdr_addr));
    }
    p.mthd(
        SUBC_3D,
        g3d::set_pipeline_reg_count(idx),
        &[u32::from(s.num_gprs), s.stage.bind_group()],
    );

    if s.stage == GfxStage::Fragment {
        let knob_a = bitpack_u32(0x10, 0, 7)
            | bitpack_u32(0x40, 8, 15)
            | bitpack_u32(0x16, 16, 23)
            | bitpack_u32(0x20, 24, 31);
        p.mthd(SUBC_3D, g3d::SET_SUBTILING_PERF_KNOB_A, &[knob_a, 0x20]);
        p.immd(
            SUBC_3D,
            g3d::SET_API_MANDATED_EARLY_Z,
            u32::from(s.flags.has(ShaderEmitFlags::EARLY_FRAGMENT_TESTS)),
        );
        if cls_eng3d >= class::MAXWELL_B {
            p.immd(
                SUBC_3D,
                g3d::SET_POST_Z_PS_IMASK,
                u32::from(s.flags.has(ShaderEmitFlags::POST_DEPTH_COVERAGE)),
            );
        }
        let wd = u32::from(s.flags.has(ShaderEmitFlags::WRITES_DEPTH));
        p.immd(SUBC_3D, g3d::SET_ZCULL_BOUNDS, wd | (wd << 4));
        return;
    }
    if !s.flags.has(ShaderEmitFlags::LAST_VTG) {
        return;
    }

    p.immd(
        SUBC_3D,
        g3d::SET_RT_LAYER,
        u32::from(s.flags.has(ShaderEmitFlags::WRITES_LAYER)) << 16,
    );
    if cls_eng3d >= class::AMPERE_B {
        let src = if s.flags.has(ShaderEmitFlags::WRITES_VPRS) {
            1
        } else {
            g3d::VPRS_SOURCE_CONSTANT
        };
        p.immd(SUBC_3D, g3d::SET_VPRS_TABLE_SELECT, src);
    }
    p.immd(
        SUBC_3D,
        g3d::SET_USER_CLIP_ENABLE,
        u32::from(s.clip_enable | s.cull_enable),
    );
    let mut clip_op = 0u32;
    for plane in 0..8u32 {
        if ((u32::from(s.cull_enable) >> plane) & 1) != 0 {
            clip_op |= 1 << (plane * 4);
        }
    }
    p.immd(SUBC_3D, g3d::SET_USER_CLIP_OP, clip_op);

    for b in 0..4usize {
        let bi = const_u32_from_usize(b);
        p.mthd(
            SUBC_3D,
            g3d::set_so_control_stream(bi),
            &[
                u32::from(s.xfb_stream[b]),
                u32::from(s.xfb_attr_count[b]),
                u32::from(s.xfb_stride[b]),
            ],
        );
        if s.xfb_attr_count[b] > 0 {
            let nwords = usize::from(s.xfb_attr_count[b]).div_ceil(4);
            p.mthd(
                SUBC_3D,
                g3d::set_so_layout_select(bi, 0),
                &s.xfb_attr_words[b][..nwords],
            );
        }
    }
}

// ---- Vertex streams, index buffer & draws -----------------------------------

/// Emits one active `SET_VERTEX_ATTRIBUTE_A(attr)` (`nvrm_emit_vertex`).
pub fn emit_vertex_attr(
    p: &mut impl PushSink,
    attr: u32,
    stream: u32,
    offset: u32,
    widths: u32,
    num_type: u32,
    swap_rb: bool,
) {
    let w = bitpack_u32(stream, 0, 4)
        | bitpack_u32(offset, 7, 20)
        | bitpack_u32(widths, 21, 26)
        | bitpack_u32(num_type, 27, 29)
        | bitpack_u32(u32::from(swap_rb), 31, 31);
    p.immd(SUBC_3D, g3d::set_vertex_attr_a(attr), w);
}

/// Emits one vertex stream binding (or disables it when `binding` is `None`).
pub fn emit_vertex_stream(
    p: &mut impl PushSink,
    cls_eng3d: u16,
    zero_page_va: u64,
    stream: u32,
    binding: Option<(u64, u32, u32, u32)>,
) {
    let Some((mut addr, size, stride, divisor)) = binding else {
        p.immd(SUBC_3D, g3d::set_vs_format(stream), 0);
        return;
    };
    if size == 0 && cls_eng3d < class::TURING_A {
        addr = zero_page_va;
    }
    let fmt = bitpack_u32(stride, 0, 11) | (1 << 12);
    p.mthd(
        SUBC_3D,
        g3d::set_vs_format(stream),
        &[fmt, high_u32(addr), low_u32(addr)],
    );
    if cls_eng3d >= class::TURING_A {
        p.mthd(SUBC_3D, g3d::set_vs_size_a(stream), &[0, size]);
    } else {
        let end = addr.wrapping_add(u64::from(size)).wrapping_sub(1);
        p.mthd_addr64(SUBC_3D, g3d::set_vs_limit_a(stream), end);
    }
    p.immd(
        SUBC_3D,
        g3d::set_vs_instance_a(stream),
        u32::from(divisor != 0),
    );
    p.immd(SUBC_3D, g3d::set_vs_freq(stream), divisor);
}

/// Emits index buffer binding (`SET_INDEX_BUFFER_*` + Turing+ `SET_INDEX_BUFFER_SIZE_*`).
pub fn emit_index_buffer(
    p: &mut impl PushSink,
    cls_eng3d: u16,
    zero_page_va: u64,
    mut addr: u64,
    size: u32,
    index_size: u8,
) {
    let idx_code = match index_size {
        1 => g3d::INDEX_SIZE_1B,
        2 => g3d::INDEX_SIZE_2B,
        _ => g3d::INDEX_SIZE_4B,
    };
    if size == 0 && cls_eng3d < class::TURING_A {
        addr = zero_page_va;
    }
    if cls_eng3d >= class::TURING_A {
        p.mthd_addr64(SUBC_3D, g3d::SET_INDEX_BUFFER_A, addr);
        p.mthd(SUBC_3D, g3d::SET_INDEX_BUFFER_SIZE_A, &[0, size]);
        p.immd(SUBC_3D, g3d::SET_INDEX_BUFFER_E, idx_code);
    } else {
        let end = addr.wrapping_add(u64::from(size)).wrapping_sub(1);
        p.mthd(
            SUBC_3D,
            g3d::SET_INDEX_BUFFER_A,
            &[
                high_u32(addr),
                low_u32(addr),
                high_u32(end),
                low_u32(end),
                idx_code,
            ],
        );
    }
}

/// Emits primitive restart enable/index and global base instance index.
pub fn emit_draw_preamble(
    p: &mut impl PushSink,
    primitive_restart: bool,
    restart_index: u32,
    start_instance: u32,
) {
    p.immd(
        SUBC_3D,
        g3d::SET_DA_PRIMITIVE_RESTART,
        u32::from(primitive_restart),
    );
    if primitive_restart {
        p.immd(SUBC_3D, g3d::SET_DA_PRIMITIVE_RESTART_INDEX, restart_index);
    }
    p.immd(SUBC_3D, g3d::SET_GLOBAL_BASE_INSTANCE_INDEX, start_instance);
}

/// Parameters for [`emit_draw_direct`].
#[derive(Debug, Clone, Copy)]
pub struct DirectDrawParams {
    /// Hardware primitive topology (`NV9097_BEGIN_OP_*`).
    pub op: u32,
    /// True for indexed draws (`DRAW_INDEX_BUFFER`).
    pub indexed: bool,
    /// Draw index passed to pre-`PASCAL_B` MME instanced draw macro (`drawid_offset + d`).
    pub draw_id: u32,
    /// First vertex or first index.
    pub start: u32,
    /// Vertex or index count.
    pub count: u32,
    /// Base vertex bias (indexed draws only).
    pub index_bias: i32,
    /// Base instance index.
    pub start_instance: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
}

/// Emits a direct (non-indirect) draw call for one span.
pub fn emit_draw_direct(p: &mut impl PushSink, cls_eng3d: u16, d: &DirectDrawParams) {
    let hw_instancing = cls_eng3d >= class::PASCAL_B;
    let mme_instancing = !hw_instancing && d.instance_count > 1;
    let base_vertex = if d.indexed {
        d.index_bias.cast_unsigned()
    } else {
        0
    };

    if mme_instancing {
        let macro_id = if d.indexed {
            MmeMacro::DrawIndexed
        } else {
            MmeMacro::Draw
        };
        p.mthd(SUBC_3D, crate::mme::mme_scratch_draw_begin_mthd(), &[d.op]);
        p.begin_one_inc(SUBC_3D, g3d::call_mme_macro(macro_id.index()));
        p.inline_data(d.draw_id);
        p.inline_data(d.count);
        p.inline_data(d.instance_count);
        p.inline_data(d.start);
        if d.indexed {
            p.inline_data(base_vertex);
        }
        p.inline_data(d.start_instance);
    } else if hw_instancing {
        p.immd(SUBC_3D, g3d::SET_GLOBAL_BASE_VERTEX_INDEX, base_vertex);
        p.immd(SUBC_3D, g3d::SET_VERTEX_ID_BASE, base_vertex);
        p.immd(SUBC_3D, g3d::SET_INSTANCE_COUNT, d.instance_count);
        p.immd(SUBC_3D, g3d::BEGIN, d.op | g3d::BEGIN_INSTANCE_ITERATE);
        if d.indexed {
            p.mthd(SUBC_3D, g3d::SET_INDEX_BUFFER_F, &[d.start, d.count]);
        } else {
            p.mthd(SUBC_3D, g3d::SET_VERTEX_ARRAY_START, &[d.start, d.count]);
        }
        p.immd(SUBC_3D, g3d::END, 0);
    } else {
        p.immd(SUBC_3D, g3d::SET_GLOBAL_BASE_VERTEX_INDEX, base_vertex);
        p.immd(SUBC_3D, g3d::SET_VERTEX_ID_BASE, base_vertex);
        for inst in 0..d.instance_count {
            let inst_bit = if inst == 0 {
                g3d::BEGIN_INSTANCE_FIRST
            } else {
                g3d::BEGIN_INSTANCE_SUBSEQUENT
            };
            p.immd(SUBC_3D, g3d::BEGIN, d.op | inst_bit);
            if d.indexed {
                p.mthd(SUBC_3D, g3d::SET_INDEX_BUFFER_F, &[d.start, d.count]);
            } else {
                p.mthd(SUBC_3D, g3d::SET_VERTEX_ARRAY_START, &[d.start, d.count]);
            }
            p.immd(SUBC_3D, g3d::END, 0);
        }
    }
}

/// Emits a Turing+ MME DMA indirect draw call (`nvrm_draw_vbo`).
pub fn emit_draw_indirect_turing(
    p: &mut impl PushSink,
    cls_eng3d: u16,
    op: u32,
    indexed: bool,
    indirect_addr: u64,
    draw_count: u32,
    stride: u32,
) {
    let begin_word = if cls_eng3d >= class::PASCAL_B {
        op | g3d::BEGIN_INSTANCE_ITERATE
    } else {
        op
    };
    let macro_id = if indexed {
        MmeMacro::DrawIndexedIndirect
    } else {
        MmeMacro::DrawIndirect
    };
    p.one_inc(
        SUBC_3D,
        g3d::call_mme_macro(macro_id.index()),
        &[
            begin_word,
            high_u32(indirect_addr),
            low_u32(indirect_addr),
            draw_count,
            stride,
        ],
    );
}

/// Emits the `DRAW_BEGIN` scratch write before pre-Turing indirect draw chunks.
pub fn emit_draw_indirect_pre_turing_setup(p: &mut impl PushSink, cls_eng3d: u16, op: u32) {
    let begin_word = if cls_eng3d >= class::PASCAL_B {
        op | g3d::BEGIN_INSTANCE_ITERATE
    } else {
        op
    };
    p.mthd(
        SUBC_3D,
        crate::mme::mme_scratch_draw_begin_mthd(),
        &[begin_word],
    );
}

/// Starts one pre-Turing indirect draw MME chunk; caller inserts the `NO_PREFETCH` GPFIFO entry.
pub fn emit_draw_indirect_pre_turing_chunk_hdr(
    p: &mut impl PushSink,
    indexed: bool,
    count: u32,
    pad_dw: u32,
    range_dw: u32,
) {
    let macro_id = if indexed {
        MmeMacro::DrawIndexedIndirect
    } else {
        MmeMacro::DrawIndirect
    };
    p.begin_one_inc(SUBC_3D, g3d::call_mme_macro(macro_id.index()));
    p.inline_data(count);
    p.inline_data(pad_dw);
    p.update_last_count(range_dw);
}

/// Emits Turing+ MME DMA indirect compute dispatch call (`nvrm_launch_grid`).
pub fn emit_dispatch_indirect_turing(
    p: &mut impl PushSink,
    cls_compute: u16,
    dispatch_addr: u64,
    desc_addr: u64,
    qmd_addr: u64,
) {
    if cls_compute < class::BLACKWELL_COMPUTE_A {
        p.immd(
            SUBC_3D,
            g3d::SET_MME_DATA_FIFO_CONFIG,
            g3d::MME_FIFO_SIZE_4KB,
        );
    }
    p.one_inc(
        SUBC_3D,
        g3d::call_mme_macro(MmeMacro::DispatchIndirect.index()),
        &[
            high_u32(dispatch_addr),
            low_u32(dispatch_addr),
            high_u32(desc_addr),
            low_u32(desc_addr),
            high_u32(qmd_addr),
            low_u32(qmd_addr),
        ],
    );
}

/// Starts pre-Turing indirect compute dispatch; caller inserts the 12-byte `NO_PREFETCH` entry.
pub fn emit_dispatch_indirect_pre_turing_hdr(p: &mut impl PushSink) {
    p.immd_word(SUBC_3D, host::SET_REFERENCE, 0);
    p.begin_one_inc(
        SUBC_3D,
        g3d::call_mme_macro(MmeMacro::DispatchIndirect.index()),
    );
    p.update_last_count(3);
}

/// Finishes pre-Turing indirect compute dispatch inline words after the `NO_PREFETCH` entry.
pub fn emit_dispatch_indirect_pre_turing_tail(
    p: &mut impl PushSink,
    desc_addr: u64,
    qmd_addr: u64,
) {
    p.inline_data(high_u32(desc_addr));
    p.inline_data(low_u32(desc_addr));
    p.inline_data(high_u32(qmd_addr));
    p.inline_data(low_u32(qmd_addr));
}

/// Emits the compute QMD PCAS launch sequence and post-dispatch shader-data flush.
pub fn emit_dispatch_pcas(p: &mut impl PushSink, cls_compute: u16, qmd_addr: u64) {
    p.immd(
        SUBC_COMPUTE,
        compute::SET_RENDER_ENABLE_OVERRIDE,
        compute::RENDER_ENABLE_ALWAYS,
    );
    p.mthd(
        SUBC_COMPUTE,
        compute::SEND_PCAS_A,
        &[low_u32(qmd_addr >> 8)],
    );
    if cls_compute <= class::TURING_COMPUTE_A {
        p.immd(
            SUBC_COMPUTE,
            compute::SEND_SIGNALING_PCAS_B,
            compute::PCAS_INVALIDATE_SCHEDULE,
        );
    } else {
        p.immd(
            SUBC_COMPUTE,
            compute::SEND_SIGNALING_PCAS2_B,
            compute::PCAS2_INVALIDATE_COPY_SCHEDULE,
        );
    }
    p.immd(SUBC_COMPUTE, compute::SET_RENDER_ENABLE_OVERRIDE, 0);
    emit_flush_shader_data(p);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::push::{VecPush, hdr_immd, hdr_incr, hdr_one_inc};

    #[test]
    fn zero_page_i2m_emits_exact_header_and_1024_zeros() {
        let mut p = VecPush::new();
        emit_zero_page_i2m(&mut p, 0x0001_0002_0000);
        let w = p.as_slice();
        assert_eq!(w.len(), 5 + 2 + 1 + 1024);
        assert_eq!(w[0], hdr_incr(SUBC_3D, g3d::LINE_LENGTH_IN, 4));
        assert_eq!(w[1..5], [4096, 1, 0x1, 0x0002_0000]);
        assert_eq!(w[5..7], [hdr_incr(SUBC_3D, g3d::LAUNCH_DMA, 1), 0x11]);
        assert!(w[8..].iter().all(|&x| x == 0));
    }

    #[test]
    fn pascal_a_clear_bracket_emits_only_for_pascal_a() {
        let mut p = VecPush::new();
        emit_pascal_a_clear_begin(&mut p, class::PASCAL_A);
        emit_pascal_a_clear_end(&mut p, class::PASCAL_A);
        assert_eq!(p.as_slice(), &[0x8001_03d8, 0x8001_03e0, 0x8000_03d8]);

        let mut p2 = VecPush::new();
        emit_pascal_a_clear_begin(&mut p2, class::BLACKWELL_A);
        emit_pascal_a_clear_end(&mut p2, class::BLACKWELL_A);
        assert_eq!(p2.as_slice(), &[0u32; 0][..]);
    }

    #[test]
    fn invalidates_emits_only_requested_bits() {
        let mut p = VecPush::new();
        emit_invalidates(&mut p, Inval::EMPTY);
        assert_eq!(p.as_slice(), &[0u32; 0][..]);

        emit_invalidates(&mut p, Inval::INSTR);
        assert_eq!(
            p.as_slice(),
            &[hdr_immd(SUBC_3D, g3d::INVALIDATE_SHADER_CACHES_NO_WFI, 0x1)]
        );

        let mut p2 = VecPush::new();
        emit_invalidates(&mut p2, Inval::BATCH);
        assert_eq!(
            p2.as_slice(),
            &[
                hdr_immd(SUBC_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 0),
                hdr_immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0),
                hdr_immd(SUBC_3D, g3d::INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0),
                hdr_immd(SUBC_3D, g3d::INVALIDATE_SHADER_CACHES_NO_WFI, 0x1010),
            ]
        );
    }

    #[test]
    fn drv_cb_load_emits_selector_and_runs_only_for_changes() {
        let target = DrvCbTarget {
            drv_cb_va: 0x10_0000,
            stage: GfxStage::Vertex,
            base_b: 0,
        };
        let mut p = VecPush::new();
        let mut shadow = [0u32; 8];
        let mut valid = 0u32;
        let mut runs = Vec::new();
        emit_drv_cb_load(
            &mut p,
            target,
            &mut shadow,
            &mut valid,
            &[11, 22, 33],
            &mut runs,
        );
        assert_eq!(
            p.as_slice(),
            &[
                hdr_incr(SUBC_3D, g3d::SET_CB_SELECTOR_A, 3),
                DRV_CB_UNIFORM_B,
                0,
                0x10_0000,
                hdr_one_inc(SUBC_3D, g3d::LOAD_CB_OFFSET, 4),
                0,
                11,
                22,
                33,
            ]
        );

        let mut p2 = VecPush::new();
        emit_drv_cb_load(
            &mut p2,
            target,
            &mut shadow,
            &mut valid,
            &[11, 22, 33],
            &mut runs,
        );
        assert_eq!(p2.as_slice(), &[0u32; 0][..]);
    }

    #[test]
    fn init_3d_golden_for_blackwell_and_maxwell() {
        let bw = ChannelInitInfo {
            cls_eng3d: class::BLACKWELL_A,
            cls_compute: class::BLACKWELL_COMPUTE_A,
            cls_copy: class::BLACKWELL_DMA_COPY_B,
            max_warps_per_mp: 48,
            mp_per_tpc: 2,
            shader_base: 0x1_0000_0000,
            zero_page_va: 0x2_0000_0000,
        };
        let mut p = VecPush::new();
        emit_3d_init(&mut p, &bw, [&[0]; 6]);
        assert_eq!(p.as_slice()[0..2], [hdr_incr(SUBC_3D, 0, 1), 0xCD97]);
        assert_eq!(p.as_slice()[2..4], [hdr_incr(SUBC_COPY, 0, 1), 0xCAB5]);
        assert_eq!(p.as_slice()[4..6], [hdr_incr(SUBC_COMPUTE, 0, 1), 0xCDC0]);

        let mx = ChannelInitInfo {
            cls_eng3d: class::MAXWELL_A,
            cls_compute: class::MAXWELL_COMPUTE_A,
            cls_copy: 0xB0B5,
            max_warps_per_mp: 64,
            mp_per_tpc: 1,
            shader_base: 0x1000_0000,
            zero_page_va: 0x2000_0000,
        };
        let mut pm = VecPush::new();
        emit_3d_init(&mut pm, &mx, [&[0]; 6]);
        assert!(pm.as_slice().contains(&hdr_immd(
            SUBC_3D,
            g3d::SET_SELECT_MAXWELL_TEXTURE_HEADERS,
            1
        )));
        assert!(pm.as_slice().contains(&hdr_immd(
            SUBC_COMPUTE,
            compute::SET_SELECT_MAXWELL_TEXTURE_HEADERS,
            1
        )));
    }

    #[test]
    fn init_3d_rop_l2_policy_gated_to_ada_and_blackwell() {
        let mk = |cls_eng3d| ChannelInitInfo {
            cls_eng3d,
            cls_compute: class::TURING_COMPUTE_A,
            cls_copy: class::PASCAL_DMA_COPY_B,
            max_warps_per_mp: 32,
            mp_per_tpc: 2,
            shader_base: 0x1_0000_0000,
            zero_page_va: 0x2_0000_0000,
        };
        let expect_0x10 = hdr_immd(
            SUBC_3D,
            g3d::SET_L2_CACHE_CTRL_ROP_PREFETCH_READ,
            g3d::L2_POLICY_EVICT_NORMAL,
        );
        let expect_0x11 = hdr_immd(
            SUBC_3D,
            g3d::SET_L2_CACHE_CTRL_ROP_PREFETCH_READ,
            g3d::L2_ROP_EVICT_NORMAL_VOLATILE,
        );

        for cls in [class::TURING_A, class::AMPERE_B] {
            let mut p = VecPush::new();
            emit_3d_init(&mut p, &mk(cls), [&[0]; 6]);
            assert!(p.as_slice().contains(&expect_0x10));
            assert!(!p.as_slice().contains(&expect_0x11));
        }
        for cls in [class::ADA_A, class::BLACKWELL_A, class::BLACKWELL_B] {
            let mut p = VecPush::new();
            emit_3d_init(&mut p, &mk(cls), [&[0]; 6]);
            assert!(p.as_slice().contains(&expect_0x11));
            assert!(!p.as_slice().contains(&expect_0x10));
        }
    }
}
