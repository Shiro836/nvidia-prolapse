// SPDX-License-Identifier: MIT
//! NVIDIA class IDs, method addresses, and DRF field values used by `nvrm`.
//!
//! Every constant in this module is transcribed verbatim from Mesa's
//! `src/nouveau/headers/nvidia/classes/cl*.h`.

/// NVIDIA hardware engine class IDs (`cl*.h`).
pub mod class {
    /// `class::FERMI_A` hardware constant.
    pub const FERMI_A: u16 = 0x9097;
    /// `class::MAXWELL_A` hardware constant.
    pub const MAXWELL_A: u16 = 0xB097;
    /// `class::MAXWELL_B` hardware constant.
    pub const MAXWELL_B: u16 = 0xB197;
    /// `class::PASCAL_A` hardware constant.
    pub const PASCAL_A: u16 = 0xC097;
    /// `class::PASCAL_B` hardware constant.
    pub const PASCAL_B: u16 = 0xC197;
    /// `class::VOLTA_A` hardware constant.
    pub const VOLTA_A: u16 = 0xC397;
    /// `class::TURING_A` hardware constant.
    pub const TURING_A: u16 = 0xC597;
    /// `class::AMPERE_B` hardware constant.
    pub const AMPERE_B: u16 = 0xC797;
    /// `class::ADA_A` hardware constant.
    pub const ADA_A: u16 = 0xC997;
    /// `class::HOPPER_A` hardware constant.
    pub const HOPPER_A: u16 = 0xCB97;
    /// `class::BLACKWELL_A` hardware constant.
    pub const BLACKWELL_A: u16 = 0xCD97;
    /// `class::BLACKWELL_B` hardware constant.
    pub const BLACKWELL_B: u16 = 0xCE97;

    /// `class::MAXWELL_COMPUTE_A` hardware constant.
    pub const MAXWELL_COMPUTE_A: u16 = 0xB0C0;
    /// `class::MAXWELL_COMPUTE_B` hardware constant.
    pub const MAXWELL_COMPUTE_B: u16 = 0xB1C0;
    /// `class::VOLTA_COMPUTE_A` hardware constant.
    pub const VOLTA_COMPUTE_A: u16 = 0xC3C0;
    /// `class::TURING_COMPUTE_A` hardware constant.
    pub const TURING_COMPUTE_A: u16 = 0xC5C0;
    /// `class::HOPPER_COMPUTE_A` hardware constant.
    pub const HOPPER_COMPUTE_A: u16 = 0xCBC0;
    /// `class::BLACKWELL_COMPUTE_A` hardware constant.
    pub const BLACKWELL_COMPUTE_A: u16 = 0xCDC0;

    /// `class::PASCAL_DMA_COPY_B` hardware constant.
    pub const PASCAL_DMA_COPY_B: u16 = 0xC1B5;
    /// `class::BLACKWELL_DMA_COPY_B` hardware constant.
    pub const BLACKWELL_DMA_COPY_B: u16 = 0xCAB5;
}

/// Host GPFIFO methods (`cl906f.h`, `clc86f.h`).
pub mod host {
    /// `host::MEM_OP_A` hardware constant.
    pub const MEM_OP_A: u32 = 0x0028;
    /// `host::MEM_OP_B` hardware constant.
    pub const MEM_OP_B: u32 = 0x002C;
    /// `host::MEM_OP_C` hardware constant.
    pub const MEM_OP_C: u32 = 0x0030;
    /// `host::MEM_OP_D` hardware constant.
    pub const MEM_OP_D: u32 = 0x0034;
    /// `host::SET_REFERENCE` hardware constant.
    pub const SET_REFERENCE: u32 = 0x0050;
    /// `host::WFI` hardware constant.
    pub const WFI: u32 = 0x0078;

    /// `NVC86F_MEM_OP_C_MEMBAR_TYPE_SYS_MEMBAR` (bits 2:0).
    pub const MEM_OP_C_MEMBAR_SYS: u32 = 0x0;
    /// `NVC86F_MEM_OP_D_OPERATION_MEMBAR` (`0x5 << 27`).
    pub const MEM_OP_D_OP_MEMBAR: u32 = 0x5 << 27;
    /// `NVC86F_WFI_SCOPE_ALL` (bit 0).
    pub const WFI_SCOPE_ALL: u32 = 0x1;
}

/// 3D graphics engine methods (`cl9097.h` through `clcd97.h`).
pub mod g3d {
    /// `g3d::SET_OBJECT` hardware constant.
    pub const SET_OBJECT: u32 = 0x0000;
    /// `g3d::WAIT_FOR_IDLE` hardware constant.
    pub const WAIT_FOR_IDLE: u32 = 0x0110;
    /// `g3d::LOAD_MME_INSTRUCTION_RAM_POINTER` hardware constant.
    pub const LOAD_MME_INSTRUCTION_RAM_POINTER: u32 = 0x0114;
    /// `g3d::LOAD_MME_INSTRUCTION_RAM` hardware constant.
    pub const LOAD_MME_INSTRUCTION_RAM: u32 = 0x0118;
    /// `g3d::LOAD_MME_START_ADDRESS_RAM_POINTER` hardware constant.
    pub const LOAD_MME_START_ADDRESS_RAM_POINTER: u32 = 0x011C;
    /// `g3d::LOAD_MME_START_ADDRESS_RAM` hardware constant.
    pub const LOAD_MME_START_ADDRESS_RAM: u32 = 0x0120;
    /// `g3d::SET_MME_SHADOW_RAM_CONTROL` hardware constant.
    pub const SET_MME_SHADOW_RAM_CONTROL: u32 = 0x0124;

    // Inline-to-memory (I2M, `cla097.h`)
    /// `g3d::LINE_LENGTH_IN` hardware constant.
    pub const LINE_LENGTH_IN: u32 = 0x0180;
    /// `g3d::LINE_COUNT` hardware constant.
    pub const LINE_COUNT: u32 = 0x0184;
    /// `g3d::OFFSET_OUT_UPPER` hardware constant.
    pub const OFFSET_OUT_UPPER: u32 = 0x0188;
    /// `g3d::OFFSET_OUT` hardware constant.
    pub const OFFSET_OUT: u32 = 0x018C;
    /// `g3d::LAUNCH_DMA` hardware constant.
    pub const LAUNCH_DMA: u32 = 0x01B0;
    /// `g3d::LOAD_INLINE_DATA` hardware constant.
    pub const LOAD_INLINE_DATA: u32 = 0x01B4;

    /// `g3d::SET_ALIASED_LINE_WIDTH_ENABLE` hardware constant.
    pub const SET_ALIASED_LINE_WIDTH_ENABLE: u32 = 0x020C;
    /// `g3d::SET_API_MANDATED_EARLY_Z` hardware constant.
    pub const SET_API_MANDATED_EARLY_Z: u32 = 0x0210;
    /// `g3d::SET_L2_CACHE_CTRL_ROP_PREFETCH_READ` hardware constant.
    pub const SET_L2_CACHE_CTRL_ROP_PREFETCH_READ: u32 = 0x0218;
    /// `g3d::INVALIDATE_SHADER_CACHES` hardware constant.
    pub const INVALIDATE_SHADER_CACHES: u32 = 0x021C;
    /// `g3d::SET_INSTANCE_COUNT` hardware constant.
    pub const SET_INSTANCE_COUNT: u32 = 0x0220;
    /// `g3d::SET_INDEX_BUFFER_SIZE_A` hardware constant.
    pub const SET_INDEX_BUFFER_SIZE_A: u32 = 0x0238;
    /// `g3d::SET_INDEX_BUFFER_SIZE_B` hardware constant.
    pub const SET_INDEX_BUFFER_SIZE_B: u32 = 0x023C;
    /// `g3d::SET_VPR_SAMPLE_ORDER_BASE` hardware constant.
    pub const SET_VPR_SAMPLE_ORDER_BASE: u32 = 0x0280;
    /// `g3d::SET_VPRS_TABLE_SELECT` hardware constant.
    pub const SET_VPRS_TABLE_SELECT: u32 = 0x02CC;
    /// `g3d::SET_PRIM_CIRCULAR_BUFFER_THROTTLE` hardware constant.
    pub const SET_PRIM_CIRCULAR_BUFFER_THROTTLE: u32 = 0x02D0;
    /// `g3d::SET_ZCULL_SUBREGION` hardware constant (`cl9297.h`).
    pub const SET_ZCULL_SUBREGION: u32 = 0x02E8;
    /// `g3d::SET_ZCULL_SUBREGION_ALLOCATION` hardware constant (`cl9297.h`).
    pub const SET_ZCULL_SUBREGION_ALLOCATION: u32 = 0x02F8;
    /// `g3d::ASSIGN_ZCULL_SUBREGIONS` hardware constant (`cl9297.h`).
    pub const ASSIGN_ZCULL_SUBREGIONS: u32 = 0x02FC;
    /// `g3d::SET_PS_OUTPUT_SAMPLE_MASK_USAGE` hardware constant.
    pub const SET_PS_OUTPUT_SAMPLE_MASK_USAGE: u32 = 0x0300;
    /// `g3d::SET_L1_CONFIGURATION` hardware constant.
    pub const SET_L1_CONFIGURATION: u32 = 0x0308;
    /// `g3d::SET_RENDER_ENABLE_CONTROL` hardware constant.
    pub const SET_RENDER_ENABLE_CONTROL: u32 = 0x030C;
    /// `g3d::SET_TESSELLATION_PARAMETERS` hardware constant.
    pub const SET_TESSELLATION_PARAMETERS: u32 = 0x0320;
    /// `g3d::SET_SUBTILING_PERF_KNOB_A` hardware constant.
    pub const SET_SUBTILING_PERF_KNOB_A: u32 = 0x0360;
    /// `g3d::SET_SUBTILING_PERF_KNOB_B` hardware constant.
    pub const SET_SUBTILING_PERF_KNOB_B: u32 = 0x0364;
    /// `g3d::SET_ZCULL_SUBREGION_REPORT_TYPE` hardware constant (`cl9297.h`).
    pub const SET_ZCULL_SUBREGION_REPORT_TYPE: u32 = 0x0370;
    /// `g3d::SET_RASTER_ENABLE` hardware constant.
    pub const SET_RASTER_ENABLE: u32 = 0x037C;

    // Stream-out buffer bindings (`0x0380 + j * 32`)
    /// `g3d::SET_SO_BUFFER_ENABLE_BASE` hardware constant.
    pub const SET_SO_BUFFER_ENABLE_BASE: u32 = 0x0380;
    /// `g3d::SET_SO_BUFFER_ADDR_A_BASE` hardware constant.
    pub const SET_SO_BUFFER_ADDR_A_BASE: u32 = 0x0384;
    /// `g3d::SET_SO_BUFFER_ADDR_B_BASE` hardware constant.
    pub const SET_SO_BUFFER_ADDR_B_BASE: u32 = 0x0388;
    /// `g3d::SET_SO_BUFFER_SIZE_BASE` hardware constant.
    pub const SET_SO_BUFFER_SIZE_BASE: u32 = 0x038C;
    /// `g3d::SET_SO_BUFFER_LOAD_WPTR_BASE` hardware constant.
    pub const SET_SO_BUFFER_LOAD_WPTR_BASE: u32 = 0x0390;

    // Turing+ MME DMA (`clc597.h`)
    /// `g3d::SET_MME_MEM_ADDRESS_A` hardware constant.
    pub const SET_MME_MEM_ADDRESS_A: u32 = 0x0550;
    /// `g3d::SET_MME_MEM_ADDRESS_B` hardware constant.
    pub const SET_MME_MEM_ADDRESS_B: u32 = 0x0554;
    /// `g3d::SET_MME_DATA_RAM_ADDRESS` hardware constant.
    pub const SET_MME_DATA_RAM_ADDRESS: u32 = 0x0558;
    /// `g3d::MME_DMA_READ` hardware constant.
    pub const MME_DMA_READ: u32 = 0x055C;
    /// `g3d::MME_DMA_READ_FIFOED` hardware constant.
    pub const MME_DMA_READ_FIFOED: u32 = 0x0560;
    /// `g3d::MME_DMA_WRITE` hardware constant.
    pub const MME_DMA_WRITE: u32 = 0x0564;
    /// `g3d::MME_DMA_SYSMEMBAR` hardware constant.
    pub const MME_DMA_SYSMEMBAR: u32 = 0x056C;
    /// `g3d::SET_MME_DATA_FIFO_CONFIG` hardware constant.
    pub const SET_MME_DATA_FIFO_CONFIG: u32 = 0x0574;

    // Turing+ vertex stream size (`0x0600 + j * 8`)
    /// `g3d::SET_VERTEX_STREAM_SIZE_A_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_SIZE_A_BASE: u32 = 0x0600;
    /// `g3d::SET_VERTEX_STREAM_SIZE_B_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_SIZE_B_BASE: u32 = 0x0604;

    // Stream-out control (`0x0700 + j * 16`)
    /// `g3d::SET_SO_CONTROL_STREAM_BASE` hardware constant.
    pub const SET_SO_CONTROL_STREAM_BASE: u32 = 0x0700;
    /// `g3d::SET_SO_CONTROL_COMP_COUNT_BASE` hardware constant.
    pub const SET_SO_CONTROL_COMP_COUNT_BASE: u32 = 0x0704;
    /// `g3d::SET_SO_CONTROL_STRIDE_BASE` hardware constant.
    pub const SET_SO_CONTROL_STRIDE_BASE: u32 = 0x0708;

    /// `g3d::SET_STREAM_OUTPUT` hardware constant.
    pub const SET_STREAM_OUTPUT: u32 = 0x0744;
    /// `g3d::SET_ALPHA_FRACTION` hardware constant.
    pub const SET_ALPHA_FRACTION: u32 = 0x074C;
    /// `g3d::SET_HYBRID_ANTI_ALIAS_CONTROL` hardware constant.
    pub const SET_HYBRID_ANTI_ALIAS_CONTROL: u32 = 0x0754;
    /// `g3d::SET_SHADER_LOCAL_MEMORY_WINDOW` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW: u32 = 0x077C;
    /// `g3d::SET_SHADER_LOCAL_MEMORY_A` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
    /// `g3d::SET_SHADER_LOCAL_MEMORY_B` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_B: u32 = 0x0794;
    /// `g3d::SET_SHADER_LOCAL_MEMORY_C` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_C: u32 = 0x0798;
    /// `g3d::SET_SHADER_LOCAL_MEMORY_D` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_D: u32 = 0x079C;
    /// `g3d::SET_SHADER_LOCAL_MEMORY_E` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_E: u32 = 0x07A0;
    /// `g3d::SET_TEXTURE_HEADER_VERSION` hardware constant.
    pub const SET_TEXTURE_HEADER_VERSION: u32 = 0x07AC;

    // ZCULL region & storage (`cl9097.h`)
    /// `g3d::SET_ZCULL_REGION_SIZE_A` hardware constant.
    pub const SET_ZCULL_REGION_SIZE_A: u32 = 0x07C0;
    /// `g3d::SET_ZCULL_REGION_LOCATION` hardware constant.
    pub const SET_ZCULL_REGION_LOCATION: u32 = 0x07E0;
    /// `g3d::SET_ZCULL_STORAGE_A` hardware constant.
    pub const SET_ZCULL_STORAGE_A: u32 = 0x07E8;
    /// `g3d::SET_ZCULL_DIR_FORMAT` hardware constant.
    pub const SET_ZCULL_DIR_FORMAT: u32 = 0x0DBC;
    /// `g3d::SET_ZCULL_CRITERION` hardware constant.
    pub const SET_ZCULL_CRITERION: u32 = 0x0DD8;
    /// `g3d::SET_COMPRESSION_THRESHOLD` hardware constant (`cl9097.h`).
    pub const SET_COMPRESSION_THRESHOLD: u32 = 0x1220;
    /// `g3d::CLEAR_ZCULL_REGION` hardware constant.
    pub const CLEAR_ZCULL_REGION: u32 = 0x12C8;
    /// `g3d::SET_ZCULL_REGION_FORMAT` hardware constant.
    pub const SET_ZCULL_REGION_FORMAT: u32 = 0x15C8;
    /// `g3d::SET_ZCULL_REGION_PIXEL_OFFSET_A` hardware constant.
    pub const SET_ZCULL_REGION_PIXEL_OFFSET_A: u32 = 0x15FC;
    /// `g3d::SET_ZCULL` hardware constant.
    pub const SET_ZCULL: u32 = 0x1968;

    // Color targets (`0x0800 + j * 64`)
    /// `g3d::SET_CT_A_BASE` hardware constant.
    pub const SET_CT_A_BASE: u32 = 0x0800;
    /// `g3d::SET_CT_B_BASE` hardware constant.
    pub const SET_CT_B_BASE: u32 = 0x0804;
    /// `g3d::SET_CT_WIDTH_BASE` hardware constant.
    pub const SET_CT_WIDTH_BASE: u32 = 0x0808;
    /// `g3d::SET_CT_HEIGHT_BASE` hardware constant.
    pub const SET_CT_HEIGHT_BASE: u32 = 0x080C;
    /// `g3d::SET_CT_FORMAT_BASE` hardware constant.
    pub const SET_CT_FORMAT_BASE: u32 = 0x0810;
    /// `g3d::SET_CT_MEMORY_BASE` hardware constant.
    pub const SET_CT_MEMORY_BASE: u32 = 0x0814;
    /// `g3d::SET_CT_THIRD_DIM_BASE` hardware constant.
    pub const SET_CT_THIRD_DIM_BASE: u32 = 0x0818;
    /// `g3d::SET_CT_ARRAY_PITCH_BASE` hardware constant.
    pub const SET_CT_ARRAY_PITCH_BASE: u32 = 0x081C;
    /// `g3d::SET_CT_LAYER_BASE` hardware constant.
    pub const SET_CT_LAYER_BASE: u32 = 0x0820;

    // Viewports (`0x0A00 + j * 32` and `0x0C00 + j * 16`)
    /// `g3d::SET_VP_SCALE_X_BASE` hardware constant.
    pub const SET_VP_SCALE_X_BASE: u32 = 0x0A00;
    /// `g3d::SET_VP_SCALE_Y_BASE` hardware constant.
    pub const SET_VP_SCALE_Y_BASE: u32 = 0x0A04;
    /// `g3d::SET_VP_SCALE_Z_BASE` hardware constant.
    pub const SET_VP_SCALE_Z_BASE: u32 = 0x0A08;
    /// `g3d::SET_VP_OFFSET_X_BASE` hardware constant.
    pub const SET_VP_OFFSET_X_BASE: u32 = 0x0A0C;
    /// `g3d::SET_VP_OFFSET_Y_BASE` hardware constant.
    pub const SET_VP_OFFSET_Y_BASE: u32 = 0x0A10;
    /// `g3d::SET_VP_OFFSET_Z_BASE` hardware constant.
    pub const SET_VP_OFFSET_Z_BASE: u32 = 0x0A14;
    /// `g3d::SET_VP_COORD_SWIZZLE_BASE` hardware constant.
    pub const SET_VP_COORD_SWIZZLE_BASE: u32 = 0x0A18;

    /// `g3d::SET_VP_CLIP_HORIZ_BASE` hardware constant.
    pub const SET_VP_CLIP_HORIZ_BASE: u32 = 0x0C00;
    /// `g3d::SET_VP_CLIP_VERT_BASE` hardware constant.
    pub const SET_VP_CLIP_VERT_BASE: u32 = 0x0C04;
    /// `g3d::SET_VP_CLIP_MIN_Z_BASE` hardware constant.
    pub const SET_VP_CLIP_MIN_Z_BASE: u32 = 0x0C08;
    /// `g3d::SET_VP_CLIP_MAX_Z_BASE` hardware constant.
    pub const SET_VP_CLIP_MAX_Z_BASE: u32 = 0x0C0C;

    /// `g3d::SET_API_VISIBLE_CALL_LIMIT` hardware constant.
    pub const SET_API_VISIBLE_CALL_LIMIT: u32 = 0x0D64;
    /// `g3d::SET_CLEAR_RECT_HORIZONTAL` hardware constant.
    pub const SET_CLEAR_RECT_HORIZONTAL: u32 = 0x0D6C;
    /// `g3d::SET_CLEAR_RECT_VERTICAL` hardware constant.
    pub const SET_CLEAR_RECT_VERTICAL: u32 = 0x0D70;
    /// `g3d::SET_VERTEX_ARRAY_START` hardware constant.
    pub const SET_VERTEX_ARRAY_START: u32 = 0x0D74;
    /// `g3d::DRAW_VERTEX_ARRAY` hardware constant.
    pub const DRAW_VERTEX_ARRAY: u32 = 0x0D78;
    /// `g3d::SET_VIEWPORT_Z_CLIP` hardware constant.
    pub const SET_VIEWPORT_Z_CLIP: u32 = 0x0D7C;
    /// `g3d::SET_COLOR_CLEAR_VALUE_BASE` hardware constant.
    pub const SET_COLOR_CLEAR_VALUE_BASE: u32 = 0x0D80;
    /// `g3d::SET_Z_CLEAR_VALUE` hardware constant.
    pub const SET_Z_CLEAR_VALUE: u32 = 0x0D90;
    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_ENABLE` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_ENABLE: u32 = 0x0D9C;
    /// `g3d::SET_STENCIL_CLEAR_VALUE` hardware constant.
    pub const SET_STENCIL_CLEAR_VALUE: u32 = 0x0DA0;
    /// `g3d::INVALIDATE_SHADER_CACHES_NO_WFI` hardware constant.
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x0DA4;
    /// `g3d::SET_FRONT_POLYGON_MODE` hardware constant.
    pub const SET_FRONT_POLYGON_MODE: u32 = 0x0DAC;
    /// `g3d::SET_BACK_POLYGON_MODE` hardware constant.
    pub const SET_BACK_POLYGON_MODE: u32 = 0x0DB0;
    /// `g3d::SET_POLY_SMOOTH` hardware constant.
    pub const SET_POLY_SMOOTH: u32 = 0x0DB4;
    /// `g3d::SET_POLY_OFFSET_POINT` hardware constant.
    pub const SET_POLY_OFFSET_POINT: u32 = 0x0DC0;
    /// `g3d::SET_POLY_OFFSET_LINE` hardware constant.
    pub const SET_POLY_OFFSET_LINE: u32 = 0x0DC4;
    /// `g3d::SET_POLY_OFFSET_FILL` hardware constant.
    pub const SET_POLY_OFFSET_FILL: u32 = 0x0DC8;
    /// `g3d::SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY` hardware constant.
    pub const SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY: u32 = 0x0DE8;
    /// `g3d::SET_WINDOW_OFFSET_X` hardware constant.
    pub const SET_WINDOW_OFFSET_X: u32 = 0x0DF8;
    /// `g3d::SET_WINDOW_OFFSET_Y` hardware constant.
    pub const SET_WINDOW_OFFSET_Y: u32 = 0x0DFC;

    // Scissors (`0x0E00 + j * 16`)
    /// `g3d::SET_SCISSOR_ENABLE_BASE` hardware constant.
    pub const SET_SCISSOR_ENABLE_BASE: u32 = 0x0E00;
    /// `g3d::SET_SCISSOR_HORIZ_BASE` hardware constant.
    pub const SET_SCISSOR_HORIZ_BASE: u32 = 0x0E04;
    /// `g3d::SET_SCISSOR_VERT_BASE` hardware constant.
    pub const SET_SCISSOR_VERT_BASE: u32 = 0x0E08;

    // Blackwell separate stencil target (`clcd97.h`)
    /// `g3d::SET_ST_A` hardware constant.
    pub const SET_ST_A: u32 = 0x0F00;
    /// `g3d::SET_ST_B` hardware constant.
    pub const SET_ST_B: u32 = 0x0F04;
    /// `g3d::SET_ST_BLOCK_SIZE` hardware constant.
    pub const SET_ST_BLOCK_SIZE: u32 = 0x0F08;
    /// `g3d::SET_ST_ARRAY_PITCH` hardware constant.
    pub const SET_ST_ARRAY_PITCH: u32 = 0x0F0C;

    /// `g3d::SET_SELECT_MAXWELL_TEXTURE_HEADERS` hardware constant.
    pub const SET_SELECT_MAXWELL_TEXTURE_HEADERS: u32 = 0x0F10;
    /// `g3d::SET_POST_Z_PS_IMASK` hardware constant.
    pub const SET_POST_Z_PS_IMASK: u32 = 0x0F1C;
    /// `g3d::SET_BACK_STENCIL_FUNC_REF` hardware constant.
    pub const SET_BACK_STENCIL_FUNC_REF: u32 = 0x0F54;
    /// `g3d::SET_BACK_STENCIL_MASK` hardware constant.
    pub const SET_BACK_STENCIL_MASK: u32 = 0x0F58;
    /// `g3d::SET_BACK_STENCIL_FUNC_MASK` hardware constant.
    pub const SET_BACK_STENCIL_FUNC_MASK: u32 = 0x0F5C;
    /// `g3d::PASCAL_A_CLEAR_BRACKET_A` hardware constant.
    pub const PASCAL_A_CLEAR_BRACKET_A: u32 = 0x0F60;
    /// `g3d::PASCAL_A_CLEAR_BRACKET_B` hardware constant.
    pub const PASCAL_A_CLEAR_BRACKET_B: u32 = 0x0F80;
    /// `g3d::SET_VERTEX_STREAM_SUBSTITUTE_A` hardware constant.
    pub const SET_VERTEX_STREAM_SUBSTITUTE_A: u32 = 0x0F84;
    /// `g3d::SET_VERTEX_STREAM_SUBSTITUTE_B` hardware constant.
    pub const SET_VERTEX_STREAM_SUBSTITUTE_B: u32 = 0x0F88;
    /// `g3d::SET_SINGLE_CT_WRITE_CONTROL` hardware constant.
    pub const SET_SINGLE_CT_WRITE_CONTROL: u32 = 0x0F90;
    /// `g3d::SET_CT_MRT_ENABLE` hardware constant.
    pub const SET_CT_MRT_ENABLE: u32 = 0x0FAC;
    /// `g3d::SET_SAMPLE_MASK_X0_Y0` hardware constant.
    pub const SET_SAMPLE_MASK_X0_Y0: u32 = 0x0FBC;
    /// `g3d::SET_SAMPLE_MASK_X1_Y0` hardware constant.
    pub const SET_SAMPLE_MASK_X1_Y0: u32 = 0x0FC0;
    /// `g3d::SET_SAMPLE_MASK_X0_Y1` hardware constant.
    pub const SET_SAMPLE_MASK_X0_Y1: u32 = 0x0FC4;
    /// `g3d::SET_SAMPLE_MASK_X1_Y1` hardware constant.
    pub const SET_SAMPLE_MASK_X1_Y1: u32 = 0x0FC8;
    /// `g3d::SET_BLEND_OPT_CONTROL` hardware constant.
    pub const SET_BLEND_OPT_CONTROL: u32 = 0x0FDC;

    // Depth/stencil target
    /// `g3d::SET_ZT_A` hardware constant.
    pub const SET_ZT_A: u32 = 0x0FE0;
    /// `g3d::SET_ZT_B` hardware constant.
    pub const SET_ZT_B: u32 = 0x0FE4;
    /// `g3d::SET_ZT_FORMAT` hardware constant.
    pub const SET_ZT_FORMAT: u32 = 0x0FE8;
    /// `g3d::SET_ZT_BLOCK_SIZE` hardware constant.
    pub const SET_ZT_BLOCK_SIZE: u32 = 0x0FEC;
    /// `g3d::SET_ZT_ARRAY_PITCH` hardware constant.
    pub const SET_ZT_ARRAY_PITCH: u32 = 0x0FF0;
    /// `g3d::SET_SURFACE_CLIP_HORIZONTAL` hardware constant.
    pub const SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0FF4;
    /// `g3d::SET_SURFACE_CLIP_VERTICAL` hardware constant.
    pub const SET_SURFACE_CLIP_VERTICAL: u32 = 0x0FF8;

    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_UNORM8` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_UNORM8: u32 = 0x10CC;
    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_UNORM10` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_UNORM10: u32 = 0x10E0;
    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_UNORM16` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_UNORM16: u32 = 0x10E4;
    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_FP11` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_FP11: u32 = 0x10E8;
    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_FP16` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_FP16: u32 = 0x10EC;
    /// `g3d::SET_REDUCE_COLOR_THRESHOLDS_SRGB8` hardware constant.
    pub const SET_REDUCE_COLOR_THRESHOLDS_SRGB8: u32 = 0x10F0;
    /// `g3d::SET_CLEAR_SURFACE_CONTROL` hardware constant.
    pub const SET_CLEAR_SURFACE_CONTROL: u32 = 0x10F8;
    /// `g3d::SET_L2_CACHE_CTRL_ROP_NONINTERLOCKED_READ` hardware constant.
    pub const SET_L2_CACHE_CTRL_ROP_NONINTERLOCKED_READ: u32 = 0x10FC;

    /// `g3d::SET_DEPTH_BIAS_CONTROL` hardware constant.
    pub const SET_DEPTH_BIAS_CONTROL: u32 = 0x1110;
    /// `g3d::SET_VERTEX_ID_BASE` hardware constant.
    pub const SET_VERTEX_ID_BASE: u32 = 0x1118;
    /// `g3d::SET_POST_PS_INITIAL_COVERAGE` hardware constant.
    pub const SET_POST_PS_INITIAL_COVERAGE: u32 = 0x1138;
    /// `g3d::SET_FILL_VIA_TRIANGLE` hardware constant.
    pub const SET_FILL_VIA_TRIANGLE: u32 = 0x113C;
    /// `g3d::SET_BLEND_PER_FORMAT_ENABLE` hardware constant.
    pub const SET_BLEND_PER_FORMAT_ENABLE: u32 = 0x1140;
    /// `g3d::SET_VERTEX_ATTRIBUTE_A_BASE` hardware constant.
    pub const SET_VERTEX_ATTRIBUTE_A_BASE: u32 = 0x1160;
    /// `g3d::SET_ANTI_ALIAS_SAMPLE_POSITIONS_BASE` hardware constant.
    pub const SET_ANTI_ALIAS_SAMPLE_POSITIONS_BASE: u32 = 0x11E0;
    /// `g3d::SET_OFFSET_RENDER_TARGET_INDEX` hardware constant.
    pub const SET_OFFSET_RENDER_TARGET_INDEX: u32 = 0x11F0;
    /// `g3d::SET_ZT_SPARSE` hardware constant.
    pub const SET_ZT_SPARSE: u32 = 0x1208;
    /// `g3d::SET_ST_SIZE_A` hardware constant.
    pub const SET_ST_SIZE_A: u32 = 0x120C;
    /// `g3d::SET_ST_SIZE_B` hardware constant.
    pub const SET_ST_SIZE_B: u32 = 0x1210;
    /// `g3d::SET_CT_SELECT` hardware constant.
    pub const SET_CT_SELECT: u32 = 0x121C;
    /// `g3d::SET_ZT_SIZE_A` hardware constant.
    pub const SET_ZT_SIZE_A: u32 = 0x1228;
    /// `g3d::SET_ZT_SIZE_B` hardware constant.
    pub const SET_ZT_SIZE_B: u32 = 0x122C;
    /// `g3d::SET_ZT_SIZE_C` hardware constant.
    pub const SET_ZT_SIZE_C: u32 = 0x1230;
    /// `g3d::SET_SAMPLER_BINDING` hardware constant.
    pub const SET_SAMPLER_BINDING: u32 = 0x1234;
    /// `g3d::INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI` hardware constant.
    pub const INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI: u32 = 0x1288;
    /// `g3d::SET_L2_CACHE_CTRL_ROP_INTERLOCKED_READ` hardware constant.
    pub const SET_L2_CACHE_CTRL_ROP_INTERLOCKED_READ: u32 = 0x1290;
    /// `g3d::SET_DEPTH_TEST` hardware constant.
    pub const SET_DEPTH_TEST: u32 = 0x12CC;
    /// `g3d::SET_SHADE_MODE` hardware constant.
    pub const SET_SHADE_MODE: u32 = 0x12D4;
    /// `g3d::SET_L2_CACHE_CTRL_ROP_NONINTERLOCKED_WRITE` hardware constant.
    pub const SET_L2_CACHE_CTRL_ROP_NONINTERLOCKED_WRITE: u32 = 0x12D8;
    /// `g3d::SET_L2_CACHE_CTRL_ROP_INTERLOCKED_WRITE` hardware constant.
    pub const SET_L2_CACHE_CTRL_ROP_INTERLOCKED_WRITE: u32 = 0x12DC;
    /// `g3d::SET_BLEND_STATE_PER_TARGET` hardware constant.
    pub const SET_BLEND_STATE_PER_TARGET: u32 = 0x12E4;
    /// `g3d::SET_DEPTH_WRITE` hardware constant.
    pub const SET_DEPTH_WRITE: u32 = 0x12E8;
    /// `g3d::SET_ALPHA_TEST` hardware constant.
    pub const SET_ALPHA_TEST: u32 = 0x12EC;
    /// `g3d::SET_DEPTH_FUNC` hardware constant.
    pub const SET_DEPTH_FUNC: u32 = 0x130C;
    /// `g3d::SET_BLEND_CONST_RED` hardware constant.
    pub const SET_BLEND_CONST_RED: u32 = 0x131C;
    /// `g3d::SET_BLEND_CONST_GREEN` hardware constant.
    pub const SET_BLEND_CONST_GREEN: u32 = 0x1320;
    /// `g3d::SET_BLEND_CONST_BLUE` hardware constant.
    pub const SET_BLEND_CONST_BLUE: u32 = 0x1324;
    /// `g3d::SET_BLEND_CONST_ALPHA` hardware constant.
    pub const SET_BLEND_CONST_ALPHA: u32 = 0x1328;
    /// `g3d::SET_BLEND_SEPARATE_FOR_ALPHA` hardware constant.
    pub const SET_BLEND_SEPARATE_FOR_ALPHA: u32 = 0x133C;
    /// `g3d::SET_BLEND_COLOR_OP` hardware constant.
    pub const SET_BLEND_COLOR_OP: u32 = 0x1340;
    /// `g3d::SET_BLEND_COLOR_SRC_COEFF` hardware constant.
    pub const SET_BLEND_COLOR_SRC_COEFF: u32 = 0x1344;
    /// `g3d::SET_BLEND_COLOR_DST_COEFF` hardware constant.
    pub const SET_BLEND_COLOR_DST_COEFF: u32 = 0x1348;
    /// `g3d::SET_BLEND_ALPHA_OP` hardware constant.
    pub const SET_BLEND_ALPHA_OP: u32 = 0x134C;
    /// `g3d::SET_BLEND_ALPHA_SRC_COEFF` hardware constant.
    pub const SET_BLEND_ALPHA_SRC_COEFF: u32 = 0x1350;
    /// `g3d::SET_BLEND_ALPHA_DST_COEFF` hardware constant.
    pub const SET_BLEND_ALPHA_DST_COEFF: u32 = 0x1358;
    /// `g3d::SET_SINGLE_ROP_CONTROL` hardware constant.
    pub const SET_SINGLE_ROP_CONTROL: u32 = 0x135C;
    /// `g3d::SET_BLEND_BASE` hardware constant.
    pub const SET_BLEND_BASE: u32 = 0x1360;
    /// `g3d::SET_STENCIL_TEST` hardware constant.
    pub const SET_STENCIL_TEST: u32 = 0x1380;
    /// `g3d::SET_STENCIL_OP_FAIL` hardware constant.
    pub const SET_STENCIL_OP_FAIL: u32 = 0x1384;
    /// `g3d::SET_STENCIL_OP_ZFAIL` hardware constant.
    pub const SET_STENCIL_OP_ZFAIL: u32 = 0x1388;
    /// `g3d::SET_STENCIL_OP_ZPASS` hardware constant.
    pub const SET_STENCIL_OP_ZPASS: u32 = 0x138C;
    /// `g3d::SET_STENCIL_FUNC` hardware constant.
    pub const SET_STENCIL_FUNC: u32 = 0x1390;
    /// `g3d::SET_STENCIL_FUNC_REF` hardware constant.
    pub const SET_STENCIL_FUNC_REF: u32 = 0x1394;
    /// `g3d::SET_STENCIL_FUNC_MASK` hardware constant.
    pub const SET_STENCIL_FUNC_MASK: u32 = 0x1398;
    /// `g3d::SET_STENCIL_MASK` hardware constant.
    pub const SET_STENCIL_MASK: u32 = 0x139C;
    /// `g3d::SET_PS_SATURATE` hardware constant.
    pub const SET_PS_SATURATE: u32 = 0x13A8;
    /// `g3d::SET_WINDOW_ORIGIN` hardware constant.
    pub const SET_WINDOW_ORIGIN: u32 = 0x13AC;
    /// `g3d::SET_LINE_WIDTH_FLOAT` hardware constant.
    pub const SET_LINE_WIDTH_FLOAT: u32 = 0x13B0;
    /// `g3d::SET_ALIASED_LINE_WIDTH_FLOAT` hardware constant.
    pub const SET_ALIASED_LINE_WIDTH_FLOAT: u32 = 0x13B4;
    /// `g3d::SET_LINE_MULTISAMPLE_OVERRIDE` hardware constant.
    pub const SET_LINE_MULTISAMPLE_OVERRIDE: u32 = 0x1418;
    /// `g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI` hardware constant.
    pub const INVALIDATE_SAMPLER_CACHE_NO_WFI: u32 = 0x1424;
    /// `g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI` hardware constant.
    pub const INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI: u32 = 0x1428;
    /// `g3d::SET_GLOBAL_BASE_VERTEX_INDEX` hardware constant.
    pub const SET_GLOBAL_BASE_VERTEX_INDEX: u32 = 0x1434;
    /// `g3d::SET_GLOBAL_BASE_INSTANCE_INDEX` hardware constant.
    pub const SET_GLOBAL_BASE_INSTANCE_INDEX: u32 = 0x1438;
    /// `g3d::SET_PS_WARP_WATERMARKS` hardware constant.
    pub const SET_PS_WARP_WATERMARKS: u32 = 0x1450;
    /// `g3d::SET_PS_REGISTER_WATERMARKS` hardware constant.
    pub const SET_PS_REGISTER_WATERMARKS: u32 = 0x1454;
    /// `g3d::SET_USER_CLIP_ENABLE` hardware constant.
    pub const SET_USER_CLIP_ENABLE: u32 = 0x1510;
    /// `g3d::SET_ZPASS_PIXEL_COUNT` hardware constant.
    pub const SET_ZPASS_PIXEL_COUNT: u32 = 0x1514;
    /// `g3d::SET_POINT_SIZE` hardware constant.
    pub const SET_POINT_SIZE: u32 = 0x1518;
    /// `g3d::SET_ZCULL_STATS` hardware constant.
    pub const SET_ZCULL_STATS: u32 = 0x151C;
    /// `g3d::SET_POINT_SPRITE` hardware constant.
    pub const SET_POINT_SPRITE: u32 = 0x1520;
    /// `g3d::CLEAR_REPORT_VALUE` hardware constant.
    pub const CLEAR_REPORT_VALUE: u32 = 0x1530;
    /// `g3d::SET_ANTI_ALIAS_ENABLE` hardware constant.
    pub const SET_ANTI_ALIAS_ENABLE: u32 = 0x1534;
    /// `g3d::SET_ZT_SELECT` hardware constant.
    pub const SET_ZT_SELECT: u32 = 0x1538;
    /// `g3d::SET_ANTI_ALIAS_ALPHA_CONTROL` hardware constant.
    pub const SET_ANTI_ALIAS_ALPHA_CONTROL: u32 = 0x153C;
    /// `g3d::SET_RENDER_ENABLE_A` hardware constant.
    pub const SET_RENDER_ENABLE_A: u32 = 0x1550;
    /// `g3d::SET_RENDER_ENABLE_B` hardware constant.
    pub const SET_RENDER_ENABLE_B: u32 = 0x1554;
    /// `g3d::SET_RENDER_ENABLE_C` hardware constant.
    pub const SET_RENDER_ENABLE_C: u32 = 0x1558;
    /// `g3d::SET_TEX_SAMPLER_POOL_A` hardware constant.
    pub const SET_TEX_SAMPLER_POOL_A: u32 = 0x155C;
    /// `g3d::SET_TEX_SAMPLER_POOL_B` hardware constant.
    pub const SET_TEX_SAMPLER_POOL_B: u32 = 0x1560;
    /// `g3d::SET_TEX_SAMPLER_POOL_C` hardware constant.
    pub const SET_TEX_SAMPLER_POOL_C: u32 = 0x1564;
    /// `g3d::SET_SLOPE_SCALE_DEPTH_BIAS` hardware constant.
    pub const SET_SLOPE_SCALE_DEPTH_BIAS: u32 = 0x156C;
    /// `g3d::SET_ANTI_ALIASED_LINE` hardware constant.
    pub const SET_ANTI_ALIASED_LINE: u32 = 0x1570;
    /// `g3d::SET_TEX_HEADER_POOL_A` hardware constant.
    pub const SET_TEX_HEADER_POOL_A: u32 = 0x1574;
    /// `g3d::SET_TEX_HEADER_POOL_B` hardware constant.
    pub const SET_TEX_HEADER_POOL_B: u32 = 0x1578;
    /// `g3d::SET_TEX_HEADER_POOL_C` hardware constant.
    pub const SET_TEX_HEADER_POOL_C: u32 = 0x157C;
    /// `g3d::SET_ACTIVE_ZCULL_REGION` hardware constant.
    pub const SET_ACTIVE_ZCULL_REGION: u32 = 0x1590;
    /// `g3d::SET_TWO_SIDED_STENCIL_TEST` hardware constant.
    pub const SET_TWO_SIDED_STENCIL_TEST: u32 = 0x1594;
    /// `g3d::SET_BACK_STENCIL_OP_FAIL` hardware constant.
    pub const SET_BACK_STENCIL_OP_FAIL: u32 = 0x1598;
    /// `g3d::SET_BACK_STENCIL_OP_ZFAIL` hardware constant.
    pub const SET_BACK_STENCIL_OP_ZFAIL: u32 = 0x159C;
    /// `g3d::SET_BACK_STENCIL_OP_ZPASS` hardware constant.
    pub const SET_BACK_STENCIL_OP_ZPASS: u32 = 0x15A0;
    /// `g3d::SET_BACK_STENCIL_FUNC` hardware constant.
    pub const SET_BACK_STENCIL_FUNC: u32 = 0x15A4;
    /// `g3d::SET_DEPTH_BIAS` hardware constant.
    pub const SET_DEPTH_BIAS: u32 = 0x15BC;
    /// `g3d::SET_RT_LAYER` hardware constant.
    pub const SET_RT_LAYER: u32 = 0x15CC;
    /// `g3d::SET_ANTI_ALIAS` hardware constant.
    pub const SET_ANTI_ALIAS: u32 = 0x15D0;
    /// `g3d::SET_EDGE_FLAG` hardware constant.
    pub const SET_EDGE_FLAG: u32 = 0x15E4;
    /// `g3d::SET_POINT_SPRITE_SELECT` hardware constant.
    pub const SET_POINT_SPRITE_SELECT: u32 = 0x1604;
    /// `g3d::SET_PROGRAM_REGION_A` hardware constant.
    pub const SET_PROGRAM_REGION_A: u32 = 0x1608;
    /// `g3d::SET_PROGRAM_REGION_B` hardware constant.
    pub const SET_PROGRAM_REGION_B: u32 = 0x160C;
    /// `g3d::SET_ATTRIBUTE_DEFAULT` hardware constant.
    pub const SET_ATTRIBUTE_DEFAULT: u32 = 0x1610;
    /// `g3d::END` hardware constant.
    pub const END: u32 = 0x1614;
    /// `g3d::BEGIN` hardware constant.
    pub const BEGIN: u32 = 0x1618;
    /// `g3d::SET_DA_PRIMITIVE_RESTART` hardware constant.
    pub const SET_DA_PRIMITIVE_RESTART: u32 = 0x1644;
    /// `g3d::SET_DA_PRIMITIVE_RESTART_INDEX` hardware constant.
    pub const SET_DA_PRIMITIVE_RESTART_INDEX: u32 = 0x1648;
    /// `g3d::SET_DA_OUTPUT` hardware constant.
    pub const SET_DA_OUTPUT: u32 = 0x164C;
    /// `g3d::SET_ANTI_ALIASED_POINT` hardware constant.
    pub const SET_ANTI_ALIASED_POINT: u32 = 0x1658;
    /// `g3d::SET_POINT_CENTER_MODE` hardware constant.
    pub const SET_POINT_CENTER_MODE: u32 = 0x165C;
    /// `g3d::SET_PROVOKING_VERTEX` hardware constant.
    pub const SET_PROVOKING_VERTEX: u32 = 0x1684;
    /// `g3d::SET_TWO_SIDED_LIGHT` hardware constant.
    pub const SET_TWO_SIDED_LIGHT: u32 = 0x1688;
    /// `g3d::CHECK_SPH_VERSION` hardware constant.
    pub const CHECK_SPH_VERSION: u32 = 0x16A8;
    /// `g3d::CHECK_AAM_VERSION` hardware constant.
    pub const CHECK_AAM_VERSION: u32 = 0x1794;
    /// `g3d::SET_ZT_LAYER` hardware constant.
    pub const SET_ZT_LAYER: u32 = 0x179C;
    /// `g3d::SET_INDEX_BUFFER_A` hardware constant.
    pub const SET_INDEX_BUFFER_A: u32 = 0x17C8;
    /// `g3d::SET_INDEX_BUFFER_B` hardware constant.
    pub const SET_INDEX_BUFFER_B: u32 = 0x17CC;
    /// `g3d::SET_INDEX_BUFFER_C` hardware constant.
    pub const SET_INDEX_BUFFER_C: u32 = 0x17D0;
    /// `g3d::SET_INDEX_BUFFER_D` hardware constant.
    pub const SET_INDEX_BUFFER_D: u32 = 0x17D4;
    /// `g3d::SET_INDEX_BUFFER_E` hardware constant.
    pub const SET_INDEX_BUFFER_E: u32 = 0x17D8;
    /// `g3d::SET_INDEX_BUFFER_F` hardware constant.
    pub const SET_INDEX_BUFFER_F: u32 = 0x17DC;
    /// `g3d::DRAW_INDEX_BUFFER` hardware constant.
    pub const DRAW_INDEX_BUFFER: u32 = 0x17E0;
    /// `g3d::SET_DEPTH_BIAS_CLAMP` hardware constant.
    pub const SET_DEPTH_BIAS_CLAMP: u32 = 0x187C;
    /// `g3d::SET_VERTEX_STREAM_INSTANCE_A_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_INSTANCE_A_BASE: u32 = 0x1880;
    /// `g3d::SET_ATTRIBUTE_POINT_SIZE` hardware constant.
    pub const SET_ATTRIBUTE_POINT_SIZE: u32 = 0x1910;
    /// `g3d::OGL_SET_CULL` hardware constant.
    pub const OGL_SET_CULL: u32 = 0x1918;
    /// `g3d::OGL_SET_FRONT_FACE` hardware constant.
    pub const OGL_SET_FRONT_FACE: u32 = 0x191C;
    /// `g3d::OGL_SET_CULL_FACE` hardware constant.
    pub const OGL_SET_CULL_FACE: u32 = 0x1920;
    /// `g3d::SET_VIEWPORT_PIXEL` hardware constant.
    pub const SET_VIEWPORT_PIXEL: u32 = 0x1924;
    /// `g3d::SET_VIEWPORT_SCALE_OFFSET` hardware constant.
    pub const SET_VIEWPORT_SCALE_OFFSET: u32 = 0x192C;
    /// `g3d::SET_VIEWPORT_CLIP_CONTROL` hardware constant.
    pub const SET_VIEWPORT_CLIP_CONTROL: u32 = 0x193C;
    /// `g3d::SET_USER_CLIP_OP` hardware constant.
    pub const SET_USER_CLIP_OP: u32 = 0x1940;
    /// `g3d::SET_WINDOW_CLIP_ENABLE` hardware constant.
    pub const SET_WINDOW_CLIP_ENABLE: u32 = 0x194C;
    /// `g3d::SET_ZCULL_BOUNDS` hardware constant.
    pub const SET_ZCULL_BOUNDS: u32 = 0x196C;
    /// `g3d::SET_CLIP_ID_TEST` hardware constant.
    pub const SET_CLIP_ID_TEST: u32 = 0x197C;
    /// `g3d::SET_DEPTH_BOUNDS_TEST` hardware constant.
    pub const SET_DEPTH_BOUNDS_TEST: u32 = 0x19BC;
    /// `g3d::SET_BLEND_FLOAT_OPTION` hardware constant.
    pub const SET_BLEND_FLOAT_OPTION: u32 = 0x19C0;
    /// `g3d::SET_Z_COMPRESSION` hardware constant.
    pub const SET_Z_COMPRESSION: u32 = 0x19CC;
    /// `g3d::CLEAR_SURFACE` hardware constant.
    pub const CLEAR_SURFACE: u32 = 0x19D0;
    /// `g3d::SET_COLOR_COMPRESSION_BASE` hardware constant.
    pub const SET_COLOR_COMPRESSION_BASE: u32 = 0x19E0;
    /// `g3d::SET_CT_WRITE_BASE` hardware constant.
    pub const SET_CT_WRITE_BASE: u32 = 0x1A00;
    /// `g3d::SET_REPORT_SEMAPHORE_A` hardware constant.
    pub const SET_REPORT_SEMAPHORE_A: u32 = 0x1B00;
    /// `g3d::SET_REPORT_SEMAPHORE_B` hardware constant.
    pub const SET_REPORT_SEMAPHORE_B: u32 = 0x1B04;
    /// `g3d::SET_REPORT_SEMAPHORE_C` hardware constant.
    pub const SET_REPORT_SEMAPHORE_C: u32 = 0x1B08;
    /// `g3d::SET_REPORT_SEMAPHORE_D` hardware constant.
    pub const SET_REPORT_SEMAPHORE_D: u32 = 0x1B0C;

    // Vertex streams (`0x1C00 + j * 16` and `0x1F00 + j * 8`)
    /// `g3d::SET_VERTEX_STREAM_A_FORMAT_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_A_FORMAT_BASE: u32 = 0x1C00;
    /// `g3d::SET_VERTEX_STREAM_A_LOC_A_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_A_LOC_A_BASE: u32 = 0x1C04;
    /// `g3d::SET_VERTEX_STREAM_A_LOC_B_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_A_LOC_B_BASE: u32 = 0x1C08;
    /// `g3d::SET_VERTEX_STREAM_A_FREQ_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_A_FREQ_BASE: u32 = 0x1C0C;
    /// `g3d::SET_VERTEX_STREAM_LIMIT_A_A_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_LIMIT_A_A_BASE: u32 = 0x1F00;
    /// `g3d::SET_VERTEX_STREAM_LIMIT_A_B_BASE` hardware constant.
    pub const SET_VERTEX_STREAM_LIMIT_A_B_BASE: u32 = 0x1F04;

    // Per-target blend (`0x1E00 + j * 32`)
    /// `g3d::SET_BLEND_PER_TARGET_SEP_ALPHA_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_SEP_ALPHA_BASE: u32 = 0x1E00;
    /// `g3d::SET_BLEND_PER_TARGET_COLOR_OP_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_COLOR_OP_BASE: u32 = 0x1E04;
    /// `g3d::SET_BLEND_PER_TARGET_COLOR_SRC_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_COLOR_SRC_BASE: u32 = 0x1E08;
    /// `g3d::SET_BLEND_PER_TARGET_COLOR_DST_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_COLOR_DST_BASE: u32 = 0x1E0C;
    /// `g3d::SET_BLEND_PER_TARGET_ALPHA_OP_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_ALPHA_OP_BASE: u32 = 0x1E10;
    /// `g3d::SET_BLEND_PER_TARGET_ALPHA_SRC_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_ALPHA_SRC_BASE: u32 = 0x1E14;
    /// `g3d::SET_BLEND_PER_TARGET_ALPHA_DST_BASE` hardware constant.
    pub const SET_BLEND_PER_TARGET_ALPHA_DST_BASE: u32 = 0x1E18;

    // Pipeline shaders (`0x2000 + j * 64`)
    /// `g3d::SET_PIPELINE_SHADER_BASE` hardware constant.
    pub const SET_PIPELINE_SHADER_BASE: u32 = 0x2000;
    /// `g3d::SET_PIPELINE_PROGRAM_BASE` hardware constant.
    pub const SET_PIPELINE_PROGRAM_BASE: u32 = 0x2004;
    /// `g3d::SET_PIPELINE_REG_COUNT_BASE` hardware constant.
    pub const SET_PIPELINE_REG_COUNT_BASE: u32 = 0x200C;
    /// `g3d::SET_PIPELINE_BINDING_BASE` hardware constant.
    pub const SET_PIPELINE_BINDING_BASE: u32 = 0x2010;
    /// `g3d::SET_PIPELINE_PROGRAM_ADDR_A_BASE` hardware constant.
    pub const SET_PIPELINE_PROGRAM_ADDR_A_BASE: u32 = 0x2014;
    /// `g3d::SET_PIPELINE_PROGRAM_ADDR_B_BASE` hardware constant.
    pub const SET_PIPELINE_PROGRAM_ADDR_B_BASE: u32 = 0x2018;

    // Falcon / constant buffers / bindings / stream-out layout / MME
    /// `g3d::SET_FALCON00` hardware constant.
    pub const SET_FALCON00: u32 = 0x2300;
    /// `g3d::SET_FALCON04` hardware constant.
    pub const SET_FALCON04: u32 = 0x2310;
    /// `g3d::SET_CB_SELECTOR_A` hardware constant.
    pub const SET_CB_SELECTOR_A: u32 = 0x2380;
    /// `g3d::SET_CB_SELECTOR_B` hardware constant.
    pub const SET_CB_SELECTOR_B: u32 = 0x2384;
    /// `g3d::SET_CB_SELECTOR_C` hardware constant.
    pub const SET_CB_SELECTOR_C: u32 = 0x2388;
    /// `g3d::LOAD_CB_OFFSET` hardware constant.
    pub const LOAD_CB_OFFSET: u32 = 0x238C;
    /// `g3d::LOAD_CB_BASE` hardware constant.
    pub const LOAD_CB_BASE: u32 = 0x2390;
    /// `g3d::BIND_GROUP_CB_BASE` hardware constant.
    pub const BIND_GROUP_CB_BASE: u32 = 0x2410;
    /// `g3d::SET_COLOR_CLAMP` hardware constant.
    pub const SET_COLOR_CLAMP: u32 = 0x2600;
    /// `g3d::SET_SO_LAYOUT_SELECT_BASE` hardware constant.
    pub const SET_SO_LAYOUT_SELECT_BASE: u32 = 0x2800;
    /// `g3d::SET_MME_SHADOW_SCRATCH_BASE` hardware constant.
    pub const SET_MME_SHADOW_SCRATCH_BASE: u32 = 0x3400;
    /// `g3d::CALL_MME_MACRO_BASE` hardware constant.
    pub const CALL_MME_MACRO_BASE: u32 = 0x3800;
    /// `g3d::CALL_MME_DATA_BASE` hardware constant.
    pub const CALL_MME_DATA_BASE: u32 = 0x3804;

    // Method index helpers matching header macros
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_so_buffer_enable(j: u32) -> u32 {
        SET_SO_BUFFER_ENABLE_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_so_buffer_addr_a(j: u32) -> u32 {
        SET_SO_BUFFER_ADDR_A_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_so_buffer_load_wptr(j: u32) -> u32 {
        SET_SO_BUFFER_LOAD_WPTR_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_so_control_stream(j: u32) -> u32 {
        SET_SO_CONTROL_STREAM_BASE + j * 16
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_so_layout_select(i: u32, j: u32) -> u32 {
        SET_SO_LAYOUT_SELECT_BASE + i * 128 + j * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_ct_a(j: u32) -> u32 {
        SET_CT_A_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_ct_format(j: u32) -> u32 {
        SET_CT_FORMAT_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vp_scale_x(j: u32) -> u32 {
        SET_VP_SCALE_X_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vp_coord_swizzle(j: u32) -> u32 {
        SET_VP_COORD_SWIZZLE_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vp_clip_horiz(j: u32) -> u32 {
        SET_VP_CLIP_HORIZ_BASE + j * 16
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_scissor_enable(j: u32) -> u32 {
        SET_SCISSOR_ENABLE_BASE + j * 16
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vpr_sample_order(i: u32) -> u32 {
        SET_VPR_SAMPLE_ORDER_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vertex_attr_a(i: u32) -> u32 {
        SET_VERTEX_ATTRIBUTE_A_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_aa_sample_positions(i: u32) -> u32 {
        SET_ANTI_ALIAS_SAMPLE_POSITIONS_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_blend(i: u32) -> u32 {
        SET_BLEND_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_blend_per_target_sep_alpha(j: u32) -> u32 {
        SET_BLEND_PER_TARGET_SEP_ALPHA_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_ct_write(i: u32) -> u32 {
        SET_CT_WRITE_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_color_compression(i: u32) -> u32 {
        SET_COLOR_COMPRESSION_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vs_instance_a(i: u32) -> u32 {
        SET_VERTEX_STREAM_INSTANCE_A_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vs_format(j: u32) -> u32 {
        SET_VERTEX_STREAM_A_FORMAT_BASE + j * 16
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vs_loc_a(j: u32) -> u32 {
        SET_VERTEX_STREAM_A_LOC_A_BASE + j * 16
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vs_freq(j: u32) -> u32 {
        SET_VERTEX_STREAM_A_FREQ_BASE + j * 16
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vs_limit_a(j: u32) -> u32 {
        SET_VERTEX_STREAM_LIMIT_A_A_BASE + j * 8
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_vs_size_a(j: u32) -> u32 {
        SET_VERTEX_STREAM_SIZE_A_BASE + j * 8
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_pipeline_shader(j: u32) -> u32 {
        SET_PIPELINE_SHADER_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_pipeline_program(j: u32) -> u32 {
        SET_PIPELINE_PROGRAM_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_pipeline_reg_count(j: u32) -> u32 {
        SET_PIPELINE_REG_COUNT_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_pipeline_binding(j: u32) -> u32 {
        SET_PIPELINE_BINDING_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_pipeline_program_addr_a(j: u32) -> u32 {
        SET_PIPELINE_PROGRAM_ADDR_A_BASE + j * 64
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn bind_group_cb(j: u32) -> u32 {
        BIND_GROUP_CB_BASE + j * 32
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn set_mme_shadow_scratch(i: u32) -> u32 {
        SET_MME_SHADOW_SCRATCH_BASE + i * 4
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn call_mme_macro(j: u32) -> u32 {
        CALL_MME_MACRO_BASE + j * 8
    }
    #[inline]
    /// `g3d::fn` hardware constant.
    pub const fn call_mme_data(j: u32) -> u32 {
        CALL_MME_DATA_BASE + j * 8
    }

    // Commonly used DRF field enum values (`cl9097.h`, `clb197.h`, `clc397.h`, `clcd97.h`)
    /// `g3d::CULL_FACE_FRONT` hardware constant.
    pub const CULL_FACE_FRONT: u32 = 0x0404;
    /// `g3d::CULL_FACE_BACK` hardware constant.
    pub const CULL_FACE_BACK: u32 = 0x0405;
    /// `g3d::CULL_FACE_FRONT_AND_BACK` hardware constant.
    pub const CULL_FACE_FRONT_AND_BACK: u32 = 0x0408;
    /// `g3d::FRONT_FACE_CW` hardware constant.
    pub const FRONT_FACE_CW: u32 = 0x0900;
    /// `g3d::FRONT_FACE_CCW` hardware constant.
    pub const FRONT_FACE_CCW: u32 = 0x0901;

    /// `g3d::POLY_MODE_POINT` hardware constant.
    pub const POLY_MODE_POINT: u32 = 0x1B00;
    /// `g3d::POLY_MODE_LINE` hardware constant.
    pub const POLY_MODE_LINE: u32 = 0x1B01;
    /// `g3d::POLY_MODE_FILL` hardware constant.
    pub const POLY_MODE_FILL: u32 = 0x1B02;

    /// `g3d::SHADE_MODE_FLAT` hardware constant.
    pub const SHADE_MODE_FLAT: u32 = 0x0001;
    /// `g3d::SHADE_MODE_GOURAUD` hardware constant.
    pub const SHADE_MODE_GOURAUD: u32 = 0x0002;

    /// `g3d::ZT_FORMAT_ZF32` hardware constant.
    pub const ZT_FORMAT_ZF32: u32 = 0x0A;
    /// `g3d::ZT_FORMAT_Z16` hardware constant.
    pub const ZT_FORMAT_Z16: u32 = 0x13;
    /// `g3d::ZT_FORMAT_Z24S8` hardware constant.
    pub const ZT_FORMAT_Z24S8: u32 = 0x14;
    /// `g3d::ZT_FORMAT_X8Z24` hardware constant.
    pub const ZT_FORMAT_X8Z24: u32 = 0x15;
    /// `g3d::ZT_FORMAT_S8Z24` hardware constant.
    pub const ZT_FORMAT_S8Z24: u32 = 0x16;
    /// `g3d::ZT_FORMAT_S8` hardware constant.
    pub const ZT_FORMAT_S8: u32 = 0x17;
    /// `g3d::ZT_FORMAT_ZF32_X24S8` hardware constant.
    pub const ZT_FORMAT_ZF32_X24S8: u32 = 0x19;
    /// `g3d::ZT_FORMAT_STENCIL_IS_SEPARATE` hardware constant.
    pub const ZT_FORMAT_STENCIL_IS_SEPARATE: u32 = 1 << 8;

    /// `g3d::AA_SAMPLES_1X1` hardware constant.
    pub const AA_SAMPLES_1X1: u32 = 0x0;
    /// `g3d::AA_SAMPLES_2X1_D3D` hardware constant.
    pub const AA_SAMPLES_2X1_D3D: u32 = 0x5;
    /// `g3d::AA_SAMPLES_2X2` hardware constant.
    pub const AA_SAMPLES_2X2: u32 = 0x2;
    /// `g3d::AA_SAMPLES_4X2_D3D` hardware constant.
    pub const AA_SAMPLES_4X2_D3D: u32 = 0x4;

    /// `g3d::RENDER_ENABLE_FALSE` hardware constant.
    pub const RENDER_ENABLE_FALSE: u32 = 0x0;
    /// `g3d::RENDER_ENABLE_TRUE` hardware constant.
    pub const RENDER_ENABLE_TRUE: u32 = 0x1;
    /// `g3d::RENDER_ENABLE_CONDITIONAL` hardware constant.
    pub const RENDER_ENABLE_CONDITIONAL: u32 = 0x2;
    /// `g3d::RENDER_ENABLE_IF_EQUAL` hardware constant.
    pub const RENDER_ENABLE_IF_EQUAL: u32 = 0x3;
    /// `g3d::RENDER_ENABLE_IF_NOT_EQUAL` hardware constant.
    pub const RENDER_ENABLE_IF_NOT_EQUAL: u32 = 0x4;

    /// `g3d::REPORT_OP_RELEASE` hardware constant.
    pub const REPORT_OP_RELEASE: u32 = 0x0;
    /// `g3d::REPORT_OP_REPORT_ONLY` hardware constant.
    pub const REPORT_OP_REPORT_ONLY: u32 = 0x2;
    /// `g3d::REPORT_LOC_STREAMING_OUTPUT` hardware constant.
    pub const REPORT_LOC_STREAMING_OUTPUT: u32 = 0x5;
    /// `g3d::REPORT_LOC_ALL` hardware constant.
    pub const REPORT_LOC_ALL: u32 = 0xF;
    /// `g3d::REPORT_TYPE_NONE` hardware constant.
    pub const REPORT_TYPE_NONE: u32 = 0x00;
    /// `g3d::REPORT_TYPE_ZPASS_PIXEL_CNT64` hardware constant.
    pub const REPORT_TYPE_ZPASS_PIXEL_CNT64: u32 = 0x15;
    /// `g3d::REPORT_TYPE_STREAMING_PRIMITIVES_SUCCEEDED` hardware constant.
    pub const REPORT_TYPE_STREAMING_PRIMITIVES_SUCCEEDED: u32 = 0x0B;
    /// `g3d::REPORT_TYPE_STREAMING_PRIMITIVES_NEEDED` hardware constant.
    pub const REPORT_TYPE_STREAMING_PRIMITIVES_NEEDED: u32 = 0x0D;
    /// `g3d::REPORT_TYPE_VTG_PRIMITIVES_OUT` hardware constant.
    pub const REPORT_TYPE_VTG_PRIMITIVES_OUT: u32 = 0x12;
    /// `g3d::REPORT_TYPE_STREAMING_BYTE_COUNT` hardware constant.
    pub const REPORT_TYPE_STREAMING_BYTE_COUNT: u32 = 0x1A;
    /// `g3d::REPORT_STRUCT_FOUR_WORDS` hardware constant.
    pub const REPORT_STRUCT_FOUR_WORDS: u32 = 0x0;
    /// `g3d::REPORT_STRUCT_ONE_WORD` hardware constant.
    pub const REPORT_STRUCT_ONE_WORD: u32 = 0x1;

    /// `g3d::CLEAR_REPORT_ZPASS_PIXEL_CNT` hardware constant.
    pub const CLEAR_REPORT_ZPASS_PIXEL_CNT: u32 = 0x01;
    /// `g3d::CLEAR_REPORT_SO_PRIMS_SUCCEEDED` hardware constant.
    pub const CLEAR_REPORT_SO_PRIMS_SUCCEEDED: u32 = 0x10;
    /// `g3d::CLEAR_REPORT_SO_PRIMS_NEEDED` hardware constant.
    pub const CLEAR_REPORT_SO_PRIMS_NEEDED: u32 = 0x11;

    /// `g3d::INDEX_SIZE_1B` hardware constant.
    pub const INDEX_SIZE_1B: u32 = 0x0;
    /// `g3d::INDEX_SIZE_2B` hardware constant.
    pub const INDEX_SIZE_2B: u32 = 0x1;
    /// `g3d::INDEX_SIZE_4B` hardware constant.
    pub const INDEX_SIZE_4B: u32 = 0x2;

    /// `g3d::BEGIN_INSTANCE_FIRST` hardware constant.
    pub const BEGIN_INSTANCE_FIRST: u32 = 0x0 << 26;
    /// `g3d::BEGIN_INSTANCE_SUBSEQUENT` hardware constant.
    pub const BEGIN_INSTANCE_SUBSEQUENT: u32 = 0x1 << 26;
    /// `g3d::BEGIN_INSTANCE_ITERATE` hardware constant.
    pub const BEGIN_INSTANCE_ITERATE: u32 = 0x1 << 31;

    /// `g3d::MME_SHADOW_METHOD_TRACK` hardware constant.
    pub const MME_SHADOW_METHOD_TRACK: u32 = 0x0;
    /// `g3d::MME_SHADOW_METHOD_REPLAY` hardware constant.
    pub const MME_SHADOW_METHOD_REPLAY: u32 = 0x3;
    /// `g3d::MME_FIFO_SIZE_4KB` hardware constant.
    pub const MME_FIFO_SIZE_4KB: u32 = 0x1;

    /// `g3d::L1_DIRECTLY_ADDRESSABLE_48KB` hardware constant.
    pub const L1_DIRECTLY_ADDRESSABLE_48KB: u32 = 0x3;
    /// `g3d::L2_POLICY_EVICT_FIRST` hardware constant.
    pub const L2_POLICY_EVICT_FIRST: u32 = 0x0 << 4;
    /// `g3d::L2_POLICY_EVICT_NORMAL` hardware constant.
    pub const L2_POLICY_EVICT_NORMAL: u32 = 0x1 << 4;
    /// `g3d::L2_ROP_EVICT_NORMAL_VOLATILE`: `POLICY_EVICT_NORMAL (0x10) | 0x1` for Turing+ ROP L2.
    pub const L2_ROP_EVICT_NORMAL_VOLATILE: u32 = (0x1 << 4) | 0x1;
    /// `NV9097_SET_COMPRESSION_THRESHOLD_SAMPLES__16` (`0x5`).
    pub const COMPRESSION_THRESHOLD_SAMPLES_16: u32 = 0x5;
    /// `NV9097_CLEAR_ZCULL_REGION`: `Z_ENABLE_TRUE (1<<0) | MAKE_CONSERVATIVE_TRUE (1<<3)`.
    pub const CLEAR_ZCULL_Z_CONSERVATIVE: u32 = (1 << 0) | (1 << 3);

    /// `g3d::FILL_VIA_TRIANGLE_DISABLED` hardware constant.
    pub const FILL_VIA_TRIANGLE_DISABLED: u32 = 0x0;
    /// `g3d::VPRS_SOURCE_CONSTANT` hardware constant.
    pub const VPRS_SOURCE_CONSTANT: u32 = 0x2;
}

/// Compute engine methods (`cl90c0.h` through `clc6c0.h`).
pub mod compute {
    /// `compute::SET_OBJECT` hardware constant.
    pub const SET_OBJECT: u32 = 0x0000;
    /// `compute::LINE_LENGTH_IN` hardware constant.
    pub const LINE_LENGTH_IN: u32 = 0x0180;
    /// `compute::LINE_COUNT` hardware constant.
    pub const LINE_COUNT: u32 = 0x0184;
    /// `compute::OFFSET_OUT_UPPER` hardware constant.
    pub const OFFSET_OUT_UPPER: u32 = 0x0188;
    /// `compute::OFFSET_OUT` hardware constant.
    pub const OFFSET_OUT: u32 = 0x018C;
    /// `compute::LAUNCH_DMA` hardware constant.
    pub const LAUNCH_DMA: u32 = 0x01B0;
    /// `compute::LOAD_INLINE_DATA` hardware constant.
    pub const LOAD_INLINE_DATA: u32 = 0x01B4;

    /// `compute::SET_SHADER_SHARED_MEMORY_WINDOW` hardware constant.
    pub const SET_SHADER_SHARED_MEMORY_WINDOW: u32 = 0x0214;
    /// `compute::SET_SELECT_MAXWELL_TEXTURE_HEADERS` hardware constant.
    pub const SET_SELECT_MAXWELL_TEXTURE_HEADERS: u32 = 0x0218;
    /// `compute::INVALIDATE_SHADER_CACHES` hardware constant.
    pub const INVALIDATE_SHADER_CACHES: u32 = 0x021C;
    /// `compute::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI` hardware constant.
    pub const INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI: u32 = 0x0244;
    /// `compute::INVALIDATE_SKED_CACHES` hardware constant.
    pub const INVALIDATE_SKED_CACHES: u32 = 0x0298;
    /// `compute::SET_SHADER_SHARED_MEMORY_WINDOW_A` hardware constant.
    pub const SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
    /// `compute::SET_SHADER_SHARED_MEMORY_WINDOW_B` hardware constant.
    pub const SET_SHADER_SHARED_MEMORY_WINDOW_B: u32 = 0x02A4;
    /// `compute::SEND_PCAS_A` hardware constant.
    pub const SEND_PCAS_A: u32 = 0x02B4;
    /// `compute::SEND_SIGNALING_PCAS_B` hardware constant.
    pub const SEND_SIGNALING_PCAS_B: u32 = 0x02BC;
    /// `compute::SEND_SIGNALING_PCAS2_B` hardware constant.
    pub const SEND_SIGNALING_PCAS2_B: u32 = 0x02C0;

    /// `compute::SET_SLM_NON_THROTTLED_A` hardware constant.
    pub const SET_SLM_NON_THROTTLED_A: u32 = 0x02E4;
    /// `compute::SET_SLM_NON_THROTTLED_B` hardware constant.
    pub const SET_SLM_NON_THROTTLED_B: u32 = 0x02E8;
    /// `compute::SET_SLM_NON_THROTTLED_C` hardware constant.
    pub const SET_SLM_NON_THROTTLED_C: u32 = 0x02EC;
    /// `compute::SET_SLM_THROTTLED_A` hardware constant.
    pub const SET_SLM_THROTTLED_A: u32 = 0x02F0;
    /// `compute::SET_SLM_THROTTLED_B` hardware constant.
    pub const SET_SLM_THROTTLED_B: u32 = 0x02F4;
    /// `compute::SET_SLM_THROTTLED_C` hardware constant.
    pub const SET_SLM_THROTTLED_C: u32 = 0x02F8;

    /// `compute::SET_SHADER_LOCAL_MEMORY_WINDOW` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW: u32 = 0x077C;
    /// `compute::SET_SHADER_LOCAL_MEMORY_A` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
    /// `compute::SET_SHADER_LOCAL_MEMORY_B` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_B: u32 = 0x0794;
    /// `compute::SET_SHADER_LOCAL_MEMORY_WINDOW_A` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
    /// `compute::SET_SHADER_LOCAL_MEMORY_WINDOW_B` hardware constant.
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW_B: u32 = 0x07B4;

    /// `compute::INVALIDATE_SAMPLER_CACHE_NO_WFI` hardware constant.
    pub const INVALIDATE_SAMPLER_CACHE_NO_WFI: u32 = 0x1424;
    /// `compute::SET_TEX_SAMPLER_POOL_A` hardware constant.
    pub const SET_TEX_SAMPLER_POOL_A: u32 = 0x155C;
    /// `compute::SET_TEX_SAMPLER_POOL_B` hardware constant.
    pub const SET_TEX_SAMPLER_POOL_B: u32 = 0x1560;
    /// `compute::SET_TEX_SAMPLER_POOL_C` hardware constant.
    pub const SET_TEX_SAMPLER_POOL_C: u32 = 0x1564;
    /// `compute::SET_TEX_HEADER_POOL_A` hardware constant.
    pub const SET_TEX_HEADER_POOL_A: u32 = 0x1574;
    /// `compute::SET_TEX_HEADER_POOL_B` hardware constant.
    pub const SET_TEX_HEADER_POOL_B: u32 = 0x1578;
    /// `compute::SET_TEX_HEADER_POOL_C` hardware constant.
    pub const SET_TEX_HEADER_POOL_C: u32 = 0x157C;
    /// `compute::SET_PROGRAM_REGION_A` hardware constant.
    pub const SET_PROGRAM_REGION_A: u32 = 0x1608;
    /// `compute::SET_PROGRAM_REGION_B` hardware constant.
    pub const SET_PROGRAM_REGION_B: u32 = 0x160C;
    /// `compute::SET_RENDER_ENABLE_OVERRIDE` hardware constant.
    pub const SET_RENDER_ENABLE_OVERRIDE: u32 = 0x1944;

    /// `NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE`.
    pub const PCAS2_INVALIDATE_COPY_SCHEDULE: u32 = 0x3;
    /// `NVA0C0_SEND_SIGNALING_PCAS_B`: `INVALIDATE_TRUE (bit 0) | SCHEDULE_TRUE (bit 1)`.
    pub const PCAS_INVALIDATE_SCHEDULE: u32 = 0x3;
    /// `NVA0C0_SET_RENDER_ENABLE_OVERRIDE_MODE_ALWAYS_RENDER`.
    pub const RENDER_ENABLE_ALWAYS: u32 = 0x1;
}

/// DMA copy engine methods (`cl90b5.h`, `clc1b5.h`, `clcab5.h`).
pub mod copy {
    /// `copy::SET_OBJECT` hardware constant.
    pub const SET_OBJECT: u32 = 0x0000;
    /// `copy::LAUNCH_DMA` hardware constant.
    pub const LAUNCH_DMA: u32 = 0x0300;
    /// `copy::OFFSET_IN_UPPER` hardware constant.
    pub const OFFSET_IN_UPPER: u32 = 0x0400;
    /// `copy::OFFSET_IN_LOWER` hardware constant.
    pub const OFFSET_IN_LOWER: u32 = 0x0404;
    /// `copy::OFFSET_OUT_UPPER` hardware constant.
    pub const OFFSET_OUT_UPPER: u32 = 0x0408;
    /// `copy::OFFSET_OUT_LOWER` hardware constant.
    pub const OFFSET_OUT_LOWER: u32 = 0x040C;
    /// `copy::PITCH_IN` hardware constant.
    pub const PITCH_IN: u32 = 0x0410;
    /// `copy::PITCH_OUT` hardware constant.
    pub const PITCH_OUT: u32 = 0x0414;
    /// `copy::LINE_LENGTH_IN` hardware constant.
    pub const LINE_LENGTH_IN: u32 = 0x0418;
    /// `copy::LINE_COUNT` hardware constant.
    pub const LINE_COUNT: u32 = 0x041C;
    /// `copy::SET_REMAP_COMPONENTS` hardware constant.
    pub const SET_REMAP_COMPONENTS: u32 = 0x0708;
    /// `copy::SET_DST_BLOCK_SIZE` hardware constant.
    pub const SET_DST_BLOCK_SIZE: u32 = 0x070C;
    /// `copy::SET_DST_WIDTH` hardware constant.
    pub const SET_DST_WIDTH: u32 = 0x0710;
    /// `copy::SET_DST_HEIGHT` hardware constant.
    pub const SET_DST_HEIGHT: u32 = 0x0714;
    /// `copy::SET_DST_DEPTH` hardware constant.
    pub const SET_DST_DEPTH: u32 = 0x0718;
    /// `copy::SET_DST_LAYER` hardware constant.
    pub const SET_DST_LAYER: u32 = 0x071C;
    /// `copy::SET_DST_ORIGIN` hardware constant.
    pub const SET_DST_ORIGIN: u32 = 0x0720;
    /// `copy::SET_SRC_BLOCK_SIZE` hardware constant.
    pub const SET_SRC_BLOCK_SIZE: u32 = 0x0728;
    /// `copy::SET_SRC_WIDTH` hardware constant.
    pub const SET_SRC_WIDTH: u32 = 0x072C;
    /// `copy::SET_SRC_HEIGHT` hardware constant.
    pub const SET_SRC_HEIGHT: u32 = 0x0730;
    /// `copy::SET_SRC_DEPTH` hardware constant.
    pub const SET_SRC_DEPTH: u32 = 0x0734;
    /// `copy::SET_SRC_LAYER` hardware constant.
    pub const SET_SRC_LAYER: u32 = 0x0738;
    /// `copy::SET_SRC_ORIGIN` hardware constant.
    pub const SET_SRC_ORIGIN: u32 = 0x073C;
    /// `copy::SRC_ORIGIN_X` hardware constant.
    pub const SRC_ORIGIN_X: u32 = 0x0744;
    /// `copy::SRC_ORIGIN_Y` hardware constant.
    pub const SRC_ORIGIN_Y: u32 = 0x0748;
    /// `copy::DST_ORIGIN_X` hardware constant.
    pub const DST_ORIGIN_X: u32 = 0x074C;
    /// `copy::DST_ORIGIN_Y` hardware constant.
    pub const DST_ORIGIN_Y: u32 = 0x0750;

    /// `copy::XFER_NON_PIPELINED` hardware constant.
    pub const XFER_NON_PIPELINED: u32 = 0x2;
    /// `copy::FLUSH_TRUE` hardware constant.
    pub const FLUSH_TRUE: u32 = 1 << 2;
    /// `copy::SRC_LAYOUT_PITCH` hardware constant.
    pub const SRC_LAYOUT_PITCH: u32 = 1 << 7;
    /// `copy::DST_LAYOUT_PITCH` hardware constant.
    pub const DST_LAYOUT_PITCH: u32 = 1 << 8;
    /// `copy::MULTI_LINE_TRUE` hardware constant.
    pub const MULTI_LINE_TRUE: u32 = 1 << 9;
    /// `copy::REMAP_TRUE` hardware constant.
    pub const REMAP_TRUE: u32 = 1 << 10;

    /// `copy::GOB_HEIGHT_FERMI_8` hardware constant.
    pub const GOB_HEIGHT_FERMI_8: u32 = 0x1;

    /// `copy::KIND_BPP_BL_32` hardware constant.
    pub const KIND_BPP_BL_32: u32 = 0x0;
    /// `copy::KIND_BPP_BL_8` hardware constant.
    pub const KIND_BPP_BL_8: u32 = 0x1;
    /// `copy::KIND_BPP_BL_16` hardware constant.
    pub const KIND_BPP_BL_16: u32 = 0x2;
    /// `copy::KIND_BPP_BL_24` hardware constant.
    pub const KIND_BPP_BL_24: u32 = 0x3;

    /// `copy::REMAP_SRC_X` hardware constant.
    pub const REMAP_SRC_X: u32 = 0x0;
    /// `copy::REMAP_SRC_Y` hardware constant.
    pub const REMAP_SRC_Y: u32 = 0x1;
    /// `copy::REMAP_SRC_Z` hardware constant.
    pub const REMAP_SRC_Z: u32 = 0x2;
    /// `copy::REMAP_SRC_W` hardware constant.
    pub const REMAP_SRC_W: u32 = 0x3;
    /// `copy::REMAP_NO_WRITE` hardware constant.
    pub const REMAP_NO_WRITE: u32 = 0x6;
}

/// Texture sampler (TSC) and texture header (TIC) bitfield constants (`cl9097tex.h`, `clb097tex.h`,
/// `clcb97tex.h`).
pub mod tex {
    // TSC wrap modes (`NV9097_TEXSAMP0_ADDRESS_*`)
    /// `tex::WRAP_REPEAT` hardware constant.
    pub const WRAP_REPEAT: u32 = 0x0;
    /// `tex::WRAP_MIRROR` hardware constant.
    pub const WRAP_MIRROR: u32 = 0x1;
    /// `tex::WRAP_CLAMP_TO_EDGE` hardware constant.
    pub const WRAP_CLAMP_TO_EDGE: u32 = 0x2;
    /// `tex::WRAP_BORDER` hardware constant.
    pub const WRAP_BORDER: u32 = 0x3;
    /// `tex::WRAP_CLAMP_OGL` hardware constant.
    pub const WRAP_CLAMP_OGL: u32 = 0x4;
    /// `tex::WRAP_MIRROR_ONCE_CLAMP_TO_EDGE` hardware constant.
    pub const WRAP_MIRROR_ONCE_CLAMP_TO_EDGE: u32 = 0x5;
    /// `tex::WRAP_MIRROR_ONCE_BORDER` hardware constant.
    pub const WRAP_MIRROR_ONCE_BORDER: u32 = 0x6;
    /// `tex::WRAP_MIRROR_ONCE_CLAMP_OGL` hardware constant.
    pub const WRAP_MIRROR_ONCE_CLAMP_OGL: u32 = 0x7;

    // TSC filter enums (`NV9097_TEXSAMP1_*`)
    /// `tex::MAG_POINT` hardware constant.
    pub const MAG_POINT: u32 = 0x1;
    /// `tex::MAG_LINEAR` hardware constant.
    pub const MAG_LINEAR: u32 = 0x2;
    /// `tex::MIN_POINT` hardware constant.
    pub const MIN_POINT: u32 = 0x1;
    /// `tex::MIN_LINEAR` hardware constant.
    pub const MIN_LINEAR: u32 = 0x2;
    /// `tex::MIP_NONE` hardware constant.
    pub const MIP_NONE: u32 = 0x1;
    /// `tex::MIP_POINT` hardware constant.
    pub const MIP_POINT: u32 = 0x2;
    /// `tex::MIP_LINEAR` hardware constant.
    pub const MIP_LINEAR: u32 = 0x3;

    /// `tex::CUBEMAP_AUTO_SPAN_SEAM` hardware constant.
    pub const CUBEMAP_AUTO_SPAN_SEAM: u32 = 0x2;
    /// `tex::FLOAT_COORD_FORCE_UNNORMALIZED` hardware constant.
    pub const FLOAT_COORD_FORCE_UNNORMALIZED: u32 = 0x1;

    // TIC swizzle source enums (`NVB097_TEXHEAD_BL_{X,Y,Z,W}_SOURCE_*`, bits 30:19 of word 0)
    /// `tex::TIC_SRC_ZERO` hardware constant.
    pub const TIC_SRC_ZERO: u32 = 0x0;
    /// `tex::TIC_SRC_R` hardware constant.
    pub const TIC_SRC_R: u32 = 0x2;
    /// `tex::TIC_SRC_G` hardware constant.
    pub const TIC_SRC_G: u32 = 0x3;
    /// `tex::TIC_SRC_B` hardware constant.
    pub const TIC_SRC_B: u32 = 0x4;
    /// `tex::TIC_SRC_A` hardware constant.
    pub const TIC_SRC_A: u32 = 0x5;
    /// `tex::TIC_SRC_ONE_INT` hardware constant.
    pub const TIC_SRC_ONE_INT: u32 = 0x6;
    /// `tex::TIC_SRC_ONE_FLOAT` hardware constant.
    pub const TIC_SRC_ONE_FLOAT: u32 = 0x7;

    /// `NVB097_TEXHEAD_BL_S_R_G_B_CONVERSION` is `MW(150:150)` = word 4, bit 22.
    pub const TIC_SRGB_WORD: usize = 4;
    /// `tex::TIC_SRGB_BIT` hardware constant.
    pub const TIC_SRGB_BIT: u32 = 1 << 22;
}
