// SPDX-License-Identifier: MIT
//! Pure Rust definitions of `nvrm`'s 6 MME macros (`nvrm_mme.c` / NVK `nvk_cmd_draw.c` and
//! `nvk_cmd_dispatch.c`), parameterized over [`MmeEmitter`].

use nv_rm_core::conv::{const_u32_from_usize, high_u32, low_u32};

use crate::mthd::{class, g3d};
use crate::push::{PushSink, SUBC_3D};
use crate::state::DESC_NUM_WG_OFFSET;

/// MME macro indices uploaded to the 3D engine's macro RAM at channel init.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MmeMacro {
    /// Non-indexed indirect draw (`glDrawArraysIndirect`).
    DrawIndirect = 0,
    /// Indexed indirect draw (`glDrawElementsIndirect`).
    DrawIndexedIndirect = 1,
    /// Indirect compute dispatch (`glDispatchComputeIndirect`).
    DispatchIndirect = 2,
    /// FECS `SET_FALCON04` privileged register update (`nvk_mme_set_priv_reg`).
    SetPrivReg = 3,
    /// Pre-`PASCAL_B` direct instanced draw loop.
    Draw = 4,
    /// Pre-`PASCAL_B` direct indexed instanced draw loop.
    DrawIndexed = 5,
}

impl MmeMacro {
    /// All six macros in upload order.
    pub const ALL: [Self; 6] = [
        Self::DrawIndirect,
        Self::DrawIndexedIndirect,
        Self::DispatchIndirect,
        Self::SetPrivReg,
        Self::Draw,
        Self::DrawIndexed,
    ];

    /// Macro table index in MME start-address RAM.
    #[inline]
    pub const fn index(self) -> u32 {
        match self {
            Self::DrawIndirect => 0,
            Self::DrawIndexedIndirect => 1,
            Self::DispatchIndirect => 2,
            Self::SetPrivReg => 3,
            Self::Draw => 4,
            Self::DrawIndexed => 5,
        }
    }
}

/// Shadow scratch slot 0 for FECS `SET_FALCON04` (`SetPrivReg`).
pub const MME_SCRATCH_FALCON_0: u32 = 0;
/// Shadow scratch slot holding pre-Turing `BEGIN` word.
pub const MME_SCRATCH_DRAW_BEGIN: u32 = 3;
/// Shadow scratch slot holding spilled pre-Turing draw count.
pub const MME_SCRATCH_DRAW_COUNT: u32 = 4;
/// Shadow scratch slot holding pre-Turing indirect command padding dwords.
pub const MME_SCRATCH_DRAW_PAD_DW: u32 = 5;
/// Shadow scratch slot holding spilled pre-Turing draw index.
pub const MME_SCRATCH_DRAW_IDX: u32 = 6;

/// Method address of MME shadow scratch register `slot`.
#[inline]
pub const fn mme_scratch_mthd(slot: u32) -> u32 {
    g3d::set_mme_shadow_scratch(slot)
}

/// Method address of the pre-Turing `DRAW_BEGIN` shadow scratch slot (`0x340C`).
#[inline]
pub const fn mme_scratch_draw_begin_mthd() -> u32 {
    g3d::set_mme_shadow_scratch(MME_SCRATCH_DRAW_BEGIN)
}

/// Whether the 3D class supports MME DMA reads (`mme_tu104_read_fifoed`, Turing+).
#[inline]
pub const fn mme_dma(cls_eng3d: u16) -> bool {
    cls_eng3d >= class::TURING_A
}

/// `gr_gpcs_tpcs_sm_disp_ctrl` register address (`nvk_cmd_draw.c`).
#[inline]
pub const fn sm_disp_ctrl_reg(cls_eng3d: u16) -> u32 {
    if cls_eng3d >= class::HOPPER_A {
        0x0042_43A4
    } else if cls_eng3d >= class::VOLTA_A {
        0x0041_9BA4
    } else {
        0x0041_9F78
    }
}

/// `gr_gpcs_tpcs_sms_hww_warp_esr_report_mask` register address (`nvk_cmd_draw.c`).
#[inline]
pub const fn warp_esr_report_mask_reg(cls_eng3d: u16) -> u32 {
    if cls_eng3d >= class::HOPPER_A {
        0x0042_46A8
    } else if cls_eng3d >= class::VOLTA_A {
        0x0041_9EA8
    } else {
        0x0041_9E44
    }
}

/// `NO_OPERATION` method address (`cl9097.h`).
const NV9097_NO_OPERATION: u32 = 0x0100;

/// Abstract 32-bit MME operand (`mme_value` in Mesa `mme_builder.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmeVal {
    /// Hardware zero register.
    Zero,
    /// Constant immediate operand.
    Imm(u32),
    /// Allocated MME register index.
    Reg(u32),
}

/// Abstract 64-bit MME operand pair (`mme_value64` in Mesa `mme_builder.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmeVal64 {
    /// Low 32-bit word.
    pub lo: MmeVal,
    /// High 32-bit word.
    pub hi: MmeVal,
}

impl MmeVal64 {
    /// Constructs a 64-bit operand pair from low and high halves.
    #[inline]
    #[must_use]
    pub const fn new(lo: MmeVal, hi: MmeVal) -> Self {
        Self { lo, hi }
    }

    /// Constructs a 64-bit immediate operand.
    #[inline]
    #[must_use]
    pub const fn imm(v: u64) -> Self {
        Self {
            lo: MmeVal::Imm(low_u32(v)),
            hi: MmeVal::Imm(high_u32(v)),
        }
    }
}

/// Comparison operation for MME `while` loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmeCmp {
    /// Unsigned less-than (`MME_CMP_OP_ULT`).
    Ult,
    /// Not-equal (`MME_CMP_OP_INE`).
    Ine,
}

/// QMD dispatch-size bit layout returned by `nak_get_qmd_dispatch_size_layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QmdDispatchLayout {
    /// Bit offset of `CTA_RASTER_WIDTH` (`x`).
    pub x_start: u16,
    /// Bit offset of `CTA_RASTER_HEIGHT` (`y`).
    pub y_start: u16,
    /// Bit offset of `CTA_RASTER_DEPTH` (`z`).
    pub z_start: u16,
}

/// Backend emitter implemented over Mesa's `mme_builder` (in `nvrm-gallium`) or a mock recorder
/// (in unit tests).
pub trait MmeEmitter {
    /// Target 3D class ID.
    fn cls_eng3d(&self) -> u16;
    /// QMD dispatch-size bit offsets for the target compute class.
    fn qmd_dispatch_layout(&self) -> QmdDispatchLayout;

    /// Allocates a free general-purpose MME register.
    fn alloc_reg(&mut self) -> MmeVal;
    /// Re-claims a previously spilled MME register.
    fn realloc_reg(&mut self, reg: MmeVal);
    /// Releases an allocated MME register.
    fn free_reg(&mut self, reg: MmeVal);

    /// Loads one 32-bit dword from the macro parameter / DMA FIFO stream.
    fn load(&mut self) -> MmeVal;
    /// Moves `src` into a newly allocated register.
    fn mov(&mut self, src: MmeVal) -> MmeVal;
    /// 32-bit addition `dst = x + y`.
    fn add_to(&mut self, dst: MmeVal, x: MmeVal, y: MmeVal);
    /// 64-bit addition `dst = x + y`.
    fn add64_to(&mut self, dst: MmeVal64, x: MmeVal64, y: MmeVal64);
    /// Bitfield merge `dst = merge(x, y, dst_pos, bits, src_pos)`.
    fn merge_to(
        &mut self,
        dst: MmeVal,
        x: MmeVal,
        y: MmeVal,
        dst_pos: u16,
        bits: u16,
        src_pos: u16,
    );
    /// Reads shadow state register `state` into `dst`.
    fn state_to(&mut self, dst: MmeVal, state: u32);

    /// Sets the active method address for subsequent [`Self::emit`] calls.
    fn mthd(&mut self, mthd: u32);
    /// Emits one method data dword.
    fn emit(&mut self, val: MmeVal);
    /// Issues a Turing+ MME DMA FIFO read of `count` dwords from `addr`.
    fn tu104_read_fifoed(&mut self, addr: MmeVal64, count: MmeVal);

    /// Begins a counted loop running `count` iterations.
    fn start_loop(&mut self, count: MmeVal);
    /// Ends the innermost counted loop.
    fn end_loop(&mut self);
    /// Begins a `while (x <cmp> y)` loop.
    fn start_while(&mut self, cmp: MmeCmp, x: MmeVal, y: MmeVal);
    /// Ends the innermost `while` loop.
    fn end_while(&mut self);
}

#[inline]
fn load_addr64(b: &mut impl MmeEmitter) -> MmeVal64 {
    let hi = b.load();
    let lo = b.load();
    MmeVal64::new(lo, hi)
}

#[inline]
fn emit_addr64(b: &mut impl MmeEmitter, addr: MmeVal64) {
    b.emit(addr.hi);
    b.emit(addr.lo);
}

#[inline]
fn free_reg64(b: &mut impl MmeEmitter, v: MmeVal64) {
    b.free_reg(v.lo);
    b.free_reg(v.hi);
}

fn load_scratch(b: &mut impl MmeEmitter, slot: u32) -> MmeVal {
    let reg = b.alloc_reg();
    b.state_to(reg, mme_scratch_mthd(slot));
    reg
}

fn store_scratch(b: &mut impl MmeEmitter, slot: u32, data: MmeVal) {
    b.mthd(mme_scratch_mthd(slot));
    b.emit(data);
}

fn load_to_scratch(b: &mut impl MmeEmitter, slot: u32) {
    let val = b.load();
    store_scratch(b, slot, val);
    b.free_reg(val);
}

fn spill(b: &mut impl MmeEmitter, slot: u32, val: MmeVal) {
    if matches!(val, MmeVal::Reg(_)) {
        store_scratch(b, slot, val);
        b.free_reg(val);
    }
}

fn unspill(b: &mut impl MmeEmitter, slot: u32, val: MmeVal) {
    if matches!(val, MmeVal::Reg(_)) {
        b.realloc_reg(val);
        b.state_to(val, mme_scratch_mthd(slot));
    }
}

fn store_global(b: &mut impl MmeEmitter, addr: MmeVal64, v: MmeVal) {
    b.mthd(g3d::SET_REPORT_SEMAPHORE_A);
    emit_addr64(b, addr);
    b.emit(v);
    b.emit(MmeVal::Imm(0x1000_0000));
}

fn store_vec3_free_addr(
    b: &mut impl MmeEmitter,
    addr: MmeVal64,
    offset: u32,
    x: MmeVal,
    y: MmeVal,
    z: MmeVal,
) {
    if offset > 0 {
        b.add64_to(addr, addr, MmeVal64::imm(u64::from(offset)));
    }
    store_global(b, addr, x);
    b.add64_to(addr, addr, MmeVal64::imm(4));
    store_global(b, addr, y);
    b.add64_to(addr, addr, MmeVal64::imm(4));
    store_global(b, addr, z);
    free_reg64(b, addr);
}

fn store_qmd_dispatch_size(
    b: &mut impl MmeEmitter,
    qmd_addr: MmeVal64,
    x: MmeVal,
    y: MmeVal,
    z: MmeVal,
) {
    let layout = b.qmd_dispatch_layout();
    assert_eq!(layout.y_start, layout.x_start + 32);
    if layout.z_start == layout.y_start + 32 {
        store_vec3_free_addr(b, qmd_addr, u32::from(layout.x_start / 8), x, y, z);
    } else {
        assert_eq!(layout.z_start, layout.y_start + 16);
        b.add64_to(
            qmd_addr,
            qmd_addr,
            MmeVal64::imm(u64::from(layout.x_start / 8)),
        );
        store_global(b, qmd_addr, x);
        let yz = b.alloc_reg();
        b.merge_to(yz, y, z, 16, 16, 0);
        b.add64_to(qmd_addr, qmd_addr, MmeVal64::imm(4));
        store_global(b, qmd_addr, yz);
        b.free_reg(yz);
        free_reg64(b, qmd_addr);
    }
}

fn build_draw_loop(
    b: &mut impl MmeEmitter,
    begin_in: MmeVal,
    instance_count: MmeVal,
    start_mthd: u32,
    first: MmeVal,
    count: MmeVal,
) {
    let cls = b.cls_eng3d();
    let begin = if cls < class::TURING_A {
        load_scratch(b, MME_SCRATCH_DRAW_BEGIN)
    } else {
        begin_in
    };

    if cls < class::PASCAL_B {
        b.start_loop(instance_count);
    } else {
        b.mthd(g3d::SET_INSTANCE_COUNT);
        b.emit(instance_count);
    }

    b.mthd(g3d::BEGIN);
    b.emit(begin);

    b.mthd(start_mthd);
    b.emit(first);
    b.emit(count);

    b.mthd(g3d::END);
    b.emit(MmeVal::Zero);

    if cls < class::PASCAL_B {
        // `NV9097_BEGIN_INSTANCE_ID` (bits 27:26) = `SUBSEQUENT` (1).
        b.merge_to(begin, begin, MmeVal::Imm(1), 26, 2, 0);
        b.end_loop();
    }

    if cls < class::TURING_A {
        b.free_reg(begin);
    }
}

fn build_draw(b: &mut impl MmeEmitter, begin: MmeVal, draw: MmeVal) {
    let vertex_count = b.load();
    let instance_count = b.load();
    let first_vertex = b.load();
    let first_instance = b.load();

    b.mthd(g3d::SET_GLOBAL_BASE_INSTANCE_INDEX);
    b.emit(first_instance);
    b.free_reg(first_instance);
    b.mthd(g3d::SET_GLOBAL_BASE_VERTEX_INDEX);
    b.emit(MmeVal::Zero);
    b.mthd(g3d::SET_VERTEX_ID_BASE);
    b.emit(MmeVal::Zero);

    let pre_turing = b.cls_eng3d() < class::TURING_A;
    if pre_turing {
        spill(b, MME_SCRATCH_DRAW_IDX, draw);
    }

    build_draw_loop(
        b,
        begin,
        instance_count,
        g3d::SET_VERTEX_ARRAY_START,
        first_vertex,
        vertex_count,
    );

    b.free_reg(instance_count);
    b.free_reg(first_vertex);
    b.free_reg(vertex_count);

    if pre_turing {
        unspill(b, MME_SCRATCH_DRAW_IDX, draw);
    }
}

fn build_draw_indexed(b: &mut impl MmeEmitter, begin: MmeVal, draw: MmeVal) {
    let index_count = b.load();
    let instance_count = b.load();
    let first_index = b.load();
    let vertex_offset = b.load();
    let first_instance = b.load();

    b.mthd(g3d::SET_GLOBAL_BASE_VERTEX_INDEX);
    b.emit(vertex_offset);
    b.mthd(g3d::SET_VERTEX_ID_BASE);
    b.emit(vertex_offset);
    b.free_reg(vertex_offset);
    b.mthd(g3d::SET_GLOBAL_BASE_INSTANCE_INDEX);
    b.emit(first_instance);
    b.free_reg(first_instance);

    let pre_turing = b.cls_eng3d() < class::TURING_A;
    if pre_turing {
        spill(b, MME_SCRATCH_DRAW_IDX, draw);
    }

    build_draw_loop(
        b,
        begin,
        instance_count,
        g3d::SET_INDEX_BUFFER_F,
        first_index,
        index_count,
    );

    b.free_reg(instance_count);
    b.free_reg(first_index);
    b.free_reg(index_count);

    if pre_turing {
        unspill(b, MME_SCRATCH_DRAW_IDX, draw);
    }
}

fn build_draw_indirect_common(b: &mut impl MmeEmitter, indexed: bool) {
    let cmd_dw = if indexed { 5 } else { 4 };
    if mme_dma(b.cls_eng3d()) {
        let begin = b.load();
        let draw_addr = load_addr64(b);
        let draw_count = b.load();
        let stride = b.load();

        let draw = b.mov(MmeVal::Zero);
        b.start_while(MmeCmp::Ult, draw, draw_count);
        b.tu104_read_fifoed(draw_addr, MmeVal::Imm(cmd_dw));
        if indexed {
            build_draw_indexed(b, begin, draw);
        } else {
            build_draw(b, begin, draw);
        }
        b.add_to(draw, draw, MmeVal::Imm(1));
        b.add64_to(draw_addr, draw_addr, MmeVal64::new(stride, MmeVal::Zero));
        b.end_while();
    } else {
        let draw_count = b.load();
        load_to_scratch(b, MME_SCRATCH_DRAW_PAD_DW);

        let draw = b.mov(MmeVal::Zero);
        b.start_while(MmeCmp::Ine, draw, draw_count);
        spill(b, MME_SCRATCH_DRAW_COUNT, draw_count);
        if indexed {
            build_draw_indexed(b, MmeVal::Zero, draw);
        } else {
            build_draw(b, MmeVal::Zero, draw);
        }
        b.add_to(draw, draw, MmeVal::Imm(1));

        let pad_dw = load_scratch(b, MME_SCRATCH_DRAW_PAD_DW);
        b.start_loop(pad_dw);
        let discarded = b.load();
        b.free_reg(discarded);
        b.end_loop();
        b.free_reg(pad_dw);

        unspill(b, MME_SCRATCH_DRAW_COUNT, draw_count);
        b.end_while();
    }
}

fn build_draw_direct(b: &mut impl MmeEmitter, indexed: bool) {
    let begin = if mme_dma(b.cls_eng3d()) {
        b.load()
    } else {
        MmeVal::Zero
    };
    let draw_index = b.load();
    if indexed {
        build_draw_indexed(b, begin, draw_index);
    } else {
        build_draw(b, begin, draw_index);
    }
}

fn build_dispatch_indirect(b: &mut impl MmeEmitter) {
    if mme_dma(b.cls_eng3d()) {
        let dispatch_addr = load_addr64(b);
        let desc_addr = load_addr64(b);
        let qmd_addr = load_addr64(b);

        b.tu104_read_fifoed(dispatch_addr, MmeVal::Imm(3));
        free_reg64(b, dispatch_addr);
        let x = b.load();
        let y = b.load();
        let z = b.load();

        store_vec3_free_addr(b, desc_addr, DESC_NUM_WG_OFFSET, x, y, z);
        store_qmd_dispatch_size(b, qmd_addr, x, y, z);
        b.free_reg(x);
        b.free_reg(y);
        b.free_reg(z);
    } else {
        let x = b.load();
        let y = b.load();
        let z = b.load();

        let desc_addr = load_addr64(b);
        store_vec3_free_addr(b, desc_addr, DESC_NUM_WG_OFFSET, x, y, z);

        let qmd_addr = load_addr64(b);
        store_qmd_dispatch_size(b, qmd_addr, x, y, z);
        b.free_reg(x);
        b.free_reg(y);
        b.free_reg(z);
    }
}

fn build_set_priv_reg(b: &mut impl MmeEmitter) {
    let value = b.load();
    let mask = b.load();
    let reg = b.load();

    b.mthd(g3d::WAIT_FOR_IDLE);
    b.emit(MmeVal::Zero);

    b.mthd(mme_scratch_mthd(MME_SCRATCH_FALCON_0));
    b.emit(MmeVal::Zero);
    b.emit(value);
    b.emit(mask);

    b.mthd(g3d::SET_FALCON04);
    b.emit(reg);

    let loop_cond = b.mov(MmeVal::Zero);
    b.start_while(MmeCmp::Ine, loop_cond, MmeVal::Imm(1));
    b.state_to(loop_cond, mme_scratch_mthd(MME_SCRATCH_FALCON_0));
    b.mthd(NV9097_NO_OPERATION);
    b.emit(MmeVal::Zero);
    b.end_while();
}

/// Builds the instruction sequence for one [`MmeMacro`] into `b`.
pub fn build_macro(macro_id: MmeMacro, b: &mut impl MmeEmitter) {
    match macro_id {
        MmeMacro::DrawIndirect => build_draw_indirect_common(b, false),
        MmeMacro::DrawIndexedIndirect => build_draw_indirect_common(b, true),
        MmeMacro::DispatchIndirect => build_dispatch_indirect(b),
        MmeMacro::SetPrivReg => build_set_priv_reg(b),
        MmeMacro::Draw => build_draw_direct(b, false),
        MmeMacro::DrawIndexed => build_draw_direct(b, true),
    }
}

/// Emits the MME macro upload and `MAXWELL_B`+ SM privilege-register setup into `p`.
pub fn emit_mme_upload(p: &mut impl PushSink, cls_eng3d: u16, macros: [&[u32]; 6]) {
    let mut mme_pos = 0u32;
    for (mme, words) in macros.iter().enumerate() {
        let mme_idx = const_u32_from_usize(mme);
        let num_dw = const_u32_from_usize(words.len());
        p.mthd(
            SUBC_3D,
            g3d::LOAD_MME_START_ADDRESS_RAM_POINTER,
            &[mme_idx, mme_pos],
        );
        p.begin_one_inc(SUBC_3D, g3d::LOAD_MME_INSTRUCTION_RAM_POINTER);
        p.inline_data(mme_pos);
        p.inline_array(words);
        mme_pos += num_dw;
    }

    if cls_eng3d < class::MAXWELL_B {
        return;
    }
    p.one_inc(
        SUBC_3D,
        g3d::call_mme_macro(MmeMacro::SetPrivReg.index()),
        &[0, 1 << 3, sm_disp_ctrl_reg(cls_eng3d)],
    );
    p.one_inc(
        SUBC_3D,
        g3d::call_mme_macro(MmeMacro::SetPrivReg.index()),
        &[0, 1 << 14, warp_esr_report_mask_reg(cls_eng3d)],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::push::{VecPush, hdr_incr, hdr_one_inc};

    struct MockMme {
        cls: u16,
        qmd: QmdDispatchLayout,
        live_regs: u32,
        next_id: u32,
        ops: Vec<&'static str>,
    }

    impl MockMme {
        fn new(cls: u16, z_packed: bool) -> Self {
            Self {
                cls,
                qmd: QmdDispatchLayout {
                    x_start: 128,
                    y_start: 160,
                    z_start: if z_packed { 176 } else { 192 },
                },
                live_regs: 0,
                next_id: 1,
                ops: Vec::new(),
            }
        }
    }

    impl MmeEmitter for MockMme {
        fn cls_eng3d(&self) -> u16 {
            self.cls
        }
        fn qmd_dispatch_layout(&self) -> QmdDispatchLayout {
            self.qmd
        }
        fn alloc_reg(&mut self) -> MmeVal {
            self.live_regs += 1;
            let id = self.next_id;
            self.next_id += 1;
            MmeVal::Reg(id)
        }
        fn realloc_reg(&mut self, reg: MmeVal) {
            assert!(matches!(reg, MmeVal::Reg(_)));
            self.live_regs += 1;
        }
        fn free_reg(&mut self, reg: MmeVal) {
            if matches!(reg, MmeVal::Reg(_)) {
                assert!(self.live_regs > 0);
                self.live_regs -= 1;
            }
        }
        fn load(&mut self) -> MmeVal {
            self.ops.push("load");
            self.alloc_reg()
        }
        fn mov(&mut self, _src: MmeVal) -> MmeVal {
            self.ops.push("mov");
            self.alloc_reg()
        }
        fn add_to(&mut self, _dst: MmeVal, _x: MmeVal, _y: MmeVal) {
            self.ops.push("add");
        }
        fn add64_to(&mut self, _dst: MmeVal64, _x: MmeVal64, _y: MmeVal64) {
            self.ops.push("add64");
        }
        fn merge_to(&mut self, _dst: MmeVal, _x: MmeVal, _y: MmeVal, _: u16, _: u16, _: u16) {
            self.ops.push("merge");
        }
        fn state_to(&mut self, _dst: MmeVal, _state: u32) {
            self.ops.push("state");
        }
        fn mthd(&mut self, _mthd: u32) {
            self.ops.push("mthd");
        }
        fn emit(&mut self, _val: MmeVal) {
            self.ops.push("emit");
        }
        fn tu104_read_fifoed(&mut self, _addr: MmeVal64, _count: MmeVal) {
            assert!(self.cls >= class::TURING_A);
            self.ops.push("fifo");
        }
        fn start_loop(&mut self, _count: MmeVal) {
            self.ops.push("loop");
        }
        fn end_loop(&mut self) {
            self.ops.push("end_loop");
        }
        fn start_while(&mut self, _cmp: MmeCmp, _x: MmeVal, _y: MmeVal) {
            self.ops.push("while");
        }
        fn end_while(&mut self) {
            self.ops.push("end_while");
        }
    }

    #[test]
    fn all_six_macros_build_across_maxwell_pascal_turing_blackwell() {
        for &(cls, z_packed) in &[
            (class::MAXWELL_A, true),
            (class::PASCAL_A, true),
            (class::PASCAL_B, true),
            (class::TURING_A, true),
            (class::BLACKWELL_A, false),
        ] {
            for macro_id in MmeMacro::ALL {
                let mut mock = MockMme::new(cls, z_packed);
                build_macro(macro_id, &mut mock);
                assert_ne!(mock.ops.len(), 0);
                if cls < class::TURING_A {
                    assert!(!mock.ops.contains(&"fifo"));
                }
            }
        }
    }

    #[test]
    fn mme_upload_emits_priv_regs_on_maxwell_b_plus_only() {
        let mut p_old = VecPush::new();
        emit_mme_upload(
            &mut p_old,
            class::MAXWELL_A,
            [&[1], &[2], &[3], &[4], &[5], &[6]],
        );
        let len_old = p_old.as_slice().len();
        assert_eq!(len_old, 6 * (3 + 3));

        let mut p_new = VecPush::new();
        emit_mme_upload(
            &mut p_new,
            class::BLACKWELL_A,
            [&[1], &[2], &[3], &[4], &[5], &[6]],
        );
        assert_eq!(p_new.as_slice().len(), len_old + 8);
        assert_eq!(
            p_new.as_slice()[0..3],
            [
                hdr_incr(SUBC_3D, g3d::LOAD_MME_START_ADDRESS_RAM_POINTER, 2),
                0,
                0
            ]
        );
        assert_eq!(
            p_new.as_slice()[len_old..],
            [
                hdr_one_inc(SUBC_3D, g3d::call_mme_macro(3), 3),
                0,
                1 << 3,
                0x0042_43A4,
                hdr_one_inc(SUBC_3D, g3d::call_mme_macro(3), 3),
                0,
                1 << 14,
                0x0042_46A8,
            ]
        );
    }
}
