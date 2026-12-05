// SPDX-License-Identifier: MIT
//! Mesa `mme_builder` implementation of [`nvrm_logic::mme::MmeEmitter`] (`nvrm_mme.c`
//! backend without any C glue).

use core::mem::MaybeUninit;

use nvrm_logic::mme::{
    MmeCmp, MmeEmitter, MmeMacro, MmeVal, MmeVal64, QmdDispatchLayout, build_macro,
};
use nvrm_logic::mthd::{class, g3d};
use nvrm_sys::{
    MME_ALU_OP_ADD, MME_ALU_OP_ADDC, MME_CMP_OP_EQ, MME_CMP_OP_LTU, MME_VALUE_TYPE_IMM,
    MME_VALUE_TYPE_REG, MME_VALUE_TYPE_ZERO, mme_builder, mme_fermi_alu_to, mme_fermi_alu64_to,
    mme_fermi_builder_finish, mme_fermi_builder_init, mme_fermi_emit, mme_fermi_end_loop,
    mme_fermi_end_while, mme_fermi_load, mme_fermi_merge_to, mme_fermi_mthd_arr,
    mme_fermi_start_loop, mme_fermi_start_while, mme_fermi_state_arr_to, mme_tu104_alu_to,
    mme_tu104_alu64_to, mme_tu104_builder_finish, mme_tu104_builder_init, mme_tu104_emit,
    mme_tu104_end_loop, mme_tu104_end_while, mme_tu104_load_barrier, mme_tu104_load_to,
    mme_tu104_merge_to, mme_tu104_mthd, mme_tu104_start_loop, mme_tu104_start_while,
    mme_tu104_state_arr_to, mme_value, mme_value__bindgen_ty_1, mme_value64,
    nak_get_qmd_dispatch_size_layout, nv_device_info,
};

use crate::diag::{c_free, fatal};

fn to_sys_val(v: MmeVal) -> mme_value {
    match v {
        MmeVal::Zero => mme_value {
            type_: MME_VALUE_TYPE_ZERO,
            __bindgen_anon_1: mme_value__bindgen_ty_1 { imm: 0 },
        },
        MmeVal::Imm(x) => mme_value {
            type_: MME_VALUE_TYPE_IMM,
            __bindgen_anon_1: mme_value__bindgen_ty_1 { imm: x },
        },
        MmeVal::Reg(r) => mme_value {
            type_: MME_VALUE_TYPE_REG,
            __bindgen_anon_1: mme_value__bindgen_ty_1 { reg: r },
        },
    }
}

fn from_sys_val(v: mme_value) -> MmeVal {
    match v.type_ {
        MME_VALUE_TYPE_ZERO => MmeVal::Zero,
        // SAFETY: `type_ == MME_VALUE_TYPE_IMM` selects the `imm` union arm.
        MME_VALUE_TYPE_IMM => MmeVal::Imm(unsafe { v.__bindgen_anon_1.imm }),
        // SAFETY: `type_ == MME_VALUE_TYPE_REG` selects the `reg` union arm.
        MME_VALUE_TYPE_REG => MmeVal::Reg(unsafe { v.__bindgen_anon_1.reg }),
        other => fatal(format_args!("unexpected mme_value type {other}")),
    }
}

fn to_sys_val64(v: MmeVal64) -> mme_value64 {
    mme_value64 {
        lo: to_sys_val(v.lo),
        hi: to_sys_val(v.hi),
    }
}

fn to_sys_cmp(cmp: MmeCmp) -> (nvrm_sys::mme_cmp_op, bool) {
    match cmp {
        MmeCmp::Ult => (MME_CMP_OP_LTU, true),
        MmeCmp::Ine => (MME_CMP_OP_EQ, false),
    }
}

/// Thin wrapper around Mesa's `mme_builder` implementing [`MmeEmitter`].
struct MesaMmeEmitter<'a> {
    b: mme_builder,
    info: &'a nv_device_info,
    qmd: QmdDispatchLayout,
    while_stack: Vec<(MmeCmp, MmeVal, MmeVal)>,
}

impl<'a> MesaMmeEmitter<'a> {
    fn new(info: &'a nv_device_info) -> Self {
        let mut b = MaybeUninit::<mme_builder>::zeroed();
        let b_ptr = b.as_mut_ptr();
        // SAFETY: zeroed `mme_builder` is initialized before use; `info` outlives `Self`.
        unsafe { (*b_ptr).devinfo = info };
        if info.cls_eng3d >= class::TURING_A {
            // SAFETY: `b_ptr` points to a valid uninitialized `mme_builder` with `devinfo` set.
            unsafe { mme_tu104_builder_init(b_ptr) };
        } else {
            // SAFETY: `b_ptr` points to a valid uninitialized `mme_builder` with `devinfo` set.
            unsafe { mme_fermi_builder_init(b_ptr) };
        }
        // SAFETY: builder_init initialized all fields of `b`.
        let b = unsafe { b.assume_init() };
        // SAFETY: `info` is a valid device info struct.
        let l = unsafe { nak_get_qmd_dispatch_size_layout(info) };
        Self {
            b,
            info,
            qmd: QmdDispatchLayout {
                x_start: l.x_start,
                y_start: l.y_start,
                z_start: l.z_start,
            },
            while_stack: Vec::new(),
        }
    }

    fn is_turing(&self) -> bool {
        self.info.cls_eng3d >= class::TURING_A
    }

    fn finish(mut self) -> Vec<u32> {
        let mut size_b = 0usize;
        let ptr = if self.is_turing() {
            // SAFETY: `self.b` was initialized by `mme_tu104_builder_init` so `tu104` is active.
            unsafe {
                mme_tu104_builder_finish(&raw mut self.b.__bindgen_anon_1.tu104, &raw mut size_b)
            }
        } else {
            // SAFETY: `self.b` was initialized by `mme_fermi_builder_init` so `fermi` is active.
            unsafe {
                mme_fermi_builder_finish(&raw mut self.b.__bindgen_anon_1.fermi, &raw mut size_b)
            }
        };
        if ptr.is_null() {
            fatal(format_args!("MME macro build failed"));
        }
        assert!(size_b.is_multiple_of(4), "MME macro size not dword-aligned");
        let count = size_b / 4;
        // SAFETY: `mme_*_builder_finish` returned a heap allocation of `size_b` bytes (`count` u32s).
        let slice = unsafe { core::slice::from_raw_parts(ptr, count) };
        let out = slice.to_vec();
        // SAFETY: `ptr` was allocated by Mesa `malloc` in `mme_*_builder_finish`.
        unsafe { c_free(ptr.cast()) };
        out
    }

    fn reg_file_alloc(&mut self) -> u32 {
        // Mirrors `mme_reg_alloc_alloc` (`mme_builder.h`): find lowest clear bit in `exists & !alloc`.
        let avail = self.b.reg_alloc.exists & !self.b.reg_alloc.alloc;
        assert!(avail != 0, "MME register file exhausted");
        let reg = avail.trailing_zeros();
        self.b.reg_alloc.alloc |= 1u32 << reg;
        reg
    }
}

impl MmeEmitter for MesaMmeEmitter<'_> {
    fn cls_eng3d(&self) -> u16 {
        self.info.cls_eng3d
    }

    fn qmd_dispatch_layout(&self) -> QmdDispatchLayout {
        self.qmd
    }

    fn alloc_reg(&mut self) -> MmeVal {
        MmeVal::Reg(self.reg_file_alloc())
    }

    fn realloc_reg(&mut self, reg: MmeVal) {
        if let MmeVal::Reg(r) = reg {
            debug_assert_ne!(self.b.reg_alloc.exists & (1u32 << r), 0);
            debug_assert_eq!(self.b.reg_alloc.alloc & (1u32 << r), 0);
            self.b.reg_alloc.alloc |= 1u32 << r;
        }
    }

    fn free_reg(&mut self, reg: MmeVal) {
        if let MmeVal::Reg(r) = reg {
            debug_assert_ne!(self.b.reg_alloc.alloc & (1u32 << r), 0);
            self.b.reg_alloc.alloc &= !(1u32 << r);
        }
    }

    fn load(&mut self) -> MmeVal {
        if self.is_turing() {
            let dst = self.alloc_reg();
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe { mme_tu104_load_to(&raw mut self.b, to_sys_val(dst)) };
            dst
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            from_sys_val(unsafe { mme_fermi_load(&raw mut self.b) })
        }
    }

    fn mov(&mut self, src: MmeVal) -> MmeVal {
        let dst = self.alloc_reg();
        self.add_to(dst, src, MmeVal::Zero);
        dst
    }

    fn add_to(&mut self, dst: MmeVal, x: MmeVal, y: MmeVal) {
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe {
                mme_tu104_alu_to(
                    &raw mut self.b,
                    to_sys_val(dst),
                    MME_ALU_OP_ADD,
                    to_sys_val(x),
                    to_sys_val(y),
                );
            }
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe {
                mme_fermi_alu_to(
                    &raw mut self.b,
                    to_sys_val(dst),
                    MME_ALU_OP_ADD,
                    to_sys_val(x),
                    to_sys_val(y),
                );
            }
        }
    }

    fn add64_to(&mut self, dst: MmeVal64, x: MmeVal64, y: MmeVal64) {
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe {
                mme_tu104_alu64_to(
                    &raw mut self.b,
                    to_sys_val64(dst),
                    MME_ALU_OP_ADD,
                    MME_ALU_OP_ADDC,
                    to_sys_val64(x),
                    to_sys_val64(y),
                );
            }
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe {
                mme_fermi_alu64_to(
                    &raw mut self.b,
                    to_sys_val64(dst),
                    MME_ALU_OP_ADD,
                    MME_ALU_OP_ADDC,
                    to_sys_val64(x),
                    to_sys_val64(y),
                );
            }
        }
    }

    fn merge_to(
        &mut self,
        dst: MmeVal,
        x: MmeVal,
        y: MmeVal,
        dst_pos: u16,
        bits: u16,
        src_pos: u16,
    ) {
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe {
                mme_tu104_merge_to(
                    &raw mut self.b,
                    to_sys_val(dst),
                    to_sys_val(x),
                    to_sys_val(y),
                    dst_pos,
                    bits,
                    src_pos,
                );
            }
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe {
                mme_fermi_merge_to(
                    &raw mut self.b,
                    to_sys_val(dst),
                    to_sys_val(x),
                    to_sys_val(y),
                    dst_pos,
                    bits,
                    src_pos,
                );
            }
        }
    }

    fn state_to(&mut self, dst: MmeVal, state: u32) {
        let state_u16 = u16::try_from(state).unwrap_or_else(|_| {
            fatal(format_args!("MME state address 0x{state:x} exceeds u16"));
        });
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe {
                mme_tu104_state_arr_to(
                    &raw mut self.b,
                    to_sys_val(dst),
                    state_u16,
                    to_sys_val(MmeVal::Zero),
                );
            }
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe {
                mme_fermi_state_arr_to(
                    &raw mut self.b,
                    to_sys_val(dst),
                    state_u16,
                    to_sys_val(MmeVal::Zero),
                );
            }
        }
    }

    fn mthd(&mut self, mthd: u32) {
        let mthd_u16 = u16::try_from(mthd).unwrap_or_else(|_| {
            fatal(format_args!("MME method address 0x{mthd:x} exceeds u16"));
        });
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe { mme_tu104_mthd(&raw mut self.b, mthd_u16, to_sys_val(MmeVal::Zero)) };
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe { mme_fermi_mthd_arr(&raw mut self.b, mthd_u16, to_sys_val(MmeVal::Zero)) };
        }
    }

    fn emit(&mut self, val: MmeVal) {
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe { mme_tu104_emit(&raw mut self.b, to_sys_val(val)) };
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe { mme_fermi_emit(&raw mut self.b, to_sys_val(val)) };
        }
    }

    fn tu104_read_fifoed(&mut self, addr: MmeVal64, count: MmeVal) {
        debug_assert!(self.is_turing());
        self.mthd(g3d::SET_MME_MEM_ADDRESS_A);
        self.emit(addr.hi);
        self.emit(addr.lo);
        self.mthd(g3d::MME_DMA_READ_FIFOED);
        self.emit(count);
        // SAFETY: `self.b` is a live TU104 builder.
        unsafe { mme_tu104_load_barrier(&raw mut self.b) };
    }

    fn start_loop(&mut self, count: MmeVal) {
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe { mme_tu104_start_loop(&raw mut self.b, to_sys_val(count)) };
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe { mme_fermi_start_loop(&raw mut self.b, to_sys_val(count)) };
        }
    }

    fn end_loop(&mut self) {
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe { mme_tu104_end_loop(&raw mut self.b) };
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe { mme_fermi_end_loop(&raw mut self.b) };
        }
    }

    fn start_while(&mut self, cmp: MmeCmp, x: MmeVal, y: MmeVal) {
        self.while_stack.push((cmp, x, y));
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe { mme_tu104_start_while(&raw mut self.b) };
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe { mme_fermi_start_while(&raw mut self.b) };
        }
    }

    fn end_while(&mut self) {
        let Some((cmp, x, y)) = self.while_stack.pop() else {
            fatal(format_args!("MME end_while without matching start_while"));
        };
        let (op, if_true) = to_sys_cmp(cmp);
        if self.is_turing() {
            // SAFETY: `self.b` is a live TU104 builder.
            unsafe {
                mme_tu104_end_while(&raw mut self.b, op, if_true, to_sys_val(x), to_sys_val(y));
            }
        } else {
            // SAFETY: `self.b` is a live Fermi builder.
            unsafe {
                mme_fermi_end_while(&raw mut self.b, op, if_true, to_sys_val(x), to_sys_val(y));
            }
        }
    }
}

/// Builds all six MME macros for `info`, returning their compiled dword streams in upload order.
pub(crate) fn build_all_mme_macros(info: &nv_device_info) -> [Vec<u32>; 6] {
    let mut out = core::array::from_fn(|_| Vec::new());
    for (idx, macro_id) in MmeMacro::ALL.iter().enumerate() {
        let mut emitter = MesaMmeEmitter::new(info);
        build_macro(*macro_id, &mut emitter);
        out[idx] = emitter.finish();
    }
    out
}
