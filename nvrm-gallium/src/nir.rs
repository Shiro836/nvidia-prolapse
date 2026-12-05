// SPDX-License-Identifier: MIT
//! NIR lowering passes (textures, shader images, SSBO/UBO descriptor table, UBO -> `ldc_nv`)
//! and NAK shader compilation.

use core::ffi::{c_int, c_uint, c_void};
use core::mem::MaybeUninit;
use std::sync::Arc;

use nv_rm_core::conv::const_u32_from_usize;
use nvrm_logic::state::{
    CS_DESC_CBUF, CS_TEX_CBUF, DESC_CBUF_SLOT, DESC_NUM_WG_OFFSET, DESC_SSBO_OFFSET,
    DESC_UBO_OFFSET, MAX_IMAGES, MAX_RTS, MAX_TEX_UNITS, TEX_CBUF_SLOT,
};
use nvrm_sys::{
    _mesa_shader_stage_to_string, ACCESS_CAN_REORDER, ACCESS_NON_WRITEABLE, GLSL_SAMPLER_DIM_2D,
    GLSL_SAMPLER_DIM_BUF, GLSL_SAMPLER_DIM_EXTERNAL, GLSL_SAMPLER_DIM_MS,
    GLSL_SAMPLER_DIM_SUBPASS_MS, MESA_LOG_ERROR, MESA_LOG_INFO, MESA_SHADER_COMPUTE,
    MESA_SHADER_FRAGMENT, MESA_SHADER_GEOMETRY, MESA_SHADER_VERTEX, VERT_ATTRIB_GENERIC0,
    gl_access_qualifier, mesa_shader_stage, nak_compile_shader, nak_compile_shader_panic_message,
    nak_shader_bin_destroy, nir_builder, nir_def, nir_def_rewrite_uses, nir_if_phi,
    nir_image_intrinsic_type_bindless, nir_instr, nir_instr_remove_v, nir_instr_type_tex,
    nir_intrinsic_bindless_image_atomic, nir_intrinsic_bindless_image_atomic_swap,
    nir_intrinsic_bindless_image_load, nir_intrinsic_bindless_image_size,
    nir_intrinsic_bindless_image_store, nir_intrinsic_get_ssbo_size, nir_intrinsic_image_atomic,
    nir_intrinsic_image_atomic_swap, nir_intrinsic_image_deref_atomic,
    nir_intrinsic_image_deref_atomic_swap, nir_intrinsic_image_deref_load,
    nir_intrinsic_image_deref_samples, nir_intrinsic_image_deref_size,
    nir_intrinsic_image_deref_store, nir_intrinsic_image_load, nir_intrinsic_image_samples,
    nir_intrinsic_image_size, nir_intrinsic_image_sparse_load, nir_intrinsic_image_store,
    nir_intrinsic_instr, nir_intrinsic_load_num_workgroups, nir_intrinsic_load_ssbo,
    nir_intrinsic_load_ubo, nir_intrinsic_ssbo_atomic, nir_intrinsic_ssbo_atomic_swap,
    nir_intrinsic_store_ssbo, nir_lower_compute_system_values,
    nir_lower_compute_system_values_options, nir_lower_fragcolor, nir_lower_image,
    nir_lower_image_options, nir_lower_tex, nir_lower_tex_options, nir_metadata_all,
    nir_metadata_control_flow, nir_metadata_none, nir_normalize_cubemap_coords, nir_pop_if,
    nir_push_else, nir_push_if, nir_rewrite_image_intrinsic, nir_shader, nir_shader_clone,
    nir_tex_instr, nir_tex_instr_add_src, nir_tex_instr_need_sampler, nir_tex_instr_remove_src,
    nir_tex_src_sampler_deref, nir_tex_src_sampler_offset, nir_tex_src_texture_deref,
    nir_tex_src_texture_handle, nir_tex_src_texture_offset, nir_variable, nvrm_mesa_nir_channel,
    nvrm_mesa_nir_foreach_shader_in_var, nvrm_mesa_nir_global_atomic,
    nvrm_mesa_nir_global_atomic_swap, nvrm_mesa_nir_iadd, nvrm_mesa_nir_iadd_imm,
    nvrm_mesa_nir_iand, nvrm_mesa_nir_imm_int, nvrm_mesa_nir_imm_zero, nvrm_mesa_nir_imul_imm,
    nvrm_mesa_nir_intrin_access, nvrm_mesa_nir_intrin_align_mul, nvrm_mesa_nir_intrin_align_offset,
    nvrm_mesa_nir_intrin_atomic_op, nvrm_mesa_nir_intrin_has_range_base,
    nvrm_mesa_nir_intrin_image_dim, nvrm_mesa_nir_intrin_range_base,
    nvrm_mesa_nir_intrin_write_mask, nvrm_mesa_nir_isub, nvrm_mesa_nir_ldc_nv,
    nvrm_mesa_nir_load_global, nvrm_mesa_nir_log_shader, nvrm_mesa_nir_pack_64_2x32_split,
    nvrm_mesa_nir_set_cursor_before_instr, nvrm_mesa_nir_shader_instructions_pass,
    nvrm_mesa_nir_shader_intrinsics_pass, nvrm_mesa_nir_src_as_uint, nvrm_mesa_nir_src_is_const,
    nvrm_mesa_nir_store_global, nvrm_mesa_nir_tex_src_index, nvrm_mesa_nir_u2u64,
    nvrm_mesa_nir_u2uN, nvrm_mesa_nir_uge, nvrm_mesa_nir_ult, ralloc_free,
};

use crate::diag::{Diag, cstr_to_lossy, fatal, log_err, log_info, log_multiline};
use crate::screen::NvrmScreen;
use crate::shader_cache::{NAK_FS_KEY, ShaderBin};

/// Returns 1 + the index of the highest set bit in `words`, or 0 if all words are zero.
fn bitset_last_bit(words: &[u32]) -> u32 {
    for (idx, &w) in words.iter().enumerate().rev() {
        if w != 0 {
            let base = u32::try_from(idx).unwrap_or(0) * 32;
            return base + (32 - w.leading_zeros());
        }
    }
    0
}

fn tex_cbuf_for_stage(stage: mesa_shader_stage) -> c_int {
    let slot = if stage == MESA_SHADER_COMPUTE {
        CS_TEX_CBUF
    } else {
        TEX_CBUF_SLOT
    };
    c_int::try_from(slot).unwrap_or(0)
}

// Uppercase aliases for bindgen's lowercase `nir_intrinsic_*` enum constants so `match` arms
// satisfy `non_upper_case_globals` without lint suppression.
const INTR_IMAGE_LOAD: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_load;
const INTR_IMAGE_SPARSE_LOAD: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_sparse_load;
const INTR_IMAGE_STORE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_store;
const INTR_IMAGE_ATOMIC: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_atomic;
const INTR_IMAGE_ATOMIC_SWAP: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_atomic_swap;
const INTR_IMAGE_SIZE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_size;
const INTR_IMAGE_SAMPLES: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_samples;
const INTR_IMAGE_DEREF_LOAD: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_deref_load;
const INTR_IMAGE_DEREF_STORE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_deref_store;
const INTR_IMAGE_DEREF_ATOMIC: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_deref_atomic;
const INTR_IMAGE_DEREF_ATOMIC_SWAP: nvrm_sys::nir_intrinsic_op =
    nir_intrinsic_image_deref_atomic_swap;
const INTR_IMAGE_DEREF_SIZE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_deref_size;
const INTR_IMAGE_DEREF_SAMPLES: nvrm_sys::nir_intrinsic_op = nir_intrinsic_image_deref_samples;
const INTR_BINDLESS_IMAGE_LOAD: nvrm_sys::nir_intrinsic_op = nir_intrinsic_bindless_image_load;
const INTR_BINDLESS_IMAGE_STORE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_bindless_image_store;
const INTR_BINDLESS_IMAGE_ATOMIC: nvrm_sys::nir_intrinsic_op = nir_intrinsic_bindless_image_atomic;
const INTR_BINDLESS_IMAGE_ATOMIC_SWAP: nvrm_sys::nir_intrinsic_op =
    nir_intrinsic_bindless_image_atomic_swap;
const INTR_BINDLESS_IMAGE_SIZE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_bindless_image_size;
const INTR_LOAD_SSBO: nvrm_sys::nir_intrinsic_op = nir_intrinsic_load_ssbo;
const INTR_STORE_SSBO: nvrm_sys::nir_intrinsic_op = nir_intrinsic_store_ssbo;
const INTR_SSBO_ATOMIC: nvrm_sys::nir_intrinsic_op = nir_intrinsic_ssbo_atomic;
const INTR_SSBO_ATOMIC_SWAP: nvrm_sys::nir_intrinsic_op = nir_intrinsic_ssbo_atomic_swap;
const INTR_GET_SSBO_SIZE: nvrm_sys::nir_intrinsic_op = nir_intrinsic_get_ssbo_size;
const INTR_LOAD_UBO: nvrm_sys::nir_intrinsic_op = nir_intrinsic_load_ubo;
const INTR_LOAD_NUM_WORKGROUPS: nvrm_sys::nir_intrinsic_op = nir_intrinsic_load_num_workgroups;

fn builder_stage(b: *mut nir_builder) -> mesa_shader_stage {
    // SAFETY: `b` is a live `nir_builder` inside a NIR pass callback.
    let shader = unsafe { (*b).shader };
    // SAFETY: `shader` is a live `nir_shader` owned by the pass.
    unsafe { (*shader).info.stage() }
}

fn set_cursor_before_intr(b: *mut nir_builder, intr: *mut nir_intrinsic_instr) {
    // SAFETY: `intr` is a live `nir_intrinsic_instr`.
    let instr_ptr = unsafe { &raw mut (*intr).instr };
    // SAFETY: `b` and `instr_ptr` are valid.
    unsafe { nvrm_mesa_nir_set_cursor_before_instr(b, instr_ptr) };
}

fn intr_src_at(intr: *mut nir_intrinsic_instr, n: usize, idx: usize) -> nvrm_sys::nir_src {
    // SAFETY: `intr` is live inside a NIR pass callback.
    let intr_ref = unsafe { &*intr };
    // SAFETY: caller ensures this intrinsic opcode has at least `n` sources.
    let srcs = unsafe { intr_ref.src.as_slice(n) };
    srcs[idx]
}

fn rewrite_and_remove_intr(intr: *mut nir_intrinsic_instr, res: *mut nir_def) {
    if !res.is_null() {
        // SAFETY: `intr` is live.
        let def_ptr = unsafe { &raw mut (*intr).def };
        // SAFETY: rewriting uses of `def_ptr` with `res`.
        unsafe { nir_def_rewrite_uses(def_ptr, res) };
    }
    // SAFETY: `intr` is live.
    let instr_ptr = unsafe { &raw mut (*intr).instr };
    // SAFETY: removing replaced instruction from NIR.
    unsafe { nir_instr_remove_v(instr_ptr) };
}

fn stage_name(stage: mesa_shader_stage) -> String {
    // SAFETY: returns a static NUL-terminated stage name string.
    let ptr = unsafe { _mesa_shader_stage_to_string(u32::try_from(stage).unwrap_or(0)) };
    // SAFETY: static string from Mesa.
    unsafe { cstr_to_lossy(ptr) }
}

// ---- Texture lowering -------------------------------------------------------

extern "C" fn lower_tex_instr_cb(
    b: *mut nir_builder,
    instr: *mut nir_instr,
    _data: *mut c_void,
) -> bool {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_lower_tex_instr", || {
        // SAFETY: `instr` is valid inside NIR instruction pass.
        if unsafe { (*instr).type_ } != nir_instr_type_tex {
            return false;
        }
        // SAFETY: `type_ == nir_instr_type_tex` means `instr` is at offset 0 of `nir_tex_instr`.
        let tex = unsafe { &mut *instr.cast::<nir_tex_instr>() };
        // SAFETY: `b` and `instr` are valid.
        unsafe { nvrm_mesa_nir_set_cursor_before_instr(b, instr) };

        if tex.sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL {
            tex.sampler_dim = GLSL_SAMPLER_DIM_2D;
        }
        // SAFETY: `tex` is valid.
        let has_tex_deref = unsafe { nvrm_mesa_nir_tex_src_index(tex, nir_tex_src_texture_deref) };
        // SAFETY: `tex` is valid.
        let has_samp_deref = unsafe { nvrm_mesa_nir_tex_src_index(tex, nir_tex_src_sampler_deref) };
        if has_tex_deref >= 0 || has_samp_deref >= 0 {
            fatal(format_args!(
                "texture derefs reached the driver (st/mesa lowers samplers)"
            ));
        }
        // SAFETY: `tex` is valid.
        if unsafe { nir_tex_instr_need_sampler(tex) } && tex.sampler_index != tex.texture_index {
            fatal(format_args!(
                "texture unit {} sampled with sampler unit {}: not implemented",
                tex.texture_index, tex.sampler_index
            ));
        }

        let base_off = c_int::try_from(tex.texture_index * 4).unwrap_or(0);
        // SAFETY: `b` is a live `nir_builder`.
        let mut offset = unsafe { nvrm_mesa_nir_imm_int(b, base_off) };
        // SAFETY: `tex` is valid.
        let toff = unsafe { nvrm_mesa_nir_tex_src_index(tex, nir_tex_src_texture_offset) };
        if toff >= 0 {
            let idx = usize::try_from(toff).unwrap_or(0);
            // SAFETY: `toff < tex.num_srcs`.
            let src_ptr = unsafe { tex.src.add(idx) };
            // SAFETY: `src_ptr` points to a valid `nir_tex_src`.
            let ssa = unsafe { (*src_ptr).src.ssa };
            // SAFETY: `b` and `ssa` are valid.
            let scaled = unsafe { nvrm_mesa_nir_imul_imm(b, ssa, 4) };
            // SAFETY: `b`, `offset`, `scaled` are valid.
            offset = unsafe { nvrm_mesa_nir_iadd(b, offset, scaled) };
        }

        let stage = builder_stage(b);
        // SAFETY: `b` is live.
        let cbuf = unsafe { nvrm_mesa_nir_imm_int(b, tex_cbuf_for_stage(stage)) };
        // SAFETY: `b`, `cbuf`, `offset` are valid.
        let handle = unsafe { nvrm_mesa_nir_ldc_nv(b, 1, 32, cbuf, offset, 0, 4, 0) };

        // SAFETY: `tex` is valid.
        let soff = unsafe { nvrm_mesa_nir_tex_src_index(tex, nir_tex_src_sampler_offset) };
        if soff >= 0 {
            let su = c_uint::try_from(soff).unwrap_or(0);
            // SAFETY: `su` is a valid source index in `tex`.
            unsafe { nir_tex_instr_remove_src(tex, su) };
        }
        // SAFETY: `tex` is valid.
        let toff2 = unsafe { nvrm_mesa_nir_tex_src_index(tex, nir_tex_src_texture_offset) };
        if toff2 >= 0 {
            let tu = c_uint::try_from(toff2).unwrap_or(0);
            // SAFETY: `tu` is a valid source index in `tex`.
            unsafe { nir_tex_instr_remove_src(tex, tu) };
        }
        // SAFETY: `tex` and `handle` are valid.
        unsafe { nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle) };
        tex.texture_index = 0;
        tex.sampler_index = 0;
        true
    })
}

fn lower_textures(nir: *mut nir_shader) {
    // SAFETY: zero-initialized plain C options struct before setting fields.
    let mut opts = unsafe { MaybeUninit::<nir_lower_tex_options>::zeroed().assume_init() };
    opts.lower_txd_3d = true;
    opts.lower_txd_cube_map = true;
    opts.lower_txd_clamp = true;
    opts.lower_txd_shadow = true;
    opts.lower_txp = u32::MAX;
    opts.lower_invalid_implicit_lod = true;
    // SAFETY: `nir` and `opts` are valid.
    let _: bool = unsafe { nir_lower_tex(nir, &raw const opts) };
    // SAFETY: `nir` is valid.
    let _: bool = unsafe { nir_normalize_cubemap_coords(nir) };
    // SAFETY: `nir` is valid.
    let _: bool = unsafe {
        nvrm_mesa_nir_shader_instructions_pass(
            nir,
            Some(lower_tex_instr_cb),
            nir_metadata_control_flow,
            core::ptr::null_mut(),
        )
    };
}

// ---- Shader image lowering --------------------------------------------------

extern "C" fn lower_image_instr_cb(
    b: *mut nir_builder,
    intr: *mut nir_intrinsic_instr,
    _data: *mut c_void,
) -> bool {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_lower_image_instr", || {
        // SAFETY: `intr` is valid inside NIR intrinsics pass.
        let op = unsafe { (*intr).intrinsic };
        match op {
            INTR_IMAGE_LOAD
            | INTR_IMAGE_SPARSE_LOAD
            | INTR_IMAGE_STORE
            | INTR_IMAGE_ATOMIC
            | INTR_IMAGE_ATOMIC_SWAP
            | INTR_IMAGE_SIZE
            | INTR_IMAGE_SAMPLES => {}
            INTR_IMAGE_DEREF_LOAD
            | INTR_IMAGE_DEREF_STORE
            | INTR_IMAGE_DEREF_ATOMIC
            | INTR_IMAGE_DEREF_ATOMIC_SWAP
            | INTR_IMAGE_DEREF_SIZE
            | INTR_IMAGE_DEREF_SAMPLES => {
                fatal(format_args!(
                    "image derefs reached the driver (nir_images_as_deref is off)"
                ));
            }
            INTR_BINDLESS_IMAGE_LOAD
            | INTR_BINDLESS_IMAGE_STORE
            | INTR_BINDLESS_IMAGE_ATOMIC
            | INTR_BINDLESS_IMAGE_ATOMIC_SWAP
            | INTR_BINDLESS_IMAGE_SIZE => {
                fatal(format_args!(
                    "bindless images (ARB_bindless_texture) are not implemented"
                ));
            }
            _ => return false,
        }
        // SAFETY: `intr` is an image intrinsic.
        let dim = unsafe { nvrm_mesa_nir_intrin_image_dim(intr) };
        if dim == GLSL_SAMPLER_DIM_MS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS {
            fatal(format_args!("multisampled shader images are not exposed"));
        }
        if dim == GLSL_SAMPLER_DIM_BUF {
            fatal(format_args!(
                "buffer images (imageBuffer) are not implemented"
            ));
        }
        set_cursor_before_intr(b, intr);
        let mut unit = intr_src_at(intr, 1, 0).ssa;
        // SAFETY: `intr` is valid.
        if unsafe { nvrm_mesa_nir_intrin_has_range_base(intr) } {
            // SAFETY: `intr` has range_base.
            let rb = unsafe { nvrm_mesa_nir_intrin_range_base(intr) };
            // SAFETY: `b` and `unit` are valid.
            unit = unsafe { nvrm_mesa_nir_iadd_imm(b, unit, u64::from(rb.cast_unsigned())) };
        }
        // SAFETY: `b` and `unit` are valid.
        let shifted = unsafe {
            nvrm_mesa_nir_iadd_imm(b, unit, u64::from(const_u32_from_usize(MAX_TEX_UNITS)))
        };
        // SAFETY: `b` and `shifted` are valid.
        let offset = unsafe { nvrm_mesa_nir_imul_imm(b, shifted, 4) };
        let stage = builder_stage(b);
        // SAFETY: `b` is live.
        let cbuf = unsafe { nvrm_mesa_nir_imm_int(b, tex_cbuf_for_stage(stage)) };
        // SAFETY: `b`, `cbuf`, `offset` are valid.
        let handle = unsafe { nvrm_mesa_nir_ldc_nv(b, 1, 32, cbuf, offset, 0, 4, 0) };
        // SAFETY: `intr` and `handle` are valid.
        unsafe { nir_rewrite_image_intrinsic(intr, handle, nir_image_intrinsic_type_bindless) };
        true
    })
}

fn lower_images(nir: *mut nir_shader) {
    let opts = nir_lower_image_options {
        lower_cube_size: true,
        lower_to_fragment_mask_load_amd: false,
        lower_image_samples_to_one: false,
    };
    // SAFETY: `nir` and `opts` are valid.
    let _: bool = unsafe { nir_lower_image(nir, &raw const opts) };
    // SAFETY: `nir` is valid.
    let _: bool = unsafe {
        nvrm_mesa_nir_shader_intrinsics_pass(
            nir,
            Some(lower_image_instr_cb),
            nir_metadata_control_flow,
            core::ptr::null_mut(),
        )
    };
}

// ---- SSBO / overflow UBO / num_workgroups lowering --------------------------

fn load_desc(b: *mut nir_builder, compute: bool, base: u32, index: *mut nir_def) -> *mut nir_def {
    let slot = if compute {
        CS_DESC_CBUF
    } else {
        DESC_CBUF_SLOT
    };
    // SAFETY: `b` is live.
    let cbuf = unsafe { nvrm_mesa_nir_imm_int(b, c_int::try_from(slot).unwrap_or(0)) };
    // SAFETY: `b` and `index` are valid.
    let scaled = unsafe { nvrm_mesa_nir_imul_imm(b, index, 16) };
    // SAFETY: `b` and `scaled` are valid.
    let off = unsafe { nvrm_mesa_nir_iadd_imm(b, scaled, u64::from(base)) };
    // SAFETY: `b`, `cbuf`, `off` are valid.
    unsafe { nvrm_mesa_nir_ldc_nv(b, 4, 32, cbuf, off, ACCESS_CAN_REORDER, 16, 0) }
}

fn desc_addr(b: *mut nir_builder, desc: *mut nir_def, offset: *mut nir_def) -> *mut nir_def {
    // SAFETY: `desc` has 4 components.
    let lo = unsafe { nvrm_mesa_nir_channel(b, desc, 0) };
    // SAFETY: `desc` has 4 components.
    let hi = unsafe { nvrm_mesa_nir_channel(b, desc, 1) };
    // SAFETY: `b`, `lo`, `hi` are valid.
    let base = unsafe { nvrm_mesa_nir_pack_64_2x32_split(b, lo, hi) };
    // SAFETY: `b` and `offset` are valid.
    let off64 = unsafe { nvrm_mesa_nir_u2u64(b, offset) };
    // SAFETY: `b`, `base`, `off64` are valid.
    unsafe { nvrm_mesa_nir_iadd(b, base, off64) }
}

fn desc_in_bounds(
    b: *mut nir_builder,
    desc: *mut nir_def,
    offset: *mut nir_def,
    bytes: u32,
) -> *mut nir_def {
    // SAFETY: `desc` has 4 components.
    let size = unsafe { nvrm_mesa_nir_channel(b, desc, 2) };
    // SAFETY: `b`, `offset`, `size` are valid.
    let lt = unsafe { nvrm_mesa_nir_ult(b, offset, size) };
    // SAFETY: `b`, `size`, `offset` are valid.
    let rem = unsafe { nvrm_mesa_nir_isub(b, size, offset) };
    // SAFETY: `b` is live.
    let bytes_def = unsafe { nvrm_mesa_nir_imm_int(b, c_int::try_from(bytes).unwrap_or(0)) };
    // SAFETY: `b`, `rem`, `bytes_def` are valid.
    let ge = unsafe { nvrm_mesa_nir_uge(b, rem, bytes_def) };
    // SAFETY: `b`, `lt`, `ge` are valid.
    unsafe { nvrm_mesa_nir_iand(b, lt, ge) }
}

fn bounded_load(
    b: *mut nir_builder,
    load: *mut nir_intrinsic_instr,
    desc: *mut nir_def,
    offset: *mut nir_def,
    access: gl_access_qualifier,
) -> *mut nir_def {
    // SAFETY: `load` is a valid load intrinsic.
    let nc = u32::from(unsafe { (*load).def.num_components });
    // SAFETY: `load` is a valid load intrinsic.
    let bs = u32::from(unsafe { (*load).def.bit_size });
    let cond = desc_in_bounds(b, desc, offset, nc * bs / 8);
    // SAFETY: `b` and `cond` are valid.
    let _: *mut nvrm_sys::nir_if = unsafe { nir_push_if(b, cond) };
    let addr = desc_addr(b, desc, offset);
    // SAFETY: `load` is valid.
    let align_mul = unsafe { nvrm_mesa_nir_intrin_align_mul(load) };
    // SAFETY: `load` is valid.
    let align_off = unsafe { nvrm_mesa_nir_intrin_align_offset(load) };
    // SAFETY: `b` and `addr` are valid.
    let val = unsafe { nvrm_mesa_nir_load_global(b, nc, bs, addr, access, align_mul, align_off) };
    // SAFETY: `b` is inside an active `if`.
    let _: *mut nvrm_sys::nir_if = unsafe { nir_push_else(b, core::ptr::null_mut()) };
    // SAFETY: `b` is live.
    let zero = unsafe { nvrm_mesa_nir_imm_zero(b, nc, bs) };
    // SAFETY: closing matching `nir_push_if`.
    unsafe { nir_pop_if(b, core::ptr::null_mut()) };
    // SAFETY: joining then/else values.
    unsafe { nir_if_phi(b, val, zero) }
}

fn lower_store_ssbo(b: *mut nir_builder, intr: *mut nir_intrinsic_instr, compute: bool) {
    let val = intr_src_at(intr, 3, 0).ssa;
    let desc = load_desc(b, compute, DESC_SSBO_OFFSET, intr_src_at(intr, 3, 1).ssa);
    let offset = intr_src_at(intr, 3, 2).ssa;
    // SAFETY: `val` is a valid `nir_def`.
    let bytes =
        u32::from(unsafe { (*val).num_components }) * u32::from(unsafe { (*val).bit_size }) / 8;
    let cond = desc_in_bounds(b, desc, offset, bytes);
    // SAFETY: `b` and `cond` are valid.
    let _: *mut nvrm_sys::nir_if = unsafe { nir_push_if(b, cond) };
    let addr = desc_addr(b, desc, offset);
    // SAFETY: `intr` is valid.
    let wmask = unsafe { nvrm_mesa_nir_intrin_write_mask(intr) };
    // SAFETY: `intr` is valid.
    let access = unsafe { nvrm_mesa_nir_intrin_access(intr) };
    // SAFETY: `intr` is valid.
    let align_mul = unsafe { nvrm_mesa_nir_intrin_align_mul(intr) };
    // SAFETY: `intr` is valid.
    let align_off = unsafe { nvrm_mesa_nir_intrin_align_offset(intr) };
    // SAFETY: `b`, `val`, `addr` are valid.
    unsafe {
        nvrm_mesa_nir_store_global(b, val, addr, wmask, access, align_mul, align_off);
    }
    // SAFETY: closing matching `nir_push_if`.
    unsafe { nir_pop_if(b, core::ptr::null_mut()) };
}

fn lower_ssbo_atomic(
    b: *mut nir_builder,
    intr: *mut nir_intrinsic_instr,
    op: nvrm_sys::nir_intrinsic_op,
    compute: bool,
) -> *mut nir_def {
    // SAFETY: `intr` is valid.
    let bs = u32::from(unsafe { (*intr).def.bit_size });
    let nsrc = if op == INTR_SSBO_ATOMIC { 3 } else { 4 };
    let desc = load_desc(b, compute, DESC_SSBO_OFFSET, intr_src_at(intr, nsrc, 0).ssa);
    let offset = intr_src_at(intr, nsrc, 1).ssa;
    let cond = desc_in_bounds(b, desc, offset, bs / 8);
    // SAFETY: `b` and `cond` are valid.
    let _: *mut nvrm_sys::nir_if = unsafe { nir_push_if(b, cond) };
    let addr = desc_addr(b, desc, offset);
    // SAFETY: `intr` is valid.
    let aop = unsafe { nvrm_mesa_nir_intrin_atomic_op(intr) };
    let s2 = intr_src_at(intr, nsrc, 2).ssa;
    let val = if op == INTR_SSBO_ATOMIC {
        // SAFETY: `b`, `addr`, `s2` are valid.
        unsafe { nvrm_mesa_nir_global_atomic(b, bs, addr, s2, aop) }
    } else {
        let s3 = intr_src_at(intr, nsrc, 3).ssa;
        // SAFETY: `b`, `addr`, `s2`, `s3` are valid.
        unsafe { nvrm_mesa_nir_global_atomic_swap(b, bs, addr, s2, s3, aop) }
    };
    // SAFETY: `b` is inside an active `if`.
    let _: *mut nvrm_sys::nir_if = unsafe { nir_push_else(b, core::ptr::null_mut()) };
    // SAFETY: `b` is live.
    let zero = unsafe { nvrm_mesa_nir_imm_zero(b, 1, bs) };
    // SAFETY: closing matching `nir_push_if`.
    unsafe { nir_pop_if(b, core::ptr::null_mut()) };
    // SAFETY: joining then/else values.
    unsafe { nir_if_phi(b, val, zero) }
}

extern "C" fn lower_buffers_instr_cb(
    b: *mut nir_builder,
    intr: *mut nir_intrinsic_instr,
    data: *mut c_void,
) -> bool {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_lower_buffers_instr", || {
        // SAFETY: `data` points to a stack `bool` (`compute`).
        let compute = unsafe { *data.cast::<bool>() };
        set_cursor_before_intr(b, intr);
        // SAFETY: `intr` is valid.
        let op = unsafe { (*intr).intrinsic };
        let res: *mut nir_def = match op {
            INTR_LOAD_SSBO => {
                let desc = load_desc(b, compute, DESC_SSBO_OFFSET, intr_src_at(intr, 2, 0).ssa);
                // SAFETY: `intr` is valid.
                let access = unsafe { nvrm_mesa_nir_intrin_access(intr) };
                bounded_load(b, intr, desc, intr_src_at(intr, 2, 1).ssa, access)
            }
            INTR_STORE_SSBO => {
                lower_store_ssbo(b, intr, compute);
                core::ptr::null_mut()
            }
            INTR_SSBO_ATOMIC | INTR_SSBO_ATOMIC_SWAP => lower_ssbo_atomic(b, intr, op, compute),
            INTR_GET_SSBO_SIZE => {
                let s0 = intr_src_at(intr, 1, 0).ssa;
                let desc = load_desc(b, compute, DESC_SSBO_OFFSET, s0);
                // SAFETY: `desc` has 4 components.
                unsafe { nvrm_mesa_nir_channel(b, desc, 2) }
            }
            INTR_LOAD_UBO => {
                let s0 = intr_src_at(intr, 2, 0);
                let s1 = intr_src_at(intr, 2, 1);
                let limit = u64::from(if compute { 1 } else { DESC_CBUF_SLOT });
                // SAFETY: `s0` is a valid `nir_src`.
                let is_const = unsafe { nvrm_mesa_nir_src_is_const(s0) };
                if is_const {
                    // SAFETY: `s0` is a constant `nir_src`.
                    let idx = unsafe { nvrm_mesa_nir_src_as_uint(s0) };
                    if idx < limit {
                        return false;
                    }
                }
                let desc = load_desc(b, compute, DESC_UBO_OFFSET, s0.ssa);
                bounded_load(
                    b,
                    intr,
                    desc,
                    s1.ssa,
                    ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER,
                )
            }
            INTR_LOAD_NUM_WORKGROUPS => {
                if !compute {
                    return false;
                }
                // SAFETY: `b` is live.
                let cbuf =
                    unsafe { nvrm_mesa_nir_imm_int(b, c_int::try_from(CS_DESC_CBUF).unwrap_or(0)) };
                // SAFETY: `b` is live.
                let off = unsafe {
                    nvrm_mesa_nir_imm_int(b, c_int::try_from(DESC_NUM_WG_OFFSET).unwrap_or(0))
                };
                // SAFETY: `b`, `cbuf`, `off` are valid.
                let mut val =
                    unsafe { nvrm_mesa_nir_ldc_nv(b, 3, 32, cbuf, off, ACCESS_CAN_REORDER, 16, 0) };
                // SAFETY: `intr` is valid.
                let bs = u32::from(unsafe { (*intr).def.bit_size });
                if bs != 32 {
                    // SAFETY: `b` and `val` are valid.
                    val = unsafe { nvrm_mesa_nir_u2uN(b, val, bs) };
                }
                val
            }
            _ => return false,
        };

        rewrite_and_remove_intr(intr, res);
        true
    })
}

fn lower_buffers(nir: *mut nir_shader) -> bool {
    // SAFETY: `nir` is live.
    let mut compute = unsafe { (*nir).info.stage() } == MESA_SHADER_COMPUTE;
    // SAFETY: `nir` and `compute` are valid.
    unsafe {
        nvrm_mesa_nir_shader_intrinsics_pass(
            nir,
            Some(lower_buffers_instr_cb),
            nir_metadata_none,
            (&raw mut compute).cast(),
        )
    }
}

// ---- UBO cbuf mask and load_ubo -> ldc_nv -----------------------------------

extern "C" fn cbuf_mask_cb(
    _b: *mut nir_builder,
    intr: *mut nir_intrinsic_instr,
    data: *mut c_void,
) -> bool {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_cbuf_mask_cb", || {
        // SAFETY: `intr` is valid.
        if unsafe { (*intr).intrinsic } != INTR_LOAD_UBO {
            return false;
        }
        // SAFETY: `data` points to a stack `u32` mask.
        let mask = unsafe { &mut *data.cast::<u32>() };
        let s0 = intr_src_at(intr, 2, 0);
        // SAFETY: `s0` is a valid `nir_src`.
        let is_const = unsafe { nvrm_mesa_nir_src_is_const(s0) };
        if is_const {
            // SAFETY: `s0` is constant.
            let idx = unsafe { nvrm_mesa_nir_src_as_uint(s0) };
            if idx < u64::from(DESC_CBUF_SLOT) {
                let shift = u32::try_from(idx).unwrap_or(0);
                *mask |= 1u32 << shift;
                return false;
            }
        }
        *mask |= (1u32 << DESC_CBUF_SLOT) - 1;
        false
    })
}

fn cbuf_mask(nir: *mut nir_shader) -> u32 {
    let mut mask = 0u32;
    // SAFETY: read-only intrinsics pass preserving all metadata.
    let _: bool = unsafe {
        nvrm_mesa_nir_shader_intrinsics_pass(
            nir,
            Some(cbuf_mask_cb),
            nir_metadata_all,
            (&raw mut mask).cast(),
        )
    };
    mask
}

extern "C" fn lower_load_ubo_cb(
    b: *mut nir_builder,
    intr: *mut nir_intrinsic_instr,
    _data: *mut c_void,
) -> bool {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_lower_load_ubo", || {
        // SAFETY: `intr` is valid.
        if unsafe { (*intr).intrinsic } != INTR_LOAD_UBO {
            return false;
        }
        set_cursor_before_intr(b, intr);
        let s0 = intr_src_at(intr, 2, 0).ssa;
        let s1 = intr_src_at(intr, 2, 1).ssa;
        // SAFETY: `intr` is valid.
        let nc = u32::from(unsafe { (*intr).num_components });
        // SAFETY: `intr` is valid.
        let bs = u32::from(unsafe { (*intr).def.bit_size });
        // SAFETY: `intr` is valid.
        let access = unsafe { nvrm_mesa_nir_intrin_access(intr) };
        // SAFETY: `intr` is valid.
        let align_mul = unsafe { nvrm_mesa_nir_intrin_align_mul(intr) };
        // SAFETY: `intr` is valid.
        let align_off = unsafe { nvrm_mesa_nir_intrin_align_offset(intr) };
        // SAFETY: `b` and source defs are valid.
        let val = unsafe { nvrm_mesa_nir_ldc_nv(b, nc, bs, s0, s1, access, align_mul, align_off) };
        rewrite_and_remove_intr(intr, val);
        true
    })
}

extern "C" fn remap_vs_in_var_cb(var: *mut nir_variable, _data: *mut c_void) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_remap_vs_in_var", || {
        if var.is_null() {
            return;
        }
        // SAFETY: `var` is a valid shader input variable.
        let v = unsafe { &mut *var };
        let base = c_int::try_from(VERT_ATTRIB_GENERIC0).unwrap_or(15);
        let drv = c_int::try_from(v.data.driver_location).unwrap_or(0);
        v.data.location = base + drv;
    });
}

struct LoweredNirMeta {
    tex_units: u32,
    image_units: u32,
    uses_desc: bool,
    mask: u32,
}

fn lower_nir_for_nak(
    nir: *mut nir_shader,
    stage: mesa_shader_stage,
    debug: bool,
) -> Result<LoweredNirMeta, &'static str> {
    if stage == MESA_SHADER_VERTEX {
        // SAFETY: `nir` is live.
        unsafe {
            nvrm_mesa_nir_foreach_shader_in_var(
                nir,
                Some(remap_vs_in_var_cb),
                core::ptr::null_mut(),
            );
        }
    } else if stage == MESA_SHADER_GEOMETRY {
        // SAFETY: `nir` is live.
        let info_ref = unsafe { &mut (*nir).info };
        // SAFETY: `stage == MESA_SHADER_GEOMETRY` selects the `gs` union variant.
        let gs = unsafe { &mut info_ref.__bindgen_anon_1.gs };
        if gs.vertices_out == 0 {
            gs.vertices_out = 1;
        }
    } else if stage == MESA_SHADER_FRAGMENT {
        // SAFETY: `nir` is live.
        let _: bool = unsafe { nir_lower_fragcolor(nir, const_u32_from_usize(MAX_RTS)) };
    }

    if debug {
        log_info(format_args!("st/mesa NIR for {}:", stage_name(stage)));
        // SAFETY: `nir` is live.
        unsafe { nvrm_mesa_nir_log_shader(nir, false) };
    }

    let max_tex = const_u32_from_usize(MAX_TEX_UNITS);
    // SAFETY: `nir` is live.
    let tex_units = bitset_last_bit(unsafe { &(*nir).info.textures_used });
    if tex_units > max_tex {
        log_err(format_args!(
            "{} shader uses {tex_units} texture units (max {max_tex})",
            stage_name(stage)
        ));
        return Err("too many texture units");
    }
    let max_img = const_u32_from_usize(MAX_IMAGES);
    // SAFETY: `nir` is live.
    let image_units = bitset_last_bit(unsafe { &(*nir).info.images_used });
    if image_units > max_img {
        log_err(format_args!(
            "{} shader uses {image_units} image units (max {max_img})",
            stage_name(stage)
        ));
        return Err("too many image units");
    }

    if stage == MESA_SHADER_COMPUTE {
        // SAFETY: zero-initialized plain C options struct before setting bitfield.
        let mut csv = unsafe {
            MaybeUninit::<nir_lower_compute_system_values_options>::zeroed().assume_init()
        };
        csv.set_lower_local_invocation_index(true);
        // SAFETY: `nir` and `csv` are valid.
        let _: bool = unsafe { nir_lower_compute_system_values(nir, &raw const csv) };
    }

    lower_textures(nir);
    lower_images(nir);
    let uses_desc = lower_buffers(nir);
    let mask = cbuf_mask(nir);
    // SAFETY: `nir` is live.
    let _: bool = unsafe {
        nvrm_mesa_nir_shader_intrinsics_pass(
            nir,
            Some(lower_load_ubo_cb),
            nir_metadata_control_flow,
            core::ptr::null_mut(),
        )
    };

    // SAFETY: `nir` is live.
    let const_sz = unsafe { (*nir).constant_data_size };
    if const_sz > 0 {
        log_err(format_args!(
            "{} shader has {const_sz} B of constant data: not implemented",
            stage_name(stage)
        ));
        return Err("shader constant data is not implemented");
    }
    Ok(LoweredNirMeta {
        tex_units,
        image_units,
        uses_desc,
        mask,
    })
}

/// Lowers and compiles one NIR shader with NAK, taking ownership of `nir` (always freed).
pub(crate) fn nak_compile(
    screen: &NvrmScreen,
    nir: *mut nir_shader,
    debug: bool,
) -> Result<Arc<ShaderBin>, &'static str> {
    // SAFETY: `nir` is live and uniquely owned by this compile call.
    let stage = unsafe { (*nir).info.stage() };
    let meta = match lower_nir_for_nak(nir, stage, debug) {
        Ok(m) => m,
        Err(reason) => {
            // SAFETY: `nir` is owned by this function.
            unsafe { ralloc_free(nir.cast()) };
            return Err(reason);
        }
    };
    let LoweredNirMeta {
        tex_units,
        image_units,
        uses_desc,
        mask,
    } = meta;

    // SAFETY: cloning `nir` so failure diagnostics can dump the exact NIR handed to NAK.
    let handed = unsafe { nir_shader_clone(core::ptr::null_mut(), nir) };
    let fs_key = NAK_FS_KEY;
    let fs_key_ptr = if stage == MESA_SHADER_FRAGMENT {
        &raw const fs_key
    } else {
        core::ptr::null()
    };
    // SAFETY: `nir`, `screen.nak`, and `fs_key_ptr` are valid; NAK compiles in place.
    let bin = unsafe { nak_compile_shader(nir, debug, screen.nak, 0, fs_key_ptr, false) };
    // SAFETY: `nir` is owned by this function and no longer needed.
    unsafe { ralloc_free(nir.cast()) };

    if bin.is_null() {
        // SAFETY: returns optional thread-local panic message string from NAK.
        let panic_ptr = unsafe { nak_compile_shader_panic_message() };
        log_err(format_args!(
            "NAK failed to compile the {} shader; NAK panic: {}",
            stage_name(stage),
            if panic_ptr.is_null() {
                "(none recorded)"
            } else {
                ""
            }
        ));
        if !panic_ptr.is_null() {
            // SAFETY: `panic_ptr` is a valid NUL-terminated string.
            let text = unsafe { cstr_to_lossy(panic_ptr) };
            log_multiline(MESA_LOG_ERROR, &text);
        }
        log_err(format_args!("NIR handed to NAK:"));
        if !handed.is_null() {
            // SAFETY: `handed` is a live cloned NIR shader.
            unsafe { nvrm_mesa_nir_log_shader(handed, true) };
            // SAFETY: freeing `handed`.
            unsafe { ralloc_free(handed.cast()) };
        }
        return Err("NAK failed to compile it (panic logged above)");
    }

    if !handed.is_null() {
        // SAFETY: freeing diagnostic clone on success.
        unsafe { ralloc_free(handed.cast()) };
    }

    // SAFETY: `bin` is non-null from `nak_compile_shader`.
    let asm_ptr = unsafe { (*bin).asm_str };
    if debug && !asm_ptr.is_null() {
        log_info(format_args!("NAK {} asm:", stage_name(stage)));
        // SAFETY: `asm_ptr` is a valid NUL-terminated string owned by `bin`.
        let asm_text = unsafe { cstr_to_lossy(asm_ptr) };
        log_multiline(MESA_LOG_INFO, &asm_text);
    }

    // SAFETY: `bin` is valid.
    let info = unsafe { (*bin).info };
    // SAFETY: `bin` is valid.
    let code_size = unsafe { (*bin).code_size };
    // SAFETY: `bin` is valid.
    let code_ptr = unsafe { (*bin).code };
    let code = if code_size == 0 || code_ptr.is_null() {
        Vec::new()
    } else {
        let len = usize::try_from(code_size).unwrap_or(0);
        // SAFETY: `code_ptr` points to `code_size` bytes of compiled machine code.
        unsafe { core::slice::from_raw_parts(code_ptr.cast::<u8>(), len) }.to_vec()
    };
    // SAFETY: destroying NAK's binary now that `info` and `code` are copied out.
    unsafe { nak_shader_bin_destroy(bin) };

    Ok(Arc::new(ShaderBin {
        info,
        code,
        tex_units,
        image_units,
        cbuf_mask: mask,
        uses_desc,
    }))
}
