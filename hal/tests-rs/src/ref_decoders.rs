// SPDX-License-Identifier: MIT
//! Safe wrappers over the pinned Mesa ASTC and ETC2/EAC CPU reference decoders compiled by
//! `hal/tests-rs/build.rs`.
//!
//! Stateless pure C/C++ entry points; safe to call from any thread.

use std::ffi::{c_int, c_uint};

use nv_rm_core::conv::usize_from_u32;
use vk_test_sys::VkFormat;

unsafe extern "C" {
    fn astc_ref_decode(
        block: *const u8,
        bw: c_uint,
        bh: c_uint,
        srgb: c_int,
        rgba: *mut u8,
    ) -> c_int;
    fn etc2_ref_decode(block: *const u8, vkfmt: c_int, out: *mut u8) -> c_int;
}

/// Decode one 16-byte ASTC LDR block of `bw x bh` texels (`bw, bh <= 12`) into `rgba`
/// (`bw * bh * 4` bytes, row-major). Returns Mesa's `decode_error::type` (`0` = ok).
///
/// # Panics
/// Panics if `bw > 12`, `bh > 12`, or `rgba.len() < bw * bh * 4`.
pub fn astc_decode_block(block: &[u8; 16], bw: u32, bh: u32, srgb: bool, rgba: &mut [u8]) -> i32 {
    assert!(bw <= 12 && bh <= 12, "ASTC block dimensions exceed 12x12");
    let needed = usize_from_u32(bw) * usize_from_u32(bh) * 4;
    assert!(rgba.len() >= needed, "ASTC output buffer too small");
    // SAFETY: `block` is 16 readable bytes, `rgba` has at least `bw * bh * 4` writable bytes,
    // and `astc_ref_decode` only reads 16 bytes and writes `bw * bh * 4` bytes.
    unsafe { astc_ref_decode(block.as_ptr(), bw, bh, i32::from(srgb), rgba.as_mut_ptr()) }
}

/// Decode one 8- or 16-byte ETC2/EAC block of `vkfmt` into 4x4 texels (`out.len() >= 64`).
/// Returns `0` on success or `-1` for an unsupported format.
///
/// # Panics
/// Panics if `block.len() < 8` or `out.len() < 64`.
pub fn etc2_decode_block(block: &[u8], vkfmt: VkFormat, out: &mut [u8; 64]) -> i32 {
    assert!(block.len() >= 8, "ETC2/EAC block shorter than 8 bytes");
    // SAFETY: `block` holds at least one full block for `vkfmt` (callers pass 8 or 16 bytes
    // matching `vkfmt`), and `out` is 64 writable bytes (max 16 texels x 4 bytes).
    unsafe { etc2_ref_decode(block.as_ptr(), vkfmt.cast_signed(), out.as_mut_ptr()) }
}
