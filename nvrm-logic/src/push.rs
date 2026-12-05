// SPDX-License-Identifier: MIT
//! Push-buffer command encoding for NVIDIA GPFIFO channels (`cl906f.h` / Mesa `nv_push.h`).
//!
//! Pure memory writer over a caller-provided mutable `&mut [u32]` (for direct zero-copy
//! recording into a mapped push chunk) or a `Vec<u32>` (for unit tests and golden byte checks).
//! Owns no GPU resources, performs no syscalls, and has no interior mutability.

use nv_rm_core::conv::{const_u32_from_usize, high_u32, low_u32, usize_from_u32};

/// Subchannel index for the 3D graphics engine (`SUBC_NV9097` in Mesa `nv_push.h`).
pub const SUBC_3D: u32 = 0;
/// Subchannel index for the compute engine (`SUBC_NV90C0` in Mesa `nv_push.h`).
pub const SUBC_COMPUTE: u32 = 1;
/// Subchannel index for the copy engine (`SUBC_NV90B5` in Mesa `nv_push.h`).
pub const SUBC_COPY: u32 = 4;

/// Maximum dword count carried by a single GPFIFO method header (`NV906F_DMA_METHOD_COUNT`,
/// bits 28:16 in `cl906f.h`).
pub const PUSH_MAX_COUNT: u32 = 0x1fff;

/// `NV906F_DMA_INCR_OPCODE_VALUE` (`cl906f.h`).
const OP_INCR: u32 = 1 << 29;
/// `NV906F_DMA_NONINCR_OPCODE_VALUE` (`cl906f.h`).
const OP_NON_INCR: u32 = 3 << 29;
/// `NV906F_DMA_IMMD_OPCODE_VALUE` (`cl906f.h`).
const OP_IMMD: u32 = 4 << 29;
/// `NV906F_DMA_ONEINCR_OPCODE_VALUE` (`cl906f.h`).
const OP_ONE_INCR: u32 = 5 << 29;

/// Encodes an incrementing method header (`NVC0_FIFO_PKHDR_SQ`, `nv_push.h`).
#[inline]
pub const fn hdr_incr(subc: u32, mthd: u32, count: u32) -> u32 {
    debug_assert!(subc <= 7);
    debug_assert!(count <= PUSH_MAX_COUNT);
    debug_assert!(mthd.is_multiple_of(4) && (mthd >> 2) <= 0x1fff);
    OP_INCR | (count << 16) | (subc << 13) | (mthd >> 2)
}

/// Encodes a non-incrementing method header (`NVC0_FIFO_PKHDR_0I`, `nv_push.h`).
#[inline]
pub const fn hdr_non_incr(subc: u32, mthd: u32, count: u32) -> u32 {
    debug_assert!(subc <= 7);
    debug_assert!(count <= PUSH_MAX_COUNT);
    debug_assert!(mthd.is_multiple_of(4) && (mthd >> 2) <= 0x1fff);
    OP_NON_INCR | (count << 16) | (subc << 13) | (mthd >> 2)
}

/// Encodes a one-incrementing method header (`NVC0_FIFO_PKHDR_1I`, `nv_push.h`).
#[inline]
pub const fn hdr_one_inc(subc: u32, mthd: u32, count: u32) -> u32 {
    debug_assert!(subc <= 7);
    debug_assert!(count <= PUSH_MAX_COUNT);
    debug_assert!(mthd.is_multiple_of(4) && (mthd >> 2) <= 0x1fff);
    OP_ONE_INCR | (count << 16) | (subc << 13) | (mthd >> 2)
}

/// Encodes an immediate 13-bit data method header (`NVC0_FIFO_PKHDR_IL`, `nv_push.h`).
#[inline]
pub const fn hdr_immd(subc: u32, mthd: u32, data: u32) -> u32 {
    debug_assert!(subc <= 7);
    debug_assert!(data <= PUSH_MAX_COUNT);
    debug_assert!(mthd.is_multiple_of(4) && (mthd >> 2) <= 0x1fff);
    OP_IMMD | (data << 16) | (subc << 13) | (mthd >> 2)
}

/// Packs unsigned `val` into bit range `[lo, hi]` (inclusive) matching Mesa `util_bitpack_uint`.
#[inline]
pub const fn bitpack_u32(val: u32, lo: u32, hi: u32) -> u32 {
    let bits = hi - lo + 1;
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    debug_assert!(val <= mask);
    (val & mask) << lo
}

/// Returns a bitmask of ones over `[lo, hi]` (inclusive).
#[inline]
pub const fn bitmask_u32(lo: u32, hi: u32) -> u32 {
    let bits = hi - lo + 1;
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    mask << lo
}

/// Packs a signed fixed-point float with `frac_bits` fractional bits into `[lo, hi]`, clamped,
/// matching Mesa `util_bitpack_sfixed_clamp` (`util/bitpack_helpers.h`).
#[inline]
pub fn bitpack_sfixed_clamp(v: f32, lo: u32, hi: u32, frac_bits: u32) -> u32 {
    let total_bits = hi - lo + 1;
    debug_assert!(total_bits < 32);
    let max_int = (1i32 << (total_bits - 1)) - 1;
    let min_int = -(1i32 << (total_bits - 1));
    let scale = f32::from(1u16 << frac_bits);
    let max_f = f64::from(max_int) / f64::from(scale);
    let min_f = f64::from(min_int) / f64::from(scale);
    let clamped = f64::from(v).clamp(min_f, max_f);
    let scaled = (clamped * f64::from(scale)).round();
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "clamped to [min_int, max_int] which fits strictly within i32"
    )]
    let raw = (scaled as i32).clamp(min_int, max_int);
    let mask = (1u32 << total_bits) - 1;
    (raw.cast_unsigned() & mask) << lo
}

/// Packs an unsigned fixed-point float with `frac_bits` fractional bits into `[lo, hi]`, clamped,
/// matching Mesa `util_bitpack_ufixed_clamp` (`util/bitpack_helpers.h`).
#[inline]
pub fn bitpack_ufixed_clamp(v: f32, lo: u32, hi: u32, frac_bits: u32) -> u32 {
    let total_bits = hi - lo + 1;
    debug_assert!(total_bits < 32);
    let max_int = (1u32 << total_bits) - 1;
    let scale = f32::from(1u16 << frac_bits);
    let max_f = f64::from(max_int) / f64::from(scale);
    let clamped = f64::from(v).clamp(0.0, max_f);
    let scaled = (clamped * f64::from(scale)).round();
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [0, max_int] which fits strictly within u32"
    )]
    let raw = (scaled as u32).min(max_int);
    (raw & max_int) << lo
}

/// Sink for GPFIFO push-buffer dwords.
///
/// Implemented by [`SlicePush`] (direct zero-copy recording into a CPU-owned push chunk) and
/// [`VecPush`] (dynamic recording for unit tests and golden-stream comparisons).
pub trait PushSink {
    /// Appends one method header and records its position for subsequent [`Self::data`] or
    /// [`Self::update_last_count`] calls.
    fn push_hdr(&mut self, hdr: u32);
    /// Appends one data dword without touching the last header.
    fn push_raw(&mut self, dw: u32);
    /// Appends a slice of data dwords without touching the last header.
    fn push_raw_slice(&mut self, dws: &[u32]);
    /// Increments the method count in the most recently emitted header by `extra`.
    fn update_last_count(&mut self, extra: u32);

    /// Emits an incrementing method (`P_MTHD` + inline dwords).
    #[inline]
    fn mthd(&mut self, subc: u32, mthd: u32, dws: &[u32]) {
        assert!(
            dws.len() <= usize_from_u32(PUSH_MAX_COUNT),
            "method 0x{mthd:x}: {} dwords exceed PUSH_MAX_COUNT",
            dws.len()
        );
        let count = const_u32_from_usize(dws.len());
        self.push_hdr(hdr_incr(subc, mthd, count));
        self.push_raw_slice(dws);
    }

    /// Emits a 64-bit address pair (`*_A` high, `*_B` low) as one incrementing method.
    #[inline]
    fn mthd_addr64(&mut self, subc: u32, mthd_a: u32, addr: u64) {
        self.mthd(subc, mthd_a, &[high_u32(addr), low_u32(addr)]);
    }

    /// Emits a single value via `IMMD` when it fits in 13 bits, otherwise a 1-word `INCR`
    /// (`P_IMMD` semantics from Mesa `nv_push.h`).
    #[inline]
    fn immd(&mut self, subc: u32, mthd: u32, val: u32) {
        if val <= PUSH_MAX_COUNT {
            self.push_hdr(hdr_immd(subc, mthd, val));
        } else {
            self.push_hdr(hdr_incr(subc, mthd, 1));
            self.push_raw(val);
        }
    }

    /// Emits a single value strictly as a 1-word `IMMD` header (`__push_immd`).
    #[inline]
    fn immd_word(&mut self, subc: u32, mthd: u32, val: u32) {
        self.push_hdr(hdr_immd(subc, mthd, val));
    }

    /// Emits a one-incrementing method (`P_1INC` + `dws`).
    #[inline]
    fn one_inc(&mut self, subc: u32, mthd: u32, dws: &[u32]) {
        assert!(
            dws.len() <= usize_from_u32(PUSH_MAX_COUNT),
            "one-inc method 0x{mthd:x}: {} dwords exceed PUSH_MAX_COUNT",
            dws.len()
        );
        let count = const_u32_from_usize(dws.len());
        self.push_hdr(hdr_one_inc(subc, mthd, count));
        self.push_raw_slice(dws);
    }

    /// Starts a one-incrementing method with initial count 0 (for callers that append indirect
    /// push segments via [`Self::update_last_count`]).
    #[inline]
    fn begin_one_inc(&mut self, subc: u32, mthd: u32) {
        self.push_hdr(hdr_one_inc(subc, mthd, 0));
    }

    /// Emits a non-incrementing method (`P_0INC` + `dws`).
    #[inline]
    fn non_inc(&mut self, subc: u32, mthd: u32, dws: &[u32]) {
        assert!(
            dws.len() <= usize_from_u32(PUSH_MAX_COUNT),
            "non-inc method 0x{mthd:x}: {} dwords exceed PUSH_MAX_COUNT",
            dws.len()
        );
        let count = const_u32_from_usize(dws.len());
        self.push_hdr(hdr_non_incr(subc, mthd, count));
        self.push_raw_slice(dws);
    }

    /// Emits a non-incrementing method repeating `val` `count` times (e.g. zeroing a page via I2M).
    #[inline]
    fn non_inc_repeat(&mut self, subc: u32, mthd: u32, val: u32, count: u32) {
        assert!(count <= PUSH_MAX_COUNT);
        self.push_hdr(hdr_non_incr(subc, mthd, count));
        for _ in 0..count {
            self.push_raw(val);
        }
    }

    /// Appends one inline data word to the open method header (`P_INLINE_DATA`).
    #[inline]
    fn inline_data(&mut self, val: u32) {
        self.update_last_count(1);
        self.push_raw(val);
    }

    /// Appends an array of inline data words to the open method header (`P_INLINE_ARRAY`).
    #[inline]
    fn inline_array(&mut self, dws: &[u32]) {
        let count = const_u32_from_usize(dws.len());
        self.update_last_count(count);
        self.push_raw_slice(dws);
    }
}

/// Zero-copy push-buffer writer over a pre-reserved mutable slice.
#[derive(Debug)]
pub struct SlicePush<'a> {
    buf: &'a mut [u32],
    pos: usize,
    last_hdr_idx: Option<usize>,
    last_hdr_dw: u32,
}

impl<'a> SlicePush<'a> {
    /// Creates a push writer at offset 0 of `buf`.
    #[inline]
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self {
            buf,
            pos: 0,
            last_hdr_idx: None,
            last_hdr_dw: 0,
        }
    }

    /// Number of dwords written so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.pos
    }

    /// Whether zero dwords have been written.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }
}

impl PushSink for SlicePush<'_> {
    #[inline]
    fn push_hdr(&mut self, hdr: u32) {
        self.last_hdr_idx = Some(self.pos);
        self.last_hdr_dw = hdr;
        self.buf[self.pos] = hdr;
        self.pos += 1;
    }

    #[inline]
    fn push_raw(&mut self, dw: u32) {
        self.buf[self.pos] = dw;
        self.pos += 1;
    }

    #[inline]
    fn push_raw_slice(&mut self, dws: &[u32]) {
        let end = self.pos + dws.len();
        self.buf[self.pos..end].copy_from_slice(dws);
        self.pos = end;
    }

    #[inline]
    fn update_last_count(&mut self, extra: u32) {
        let idx = self
            .last_hdr_idx
            .expect("update_last_count requires an open method header");
        let old_count = (self.last_hdr_dw >> 16) & PUSH_MAX_COUNT;
        let new_count = old_count + extra;
        assert!(
            new_count <= PUSH_MAX_COUNT,
            "method count overflow: {old_count} + {extra} > {PUSH_MAX_COUNT}"
        );
        let hdr = (self.last_hdr_dw & !(PUSH_MAX_COUNT << 16)) | (new_count << 16);
        self.last_hdr_dw = hdr;
        self.buf[idx] = hdr;
    }
}

/// Heap-backed push-buffer writer for tests and golden push verification.
#[derive(Debug, Default, Clone)]
pub struct VecPush {
    words: Vec<u32>,
    last_hdr_idx: Option<usize>,
    last_hdr_dw: u32,
}

impl VecPush {
    /// Creates an empty push vector.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the recorded dwords.
    pub fn as_slice(&self) -> &[u32] {
        &self.words
    }

    /// Consumes the writer and returns the recorded dwords.
    pub fn into_vec(self) -> Vec<u32> {
        self.words
    }
}

impl PushSink for VecPush {
    #[inline]
    fn push_hdr(&mut self, hdr: u32) {
        self.last_hdr_idx = Some(self.words.len());
        self.last_hdr_dw = hdr;
        self.words.push(hdr);
    }

    #[inline]
    fn push_raw(&mut self, dw: u32) {
        self.words.push(dw);
    }

    #[inline]
    fn push_raw_slice(&mut self, dws: &[u32]) {
        self.words.extend_from_slice(dws);
    }

    #[inline]
    fn update_last_count(&mut self, extra: u32) {
        let idx = self
            .last_hdr_idx
            .expect("update_last_count requires an open method header");
        let old_count = (self.last_hdr_dw >> 16) & PUSH_MAX_COUNT;
        let new_count = old_count + extra;
        assert!(
            new_count <= PUSH_MAX_COUNT,
            "method count overflow: {old_count} + {extra} > {PUSH_MAX_COUNT}"
        );
        let hdr = (self.last_hdr_dw & !(PUSH_MAX_COUNT << 16)) | (new_count << 16);
        self.last_hdr_dw = hdr;
        self.words[idx] = hdr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn method_headers_match_cl906f_layout() {
        // NV9097_WAIT_FOR_IDLE = 0x0110 -> word offset 0x44, subc 0, immd 0
        assert_eq!(hdr_immd(SUBC_3D, 0x0110, 0), 0x8000_0044);
        // PASCAL_A clear bracket words verified against mesa/tests/pascal-a-clear.c:
        // 0x800103d8 (immd subc 0 mthd 0x0f60 val 1), 0x800103e0 (mthd 0x0f80 val 1), 0x800003d8
        assert_eq!(hdr_immd(SUBC_3D, 0x0f60, 1), 0x8001_03d8);
        assert_eq!(hdr_immd(SUBC_3D, 0x0f80, 1), 0x8001_03e0);
        assert_eq!(hdr_immd(SUBC_3D, 0x0f60, 0), 0x8000_03d8);
        // Subchannel 4 SET_OBJECT = 0x0000, incr count 1
        assert_eq!(hdr_incr(SUBC_COPY, 0x0000, 1), 0x2001_8000);
        // One-inc and non-inc headers
        assert_eq!(hdr_one_inc(SUBC_3D, 0x238c, 5), 0xa005_08e3);
        assert_eq!(hdr_non_incr(SUBC_3D, 0x01b4, 8), 0x6008_006d);
    }

    #[test]
    fn immd_uses_one_or_two_words_by_value_width() {
        let mut p = VecPush::new();
        p.immd(SUBC_3D, 0x0110, 0x1fff);
        assert_eq!(p.as_slice(), &[0x9fff_0044]);
        let mut p2 = VecPush::new();
        p2.immd(SUBC_3D, 0x0110, 0x2000);
        assert_eq!(p2.as_slice(), &[0x2001_0044, 0x2000]);
    }

    #[test]
    fn slice_push_and_update_count_match_vec_push() {
        let mut backing = [0u32; 16];
        let mut sp = SlicePush::new(&mut backing);
        sp.begin_one_inc(SUBC_3D, 0x3800);
        sp.inline_data(1);
        sp.inline_data(2);
        sp.update_last_count(4);
        let n = sp.len();
        assert_eq!(n, 3);
        assert_eq!(&backing[..n], &[hdr_one_inc(SUBC_3D, 0x3800, 6), 1, 2]);
    }

    #[test]
    fn fixed_point_bitpack_clamps_correctly() {
        assert_eq!(bitpack_ufixed_clamp(0.0, 0, 11, 8), 0);
        assert_eq!(bitpack_ufixed_clamp(1.5, 0, 11, 8), 384);
        assert_eq!(bitpack_ufixed_clamp(100.0, 0, 11, 8), 0xfff);
        assert_eq!(bitpack_ufixed_clamp(-5.0, 0, 11, 8), 0);
        assert_eq!(bitpack_sfixed_clamp(0.0, 12, 24, 8), 0);
        assert_eq!(
            bitpack_sfixed_clamp(-1.0, 12, 24, 8),
            ((-256i32).cast_unsigned() & 0x1fff) << 12
        );
    }
}
