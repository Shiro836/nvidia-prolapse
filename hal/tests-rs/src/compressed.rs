// SPDX-License-Identifier: MIT
//! Pure ASTC LDR and ETC2/EAC block generation, mode classification, and format helpers.
//!
//! `#![forbid(unsafe_code)]`; deterministic xorshift64* PRNG with no global state.
#![forbid(unsafe_code)]

use nv_rm_core::conv::usize_from_u32;
use vk_test_sys::{
    VK_FORMAT_EAC_R11_SNORM_BLOCK, VK_FORMAT_EAC_R11G11_SNORM_BLOCK,
    VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UNORM,
    VkFormat,
};

/// 14 standard ASTC 2D LDR block footprints (`4x4` through `12x12`).
pub const ASTC_DIMS: [[u32; 2]; 14] = [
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

/// First ETC2/EAC `VkFormat` (`VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK`).
pub const ETC2_FIRST: VkFormat = VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;

/// Last ETC2/EAC `VkFormat` (`VK_FORMAT_EAC_R11G11_SNORM_BLOCK`).
pub const ETC2_LAST: VkFormat = VK_FORMAT_EAC_R11G11_SNORM_BLOCK;

/// Human-readable names of the 10 ETC2/EAC formats indexed by `fmt - ETC2_FIRST`.
pub const ETC2_NAMES: [&str; 10] = [
    "ETC2_R8G8B8_UNORM",
    "ETC2_R8G8B8_SRGB",
    "ETC2_R8G8B8A1_UNORM",
    "ETC2_R8G8B8A1_SRGB",
    "ETC2_R8G8B8A8_UNORM",
    "ETC2_R8G8B8A8_SRGB",
    "EAC_R11_UNORM",
    "EAC_R11_SNORM",
    "EAC_R11G11_UNORM",
    "EAC_R11G11_SNORM",
];

/// Deterministic xorshift64* generator matching the C ASTC/ETC2 harnesses.
#[derive(Debug, Clone)]
pub struct Xorshift64 {
    state: u64,
}

impl Default for Xorshift64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Xorshift64 {
    /// Initialise with the fixed golden-ratio seed `0x9E37_79B9_7F4A_7C15`.
    pub const fn new() -> Self {
        Self {
            state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Generate the next pseudo-random `u64`.
    pub const fn next_u64(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Dimension of mip level `m` (`max(1, d >> m)`).
pub const fn mip_dim(d: u32, m: u32) -> u32 {
    let shifted = d >> m;
    if shifted != 0 { shifted } else { 1 }
}

/// Integer ceiling division `ceil(a / b)`.
pub const fn div_up(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Build an LDR void-extent ASTC block (mode `0x1FC`, reserved `11b`, all-ones extents = constant
/// colour).
pub fn astc_void_extent_block(rgba16: u64) -> [u8; 16] {
    let mut out = [0_u8; 16];
    out[..8].copy_from_slice(&0xFFFF_FFFF_FFFF_FDFC_u64.to_le_bytes());
    out[8..].copy_from_slice(&rgba16.to_le_bytes());
    out
}

/// Whether all `n` RGBA8 texels equal the ASTC error colour `(255, 0, 255, 255)`.
pub fn is_astc_error_colour(rgba: &[u8], n: usize) -> bool {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .all(|px| *px == [255, 0, 255, 255])
}

/// Index `0..10` of an ETC2/EAC `VkFormat`.
pub const fn etc2_index(fmt: VkFormat) -> usize {
    usize_from_u32(fmt - ETC2_FIRST)
}

/// Compressed block byte size (`8` or `16`) for an ETC2/EAC format.
pub const fn etc2_block_bytes(fmt: VkFormat) -> u32 {
    let idx = etc2_index(fmt);
    if idx == 4 || idx == 5 || idx >= 8 {
        16
    } else {
        8
    }
}

/// Whether `fmt` is one of the four EAC R11/RG11 formats.
pub const fn etc2_is_eac(fmt: VkFormat) -> bool {
    etc2_index(fmt) >= 6
}

/// Whether `fmt` is an EAC SNORM format (`EAC_R11_SNORM` or `EAC_R11G11_SNORM`).
pub const fn etc2_is_snorm(fmt: VkFormat) -> bool {
    fmt == VK_FORMAT_EAC_R11_SNORM_BLOCK || fmt == VK_FORMAT_EAC_R11G11_SNORM_BLOCK
}

/// Whether `fmt` is an sRGB ETC2 format.
pub const fn etc2_is_srgb(fmt: VkFormat) -> bool {
    !etc2_is_eac(fmt) && (etc2_index(fmt) & 1) != 0
}

/// Whether `fmt` is a two-channel EAC RG11 format.
pub const fn etc2_is_rg(fmt: VkFormat) -> bool {
    etc2_index(fmt) >= 8
}

/// Uncompressed `VkFormat` the HAL decodes `fmt` into (and blit target).
pub const fn etc2_decoded_format(fmt: VkFormat) -> VkFormat {
    const MAP: [VkFormat; 10] = [
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R16_UNORM,
        VK_FORMAT_R16_SNORM,
        VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_R16G16_SNORM,
    ];
    MAP[etc2_index(fmt)]
}

/// Uncompressed byte stride per texel (`2` for R11, `4` for RGBA8 and RG11).
pub const fn etc2_decoded_bytes(fmt: VkFormat) -> u32 {
    if etc2_is_eac(fmt) && !etc2_is_rg(fmt) {
        2
    } else {
        4
    }
}

/// Sampling shader push-constant mode (`0` = RGBA8, `1` = EAC UNORM, `2` = EAC SNORM).
pub const fn etc2_sample_mode(fmt: VkFormat) -> u32 {
    if !etc2_is_eac(fmt) {
        0
    } else if etc2_is_snorm(fmt) {
        2
    } else {
        1
    }
}

/// Mode of an 8-byte ETC2 colour block (`0` individual, `1` differential, `2` T, `3` H, `4`
/// planar; `+5` for punchthrough with the opaque bit clear).
pub fn etc2_colour_mode(b: &[u8; 8], punch: bool) -> usize {
    const DELTA: [i32; 8] = [0, 1, 2, 3, -4, -3, -2, -1];
    let diff = (b[3] & 2) != 0;
    let r = i32::from(b[0] >> 3) + DELTA[usize::from(b[0] & 7)];
    let g = i32::from(b[1] >> 3) + DELTA[usize::from(b[1] & 7)];
    let bl = i32::from(b[2] >> 3) + DELTA[usize::from(b[2] & 7)];
    let m = if !punch && !diff {
        0
    } else if !(0..=31).contains(&r) {
        2
    } else if !(0..=31).contains(&g) {
        3
    } else if !(0..=31).contains(&bl) {
        4
    } else {
        1
    };
    if punch && !diff { m + 5 } else { m }
}

/// Coverage counters and PRNG state for deterministic ETC2/EAC block generation.
#[derive(Debug, Default)]
pub struct Etc2Generator {
    /// Underlying deterministic PRNG.
    pub rng: Xorshift64,
    /// Running block counter used to steer T/H/planar modes and EAC corners.
    pub block_no: u32,
    /// Counts per colour mode (`0..5` normal, `5..10` punchthrough transparent).
    pub mode_counts: [u32; 10],
    /// Count of generated EAC blocks with multiplier 0.
    pub eac_mult0: u32,
    /// Count of generated EAC blocks with base `0x80` (`-128` signed).
    pub eac_m128: u32,
}

impl Etc2Generator {
    /// Create a fresh generator with the standard seed.
    pub const fn new() -> Self {
        Self {
            rng: Xorshift64::new(),
            block_no: 0,
            mode_counts: [0; 10],
            eac_mult0: 0,
            eac_m128: 0,
        }
    }

    fn base_byte(&mut self, overflow: bool) -> u8 {
        const DELTA: [i32; 8] = [0, 1, 2, 3, -4, -3, -2, -1];
        loop {
            let v = self.rng.next_u64().to_le_bytes()[0];
            let s = i32::from(v >> 3) + DELTA[usize::from(v & 7)];
            if (0..=31).contains(&s) != overflow {
                return v;
            }
        }
    }

    fn gen_colour(&mut self, out: &mut [u8; 8], punch: bool) {
        *out = self.rng.next_u64().to_le_bytes();
        let steer = self.block_no % 5;
        if (1..=3).contains(&steer) {
            out[0] = self.base_byte(steer == 1);
            out[1] = self.base_byte(steer == 2);
            if steer == 3 {
                out[2] = self.base_byte(true);
            }
            if !punch {
                out[3] |= 2;
            }
        }
        self.mode_counts[etc2_colour_mode(out, punch)] += 1;
    }

    fn gen_eac(&mut self, out: &mut [u8; 8]) {
        *out = self.rng.next_u64().to_le_bytes();
        if self.block_no % 7 == 3 {
            out[1] &= 0x0f;
            self.eac_mult0 += 1;
        }
        if self.block_no % 11 == 5 {
            out[0] = 0x80;
            self.eac_m128 += 1;
        }
    }

    /// Generate one ETC2/EAC block (`8` or `16` bytes depending on `fmt`) into `out`.
    pub fn gen_block(&mut self, out: &mut [u8], fmt: VkFormat) {
        self.block_no += 1;
        match etc2_index(fmt) {
            0 | 1 => {
                let mut b = [0_u8; 8];
                self.gen_colour(&mut b, false);
                out[..8].copy_from_slice(&b);
            }
            2 | 3 => {
                let mut b = [0_u8; 8];
                self.gen_colour(&mut b, true);
                out[..8].copy_from_slice(&b);
            }
            4 | 5 => {
                let mut a = [0_u8; 8];
                let mut c = [0_u8; 8];
                self.gen_eac(&mut a);
                self.gen_colour(&mut c, false);
                out[..8].copy_from_slice(&a);
                out[8..16].copy_from_slice(&c);
            }
            6 | 7 => {
                let mut a = [0_u8; 8];
                self.gen_eac(&mut a);
                out[..8].copy_from_slice(&a);
            }
            _ => {
                let mut r = [0_u8; 8];
                let mut g = [0_u8; 8];
                self.gen_eac(&mut r);
                self.block_no += 1;
                self.gen_eac(&mut g);
                out[..8].copy_from_slice(&r);
                out[8..16].copy_from_slice(&g);
            }
        }
    }

    /// Whether every normal and punchthrough ETC2 mode plus both EAC corners were exercised.
    pub const fn all_modes_covered(&self) -> bool {
        self.mode_counts[0] > 0
            && self.mode_counts[1] > 0
            && self.mode_counts[2] > 0
            && self.mode_counts[3] > 0
            && self.mode_counts[4] > 0
            && self.mode_counts[6] > 0
            && self.mode_counts[7] > 0
            && self.mode_counts[8] > 0
            && self.mode_counts[9] > 0
            && self.eac_mult0 > 0
            && self.eac_m128 > 0
    }
}

#[cfg(test)]
mod tests {
    use vk_test_sys::{
        VK_FORMAT_EAC_R11_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
    };

    use super::*;

    #[test]
    fn astc_void_extent_and_error_colour() {
        let blk = astc_void_extent_block(0x0102_0304_0506_0708);
        assert_eq!(blk[0], 0xfc);
        assert_eq!(blk[1], 0xfd);
        let err = [255_u8, 0, 255, 255, 255, 0, 255, 255];
        assert!(is_astc_error_colour(&err, 2));
        let ok = [255_u8, 1, 255, 255];
        assert!(!is_astc_error_colour(&ok, 1));
    }

    #[test]
    fn etc2_generator_covers_all_modes_and_corners() {
        let mut g = Etc2Generator::new();
        let mut blk = [0_u8; 16];
        for _ in 0..80 {
            g.gen_block(&mut blk[..8], VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK);
            g.gen_block(&mut blk[..8], VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK);
            g.gen_block(&mut blk[..16], VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK);
            g.gen_block(&mut blk[..8], VK_FORMAT_EAC_R11_UNORM_BLOCK);
        }
        assert!(g.all_modes_covered());
        assert_eq!(etc2_block_bytes(VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK), 8);
        assert_eq!(etc2_block_bytes(VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK), 16);
        assert_eq!(etc2_decoded_bytes(VK_FORMAT_EAC_R11_UNORM_BLOCK), 2);
        assert_eq!(mip_dim(64, 6), 1);
        assert_eq!(mip_dim(64, 7), 1);
        assert_eq!(div_up(17, 5), 4);
    }
}
