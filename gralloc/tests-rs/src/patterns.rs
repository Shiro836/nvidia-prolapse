// SPDX-License-Identifier: MIT
//! Pure pixel-pattern, DRM modifier, format table and scene-verification logic.
//!
//! Free of `unsafe` code so it is directly checked under Miri.
#![forbid(unsafe_code)]

use nv_rm_core::conv::{u64_from_usize, usize_from_u32};
use vk_test_sys::{
    VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R5G6B5_UNORM_PACK16,
    VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_TEST_SYS_DRM_FORMAT_ABGR8888, VK_TEST_SYS_DRM_FORMAT_ABGR2101010,
    VK_TEST_SYS_DRM_FORMAT_ABGR16161616F, VK_TEST_SYS_DRM_FORMAT_ARGB8888,
    VK_TEST_SYS_DRM_FORMAT_MOD_VENDOR_NVIDIA, VK_TEST_SYS_DRM_FORMAT_R8,
    VK_TEST_SYS_DRM_FORMAT_RGB565, VK_TEST_SYS_DRM_FORMAT_XBGR8888,
    VK_TEST_SYS_DRM_FORMAT_XRGB8888, VkFormat,
};

/// Returns `true` when `modifier` is an NVIDIA 16Bx2 block-linear modifier.
pub fn is_nv_block_linear(modifier: u64) -> bool {
    let vendor = modifier >> 56;
    vendor == u64::from(VK_TEST_SYS_DRM_FORMAT_MOD_VENDOR_NVIDIA) && (modifier & 0x10) != 0
}

/// Format description for `alloc-test`.
#[derive(Debug, Clone, Copy)]
pub struct AllocFormat {
    /// Human-readable DRM format name.
    pub name: &'static str,
    /// DRM fourcc code.
    pub drm: u32,
    /// Corresponding Vulkan format.
    pub vk: VkFormat,
    /// Bytes per pixel.
    pub bpp: u32,
    /// Whether `alloc-test` runs GPU block-linear roundtrip on this format.
    pub gpu: bool,
    /// Whether this format is the `HAL_PIXEL_FORMAT_BLOB` carrier (`DRM_FORMAT_R8`).
    pub blob: bool,
}

/// Whitelisted DRM formats tested by `alloc-test`.
pub const ALLOC_FORMATS: &[AllocFormat] = &[
    AllocFormat {
        name: "R8",
        drm: VK_TEST_SYS_DRM_FORMAT_R8,
        vk: VK_FORMAT_R8_UNORM,
        bpp: 1,
        gpu: false,
        blob: true,
    },
    AllocFormat {
        name: "RGB565",
        drm: VK_TEST_SYS_DRM_FORMAT_RGB565,
        vk: VK_FORMAT_R5G6B5_UNORM_PACK16,
        bpp: 2,
        gpu: true,
        blob: false,
    },
    AllocFormat {
        name: "XRGB8888",
        drm: VK_TEST_SYS_DRM_FORMAT_XRGB8888,
        vk: VK_FORMAT_B8G8R8A8_UNORM,
        bpp: 4,
        gpu: true,
        blob: false,
    },
    AllocFormat {
        name: "ARGB8888",
        drm: VK_TEST_SYS_DRM_FORMAT_ARGB8888,
        vk: VK_FORMAT_B8G8R8A8_UNORM,
        bpp: 4,
        gpu: true,
        blob: false,
    },
    AllocFormat {
        name: "XBGR8888",
        drm: VK_TEST_SYS_DRM_FORMAT_XBGR8888,
        vk: VK_FORMAT_R8G8B8A8_UNORM,
        bpp: 4,
        gpu: true,
        blob: false,
    },
    AllocFormat {
        name: "ABGR8888",
        drm: VK_TEST_SYS_DRM_FORMAT_ABGR8888,
        vk: VK_FORMAT_R8G8B8A8_UNORM,
        bpp: 4,
        gpu: true,
        blob: false,
    },
    AllocFormat {
        name: "ABGR2101010",
        drm: VK_TEST_SYS_DRM_FORMAT_ABGR2101010,
        vk: VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        bpp: 4,
        gpu: true,
        blob: false,
    },
    AllocFormat {
        name: "ABGR16161616F",
        drm: VK_TEST_SYS_DRM_FORMAT_ABGR16161616F,
        vk: VK_FORMAT_R16G16B16A16_SFLOAT,
        bpp: 8,
        gpu: true,
        blob: false,
    },
];

/// Deterministic 32-bit pixel pattern used by `alloc-test`.
pub const fn pat32(x: u32, y: u32, seed: u32) -> u32 {
    ((seed & 0xff) << 24) | ((y & 0xff) << 16) | ((x & 0xff) << 8) | ((x ^ y ^ seed) & 0xff)
}

/// Deterministic 16-bit pixel pattern used by `alloc-test`.
pub const fn pat16(x: u32, y: u32, seed: u32) -> u16 {
    let v = (((x.wrapping_add(seed)) & 0x1f) << 11)
        | (((y.wrapping_add(seed)) & 0x3f) << 5)
        | (((x ^ y).wrapping_add(seed)) & 0x1f);
    let [lo, hi, _, _] = v.to_le_bytes();
    u16::from_le_bytes([lo, hi])
}

/// Writes one `bpp`-byte deterministic pixel for `alloc-test` into `dst[..bpp]`.
pub fn write_alloc_px(dst: &mut [u8], bpp: u32, x: u32, y: u32, seed: u32) {
    match bpp {
        1 => {
            let [b0, _, _, _] = (x ^ y ^ seed).to_le_bytes();
            dst[0] = b0;
        }
        2 => dst[..2].copy_from_slice(&pat16(x, y, seed).to_le_bytes()),
        4 => dst[..4].copy_from_slice(&pat32(x, y, seed).to_le_bytes()),
        8 => {
            dst[..4].copy_from_slice(&pat32(x, y, seed).to_le_bytes());
            dst[4..8].copy_from_slice(&pat32(x, y, seed ^ 0x5a).to_le_bytes());
        }
        _ => {}
    }
}

/// Reads back and compares a tightly-packed `w x h` image of `bpp`-byte pixels against
/// [`write_alloc_px`], returning the count of mismatching pixels.
pub fn check_alloc_image(
    buf: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    bpp: u32,
    seed: u32,
) -> usize {
    let bpp_usize = usize_from_u32(bpp);
    let mut expected = [0u8; 8];
    let mut bad = 0usize;
    for y in 0..height {
        let row = usize_from_u32(y) * stride;
        for x in 0..width {
            write_alloc_px(&mut expected, bpp, x, y, seed);
            let off = row + usize_from_u32(x) * bpp_usize;
            if buf[off..off + bpp_usize] != expected[..bpp_usize] {
                bad += 1;
            }
        }
    }
    bad
}

/// Format description for `lock-test`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockFormat {
    /// DRM fourcc code.
    pub drm: u32,
    /// Corresponding Vulkan format.
    pub vk: VkFormat,
    /// Bytes per pixel.
    pub bpp: u32,
    /// Short name.
    pub name: &'static str,
}

/// `R8` format for `lock-test`.
pub const LOCK_FMT_R8: LockFormat = LockFormat {
    drm: VK_TEST_SYS_DRM_FORMAT_R8,
    vk: VK_FORMAT_R8_UNORM,
    bpp: 1,
    name: "R8",
};
/// `ABGR8888` format for `lock-test`.
pub const LOCK_FMT_RGBA8: LockFormat = LockFormat {
    drm: VK_TEST_SYS_DRM_FORMAT_ABGR8888,
    vk: VK_FORMAT_R8G8B8A8_UNORM,
    bpp: 4,
    name: "ABGR8888",
};
/// `RGB565` format for `lock-test`.
pub const LOCK_FMT_565: LockFormat = LockFormat {
    drm: VK_TEST_SYS_DRM_FORMAT_RGB565,
    vk: VK_FORMAT_R5G6B5_UNORM_PACK16,
    bpp: 2,
    name: "RGB565",
};
/// `ABGR16161616F` format for `lock-test`.
pub const LOCK_FMT_FP16: LockFormat = LockFormat {
    drm: VK_TEST_SYS_DRM_FORMAT_ABGR16161616F,
    vk: VK_FORMAT_R16G16B16A16_SFLOAT,
    bpp: 8,
    name: "ABGR16161616F",
};

/// Resolves a `lock-test` format from its DRM fourcc.
pub fn lock_fmt_by_drm(drm: u32) -> Option<LockFormat> {
    [LOCK_FMT_RGBA8, LOCK_FMT_565, LOCK_FMT_FP16, LOCK_FMT_R8]
        .into_iter()
        .find(|f| f.drm == drm)
}

/// Solid test colours painted by `lock-test`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colour {
    /// `(1, 0, 0, 1)`.
    Red,
    /// `(0, 0, 1, 1)`.
    Blue,
    /// `(0, 1, 0, 1)`.
    Green,
}

impl Colour {
    /// RGBA float components for GL/Vulkan clear values.
    pub const fn rgba_f32(self) -> [f32; 4] {
        match self {
            Self::Red => [1.0, 0.0, 0.0, 1.0],
            Self::Blue => [0.0, 0.0, 1.0, 1.0],
            Self::Green => [0.0, 1.0, 0.0, 1.0],
        }
    }

    /// Encoded pixel value in memory (little-endian low bytes).
    pub const fn encode(self, fmt: LockFormat) -> u64 {
        let (r, g, b, a): (u64, u64, u64, u64) = match self {
            Self::Red => (1, 0, 0, 1),
            Self::Blue => (0, 0, 1, 1),
            Self::Green => (0, 1, 0, 1),
        };
        match fmt.bpp {
            1 => r * 255,
            2 => (r * 31) << 11 | (g * 63) << 5 | (b * 31),
            4 => (r * 255) | ((g * 255) << 8) | ((b * 255) << 16) | ((a * 255) << 24),
            // IEEE 754 binary16: 1.0 = 0x3c00, 0.0 = 0x0000.
            _ => (r * 0x3c00) | ((g * 0x3c00) << 16) | ((b * 0x3c00) << 32) | ((a * 0x3c00) << 48),
        }
    }
}

/// Deterministic per-pixel hash pattern used by `lock-test`.
pub fn lock_pat_px(fmt: LockFormat, seed: u32, x: u32, y: u32) -> u64 {
    let mut h = u64::from(x).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::from(y).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ u64::from(seed).wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 32;
    if fmt.bpp == 8 {
        h
    } else {
        h & ((1u64 << (8 * fmt.bpp)) - 1)
    }
}

/// Reads a `fmt.bpp`-byte pixel at column `x` of `row`.
pub fn get_px(row: &[u8], fmt: LockFormat, x: u32) -> u64 {
    let bpp = usize_from_u32(fmt.bpp);
    let off = usize_from_u32(x) * bpp;
    let mut bytes = [0u8; 8];
    bytes[..bpp].copy_from_slice(&row[off..off + bpp]);
    u64::from_le_bytes(bytes)
}

/// Writes a `fmt.bpp`-byte pixel at column `x` of `row`.
pub fn set_px(row: &mut [u8], fmt: LockFormat, x: u32, value: u64) {
    let bpp = usize_from_u32(fmt.bpp);
    let off = usize_from_u32(x) * bpp;
    let bytes = value.to_le_bytes();
    row[off..off + bpp].copy_from_slice(&bytes[..bpp]);
}

/// Half-open pixel rectangle `[x0, x1) x [y0, y1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left column (inclusive).
    pub x0: u32,
    /// Top row (inclusive).
    pub y0: u32,
    /// Right column (exclusive).
    pub x1: u32,
    /// Bottom row (exclusive).
    pub y1: u32,
}

impl Rect {
    /// Returns `true` when `(x, y)` lies inside this rectangle.
    pub const fn contains(self, x: u32, y: u32) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }

    /// Returns `true` when this rectangle has zero area.
    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
}

/// Multi-stage paint scene for `lock-test`:
/// stage 0 = P1 everywhere; 1 = +GL clear red (`rect_a`); 2 = +GL draw blue (`rect_a2`);
/// 3 = +Vulkan clear green (`rect_b`); 4 = +child CPU pattern 3 (`rect_d`).
#[derive(Debug, Clone, Copy)]
pub struct Scene {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Stage-1 GL scissored clear rectangle.
    pub rect_a: Rect,
    /// Stage-2 GL shader draw rectangle.
    pub rect_a2: Rect,
    /// Stage-3 Vulkan `vkCmdClearAttachments` rectangle.
    pub rect_b: Rect,
    /// Stage-4 cross-process CPU write rectangle.
    pub rect_d: Rect,
    /// Completed paint stage (`0..=4`).
    pub stage: u32,
}

/// First mismatching pixel reported by [`Scene::check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mismatch {
    /// Total count of mismatching pixels.
    pub count: u64,
    /// X coordinate of the first mismatch.
    pub first_x: u32,
    /// Y coordinate of the first mismatch.
    pub first_y: u32,
    /// Observed pixel value at `(first_x, first_y)`.
    pub got: u64,
}

impl Scene {
    /// Builds the standard `lock-test` scene rectangles for a `width x height` image.
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rect_a: Rect {
                x0: 0,
                y0: 0,
                x1: width.div_ceil(2),
                y1: height.div_ceil(3),
            },
            rect_a2: Rect {
                x0: width / 4,
                y0: height / 2,
                x1: width,
                y1: height,
            },
            rect_b: Rect {
                x0: width / 3,
                y0: height / 5,
                x1: width / 3 + width.div_ceil(3),
                y1: height / 5 + height.div_ceil(2),
            },
            rect_d: Rect {
                x0: width / 2,
                y0: 0,
                x1: width,
                y1: height.div_ceil(2),
            },
            stage: 0,
        }
    }

    /// Expected pixel value at `(x, y)` after `self.stage` paints.
    pub fn expected_px(self, fmt: LockFormat, x: u32, y: u32) -> u64 {
        if self.stage >= 4 && self.rect_d.contains(x, y) {
            return lock_pat_px(fmt, 3, x, y);
        }
        if self.stage >= 3 && self.rect_b.contains(x, y) {
            return Colour::Green.encode(fmt);
        }
        if self.stage >= 2 && self.rect_a2.contains(x, y) {
            return Colour::Blue.encode(fmt);
        }
        if self.stage >= 1 && self.rect_a.contains(x, y) {
            return Colour::Red.encode(fmt);
        }
        lock_pat_px(fmt, 1, x, y)
    }

    /// Verifies every pixel in a linear buffer with `pitch`-byte rows against `self`.
    pub fn check(self, fmt: LockFormat, base: &[u8], pitch: usize) -> Option<Mismatch> {
        let mut first: Option<(u32, u32, u64)> = None;
        let mut count = 0u64;
        for y in 0..self.height {
            let row_start = usize_from_u32(y) * pitch;
            let row = &base[row_start..row_start + pitch];
            for x in 0..self.width {
                let got = get_px(row, fmt, x);
                if got != self.expected_px(fmt, x, y) {
                    if first.is_none() {
                        first = Some((x, y, got));
                    }
                    count += 1;
                }
            }
        }
        first.map(|(first_x, first_y, got)| Mismatch {
            count,
            first_x,
            first_y,
            got,
        })
    }
}

/// Wire layout shared between allocator and client processes in `import-lock-test`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MgLayout {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// DRM fourcc code.
    pub format: u32,
    /// Number of planes (`<= 4`).
    pub num_planes: u32,
    /// Row stride per plane in bytes.
    pub strides: [u32; 4],
    /// Byte offset per plane from base of dma-buf.
    pub offsets: [u32; 4],
    /// DRM format modifier.
    pub modifier: u64,
    /// Minigbm `BO_USE_*` flags.
    pub use_flags: u64,
    /// Total buffer size in bytes.
    pub total_size: u64,
}

impl MgLayout {
    /// Number of rows for plane `plane` of a 4:2:0 semi-planar buffer (`NV12`/`P010`).
    pub const fn plane_rows(self, plane: u32) -> u32 {
        if plane == 0 {
            self.height
        } else {
            self.height.div_ceil(2)
        }
    }

    /// Deterministic byte value at `(plane, row, col)` for `import-lock-test`.
    pub const fn plane_byte(plane: u32, row: u32, col: u32, seed: u32) -> u8 {
        let v = row
            .wrapping_mul(31)
            .wrapping_add(col.wrapping_mul(7))
            .wrapping_add(plane.wrapping_mul(101))
            .wrapping_add(seed);
        let [b0, _, _, _] = v.to_le_bytes();
        b0
    }

    /// Fills every byte of every plane (including row padding) with `seed`.
    pub fn fill_planes(self, base: &mut [u8], seed: u32) {
        let planes = self.num_planes.min(4);
        for plane in 0..planes {
            let pidx = usize_from_u32(plane);
            let off = usize_from_u32(self.offsets[pidx]);
            let stride = usize_from_u32(self.strides[pidx]);
            let rows = self.plane_rows(plane);
            for row in 0..rows {
                let row_off = off + usize_from_u32(row) * stride;
                for col in 0..self.strides[pidx] {
                    base[row_off + usize_from_u32(col)] = Self::plane_byte(plane, row, col, seed);
                }
            }
        }
    }

    /// Counts mismatching bytes across all planes against `seed`.
    pub fn check_planes(self, base: &[u8], seed: u32) -> u64 {
        let planes = self.num_planes.min(4);
        let mut bad = 0usize;
        for plane in 0..planes {
            let pidx = usize_from_u32(plane);
            let off = usize_from_u32(self.offsets[pidx]);
            let stride = usize_from_u32(self.strides[pidx]);
            let rows = self.plane_rows(plane);
            for row in 0..rows {
                let row_off = off + usize_from_u32(row) * stride;
                for col in 0..self.strides[pidx] {
                    if base[row_off + usize_from_u32(col)]
                        != Self::plane_byte(plane, row, col, seed)
                    {
                        bad += 1;
                    }
                }
            }
        }
        u64_from_usize(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_block_linear_modifier_detection() {
        assert!(!is_nv_block_linear(0));
        assert!(!is_nv_block_linear(u64::MAX));
        let nv_bl = (u64::from(VK_TEST_SYS_DRM_FORMAT_MOD_VENDOR_NVIDIA) << 56) | 0x10;
        assert!(is_nv_block_linear(nv_bl));
        let nv_non_bl = u64::from(VK_TEST_SYS_DRM_FORMAT_MOD_VENDOR_NVIDIA) << 56;
        assert!(!is_nv_block_linear(nv_non_bl));
    }

    #[test]
    fn alloc_pixel_roundtrip_all_bpps() {
        for &bpp in &[1u32, 2, 4, 8] {
            let w = 7u32;
            let h = 5u32;
            let stride = usize_from_u32(w * bpp) + 4;
            let mut img = vec![0u8; stride * usize_from_u32(h)];
            let bpp_u = usize_from_u32(bpp);
            for y in 0..h {
                for x in 0..w {
                    let off = usize_from_u32(y) * stride + usize_from_u32(x) * bpp_u;
                    write_alloc_px(&mut img[off..off + bpp_u], bpp, x, y, 0x42);
                }
            }
            assert_eq!(check_alloc_image(&img, w, h, stride, bpp, 0x42), 0);
            img[0] ^= 1;
            assert_eq!(check_alloc_image(&img, w, h, stride, bpp, 0x42), 1);
        }
    }

    #[test]
    fn scene_paint_order_and_mismatch_detection() {
        let mut scene = Scene::new(17, 13);
        let fmt = LOCK_FMT_RGBA8;
        let pitch = usize_from_u32(scene.width * fmt.bpp) + 16;
        let mut img = vec![0u8; pitch * usize_from_u32(scene.height)];

        for stage in 0..=4 {
            scene.stage = stage;
            for y in 0..scene.height {
                let row = &mut img[usize_from_u32(y) * pitch..(usize_from_u32(y) + 1) * pitch];
                for x in 0..scene.width {
                    set_px(row, fmt, x, scene.expected_px(fmt, x, y));
                }
            }
            assert!(scene.check(fmt, &img, pitch).is_none());
        }

        let bad_row = usize_from_u32(3) * pitch;
        img[bad_row + usize_from_u32(5 * fmt.bpp)] ^= 0xff;
        let mm = scene.check(fmt, &img, pitch);
        assert!(mm.is_some());
        if let Some(m) = mm {
            assert_eq!(m.count, 1);
            assert_eq!((m.first_x, m.first_y), (5, 3));
        }
    }

    #[test]
    fn colour_encoding_matches_formats() {
        assert_eq!(Colour::Red.encode(LOCK_FMT_R8), 0xff);
        assert_eq!(Colour::Green.encode(LOCK_FMT_R8), 0);
        assert_eq!(Colour::Red.encode(LOCK_FMT_RGBA8), 0xff00_00ff);
        assert_eq!(Colour::Blue.encode(LOCK_FMT_RGBA8), 0xffff_0000);
        assert_eq!(Colour::Green.encode(LOCK_FMT_565), 63 << 5);
        assert_eq!(Colour::Red.encode(LOCK_FMT_FP16), 0x3c00_0000_0000_3c00);
    }

    #[test]
    fn mg_layout_plane_fill_and_check() {
        let layout = MgLayout {
            width: 16,
            height: 6,
            format: 0,
            num_planes: 2,
            strides: [32, 32, 0, 0],
            offsets: [0, 32 * 6, 0, 0],
            modifier: 0,
            use_flags: 0,
            total_size: 32 * 9,
        };
        let mut buf = vec![0u8; 32 * 9];
        layout.fill_planes(&mut buf, 1);
        assert_eq!(layout.check_planes(&buf, 1), 0);
        assert!(layout.check_planes(&buf, 2) > 0);
        buf[32 * 6 + 5] ^= 1;
        assert_eq!(layout.check_planes(&buf, 1), 1);
    }
}
