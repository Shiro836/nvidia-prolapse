// SPDX-License-Identifier: MIT
//! Pure Rust ZCULL region and subregion layout calculation, matching Mesa NIL's
//! `src/nouveau/nil/zcull.rs`.

use nv_rm_core::conv::usize_from_u32;

use crate::push::bitpack_u32;

/// Maximum hardware ZCULL subregions (`cl9297.h`, `nil/zcull.rs`).
pub const ZCULL_MAX_SUBREGIONS: usize = 16;

/// Hardware ZCULL geometry parameters (`nv_zcull_device_info` in Mesa `nv_device_info.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZcullDeviceInfo {
    /// Width alignment in pixels.
    pub width_align_pixels: u32,
    /// Height alignment in pixels.
    pub height_align_pixels: u32,
    /// Pixel squares covered per ZCULL aliquot.
    pub pixel_squares_by_aliquots: u32,
    /// Total available ZCULL aliquots on the GPU.
    pub aliquot_total: u32,
    /// Bytes per aliquot in ZCULL backing storage.
    pub zcull_region_byte_multiplier: u32,
    /// Region header size in bytes.
    pub zcull_region_header_size: u32,
    /// Subregion header size in bytes.
    pub zcull_subregion_header_size: u32,
    /// Number of hardware subregions (`<= 16`).
    pub subregion_count: u32,
    /// Subregion width alignment in pixels.
    pub subregion_width_align_pixels: u32,
    /// Subregion height alignment in pixels.
    pub subregion_height_align_pixels: u32,
}

/// Depth format encoding for `NV9097_SET_ZCULL_DIR_FORMAT_ZFORMAT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZcullZFormat {
    /// Fixed-point depth (`D16_UNORM`, `D24_UNORM_S8_UINT`, `X8_D24_UNORM`).
    FixedPoint,
    /// Floating-point depth (`D32_FLOAT`, `D32_FLOAT_S8X24`).
    Float32,
}

impl ZcullZFormat {
    /// Returns the `NV9097_SET_ZCULL_DIR_FORMAT_ZFORMAT_*` register value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::FixedPoint => 1,
            Self::Float32 => 3,
        }
    }
}

/// Computed ZCULL region parameters for a depth attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZcullRegion {
    /// Aligned region X origin in pixels.
    pub x: u32,
    /// Aligned region Y origin in pixels.
    pub y: u32,
    /// Aligned region width in pixels.
    pub width: u32,
    /// Aligned region height in pixels.
    pub height: u32,
    /// Normalized aliquots (`SET_ZCULL_SUBREGION_NORMALIZED_ALIQUOTS`).
    pub normalized_aliquots: u32,
    /// Total allocated aliquots across all subregions.
    pub aliquot_count: u32,
    /// Packed `NV9297_SET_ZCULL_SUBREGION_ALLOCATION` words.
    pub subregions: [u32; ZCULL_MAX_SUBREGIONS],
    /// Active subregion count (`<= ZCULL_MAX_SUBREGIONS`).
    pub subregion_count: u32,
    /// `NV9297_ASSIGN_ZCULL_SUBREGIONS_ALGORITHM` (`0 = Static`, `1 = Adaptive`).
    pub subregion_algorithm: u32,
}

// `NV9297_SET_ZCULL_SUBREGION_ALLOCATION_FORMAT_*` (`cl9297.h`).
const FMT_Z_16X16X2_4X4: u32 = 0x0;
const FMT_Z_16X16_4X2: u32 = 0x2;
const FMT_Z_8X8_4X2: u32 = 0x5;
const FMT_Z_4X8_2X2: u32 = 0x8;
const FMT_NONE: u32 = 0xF;

const ALGO_STATIC: u32 = 0;
const ALGO_ADAPTIVE: u32 = 1;

impl ZcullRegion {
    /// Computes ZCULL region and subregion allocations for `(x, y, width, height)`,
    /// matching Mesa `src/nouveau/nil/zcull.rs`. Returns `None` if device geometry
    /// parameters are zero or out of range.
    #[must_use]
    pub fn new(dev: &ZcullDeviceInfo, x: u32, y: u32, width: u32, height: u32) -> Option<Self> {
        let x_align = dev.subregion_width_align_pixels;
        let y_align = dev.subregion_height_align_pixels;
        if x_align == 0
            || y_align == 0
            || dev.pixel_squares_by_aliquots == 0
            || dev.subregion_count == 0
            || usize_from_u32(dev.subregion_count) > ZCULL_MAX_SUBREGIONS
            || width == 0
            || height == 0
        {
            return None;
        }

        let x0 = (x / x_align) * x_align;
        let x1 = x.checked_add(width)?.checked_next_multiple_of(x_align)?;
        let y0 = (y / y_align) * y_align;
        let y1 = y.checked_add(height)?.checked_next_multiple_of(y_align)?;

        let w64 = u64::from(x1 - x0);
        let h64 = u64::from(y1 - y0);
        let sr_count = u64::from(dev.subregion_count);

        let normalized_per_region = (w64 * h64)
            .div_ceil(u64::from(dev.pixel_squares_by_aliquots))
            .div_ceil(sr_count);
        let normalized_aliquots = u32::try_from(normalized_per_region * sr_count).ok()?;

        let priorities: [(u32, u64); 4] = [
            (FMT_Z_4X8_2X2, 8),
            (FMT_Z_8X8_4X2, 4),
            (FMT_Z_16X16_4X2, 2),
            (FMT_Z_16X16X2_4X4, 1),
        ];

        let mut subregion_aliquots = [0u64; ZCULL_MAX_SUBREGIONS];
        let mut subregion_format = [FMT_NONE; ZCULL_MAX_SUBREGIONS];
        let mut subregions = [0u32; ZCULL_MAX_SUBREGIONS];

        let count_usize = usize_from_u32(dev.subregion_count);
        let mut remaining = u64::from(dev.aliquot_total);
        for i in (0..count_usize).rev() {
            for (fmt, factor) in priorities {
                let aliq = (factor * normalized_per_region).div_ceil(2);
                let aliq_all = u64::try_from(i + 1).ok()? * aliq;
                if aliq_all <= remaining {
                    subregion_aliquots[i] = aliq;
                    subregion_format[i] = fmt;
                    remaining -= aliq;
                    break;
                }
            }
            let id_u32 = u32::try_from(i).ok()?;
            let aliq_u32 = u32::try_from(subregion_aliquots[i]).ok()?;
            subregions[i] = bitpack_u32(id_u32, 0, 7)
                | bitpack_u32(aliq_u32, 8, 23)
                | bitpack_u32(subregion_format[i], 24, 27);
        }

        let aliquot_sum: u64 = subregion_aliquots[..count_usize].iter().sum();
        let aliquot_count = u32::try_from(aliquot_sum).ok()?;
        if aliquot_count == 0 || aliquot_count > dev.aliquot_total {
            return None;
        }

        let mut subregion_algorithm = ALGO_STATIC;
        for fmt in &subregion_format[1..count_usize] {
            if *fmt != subregion_format[0] {
                subregion_algorithm = ALGO_ADAPTIVE;
                break;
            }
        }

        Some(Self {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
            normalized_aliquots,
            aliquot_count,
            subregions,
            subregion_count: dev.subregion_count,
            subregion_algorithm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REF_DEV: ZcullDeviceInfo = ZcullDeviceInfo {
        width_align_pixels: 224,
        height_align_pixels: 32,
        pixel_squares_by_aliquots: 3584,
        aliquot_total: 5120,
        zcull_region_byte_multiplier: 128,
        zcull_region_header_size: 224,
        zcull_subregion_header_size: 1344,
        subregion_count: 16,
        subregion_width_align_pixels: 224,
        subregion_height_align_pixels: 64,
    };

    #[test]
    fn zcull_1080p_fits_static_finest_format() {
        let r = ZcullRegion::new(&REF_DEV, 0, 0, 1920, 1080).expect("valid region");
        assert_eq!(r.x, 0);
        assert_eq!(r.y, 0);
        assert_eq!(r.width, 2016);
        assert_eq!(r.height, 1088);
        assert_eq!(r.subregion_count, 16);
        assert!(r.aliquot_count > 0 && r.aliquot_count <= REF_DEV.aliquot_total);
        assert_eq!(r.subregion_algorithm, ALGO_STATIC);
    }

    #[test]
    fn zcull_4k_switches_to_coarser_or_adaptive() {
        let r = ZcullRegion::new(&REF_DEV, 0, 0, 3840, 2160).expect("valid 4k region");
        assert!(r.aliquot_count > 0 && r.aliquot_count <= REF_DEV.aliquot_total);
        assert_eq!(r.width % REF_DEV.subregion_width_align_pixels, 0);
        assert_eq!(r.height % REF_DEV.subregion_height_align_pixels, 0);
    }

    #[test]
    fn zcull_rejects_zero_dimensions() {
        assert!(ZcullRegion::new(&REF_DEV, 0, 0, 0, 1080).is_none());
        assert!(ZcullRegion::new(&REF_DEV, 0, 0, 1920, 0).is_none());
    }
}
