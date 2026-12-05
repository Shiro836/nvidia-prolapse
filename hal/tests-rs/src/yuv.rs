// SPDX-License-Identifier: MIT
//! Pure NV12/P010 test-pattern and Vulkan spec `Y'CbCr` CPU reference implementation.
//!
//! `#![forbid(unsafe_code)]`; stateless, safe to run under Miri.
#![forbid(unsafe_code)]

use vk_test_sys::{
    VK_FILTER_NEAREST, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020, VK_SAMPLER_YCBCR_RANGE_ITU_NARROW, VkFilter,
    VkSamplerYcbcrModelConversion, VkSamplerYcbcrRange,
};

/// Round `v` up to a multiple of `a` (`a > 0`).
pub const fn align_up_u32(v: u32, a: u32) -> u32 {
    v.div_ceil(a) * a
}

/// Round `v` up to a multiple of `a` (`a > 0`).
pub const fn align_up_u64(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Deterministic legal-range 8-bit luma pattern.
pub const fn pat_y(x: u32, y: u32) -> u32 {
    16 + (x * 7 + y * 3 + (x / 16) * 29) % 220
}

/// Deterministic legal-range 8-bit Cb pattern.
pub const fn pat_u(x: u32, y: u32) -> u32 {
    16 + (x * 11 + y * 5 + (y / 8) * 37) % 225
}

/// Deterministic legal-range 8-bit Cr pattern.
pub const fn pat_v(x: u32, y: u32) -> u32 {
    16 + (x * 3 + y * 13 + (x / 8) * 17) % 225
}

fn code_y(p010: bool, x: u32, y: u32) -> f64 {
    let v = if p010 {
        pat_y(x, y) * 4 + (x & 3)
    } else {
        pat_y(x, y)
    };
    f64::from(v)
}

fn code_c(p010: bool, w: u32, h: u32, cx: i32, cy: i32, comp: u32) -> f64 {
    let cw = w.div_ceil(2).cast_signed();
    let ch = h.div_ceil(2).cast_signed();
    let cx = cx.clamp(0, cw - 1).cast_unsigned();
    let cy = cy.clamp(0, ch - 1).cast_unsigned();
    let v = if p010 {
        if comp == 0 {
            pat_u(cx, cy) * 4 + (cy & 3)
        } else {
            pat_v(cx, cy) * 4
        }
    } else if comp == 0 {
        pat_u(cx, cy)
    } else {
        pat_v(cx, cy)
    };
    f64::from(v)
}

/// Parameters for [`reference_rgb`].
#[derive(Debug, Clone, Copy)]
pub struct YuvSpec {
    /// True for 10-bit P010, false for 8-bit NV12.
    pub p010: bool,
    /// Image width in luma texels.
    pub width: u32,
    /// Image height in luma texels.
    pub height: u32,
    /// Vulkan `Y'CbCr` model conversion (BT.601 / BT.709 / BT.2020).
    pub model: VkSamplerYcbcrModelConversion,
    /// Narrow (ITU) or full range.
    pub range: VkSamplerYcbcrRange,
    /// Chroma reconstruction filter (`VK_FILTER_NEAREST` or `VK_FILTER_LINEAR`).
    pub chroma: VkFilter,
}

/// Vulkan spec "Sampler `Y'CbCr` Conversion": midpoint chroma reconstruction, narrow/full range
/// expansion, and model conversion to `[0, 1]` clamped RGB.
pub fn reference_rgb(spec: YuvSpec, x: u32, y: u32) -> [f64; 3] {
    let bits: u32 = if spec.p010 { 10 } else { 8 };
    let sc = f64::from(1_u32 << (bits - 8));
    let mut chroma_samples = [0.0_f64; 2];
    for (k, ck) in chroma_samples.iter_mut().enumerate() {
        let comp = u32::try_from(k).unwrap_or(0);
        if spec.chroma == VK_FILTER_NEAREST {
            *ck = code_c(
                spec.p010,
                spec.width,
                spec.height,
                (x / 2).cast_signed(),
                (y / 2).cast_signed(),
                comp,
            );
        } else {
            let tx = f64::midpoint(f64::from(x), 0.5) - 0.5;
            let ty = f64::midpoint(f64::from(y), 0.5) - 0.5;
            let fx = tx.floor();
            let fy = ty.floor();
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "image coordinates fit comfortably within i32"
            )]
            let (x0, y0) = (fx as i32, fy as i32);
            let ax = tx - fx;
            let ay = ty - fy;
            *ck = (1.0 - ax)
                * (1.0 - ay)
                * code_c(spec.p010, spec.width, spec.height, x0, y0, comp)
                + ax * (1.0 - ay) * code_c(spec.p010, spec.width, spec.height, x0 + 1, y0, comp)
                + (1.0 - ax) * ay * code_c(spec.p010, spec.width, spec.height, x0, y0 + 1, comp)
                + ax * ay * code_c(spec.p010, spec.width, spec.height, x0 + 1, y0 + 1, comp);
        }
    }

    let (luma, cb, cr) = if spec.range == VK_SAMPLER_YCBCR_RANGE_ITU_NARROW {
        (
            (code_y(spec.p010, x, y) - 16.0 * sc) / (219.0 * sc),
            (chroma_samples[0] - 128.0 * sc) / (224.0 * sc),
            (chroma_samples[1] - 128.0 * sc) / (224.0 * sc),
        )
    } else {
        let mx = f64::from((1_u32 << bits) - 1);
        (
            code_y(spec.p010, x, y) / mx,
            (chroma_samples[0] - 128.0 * sc) / mx,
            (chroma_samples[1] - 128.0 * sc) / mx,
        )
    };

    let (kr, kb) = if spec.model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601 {
        (0.299, 0.114)
    } else if spec.model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020 {
        (0.2627, 0.0593)
    } else {
        (0.2126, 0.0722)
    };
    let kg = 1.0 - kr - kb;
    let red = (luma + (2.0 - 2.0 * kr) * cr).clamp(0.0, 1.0);
    let green = (luma - (2.0 * kb * (1.0 - kb) / kg) * cb - (2.0 * kr * (1.0 - kr) / kg) * cr)
        .clamp(0.0, 1.0);
    let blue = (luma + (2.0 - 2.0 * kb) * cb).clamp(0.0, 1.0);
    [red, green, blue]
}

#[cfg(test)]
mod tests {
    use vk_test_sys::{VK_FILTER_LINEAR, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709};

    use super::*;

    #[test]
    fn reference_rgb_produces_unit_clamped_values() {
        let spec = YuvSpec {
            p010: false,
            width: 64,
            height: 36,
            model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
            range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            chroma: VK_FILTER_LINEAR,
        };
        for y in [0, 1, 17, 35] {
            for x in [0, 1, 31, 63] {
                let rgb = reference_rgb(spec, x, y);
                for ch in rgb {
                    assert!((0.0..=1.0).contains(&ch));
                }
            }
        }
        assert_eq!(align_up_u32(854, 256), 1024);
        assert_eq!(align_up_u64(1, 4096), 4096);
    }
}
