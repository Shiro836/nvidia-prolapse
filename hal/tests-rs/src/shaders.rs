// SPDX-License-Identifier: MIT
//! Validated SPIR-V compute shaders compiled by `hal/tests-rs/build.rs`.
//!
//! `#![forbid(unsafe_code)]`; immutable static slices.
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/astc_sample_spv.rs"));
include!(concat!(env!("OUT_DIR"), "/etc2_sample_spv.rs"));
include!(concat!(env!("OUT_DIR"), "/ahb_yuv_spv.rs"));

#[cfg(test)]
mod tests {
    use vk_probes::io_util::SPIRV_MAGIC;

    use super::{AHB_YUV_SPV, ASTC_SAMPLE_SPV, ETC2_SAMPLE_SPV};

    #[test]
    fn embedded_shaders_have_valid_spirv_magic() {
        assert_eq!(ASTC_SAMPLE_SPV.first().copied(), Some(SPIRV_MAGIC));
        assert_eq!(ETC2_SAMPLE_SPV.first().copied(), Some(SPIRV_MAGIC));
        assert_eq!(AHB_YUV_SPV.first().copied(), Some(SPIRV_MAGIC));
    }
}
