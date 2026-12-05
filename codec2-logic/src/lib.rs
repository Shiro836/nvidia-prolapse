// SPDX-License-Identifier: MIT
//! Pure Rust logic for the Codec2 NVDEC HAL and `nvc2-xmlgen`:
//! - [`caps`]: GPU capability validation, `media_codecs_c2.xml` generation, and startup verification.
//! - [`decoder`]: codec-agnostic decoder state machine between Codec2 and the `nv_video` ABI.
//! - [`policy`]: Codec2 parameter tables, color-space/HDR conversions, and status mapping.
//! - [`buffer`]: gralloc block sizing and `cros_gralloc_handle` layout validation.
//! - [`route`]: runtime routing property (`persist.waydroid.nvidia_video_decode`) evaluation.
//!
//! No `unsafe`, no OS or GPU dependencies; every module runs natively and under Miri.
#![forbid(unsafe_code)]

pub mod buffer;
pub mod caps;
pub mod decoder;
pub mod policy;
pub mod route;
