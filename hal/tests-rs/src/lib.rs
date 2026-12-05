// SPDX-License-Identifier: MIT
//! Shared helpers and pure verification logic for the HAL integration test binaries.
//!
//! Pure algorithm modules (`checks`, `compressed`, `shaders`, `yuv`) forbid `unsafe`; `hal` and
//! `ref_decoders` wrap the `hwvulkan` HMI loader and Mesa CPU reference decoders.

pub mod checks;
pub mod compressed;
pub mod compressed_vk;
pub mod hal;
pub mod ref_decoders;
pub mod shaders;
pub mod yuv;
