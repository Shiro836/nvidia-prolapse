// SPDX-License-Identifier: MIT
//! Pure policy of the NVIDIA `libgbm_mesa_wrapper.so` gralloc backend: format mapping,
//! DRM modifier selection, memory type placement, multi-planar offset/size calculation,
//! lock access flag rules, and GPU selection.
//!
//! This crate performs no I/O, no FFI, and no `unsafe` operations; every function is pure
//! and callable from any thread.
#![forbid(unsafe_code)]

pub mod device;
pub mod flags;
pub mod format;
pub mod layout;
pub mod memory;
