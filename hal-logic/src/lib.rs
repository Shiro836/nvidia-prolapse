// SPDX-License-Identifier: MIT
//! Pure policy, format/layout translation, compressed-texture emulation math, compute-state
//! shadow tracking, and GPU timing aggregation for the Android Vulkan HAL (`vulkan.nvidia.so`).
//!
//! This crate contains no FFI calls, no OS syscalls, and no `unsafe` code (`#![forbid(unsafe_code)]`).
//! Every function operates on plain Rust values and `hal-sys` ABI types so all logic can be tested
//! natively and under Miri without a GPU.
#![forbid(unsafe_code)]

pub mod ahb;
pub mod anb;
pub mod astc;
pub mod cmdstate;
pub mod ext;
pub mod gputime;
pub mod handle;
pub mod registry;
