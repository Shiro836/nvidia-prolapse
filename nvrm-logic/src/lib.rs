// SPDX-License-Identifier: MIT
//! Pure Rust push-buffer encoding, hardware state translation, MME macro builders,
//! texture pool slot allocation, and shader cache codec for the `nvrm` Gallium driver.
//!
//! Contains no `unsafe` code, no OS syscalls, and no GPU handles.

#![forbid(unsafe_code)]

pub mod emit;
pub mod mme;
pub mod mthd;
pub mod push;
pub mod state;
pub mod zcull;
