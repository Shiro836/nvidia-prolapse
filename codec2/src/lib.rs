// SPDX-License-Identifier: MIT
//! Boundary crate for the Codec2 NVDEC HAL (`staticlib` linked into the Android Codec2 service
//! and host tests) and the `nvc2-xmlgen` CLI binary.
//!
//! All `unsafe` interactions with `codec2-sys` (`nv_video_*`, `poll`, `close`) and C pointers
//! live here, behind `nv_ffi::guard` / `nv_ffi::guard_or_abort`. Pure capabilities, XML
//! formatting, decoder state machine, buffer validation, and component policy live in
//! `codec2-logic` (`#![forbid(unsafe_code)]`).

pub mod abi;
pub mod backend;
pub mod xmlgen;

use std::fmt;

/// Panic sink for every `extern "C"` entry point in this crate (`RUST.md §4`).
pub(crate) struct Codec2Log;

impl nv_ffi::PanicLog for Codec2Log {
    fn write(message: fmt::Arguments<'_>) {
        nv_ffi::diag::write(c"nvc2", message);
    }
}
