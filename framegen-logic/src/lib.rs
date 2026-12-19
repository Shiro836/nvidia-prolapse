// SPDX-License-Identifier: MIT
//! Pure-Rust logic crate for in-window frame generation, spatial upscaling, IPC wire framing,
//! and in-window HUD/toast layout (`#![forbid(unsafe_code)]`, zero OS/FFI calls, Miri-verified).
//!
//! Threading: every type here is plain data with no internal locking or global state.

#![forbid(unsafe_code)]

pub mod config;
pub mod hud;
pub mod ipc;
pub mod pacing;
