// SPDX-License-Identifier: MIT
//! Syscall-free core of the RM backend, shared by the boundary crate `rm` and the logic crates:
//! the backend's error type, the workspace's integer conversions (`conv`), push-buffer method encoding
//! and the deferred-reclamation policy.
#![forbid(unsafe_code)]
// Debt ledger (RUST.md "Existing code"): every workspace lint this crate still violates.
#![cfg_attr(
    test,
    expect(clippy::assert_is_empty, reason = "pre-standard code; cleanup tracked")
)]
pub mod conv;
pub mod error;
pub mod push;
pub mod reclaim;
pub mod units;

pub use error::{ChannelError, Error, MemoryError, Result, SyncError, WaitError};
pub use units::{
    BIG_PAGE, ByteSize, ClassId, FenceValue, GIB, GpuVa, KIB, MIB, PAGE_SIZE, POOL_BLOCK_SIZE,
    RmHandle,
};
