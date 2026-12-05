// SPDX-License-Identifier: MIT
//! Process fork-generation tracking (RUST.md §13).
//!
//! `vulkan.nvidia.so` may be loaded before `fork` (e.g. Android zygote or test harnesses).
//! [`ProcessBound`] records the fork generation at creation via a `pthread_atfork` child hook
//! so inherited Vulkan instances/devices are detected in O(1) with one relaxed atomic load.
//!
//! Lock-free; callable from any thread.

use std::{
    ffi::c_int,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

static FORKS: AtomicU64 = AtomicU64::new(0);
static REGISTERED: OnceLock<c_int> = OnceLock::new();

/// Runs in the child after `fork` on the single surviving thread: async-signal-safe.
unsafe extern "C" fn in_child() {
    // Relaxed: the child has one thread and every subsequent load follows this store in program order.
    FORKS.fetch_add(1, Ordering::Relaxed);
}

/// Process generation captured when an object was created.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProcessBound {
    generation: u64,
}

impl ProcessBound {
    /// Bind to the calling process, registering the `pthread_atfork` child hook on first call.
    pub(crate) fn new() -> Result<Self, c_int> {
        let status = *REGISTERED.get_or_init(|| {
            // SAFETY: registers an async-signal-safe function of this `-z nodelete` DSO with no
            // prepare/parent handlers.
            unsafe { hal_sys::pthread_atfork(None, None, Some(in_child)) }
        });
        if status != 0 {
            return Err(status);
        }
        Ok(Self {
            // Relaxed: see `in_child`.
            generation: FORKS.load(Ordering::Relaxed),
        })
    }

    /// True if the calling process is the same fork generation that created this object.
    #[inline]
    pub(crate) fn is_current(self) -> bool {
        // Relaxed: see `in_child`.
        FORKS.load(Ordering::Relaxed) == self.generation
    }
}

#[cfg(test)]
mod tests {
    use super::ProcessBound;

    #[test]
    fn current_process_is_bound() {
        let bound = ProcessBound::new().expect("atfork registration");
        assert!(bound.is_current());
    }
}
