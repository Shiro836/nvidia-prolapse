// SPDX-License-Identifier: MIT
//! Process fork-generation tracking (RUST.md §13).
//!
//! `libgbm_mesa_wrapper.so` may be loaded before `fork` (e.g. Android zygote or test harnesses).
//! Vulkan devices, command pools, and imported buffer objects created in the parent must never be
//! used or torn down in a forked child. [`ProcessBound`] records the fork generation at creation
//! via a `pthread_atfork` child handler; checking costs one relaxed atomic load and no syscall
//! (RUST.md §14).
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
    pid: u32,
}

impl ProcessBound {
    /// Bind to the calling process, registering the `pthread_atfork` child hook on first call.
    pub(crate) fn new() -> Result<Self, c_int> {
        let status = *REGISTERED.get_or_init(|| {
            // SAFETY: registers a plain async-signal-safe function of this DSO with no
            // prepare/parent handlers; glibc and bionic unregister on dlclose (and this DSO is
            // linked -z nodelete).
            unsafe { gralloc_sys::pthread_atfork(None, None, Some(in_child)) }
        });
        if status != 0 {
            return Err(status);
        }
        Ok(Self {
            // Relaxed: see `in_child`.
            generation: FORKS.load(Ordering::Relaxed),
            pid: std::process::id(),
        })
    }

    /// True if the calling process is the same fork generation that created this object.
    #[inline]
    pub(crate) fn is_current(self) -> bool {
        // Relaxed: see `in_child`.
        FORKS.load(Ordering::Relaxed) == self.generation
    }

    /// PID of the process that created this object, for diagnostics.
    pub(crate) const fn creator_pid(self) -> u32 {
        self.pid
    }
}

#[cfg(test)]
mod tests {
    use super::ProcessBound;

    #[test]
    fn current_process_is_bound() {
        let bound = ProcessBound::new().expect("atfork registration");
        assert!(bound.is_current());
        assert_eq!(bound.creator_pid(), std::process::id());
    }

    #[test]
    #[cfg_attr(miri, ignore = "fork(2) is unsupported under Miri")]
    fn inherited_object_is_not_current_in_forked_child() {
        unsafe extern "C" {
            fn fork() -> i32;
            fn waitpid(pid: i32, status: *mut i32, flags: i32) -> i32;
            fn _exit(status: i32) -> !;
        }
        let bound = ProcessBound::new().expect("atfork registration");
        assert!(bound.is_current());
        // SAFETY: the child only reads an atomic and exits via async-signal-safe _exit.
        let pid = unsafe { fork() };
        assert!(pid >= 0);
        if pid == 0 {
            let code = i32::from(bound.is_current());
            // SAFETY: async-signal-safe exit in forked child.
            unsafe { _exit(code) };
        }
        let mut status = -1;
        loop {
            // SAFETY: `status` is a valid mutable local for waitpid.
            let got = unsafe { waitpid(pid, &raw mut status, 0) };
            if got == pid {
                break;
            }
        }
        assert_eq!(status, 0);
        assert!(bound.is_current());
    }
}
