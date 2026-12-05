// SPDX-License-Identifier: MIT
//! Pass/fail check tracker and `VkResult` logging helpers shared by HAL test harnesses.
//!
//! `#![forbid(unsafe_code)]`; no global state.
#![forbid(unsafe_code)]

use std::fmt;

use vk_probes::io_util::outln;
use vk_test_sys::{VK_SUCCESS, VkResult};

/// Accumulates `[PASS]` / `[FAIL]` assertions and logs `VkResult` calls.
#[derive(Debug, Default)]
pub struct Checks {
    failures: u32,
}

impl Checks {
    /// Create a fresh tracker with zero failures.
    pub const fn new() -> Self {
        Self { failures: 0 }
    }

    /// Record one boolean check and print `  [PASS]` or `  [FAIL]` with formatted context.
    pub fn check(&mut self, ok: bool, args: fmt::Arguments<'_>) {
        let tag = if ok { "PASS" } else { "FAIL" };
        outln(format_args!("  [{tag}] {args}"));
        if !ok {
            self.failures += 1;
        }
    }

    /// Number of failed checks recorded so far.
    pub const fn failures(&self) -> u32 {
        self.failures
    }

    /// Process exit status (`0` if all checks passed, `1` otherwise).
    pub const fn exit_code(&self) -> i32 {
        if self.failures == 0 { 0 } else { 1 }
    }
}

/// Print a formatted `VkResult` line matching the C HAL test format and return `r`.
pub fn vkr(what: &str, r: VkResult) -> VkResult {
    let bang = if r == VK_SUCCESS { "" } else { " (!)" };
    outln(format_args!("  {what:<72.72} -> {r}{bang}"));
    r
}

/// Exit with status 2 if `r != VK_SUCCESS`, printing `FATAL: <what> -> <r>`.
pub fn must(what: &str, r: VkResult) {
    if r != VK_SUCCESS {
        outln(format_args!("FATAL: {what} -> {r}"));
        std::process::exit(2);
    }
}

/// Print `FATAL: <msg>` to stdout and exit with status 2 (HAL setup error convention).
pub fn fatal(msg: impl fmt::Display) -> ! {
    outln(format_args!("FATAL: {msg}"));
    std::process::exit(2);
}

/// Print `VKR(call)` and exit with status 2 if non-zero.
pub fn must_vkr(what: &str, r: VkResult) {
    if vkr(what, r) != VK_SUCCESS {
        outln(format_args!("FATAL"));
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::Checks;

    #[test]
    fn tracks_failures_and_exit_code() {
        let mut c = Checks::new();
        assert_eq!(c.failures(), 0);
        assert_eq!(c.exit_code(), 0);
        c.check(true, format_args!("ok"));
        assert_eq!(c.failures(), 0);
        c.check(false, format_args!("bad"));
        assert_eq!(c.failures(), 1);
        assert_eq!(c.exit_code(), 1);
    }
}
