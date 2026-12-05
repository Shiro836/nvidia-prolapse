// SPDX-License-Identifier: MIT
//! Shared Vulkan probe and test harness support library.
//!
//! Owns driver identity checking ([`identity`]), pure formatting/SPIR-V/alignment helpers
//! ([`io_util`]), dynamic-library loading ([`dl`]), OS/fd/clock/sysfs helpers ([`sys`]), and
//! Vulkan entry-point/handle/device utilities ([`vk`]). Reused by the independent Vulkan probes
//! and the HAL and gralloc host/Android test harnesses.
//!
//! Stateless except for process-scoped environment/dlopen calls in [`sys`] and [`dl`]; callers
//! running on the host GPU invoke these single-threaded or synchronise their own device queues.

pub mod dl;
pub mod identity;
pub mod io_util;
pub mod sys;
pub mod vk;

pub use vk_test_sys;
