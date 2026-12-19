// SPDX-License-Identifier: MIT
//! Pre-compiled Vulkan 1.1 SPIR-V shader word tables embedded at build time by `framegen/build.rs`.
//!
//! Public so host tools (`nvpresent-daemon`) can share the compiled BSD-3-Clause SGSR 1 shader
//! without duplicating compilation.

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
