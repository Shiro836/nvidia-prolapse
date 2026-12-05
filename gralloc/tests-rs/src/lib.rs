// SPDX-License-Identifier: MIT
//! Shared helpers for the `libgbm_mesa_wrapper.so` and minigbm gralloc test harnesses.
//!
//! Pure pixel-pattern, scene-evaluation and DRM modifier logic lives in [`patterns`] with
//! `#![forbid(unsafe_code)]` so Miri can check it directly. The FFI modules wrap `gbm_ops`,
//! system Vulkan (`libvulkan.so.1`), host EGL/GLES3 (`libEGL.so.1`/`libGLESv2.so.2`), and Linux
//! sysfs/procfs helpers.

pub mod gbm;
#[cfg(not(target_os = "android"))]
pub mod gl_verify;
pub mod patterns;
pub mod sys_info;
pub mod vk_verify;
