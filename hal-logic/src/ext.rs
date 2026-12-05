// SPDX-License-Identifier: MIT
//! Instance and device extension filtering, prerequisite lists, intercept dispatch policy, and
//! NVIDIA driver-branch workaround detection.
//!
//! Pure policy tables and predicates; no state, usable from any thread.

use hal_sys::{
    HAL_SYS_VK_API_VERSION_1_2, VK_DRIVER_ID_NVIDIA_PROPRIETARY, VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
    VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR, VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR,
    VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR, VkQueueGlobalPriorityKHR,
};

use crate::registry;

/// Instance extensions that need a host surface or display replaced by Android's Vulkan loader.
pub const HIDDEN_INSTANCE_EXTS: &[&str] = &[
    "VK_KHR_surface",
    "VK_KHR_xcb_surface",
    "VK_KHR_xlib_surface",
    "VK_KHR_wayland_surface",
    "VK_KHR_display",
    "VK_KHR_get_display_properties2",
    "VK_EXT_direct_mode_display",
    "VK_EXT_display_surface_counter",
    "VK_KHR_get_surface_capabilities2",
    "VK_EXT_surface_maintenance1",
    "VK_KHR_surface_maintenance1",
    "VK_EXT_swapchain_colorspace",
    "VK_KHR_surface_protected_capabilities",
    "VK_EXT_headless_surface",
    "VK_NV_display_stereo",
];

/// Instance extensions added on Vulkan 1.0 instances so devices can enable ANB/AHB prerequisites.
pub const LEGACY_INSTANCE_EXTS: &[&str] = &[
    "VK_KHR_get_physical_device_properties2",
    "VK_KHR_external_memory_capabilities",
    "VK_KHR_external_semaphore_capabilities",
    "VK_KHR_external_fence_capabilities",
];

/// Device extensions requiring an ICD-owned surface, swapchain, or display.
pub const HIDDEN_DEVICE_EXTS_WSI: &[&str] = &[
    "VK_KHR_swapchain",
    "VK_KHR_display_swapchain",
    "VK_EXT_display_control",
    "VK_KHR_swapchain_mutable_format",
    "VK_EXT_swapchain_maintenance1",
    "VK_KHR_swapchain_maintenance1",
    "VK_KHR_present_id",
    "VK_KHR_present_id2",
    "VK_KHR_present_wait",
    "VK_KHR_present_wait2",
    "VK_KHR_present_mode_fifo_latest_ready",
    "VK_EXT_present_mode_fifo_latest_ready",
    "VK_EXT_present_timing",
    "VK_NV_present_metering",
    "VK_NV_internal_nvpresent",
    "VK_GOOGLE_display_timing",
    "VK_KHR_incremental_present",
    "VK_KHR_shared_presentable_image",
    "VK_EXT_hdr_metadata",
    "VK_EXT_full_screen_exclusive",
    "VK_NV_acquire_winrt_display",
    "VK_NV_low_latency2",
];

/// Device extensions whose `vkCreateDevice` requires a host library absent from the guest closure
/// (`libnvidia-rtcore` for ray tracing, `libcuda.so.1` for CUDA/optical flow).
pub const HIDDEN_DEVICE_EXTS_MISSING_LIB: &[&str] = &[
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    "VK_KHR_ray_tracing_pipeline",
    "VK_NV_ray_tracing",
    "VK_NV_cuda_kernel_launch",
    "VK_NVX_binary_import",
    "VK_NV_optical_flow",
];

/// Device extensions whose HIGH/REALTIME queue priorities the proprietary ICD refuses to
/// unprivileged Android app processes with `VK_ERROR_NOT_PERMITTED`.
pub const HIDDEN_DEVICE_EXTS_PRIORITY: &[&str] = &[
    "VK_EXT_global_priority",
    "VK_KHR_global_priority",
    "VK_EXT_global_priority_query",
];

/// ICD device extensions required to implement `VK_ANDROID_native_buffer`.
pub const ANB_REQUIRED_EXTS: &[&str] = &[
    "VK_KHR_external_memory_fd",
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_image_drm_format_modifier",
    "VK_KHR_external_semaphore_fd",
    "VK_KHR_external_fence_fd",
    "VK_EXT_queue_family_foreign",
    "VK_KHR_image_format_list",
];

/// ICD device extensions enabled to implement `VK_ANDROID_external_memory_android_hardware_buffer`.
pub const AHB_REQUIRED_EXTS: &[&str] = &[
    "VK_KHR_external_memory_fd",
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_image_drm_format_modifier",
    "VK_EXT_queue_family_foreign",
    "VK_KHR_image_format_list",
];

/// ICD device extensions that must be supported (queried, not necessarily enabled) for AHB.
pub const AHB_SUPPORTED_EXTS: &[&str] = &["VK_KHR_format_feature_flags2"];

/// Additional device extensions required on Vulkan 1.0 devices (promoted to core in 1.1).
pub const REQUIRED_EXTS_1_0: &[&str] = &[
    "VK_KHR_external_memory",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_fence",
    "VK_KHR_bind_memory2",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_maintenance1",
    "VK_KHR_sampler_ycbcr_conversion",
];

/// Remedy text for `HIDDEN_DEVICE_EXTS_MISSING_LIB`.
pub const MISSING_LIB_REMEDY: &str = "ship libnvidia-rtcore.so.<driver version> (+ its libgcc_s front) for the \
    ray-tracing extensions and libcuda.so.1 for the CUDA ones in the guest closure \
    (/vendor_extra/lib64), then drop them from HIDDEN_DEVICE_EXTS_MISSING_LIB";

/// Remedy text for `HIDDEN_DEVICE_EXTS_PRIORITY`.
pub const PRIORITY_REMEDY: &str = "run the process with the privilege NVIDIA requires for high queue priority \
    (root/CAP_SYS_NICE) and drop the group (HIDDEN_DEVICE_EXTS_PRIORITY)";

/// Whether an instance extension must be hidden from Android applications.
pub fn is_instance_ext_hidden(name: &str) -> bool {
    if HIDDEN_INSTANCE_EXTS.contains(&name) {
        return true;
    }
    // VK_EXT_acquire_xlib_display, VK_EXT_acquire_drm_display, ...
    name.starts_with("VK_EXT_acquire_") && name.ends_with("_display")
}

/// Whether a device extension is in the missing-library hidden group.
pub fn is_device_ext_missing_lib(name: &str) -> bool {
    HIDDEN_DEVICE_EXTS_MISSING_LIB.contains(&name)
}

/// Whether a device extension is in the unprivileged-priority hidden group.
pub fn is_device_ext_priority(name: &str) -> bool {
    HIDDEN_DEVICE_EXTS_PRIORITY.contains(&name)
}

/// Whether a device extension is hidden by any HAL policy (WSI, missing library, priority, or
/// untranslated `VkImage` commands).
pub fn is_device_ext_hidden(name: &str) -> bool {
    HIDDEN_DEVICE_EXTS_WSI.contains(&name)
        || is_device_ext_missing_lib(name)
        || is_device_ext_priority(name)
        || registry::image_ext_hidden(name)
}

/// Whether a device extension advertised by the ICD is exposed by this HAL.
pub fn is_device_ext_exposed(name: &str) -> bool {
    !is_device_ext_hidden(name) && registry::device_ext_known(name)
}

/// Return the first name from `required` absent from `present`.
pub fn first_missing_ext<'a>(present: &[&str], required: &[&'a str]) -> Option<&'a str> {
    required
        .iter()
        .copied()
        .find(|&req| !present.contains(&req))
}

/// Return the first ICD extension required for `VK_ANDROID_native_buffer` that is absent.
pub fn anb_missing_ext(icd_exts: &[&str], legacy_1_0: bool) -> Option<&'static str> {
    if let Some(miss) = first_missing_ext(icd_exts, ANB_REQUIRED_EXTS) {
        return Some(miss);
    }
    if legacy_1_0 {
        return first_missing_ext(icd_exts, REQUIRED_EXTS_1_0);
    }
    None
}

/// Return the first ICD extension required for AHB that is absent.
pub fn ahb_missing_ext(icd_exts: &[&str], legacy_1_0: bool) -> Option<&'static str> {
    if let Some(miss) = first_missing_ext(icd_exts, AHB_REQUIRED_EXTS) {
        return Some(miss);
    }
    if let Some(miss) = first_missing_ext(icd_exts, AHB_SUPPORTED_EXTS) {
        return Some(miss);
    }
    if legacy_1_0 {
        return first_missing_ext(icd_exts, REQUIRED_EXTS_1_0);
    }
    None
}

/// Human-readable name for a `VkQueueGlobalPriorityKHR` value.
pub fn global_priority_name(priority: VkQueueGlobalPriorityKHR) -> &'static str {
    match priority {
        VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR => "LOW",
        VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR => "MEDIUM",
        VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR => "HIGH",
        VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR => "REALTIME",
        _ => "invalid",
    }
}

/// Per-device CPU-wait workaround flags for proprietary NVIDIA `SYNC_FD` import defects.
///
/// - Branches `< 565`: `vkWaitForFences` on a pending imported `SYNC_FD` dereferences NULL.
/// - Branch `== 580`: importing an already-signalled `SYNC_FD` into a binary semaphore leaks fds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AcquireWaitFlags {
    /// Wait on the native fence fd before importing into a `VkFence`.
    pub wait_fence: bool,
    /// Wait on the native fence fd before importing into a `VkSemaphore`.
    pub wait_semaphore: bool,
}

/// Determine `SYNC_FD` acquire wait workarounds from physical-device driver identity.
pub const fn acquire_wait_flags(
    vendor_id: u32,
    api_version: u32,
    driver_id: u32,
    driver_version: u32,
) -> AcquireWaitFlags {
    if vendor_id != 0x10de
        || api_version < HAL_SYS_VK_API_VERSION_1_2
        || driver_id != VK_DRIVER_ID_NVIDIA_PROPRIETARY
    {
        return AcquireWaitFlags {
            wait_fence: false,
            wait_semaphore: false,
        };
    }
    let branch = driver_version >> 22;
    AcquireWaitFlags {
        wait_fence: branch < 565,
        wait_semaphore: branch == 580,
    }
}

/// Intercept category controlling when `vkGetDeviceProcAddr` returns a HAL wrapper vs the ICD's
/// direct entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterceptKind {
    /// Instance-level command (never returned by `vkGetDeviceProcAddr`).
    Any,
    /// Device-level command intercepted on every device.
    Device,
    /// `VK_ANDROID_native_buffer` extension command (returned only when ANB is enabled).
    Anb,
    /// AHB semantics command (intercepted when AHB is enabled, ICD's own otherwise).
    Ahb,
    /// AHB extension's own command with no ICD counterpart (returned only when AHB is enabled).
    AhbOnly,
    /// Command that translates wrapper or emulated compressed images (intercepted when AHB, ANB,
    /// or compressed-format emulation is active).
    Wrap,
    /// Compute-state shadow command (intercepted only when compressed-format emulation is active).
    Astc,
}

/// Action `vkGetDeviceProcAddr` should take for an intercepted command on a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceProcAction {
    /// Return the HAL's intercept (if its `needs` ICD command exists, when applicable).
    UseHal,
    /// Forward directly to the ICD's `vkGetDeviceProcAddr`.
    ForwardIcd,
    /// Return `NULL` (extension disabled or instance-level command).
    ReturnNull,
}

/// Active feature flags of a logical device relevant to `vkGetDeviceProcAddr` dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceInterceptState {
    /// `VK_ANDROID_native_buffer` enabled on this device.
    pub anb_enabled: bool,
    /// `VK_ANDROID_external_memory_android_hardware_buffer` enabled on this device.
    pub ahb_enabled: bool,
    /// ASTC LDR or ETC2/EAC emulation active on this device.
    pub astc_emulating: bool,
}

/// Decide how `vkGetDeviceProcAddr` dispatches a command of `kind` for `state`.
pub const fn decide_device_proc(
    kind: InterceptKind,
    state: DeviceInterceptState,
) -> DeviceProcAction {
    match kind {
        InterceptKind::Any => DeviceProcAction::ReturnNull,
        InterceptKind::Device => DeviceProcAction::UseHal,
        InterceptKind::Anb => {
            if state.anb_enabled {
                DeviceProcAction::UseHal
            } else {
                DeviceProcAction::ReturnNull
            }
        }
        InterceptKind::AhbOnly => {
            if state.ahb_enabled {
                DeviceProcAction::UseHal
            } else {
                DeviceProcAction::ReturnNull
            }
        }
        InterceptKind::Ahb => {
            if state.ahb_enabled {
                DeviceProcAction::UseHal
            } else {
                DeviceProcAction::ForwardIcd
            }
        }
        InterceptKind::Wrap => {
            if state.ahb_enabled || state.anb_enabled || state.astc_emulating {
                DeviceProcAction::UseHal
            } else {
                DeviceProcAction::ForwardIcd
            }
        }
        InterceptKind::Astc => {
            if state.astc_emulating {
                DeviceProcAction::UseHal
            } else {
                DeviceProcAction::ForwardIcd
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hal_sys::VK_DRIVER_ID_MESA_NVK;

    #[test]
    fn instance_ext_filtering() {
        assert!(is_instance_ext_hidden("VK_KHR_surface"));
        assert!(is_instance_ext_hidden("VK_KHR_xcb_surface"));
        assert!(is_instance_ext_hidden("VK_EXT_acquire_drm_display"));
        assert!(!is_instance_ext_hidden(
            "VK_KHR_get_physical_device_properties2"
        ));
        assert!(!is_instance_ext_hidden("VK_EXT_debug_utils"));
    }

    #[test]
    fn device_ext_filtering_and_prereqs() {
        assert!(!is_device_ext_exposed("VK_KHR_swapchain"));
        assert!(!is_device_ext_exposed("VK_KHR_ray_query"));
        assert!(!is_device_ext_exposed("VK_EXT_global_priority"));
        assert!(!is_device_ext_exposed("VK_NV_totally_unknown_future_ext"));
        assert!(is_device_ext_exposed("VK_EXT_external_memory_dma_buf"));
        assert!(anb_missing_ext(ANB_REQUIRED_EXTS, false).is_none());
        assert_eq!(
            anb_missing_ext(ANB_REQUIRED_EXTS, true),
            Some("VK_KHR_external_memory")
        );
    }

    #[test]
    fn acquire_wait_flags_match_measured_branches() {
        let v14 = crate::handle::vk_make_api_version(0, 1, 4, 0);
        // 560.35.03 -> wait_fence
        assert_eq!(
            acquire_wait_flags(0x10de, v14, VK_DRIVER_ID_NVIDIA_PROPRIETARY, 560 << 22),
            AcquireWaitFlags {
                wait_fence: true,
                wait_semaphore: false
            }
        );
        // 580.178.04 -> wait_semaphore
        assert_eq!(
            acquire_wait_flags(0x10de, v14, VK_DRIVER_ID_NVIDIA_PROPRIETARY, 580 << 22),
            AcquireWaitFlags {
                wait_fence: false,
                wait_semaphore: true
            }
        );
        // 620.73.04 -> neither
        assert_eq!(
            acquire_wait_flags(0x10de, v14, VK_DRIVER_ID_NVIDIA_PROPRIETARY, 620 << 22),
            AcquireWaitFlags {
                wait_fence: false,
                wait_semaphore: false
            }
        );
        // NVK (same vendor 0x10de, different driverID) -> neither
        assert_eq!(
            acquire_wait_flags(0x10de, v14, VK_DRIVER_ID_MESA_NVK, 25 << 22),
            AcquireWaitFlags {
                wait_fence: false,
                wait_semaphore: false
            }
        );
    }

    #[test]
    fn device_proc_dispatch_matrix() {
        let plain = DeviceInterceptState {
            anb_enabled: false,
            ahb_enabled: false,
            astc_emulating: false,
        };
        assert_eq!(
            decide_device_proc(InterceptKind::Any, plain),
            DeviceProcAction::ReturnNull
        );
        assert_eq!(
            decide_device_proc(InterceptKind::Device, plain),
            DeviceProcAction::UseHal
        );
        assert_eq!(
            decide_device_proc(InterceptKind::Anb, plain),
            DeviceProcAction::ReturnNull
        );
        assert_eq!(
            decide_device_proc(InterceptKind::AhbOnly, plain),
            DeviceProcAction::ReturnNull
        );
        assert_eq!(
            decide_device_proc(InterceptKind::Wrap, plain),
            DeviceProcAction::ForwardIcd
        );
        assert_eq!(
            decide_device_proc(InterceptKind::Astc, plain),
            DeviceProcAction::ForwardIcd
        );

        let anb_only = DeviceInterceptState {
            anb_enabled: true,
            ahb_enabled: false,
            astc_emulating: false,
        };
        assert_eq!(
            decide_device_proc(InterceptKind::Wrap, anb_only),
            DeviceProcAction::UseHal
        );
        assert_eq!(
            decide_device_proc(InterceptKind::Ahb, anb_only),
            DeviceProcAction::ForwardIcd
        );
    }
}
