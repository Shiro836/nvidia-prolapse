// SPDX-License-Identifier: MIT
//! NVIDIA physical device selection, driver version unpacking, and queue family selection.
//!
//! Stateless pure functions; callable from any thread.

use gralloc_sys::VK_QUEUE_GRAPHICS_BIT;
use nv_rm_core::conv::{high_u32, low_u32};
use thiserror::Error;

/// PCI vendor ID for NVIDIA GPUs.
pub const NVIDIA_VENDOR_ID: u32 = 0x10de;

/// Minimum Khronos Vulkan loader/ICD interface version required by this backend.
pub const ICD_INTERFACE_VERSION: u32 = 5;

/// Major/minor device number of a DRM character device (from `fstat().st_rdev`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrmRdev {
    /// Device major number.
    pub major: u32,
    /// Device minor number.
    pub minor: u32,
}

impl DrmRdev {
    /// Decode a Linux `dev_t` (glibc and bionic `<sys/sysmacros.h>` encoding) into major:minor.
    pub const fn from_linux_dev_t(raw: u64) -> Option<Self> {
        if raw == 0 {
            return None;
        }
        let major = (low_u32(raw >> 8) & 0x0fff) | (high_u32(raw) & !0x0fff);
        let minor = (low_u32(raw) & 0x00ff) | (low_u32(raw >> 12) & !0x00ff);
        Some(Self { major, minor })
    }
}

/// Summary of one Vulkan physical device for GPU selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuCandidate {
    /// Index into the enumerated physical-device slice.
    pub index: usize,
    /// PCI vendor ID (`VkPhysicalDeviceProperties::vendorID`).
    pub vendor_id: u32,
    /// PCI device ID (`VkPhysicalDeviceProperties::deviceID`).
    pub device_id: u32,
    /// Packed Vulkan `driverVersion`.
    pub driver_version: u32,
    /// Whether `VK_EXT_physical_device_drm` was queried.
    pub has_drm: bool,
    /// `VkPhysicalDeviceDrmPropertiesEXT::hasRender != 0`.
    pub has_render: bool,
    /// `VkPhysicalDeviceDrmPropertiesEXT::renderMajor`.
    pub render_major: i64,
    /// `VkPhysicalDeviceDrmPropertiesEXT::renderMinor`.
    pub render_minor: i64,
}

/// Selected NVIDIA physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSelection {
    /// Index into the enumerated physical-device slice.
    pub index: usize,
    /// True when matched by DRM render major:minor; false when chosen as the sole NVIDIA GPU.
    pub matched_rdev: bool,
}

/// Failure to select an NVIDIA Vulkan physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DeviceSelectError {
    /// None of the enumerated physical devices had vendor ID `0x10de`.
    #[error("no Vulkan physical device with vendorID 0x{vendor:04x} among {total}")]
    NoNvidiaGpu {
        /// Expected vendor ID (`0x10de`).
        vendor: u32,
        /// Total number of enumerated Vulkan physical devices.
        total: usize,
    },
    /// Multiple NVIDIA GPUs exist and minigbm's DRM fd matched none of them.
    #[error(
        "{nv_count} NVIDIA GPUs and the DRM fd minigbm opened ({major}:{minor}) is none of their render nodes. Remedy: set the property gralloc.gbm.device to the render node of the NVIDIA GPU to allocate on"
    )]
    AmbiguousMultiGpu {
        /// Number of NVIDIA GPUs enumerated.
        nv_count: usize,
        /// Major number of minigbm's DRM fd (or 0).
        major: u32,
        /// Minor number of minigbm's DRM fd (or 0).
        minor: u32,
    },
}

/// Select the NVIDIA physical device to allocate on, matching by vendor ID and (when several
/// NVIDIA GPUs exist) by DRM render major:minor device number — never by `/dev/dri` path.
///
/// # Errors
/// Returns [`DeviceSelectError::NoNvidiaGpu`] when no candidate has vendor ID `0x10de`, or
/// [`DeviceSelectError::AmbiguousMultiGpu`] when multiple NVIDIA GPUs exist and `rdev` matches none.
pub fn select_nvidia_gpu(
    candidates: &[GpuCandidate],
    rdev: Option<DrmRdev>,
) -> Result<GpuSelection, DeviceSelectError> {
    let mut nv_count: usize = 0;
    let mut sole_nv_index: Option<usize> = None;
    let mut rdev_match: Option<usize> = None;

    for cand in candidates {
        if cand.vendor_id != NVIDIA_VENDOR_ID {
            continue;
        }
        nv_count += 1;
        if sole_nv_index.is_none() {
            sole_nv_index = Some(cand.index);
        }
        if let Some(want) = rdev
            && cand.has_drm
            && cand.has_render
            && cand.render_major == i64::from(want.major)
            && cand.render_minor == i64::from(want.minor)
        {
            rdev_match = Some(cand.index);
        }
    }

    if nv_count == 0 {
        return Err(DeviceSelectError::NoNvidiaGpu {
            vendor: NVIDIA_VENDOR_ID,
            total: candidates.len(),
        });
    }
    if let Some(index) = rdev_match {
        return Ok(GpuSelection {
            index,
            matched_rdev: true,
        });
    }
    if nv_count == 1
        && let Some(index) = sole_nv_index
    {
        return Ok(GpuSelection {
            index,
            matched_rdev: false,
        });
    }

    let (major, minor) = rdev.map_or((0, 0), |d| (d.major, d.minor));
    Err(DeviceSelectError::AmbiguousMultiGpu {
        nv_count,
        major,
        minor,
    })
}

/// Unpack NVIDIA's Vulkan `driverVersion` encoding (`major:10 minor:8 patch:8 build:6`).
pub const fn unpack_nvidia_driver_version(raw: u32) -> (u32, u32, u32) {
    ((raw >> 22) & 0x3ff, (raw >> 14) & 0xff, (raw >> 6) & 0xff)
}

/// Pick the first queue family supporting `VK_QUEUE_GRAPHICS_BIT`.
pub fn select_graphics_queue_family(queue_flags: &[u32]) -> Option<u32> {
    for (idx, &flags) in queue_flags.iter().enumerate() {
        if (flags & VK_QUEUE_GRAPHICS_BIT) != 0 {
            return u32::try_from(idx).ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(index: usize, vendor_id: u32, minor: i64) -> GpuCandidate {
        GpuCandidate {
            index,
            vendor_id,
            device_id: 0x2b85,
            driver_version: (620 << 22) | (73 << 14) | (4 << 6),
            has_drm: true,
            has_render: true,
            render_major: 226,
            render_minor: minor,
        }
    }

    #[test]
    fn single_nvidia_gpu_chosen_even_if_rdev_differs() {
        let cands = [mk(0, 0x8086, 128), mk(1, NVIDIA_VENDOR_ID, 129)];
        let sel = select_nvidia_gpu(
            &cands,
            Some(DrmRdev {
                major: 226,
                minor: 128,
            }),
        )
        .unwrap();
        assert_eq!(
            sel,
            GpuSelection {
                index: 1,
                matched_rdev: false
            }
        );
    }

    #[test]
    fn multi_nvidia_gpu_matches_rdev_or_errors() {
        let cands = [mk(0, NVIDIA_VENDOR_ID, 128), mk(1, NVIDIA_VENDOR_ID, 129)];
        assert_eq!(
            select_nvidia_gpu(
                &cands,
                Some(DrmRdev {
                    major: 226,
                    minor: 129
                })
            ),
            Ok(GpuSelection {
                index: 1,
                matched_rdev: true
            })
        );
        assert_eq!(
            select_nvidia_gpu(
                &cands,
                Some(DrmRdev {
                    major: 226,
                    minor: 130
                })
            ),
            Err(DeviceSelectError::AmbiguousMultiGpu {
                nv_count: 2,
                major: 226,
                minor: 130
            })
        );
    }

    #[test]
    fn no_nvidia_gpu_fails() {
        let cands = [mk(0, 0x1002, 128)];
        assert_eq!(
            select_nvidia_gpu(&cands, None),
            Err(DeviceSelectError::NoNvidiaGpu {
                vendor: NVIDIA_VENDOR_ID,
                total: 1
            })
        );
    }

    #[test]
    fn unpack_driver_version_and_queue_family() {
        let packed = (620u32 << 22) | (73u32 << 14) | (4u32 << 6);
        assert_eq!(unpack_nvidia_driver_version(packed), (620, 73, 4));
        assert_eq!(select_graphics_queue_family(&[0, 0x2, 0x1]), Some(2));
        assert_eq!(select_graphics_queue_family(&[0, 0x2]), None);
    }
}
