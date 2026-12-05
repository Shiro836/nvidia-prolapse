// SPDX-License-Identifier: MIT
//! Vulkan memory type selection policy for buffer allocations, dma-buf imports, and staging buffers.
//!
//! Stateless pure functions; callable from any thread.

use gralloc_sys::{
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
};
use nv_rm_core::conv::usize_from_u32;
use thiserror::Error;

/// Failure to find a Vulkan memory type matching placement requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum MemoryError {
    /// `GBM_ALLOC_FLAG_CPU_READ_OFTEN` requires cached coherent host memory; uncached placement is refused.
    #[error(
        "memoryTypeBits 0x{type_bits:x} has no HOST_VISIBLE|HOST_COHERENT|HOST_CACHED type for a buffer the CPU reads often; refusing an uncached placement"
    )]
    NoCachedHostType {
        /// Allowed `VkMemoryRequirements::memoryTypeBits`.
        type_bits: u32,
    },
    /// No memory type satisfied the allocation's linear or device-local requirement.
    #[error(
        "memoryTypeBits 0x{type_bits:x} has no {need} type",
        need = if *.linear { "HOST_VISIBLE|HOST_COHERENT or DEVICE_LOCAL" } else { "DEVICE_LOCAL" }
    )]
    NoAllocType {
        /// Allowed `VkMemoryRequirements::memoryTypeBits`.
        type_bits: u32,
        /// Whether the allocation was LINEAR.
        linear: bool,
    },
    /// No non-`DEVICE_LOCAL`, `HOST_VISIBLE|HOST_CACHED` system memory type for tiled staging.
    #[error(
        "staging memoryTypeBits 0x{type_bits:x} has no HOST_VISIBLE|HOST_CACHED system memory type; not substituting an uncached one"
    )]
    NoStagingType {
        /// Allowed `VkMemoryRequirements::memoryTypeBits`.
        type_bits: u32,
    },
}

/// Selected memory type index for a gralloc allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySelection {
    /// Selected index into `VkPhysicalDeviceMemoryProperties::memoryTypes`.
    pub index: u32,
    /// True when a LINEAR allocation fell back to `DEVICE_LOCAL` because no host-coherent type matched.
    pub fell_back_to_device_local: bool,
}

/// Selected memory type index for a block-linear CPU staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingMemorySelection {
    /// Selected index into `VkPhysicalDeviceMemoryProperties::memoryTypes`.
    pub index: u32,
    /// True when the selected type is `HOST_COHERENT` (no explicit flush/invalidate needed).
    pub coherent: bool,
}

/// Find the first index `< types.len().min(32)` whose bit is set in `type_bits` and whose
/// property flags satisfy `required` (and have none of `forbidden`).
fn find_memory_type(
    type_flags: &[u32],
    type_bits: u32,
    required: u32,
    forbidden: u32,
) -> Option<u32> {
    let limit = type_flags.len().min(32);
    for (idx, &flags) in type_flags.iter().take(limit).enumerate() {
        let Ok(idx_u32) = u32::try_from(idx) else {
            break;
        };
        let bit = 1u32.checked_shl(idx_u32)?;
        if (type_bits & bit) != 0 && (flags & required) == required && (flags & forbidden) == 0 {
            return Some(idx_u32);
        }
    }
    None
}

/// Select the memory type for a buffer allocation.
///
/// - Block-linear (`!linear`): first `DEVICE_LOCAL` type.
/// - LINEAR with `cpu_read_often`: `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` only;
///   never degrades to uncached or BAR memory.
/// - Other LINEAR: first `HOST_VISIBLE | HOST_COHERENT` type, else `DEVICE_LOCAL`.
///
/// # Errors
/// Returns [`MemoryError::NoCachedHostType`] when `cpu_read_often` finds no cached coherent type,
/// or [`MemoryError::NoAllocType`] when no suitable memory type exists.
pub fn select_alloc_memory_type(
    type_flags: &[u32],
    type_bits: u32,
    linear: bool,
    cpu_read_often: bool,
) -> Result<MemorySelection, MemoryError> {
    if linear && cpu_read_often {
        let want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        return find_memory_type(type_flags, type_bits, want, 0)
            .map(|index| MemorySelection {
                index,
                fell_back_to_device_local: false,
            })
            .ok_or(MemoryError::NoCachedHostType { type_bits });
    }

    if linear {
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if let Some(index) = find_memory_type(type_flags, type_bits, host, 0) {
            return Ok(MemorySelection {
                index,
                fell_back_to_device_local: false,
            });
        }
        return find_memory_type(
            type_flags,
            type_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
        )
        .map(|index| MemorySelection {
            index,
            fell_back_to_device_local: true,
        })
        .ok_or(MemoryError::NoAllocType {
            type_bits,
            linear: true,
        });
    }

    find_memory_type(
        type_flags,
        type_bits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        0,
    )
    .map(|index| MemorySelection {
        index,
        fell_back_to_device_local: false,
    })
    .ok_or(MemoryError::NoAllocType {
        type_bits,
        linear: false,
    })
}

/// Select the first memory type allowed by both the imported `VkImage` and `vkGetMemoryFdPropertiesKHR`.
pub fn select_import_memory_type(
    memory_type_count: u32,
    image_type_bits: u32,
    fd_type_bits: u32,
) -> Option<u32> {
    let common = image_type_bits & fd_type_bits;
    let limit = usize_from_u32(memory_type_count).min(32);
    for idx in 0..limit {
        let idx_u32 = u32::try_from(idx).ok()?;
        let bit = 1u32.checked_shl(idx_u32)?;
        if (common & bit) != 0 {
            return Some(idx_u32);
        }
    }
    None
}

/// Select a system-memory `HOST_VISIBLE | HOST_CACHED` (non-`DEVICE_LOCAL`) type for a
/// block-linear staging buffer, preferring `HOST_COHERENT`.
///
/// # Errors
/// Returns [`MemoryError::NoStagingType`] when no non-`DEVICE_LOCAL` cached host type matches.
pub fn select_staging_memory_type(
    type_flags: &[u32],
    type_bits: u32,
) -> Result<StagingMemorySelection, MemoryError> {
    let cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    let coherent = cached | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let forbid = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if let Some(index) = find_memory_type(type_flags, type_bits, coherent, forbid) {
        return Ok(StagingMemorySelection {
            index,
            coherent: true,
        });
    }
    if let Some(index) = find_memory_type(type_flags, type_bits, cached, forbid) {
        return Ok(StagingMemorySelection {
            index,
            coherent: false,
        });
    }
    Err(MemoryError::NoStagingType { type_bits })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEV: u32 = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const HV_HC: u32 = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const HV_CACHED: u32 = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const HV_HC_CACHED: u32 = HV_HC | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const BAR: u32 = DEV | HV_HC;

    #[test]
    fn alloc_memory_type_rules() {
        let types = [DEV, HV_HC, HV_HC_CACHED, BAR];
        // Block-linear picks DEVICE_LOCAL.
        assert_eq!(
            select_alloc_memory_type(&types, 0b1111, false, false),
            Ok(MemorySelection {
                index: 0,
                fell_back_to_device_local: false
            })
        );
        // Linear without cpu_read_often picks first HOST_VISIBLE|HOST_COHERENT.
        assert_eq!(
            select_alloc_memory_type(&types, 0b1111, true, false),
            Ok(MemorySelection {
                index: 1,
                fell_back_to_device_local: false
            })
        );
        // Linear with cpu_read_often requires HOST_CACHED.
        assert_eq!(
            select_alloc_memory_type(&types, 0b1111, true, true),
            Ok(MemorySelection {
                index: 2,
                fell_back_to_device_local: false
            })
        );
        // Linear with cpu_read_often refuses fallback when only uncached/BAR exist.
        assert_eq!(
            select_alloc_memory_type(&types, 0b1011, true, true),
            Err(MemoryError::NoCachedHostType { type_bits: 0b1011 })
        );
        // Plain linear falls back to DEVICE_LOCAL if no host-coherent type matches.
        assert_eq!(
            select_alloc_memory_type(&types, 0b0001, true, false),
            Ok(MemorySelection {
                index: 0,
                fell_back_to_device_local: true
            })
        );
    }

    #[test]
    fn staging_memory_type_rejects_device_local_and_prefers_coherent() {
        let types = [
            DEV,
            BAR | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            HV_CACHED,
            HV_HC_CACHED,
        ];
        assert_eq!(
            select_staging_memory_type(&types, 0b1111),
            Ok(StagingMemorySelection {
                index: 3,
                coherent: true
            })
        );
        assert_eq!(
            select_staging_memory_type(&types, 0b0111),
            Ok(StagingMemorySelection {
                index: 2,
                coherent: false
            })
        );
        // DEVICE_LOCAL + HOST_CACHED (index 1) is rejected.
        assert_eq!(
            select_staging_memory_type(&types, 0b0011),
            Err(MemoryError::NoStagingType { type_bits: 0b0011 })
        );
    }

    #[test]
    fn import_memory_type_picks_first_common_bit() {
        assert_eq!(select_import_memory_type(8, 0b1010, 0b1100), Some(3));
        assert_eq!(select_import_memory_type(3, 0b1000, 0b1000), None);
        assert_eq!(select_import_memory_type(8, 0b0011, 0b1100), None);
    }
}
