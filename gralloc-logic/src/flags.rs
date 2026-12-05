// SPDX-License-Identifier: MIT
//! Allocation placement flags and CPU lock access flags (`gbm_mesa_wrapper_{alloc,map}_flags.h`).
//!
//! Stateless pure functions; callable from any thread.

use gralloc_sys::{
    DMA_BUF_SYNC_READ, DMA_BUF_SYNC_WRITE, GBM_ALLOC_FLAG_CPU_READ_OFTEN, GBM_MAP_FLAG_READ,
    GBM_MAP_FLAG_WRITE,
};
use thiserror::Error;

/// Validated mask of known map access bits.
const KNOWN_MAP_FLAGS: u32 = GBM_MAP_FLAG_READ | GBM_MAP_FLAG_WRITE;

/// Invalid flag bits passed across the wrapper ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum FlagsError {
    /// Unknown bit(s) set in `gbm_alloc_flags_ops.alloc`.
    #[error("unknown allocation flags 0x{unknown_bits:x}")]
    UnknownAllocFlags {
        /// Bitmask of unrecognized flags.
        unknown_bits: u32,
    },
    /// `gbm_map_flags_ops.map` received zero or unrecognized bits.
    #[error("access flags 0x{raw:x} are not a non-empty subset of READ|WRITE")]
    InvalidMapFlags {
        /// Raw flag word passed by the caller.
        raw: u32,
    },
}

/// Validated placement hints from `gbm_alloc_flags_ops.alloc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AllocFlags {
    cpu_read_often: bool,
}

impl AllocFlags {
    /// Empty hint set (plain `gbm_ops.alloc`).
    pub const NONE: Self = Self {
        cpu_read_often: false,
    };

    /// Hint that the CPU reads a non-scanout LINEAR buffer often (requires cached memory).
    pub const fn cpu_read_often(self) -> bool {
        self.cpu_read_often
    }

    /// Raw bitmask representation for trace diagnostics.
    pub const fn raw(self) -> u32 {
        if self.cpu_read_often {
            GBM_ALLOC_FLAG_CPU_READ_OFTEN
        } else {
            0
        }
    }
}

impl TryFrom<u32> for AllocFlags {
    type Error = FlagsError;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        let unknown_bits = raw & !GBM_ALLOC_FLAG_CPU_READ_OFTEN;
        if unknown_bits != 0 {
            return Err(FlagsError::UnknownAllocFlags { unknown_bits });
        }
        Ok(Self {
            cpu_read_often: (raw & GBM_ALLOC_FLAG_CPU_READ_OFTEN) != 0,
        })
    }
}

/// Validated non-empty CPU access flag set for `map`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapFlags {
    read: bool,
    write: bool,
}

impl MapFlags {
    /// Read-only CPU lock.
    pub const READ: Self = Self {
        read: true,
        write: false,
    };
    /// Write-only CPU lock.
    pub const WRITE: Self = Self {
        read: false,
        write: true,
    };
    /// Read-write CPU lock (used by plain `gbm_ops.map/unmap` which carry no flags).
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
    };

    /// Whether the mapping allows CPU reads.
    pub const fn has_read(self) -> bool {
        self.read
    }

    /// Whether the mapping allows CPU writes.
    pub const fn has_write(self) -> bool {
        self.write
    }

    /// Combine a mapping's initial access flags with widened flags reported at `unmap`
    /// (nested locks may add `WRITE` while a `READ` mapping is held).
    #[must_use]
    pub const fn widen(self, extra: MapFlagsMask) -> Self {
        Self {
            read: self.read || extra.read,
            write: self.write || extra.write,
        }
    }

    /// Raw `GBM_MAP_FLAG_*` bitmask for diagnostics.
    pub const fn raw(self) -> u32 {
        (if self.read { GBM_MAP_FLAG_READ } else { 0 })
            | (if self.write { GBM_MAP_FLAG_WRITE } else { 0 })
    }

    /// `DMA_BUF_SYNC_READ` / `DMA_BUF_SYNC_WRITE` direction bits matching these flags.
    pub fn dma_buf_sync_dir(self) -> u64 {
        let mut dir: u64 = 0;
        if self.read {
            dir |= u64::from(DMA_BUF_SYNC_READ);
        }
        if self.write {
            dir |= u64::from(DMA_BUF_SYNC_WRITE);
        }
        dir
    }
}

impl TryFrom<u32> for MapFlags {
    type Error = FlagsError;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        if raw == 0 || (raw & !KNOWN_MAP_FLAGS) != 0 {
            return Err(FlagsError::InvalidMapFlags { raw });
        }
        Ok(Self {
            read: (raw & GBM_MAP_FLAG_READ) != 0,
            write: (raw & GBM_MAP_FLAG_WRITE) != 0,
        })
    }
}

/// Potentially empty subset of `GBM_MAP_FLAG_READ | GBM_MAP_FLAG_WRITE` passed to `unmap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapFlagsMask {
    read: bool,
    write: bool,
}

impl MapFlagsMask {
    /// Both `READ` and `WRITE` (plain `gbm_ops.unmap`).
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
    };

    /// Split raw `unmap` flags into the recognized mask and any unknown bits to log and ignore.
    pub const fn split_raw(raw: u32) -> (Self, u32) {
        let unknown = raw & !KNOWN_MAP_FLAGS;
        let known = raw & KNOWN_MAP_FLAGS;
        (
            Self {
                read: (known & GBM_MAP_FLAG_READ) != 0,
                write: (known & GBM_MAP_FLAG_WRITE) != 0,
            },
            unknown,
        )
    }
}

/// Whether unmapping a block-linear staging copy must copy back to the tiled `VkImage`.
///
/// Read-only locks drop CPU scribbles and preserve concurrent GPU writes; any lock that
/// requested `WRITE` at map or widened to `WRITE` before unmap copies back.
pub const fn should_write_back(map_flags: MapFlags, unmap_flags: MapFlagsMask) -> bool {
    map_flags.widen(unmap_flags).has_write()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_flags_validation() {
        assert_eq!(AllocFlags::try_from(0), Ok(AllocFlags::NONE));
        assert!(!AllocFlags::NONE.cpu_read_often());
        let cached = AllocFlags::try_from(GBM_ALLOC_FLAG_CPU_READ_OFTEN).unwrap();
        assert!(cached.cpu_read_often());
        assert_eq!(cached.raw(), GBM_ALLOC_FLAG_CPU_READ_OFTEN);
        assert_eq!(
            AllocFlags::try_from(0x6),
            Err(FlagsError::UnknownAllocFlags { unknown_bits: 0x6 })
        );
    }

    #[test]
    fn map_flags_validation_and_widening() {
        assert!(MapFlags::try_from(0).is_err());
        assert!(MapFlags::try_from(0x4).is_err());
        assert!(MapFlags::try_from(GBM_MAP_FLAG_READ | 0x8).is_err());

        let r = MapFlags::try_from(GBM_MAP_FLAG_READ).unwrap();
        let w = MapFlags::try_from(GBM_MAP_FLAG_WRITE).unwrap();
        let rw = MapFlags::try_from(GBM_MAP_FLAG_READ | GBM_MAP_FLAG_WRITE).unwrap();
        assert_eq!(r, MapFlags::READ);
        assert_eq!(w, MapFlags::WRITE);
        assert_eq!(rw, MapFlags::READ_WRITE);

        let (read_mask, unk) = MapFlagsMask::split_raw(GBM_MAP_FLAG_READ);
        assert_eq!(unk, 0);
        assert!(!should_write_back(r, read_mask));

        let (both_mask, unk2) =
            MapFlagsMask::split_raw(GBM_MAP_FLAG_READ | GBM_MAP_FLAG_WRITE | 0x4);
        assert_eq!(unk2, 0x4);
        assert!(should_write_back(r, both_mask));
        assert!(should_write_back(w, read_mask));
        assert_eq!(
            r.widen(both_mask).dma_buf_sync_dir(),
            u64::from(DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)
        );
        assert_eq!(r.dma_buf_sync_dir(), u64::from(DMA_BUF_SYNC_READ));
        assert_eq!(w.dma_buf_sync_dir(), u64::from(DMA_BUF_SYNC_WRITE));
    }
}
