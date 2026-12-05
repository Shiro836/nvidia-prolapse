// SPDX-License-Identifier: MIT
//! Output graphic-block fetch parameters and `cros_gralloc_handle` layout validation.
//!
//! Computes the HAL pixel format, aligned block dimensions, and `NvVideoTarget` plane layout
//! for both Surface (`BUFFERQUEUE`: NV12/P010) and CPU/ByteBuffer (`GRALLOC`: Android YV12
//! 3-plane layout per Waydroid `0019-C2Gralloc-Drop-lockYCbCr-use.patch` and AOSP
//! `C2SoftAvcDec.cpp`). Stateless; usable from any thread.

use crate::decoder::{Target, VideoFormat};
use crate::policy::hal_pixel_format;
use thiserror::Error;

/// `cros_gralloc_handle::magic` (`minigbm/cros_gralloc/cros_gralloc_helpers.h:35`).
pub const CROS_GRALLOC_MAGIC: u32 = 0xABCD_DCBA;

/// Parameters passed to `C2BlockPool::fetchGraphicBlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockFetchParams {
    /// Aligned block width in pixels.
    pub block_width: u32,
    /// Even-aligned block height in pixels.
    pub block_height: u32,
    /// Android `HAL_PIXEL_FORMAT_*` value.
    pub hal_format: u32,
    /// Whether `C2MemoryUsage::CPU_READ` must be requested.
    pub cpu_read: bool,
    /// Whether the fetched block is Android YV12 written as `NV_VIDEO_FORMAT_YUV420P`.
    pub is_yv12: bool,
}

/// Fields extracted from a `cros_gralloc_handle` at the C++ boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrallocHandleInfo {
    /// `cros_gralloc_handle::magic`.
    pub magic: u32,
    /// `native_handle_t::numFds`.
    pub num_fds: u32,
    /// `cros_gralloc_handle::num_planes`.
    pub num_planes: u32,
    /// Buffer width in pixels.
    pub width: u32,
    /// Buffer height in pixels.
    pub height: u32,
    /// Plane 0 and plane 1 dma-buf fds (plane 1 ignored when `num_fds < 2`).
    pub fds: [i32; 2],
    /// Plane 0 and plane 1 byte strides.
    pub strides: [u32; 2],
    /// Plane 0 and plane 1 byte offsets.
    pub offsets: [u32; 2],
    /// DRM format modifier.
    pub format_modifier: u64,
    /// Total allocated byte size of the carrier buffer.
    pub total_size: u64,
}

/// Errors produced when computing block dimensions or validating a gralloc handle.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BufferError {
    /// Dimension alignment overflowed `u32` or byte offset calculation overflowed `u64`.
    #[error("output block geometry overflow for {width}x{height}")]
    GeometryOverflow {
        /// Requested or reported width.
        width: u32,
        /// Requested or reported height.
        height: u32,
    },
    /// Handle magic, fd count, or plane count does not match minigbm's expected layout.
    #[error(
        "output block is not a {kind} minigbm buffer (magic 0x{magic:x}, planes {planes}): \
         the decoder needs minigbm gbm_mesa with nvidia-prolapse/gralloc"
    )]
    NotMinigbmBuffer {
        /// `"YV12"` or `"2-plane"`.
        kind: &'static str,
        /// Observed handle magic.
        magic: u32,
        /// Observed plane count.
        planes: u32,
    },
    /// YV12 block stride or total allocation size disagrees with Android's YV12 layout.
    #[error(
        "YV12 output block {width}x{height}: stride {stride}, {total_size} bytes; \
         the Android YV12 layout needs stride {expected_stride} and {expected_bytes} bytes"
    )]
    InvalidYv12Layout {
        /// Buffer width.
        width: u32,
        /// Buffer height.
        height: u32,
        /// Observed Y plane stride.
        stride: u32,
        /// Observed total byte size.
        total_size: u64,
        /// Required Y plane stride.
        expected_stride: u32,
        /// Required minimum byte size.
        expected_bytes: u64,
    },
}

/// Round `value` up to a multiple of `align` (which must be non-zero), returning `None` on overflow.
pub const fn align_up(value: u32, align: u32) -> Option<u32> {
    if align == 0 {
        return None;
    }
    let Some(sum) = value.checked_add(align - 1) else {
        return None;
    };
    Some((sum / align) * align)
}

/// Compute `fetchGraphicBlock` arguments for a decoded picture.
///
/// # Errors
/// Returns [`BufferError::GeometryOverflow`] if aligning `width` or `height` overflows `u32`.
pub fn fetch_block_params(
    width: u32,
    height: u32,
    format: VideoFormat,
    is_cpu_client: bool,
) -> Result<BlockFetchParams, BufferError> {
    let is_yv12 = is_cpu_client && format == VideoFormat::Nv12;
    let hal_format = match format {
        VideoFormat::P010 => hal_pixel_format::YCBCR_P010,
        VideoFormat::Nv12 if is_yv12 => hal_pixel_format::YV12,
        VideoFormat::Nv12 | VideoFormat::Yuv420p => hal_pixel_format::YCBCR_420_888,
    };
    let block_width = if is_yv12 {
        align_up(width, 128)
    } else {
        align_up(width, 2)
    }
    .ok_or(BufferError::GeometryOverflow { width, height })?;
    let block_height =
        align_up(height, 2).ok_or(BufferError::GeometryOverflow { width, height })?;
    Ok(BlockFetchParams {
        block_width,
        block_height,
        hal_format,
        cpu_read: is_cpu_client,
        is_yv12,
    })
}

/// Validate a minigbm `cros_gralloc_handle` and build the `NvVideoTarget` plane layout.
///
/// # Errors
/// Returns [`BufferError`] when the handle magic, fd/plane count, or YV12 stride/size disagrees
/// with the expected minigbm layout or overflows byte-offset arithmetic.
pub fn validate_gralloc_target(
    handle: &GrallocHandleInfo,
    format: VideoFormat,
    is_yv12: bool,
) -> Result<Target, BufferError> {
    if handle.magic != CROS_GRALLOC_MAGIC
        || handle.num_fds < 1
        || (!is_yv12 && handle.num_planes < 2)
    {
        return Err(BufferError::NotMinigbmBuffer {
            kind: if is_yv12 { "YV12" } else { "2-plane" },
            magic: handle.magic,
            planes: handle.num_planes,
        });
    }

    if is_yv12 {
        // Android YV12: Y, then Cr, then Cb, both chroma planes at ALIGN(ys / 2, 16).
        let ys = align_up(handle.width, 16).ok_or(BufferError::GeometryOverflow {
            width: handle.width,
            height: handle.height,
        })?;
        let cs = align_up(ys / 2, 16).ok_or(BufferError::GeometryOverflow {
            width: handle.width,
            height: handle.height,
        })?;
        let chroma_rows = u64::from(handle.height / 2);
        let cr = u64::from(ys).checked_mul(u64::from(handle.height)).ok_or(
            BufferError::GeometryOverflow {
                width: handle.width,
                height: handle.height,
            },
        )?;
        let chroma_plane_bytes =
            u64::from(cs)
                .checked_mul(chroma_rows)
                .ok_or(BufferError::GeometryOverflow {
                    width: handle.width,
                    height: handle.height,
                })?;
        let cb = cr
            .checked_add(chroma_plane_bytes)
            .ok_or(BufferError::GeometryOverflow {
                width: handle.width,
                height: handle.height,
            })?;
        let end = cb
            .checked_add(chroma_plane_bytes)
            .ok_or(BufferError::GeometryOverflow {
                width: handle.width,
                height: handle.height,
            })?;
        if handle.strides[0] != ys || end > handle.total_size {
            return Err(BufferError::InvalidYv12Layout {
                width: handle.width,
                height: handle.height,
                stride: handle.strides[0],
                total_size: handle.total_size,
                expected_stride: ys,
                expected_bytes: end,
            });
        }
        Ok(Target {
            dmabuf_fd: [handle.fds[0], handle.fds[0]],
            offset: [0, cb],
            pitch: [ys, cs],
            modifier: 0,
            format: VideoFormat::Yuv420p.as_raw(),
            width: handle.width,
            height: handle.height,
            acquire_fence_fd: -1,
            cr_dmabuf_fd: handle.fds[0],
            cr_pitch: cs,
            cr_offset: cr,
        })
    } else {
        let plane1_fd = if handle.num_planes > 1 && handle.num_fds > 1 {
            handle.fds[1]
        } else {
            handle.fds[0]
        };
        Ok(Target {
            dmabuf_fd: [handle.fds[0], plane1_fd],
            offset: [u64::from(handle.offsets[0]), u64::from(handle.offsets[1])],
            pitch: [handle.strides[0], handle.strides[1]],
            modifier: handle.format_modifier,
            format: format.as_raw(),
            width: handle.width,
            height: handle.height,
            acquire_fence_fd: -1,
            cr_dmabuf_fd: -1,
            cr_pitch: 0,
            cr_offset: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_params_for_surface_and_cpu_clients() {
        let surface_nv12 = fetch_block_params(641, 361, VideoFormat::Nv12, false).unwrap();
        assert_eq!(surface_nv12.block_width, 642);
        assert_eq!(surface_nv12.block_height, 362);
        assert_eq!(surface_nv12.hal_format, hal_pixel_format::YCBCR_420_888);
        assert!(!surface_nv12.cpu_read);
        assert!(!surface_nv12.is_yv12);

        let cpu_nv12 = fetch_block_params(320, 180, VideoFormat::Nv12, true).unwrap();
        assert_eq!(cpu_nv12.block_width, 384);
        assert_eq!(cpu_nv12.block_height, 180);
        assert_eq!(cpu_nv12.hal_format, hal_pixel_format::YV12);
        assert!(cpu_nv12.cpu_read);
        assert!(cpu_nv12.is_yv12);

        let cpu_p010 = fetch_block_params(320, 180, VideoFormat::P010, true).unwrap();
        assert_eq!(cpu_p010.block_width, 320);
        assert_eq!(cpu_p010.hal_format, hal_pixel_format::YCBCR_P010);
        assert!(cpu_p010.cpu_read);
        assert!(!cpu_p010.is_yv12);
    }

    #[test]
    fn validate_yv12_and_nv12_handles() {
        let yv12_handle = GrallocHandleInfo {
            magic: CROS_GRALLOC_MAGIC,
            num_fds: 1,
            num_planes: 1,
            width: 384,
            height: 180,
            fds: [7, -1],
            strides: [384, 0],
            offsets: [0, 0],
            format_modifier: 0,
            total_size: 384 * 180 + 192 * 90 * 2,
        };
        let target = validate_gralloc_target(&yv12_handle, VideoFormat::Nv12, true).unwrap();
        assert_eq!(target.format, VideoFormat::Yuv420p.as_raw());
        assert_eq!(target.dmabuf_fd, [7, 7]);
        assert_eq!(target.cr_dmabuf_fd, 7);
        assert_eq!(target.cr_offset, 384 * 180);
        assert_eq!(target.offset[1], 384 * 180 + 192 * 90);
        assert_eq!(target.pitch, [384, 192]);
        assert_eq!(target.cr_pitch, 192);

        let mut bad_size = yv12_handle;
        bad_size.total_size -= 1;
        assert!(matches!(
            validate_gralloc_target(&bad_size, VideoFormat::Nv12, true),
            Err(BufferError::InvalidYv12Layout { .. })
        ));

        let nv12_handle = GrallocHandleInfo {
            magic: CROS_GRALLOC_MAGIC,
            num_fds: 2,
            num_planes: 2,
            width: 640,
            height: 360,
            fds: [9, 10],
            strides: [768, 768],
            offsets: [0, 768 * 360],
            format_modifier: 0x0300_0000_0000_0010,
            total_size: 1 << 20,
        };
        let target = validate_gralloc_target(&nv12_handle, VideoFormat::Nv12, false).unwrap();
        assert_eq!(target.dmabuf_fd, [9, 10]);
        assert_eq!(target.modifier, 0x0300_0000_0000_0010);
        assert_eq!(target.format, VideoFormat::Nv12.as_raw());

        let mut bad_magic = nv12_handle;
        bad_magic.magic = 0x1234;
        assert!(matches!(
            validate_gralloc_target(&bad_magic, VideoFormat::Nv12, false),
            Err(BufferError::NotMinigbmBuffer { .. })
        ));
    }
}
