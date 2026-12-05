// SPDX-License-Identifier: MIT
//! Codec2 component policy: profile/level tables, parameter sizing, color-space mapping,
//! and fatal error status classification.
//!
//! Numeric constants mirror AOSP `frameworks/av` (`media/codec2/core/include/{C2,C2Config}.h`)
//! and `system/core` (`libsystem/include/system/graphics-base-v1.{0,1}.h`), pinned at compile
//! time by `static_assert`s in the C++ Codec2 shim. Stateless; usable from any thread.

use crate::caps::{Codec, CodecCaps};
use crate::decoder::FatalErrorKind;

/// Minimum input buffer size advertised to Codec2 (`2 MiB`).
pub const MIN_INPUT_BUFFER_SIZE: u32 = 2 * 1024 * 1024;

/// `BufferUsage::VIDEO_DECODER` (`1 << 22`, Android `hardware/graphics/common`).
pub const GRALLOC_USAGE_VIDEO_DECODER: u64 = 1u64 << 22;

/// Copy-out `sync_file` wait timeout in milliseconds.
pub const COPY_FENCE_TIMEOUT_MS: i32 = 2000;

/// Store component rank (ahead of software decoders at `0x200`).
pub const COMPONENT_RANK: u32 = 0x10;

/// Android `c2_status_t` values (`frameworks/av/media/codec2/core/include/C2.h`, POSIX errnos).
pub mod c2_status {
    /// Operation completed successfully (`C2_OK`).
    pub const OK: i32 = 0;
    /// Operation not permitted in the current state (`C2_BAD_STATE = EPERM`).
    pub const BAD_STATE: i32 = 1;
    /// Object not found (`C2_NOT_FOUND = ENOENT`).
    pub const NOT_FOUND: i32 = 2;
    /// Argument uses invalid index (`C2_BAD_INDEX = ENXIO`).
    pub const BAD_INDEX: i32 = 6;
    /// Operation would block (`C2_BLOCKING = EWOULDBLOCK`).
    pub const BLOCKING: i32 = 11;
    /// Not enough memory (`C2_NO_MEMORY = ENOMEM`).
    pub const NO_MEMORY: i32 = 12;
    /// Unexpected fatal error (`C2_CORRUPTED = EFAULT`).
    pub const CORRUPTED: i32 = 14;
    /// Argument has invalid value (`C2_BAD_VALUE = EINVAL`).
    pub const BAD_VALUE: i32 = 22;
    /// Operation is not implemented (`C2_OMITTED = ENOSYS`).
    pub const OMITTED: i32 = 38;
    /// Operation timed out (`C2_TIMED_OUT = ETIMEDOUT`).
    pub const TIMED_OUT: i32 = 110;
}

/// Android HAL pixel formats (`system/core/libsystem/include/system/graphics-base-v1.{0,1}.h`).
pub mod hal_pixel_format {
    /// `HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED`.
    pub const IMPLEMENTATION_DEFINED: u32 = 34;
    /// `HAL_PIXEL_FORMAT_YCBCR_420_888`.
    pub const YCBCR_420_888: u32 = 35;
    /// `HAL_PIXEL_FORMAT_YCBCR_P010`.
    pub const YCBCR_P010: u32 = 54;
    /// `HAL_PIXEL_FORMAT_YV12` (`0x32315659`).
    pub const YV12: u32 = 842_094_169;
}

/// `C2Config::profile_t` values (`frameworks/av/media/codec2/core/include/C2Config.h`).
pub mod c2_profile {
    const AVC_BASE: u32 = 0x5000;
    const HEVC_BASE: u32 = 0x6000;
    const VP9_BASE: u32 = 0x7000;
    const AV1_BASE: u32 = 0x9000;

    /// `C2Config::PROFILE_AVC_BASELINE`.
    pub const AVC_BASELINE: u32 = AVC_BASE;
    /// `C2Config::PROFILE_AVC_CONSTRAINED_BASELINE`.
    pub const AVC_CONSTRAINED_BASELINE: u32 = AVC_BASE + 1;
    /// `C2Config::PROFILE_AVC_MAIN`.
    pub const AVC_MAIN: u32 = AVC_BASE + 2;
    /// `C2Config::PROFILE_AVC_HIGH`.
    pub const AVC_HIGH: u32 = AVC_BASE + 4;
    /// `C2Config::PROFILE_AVC_PROGRESSIVE_HIGH`.
    pub const AVC_PROGRESSIVE_HIGH: u32 = AVC_BASE + 5;
    /// `C2Config::PROFILE_AVC_CONSTRAINED_HIGH`.
    pub const AVC_CONSTRAINED_HIGH: u32 = AVC_BASE + 6;

    /// `C2Config::PROFILE_HEVC_MAIN`.
    pub const HEVC_MAIN: u32 = HEVC_BASE;
    /// `C2Config::PROFILE_HEVC_MAIN_10`.
    pub const HEVC_MAIN_10: u32 = HEVC_BASE + 1;
    /// `C2Config::PROFILE_HEVC_MAIN_STILL`.
    pub const HEVC_MAIN_STILL: u32 = HEVC_BASE + 2;

    /// `C2Config::PROFILE_VP9_0`.
    pub const VP9_0: u32 = VP9_BASE;
    /// `C2Config::PROFILE_VP9_2`.
    pub const VP9_2: u32 = VP9_BASE + 2;
    /// `C2Config::PROFILE_VP9_3`.
    pub const VP9_3: u32 = VP9_BASE + 3;

    /// `C2Config::PROFILE_AV1_0`.
    pub const AV1_0: u32 = AV1_BASE;
}

/// `C2Config::level_t` values (`frameworks/av/media/codec2/core/include/C2Config.h`).
pub mod c2_level {
    const AVC_BASE: u32 = 0x5000;
    const HEVC_BASE: u32 = 0x6000;
    const VP9_BASE: u32 = 0x7000;
    const AV1_BASE: u32 = 0x9000;

    /// `LEVEL_AVC_1` through `LEVEL_AVC_4_2`.
    pub const AVC_BASE_LEVELS: [u32; 14] = [
        AVC_BASE,
        AVC_BASE + 1,
        AVC_BASE + 2,
        AVC_BASE + 3,
        AVC_BASE + 4,
        AVC_BASE + 5,
        AVC_BASE + 6,
        AVC_BASE + 7,
        AVC_BASE + 8,
        AVC_BASE + 9,
        AVC_BASE + 10,
        AVC_BASE + 11,
        AVC_BASE + 12,
        AVC_BASE + 13,
    ];
    /// `LEVEL_AVC_5` through `LEVEL_AVC_5_2`.
    pub const AVC_5_LEVELS: [u32; 3] = [AVC_BASE + 14, AVC_BASE + 15, AVC_BASE + 16];
    /// `LEVEL_AVC_6` through `LEVEL_AVC_6_2`.
    pub const AVC_6_LEVELS: [u32; 3] = [AVC_BASE + 17, AVC_BASE + 18, AVC_BASE + 19];

    /// `LEVEL_HEVC_MAIN_1..4_1` and `LEVEL_HEVC_HIGH_4..4_1`.
    pub const HEVC_BASE_LEVELS: [u32; 9] = [
        HEVC_BASE,
        HEVC_BASE + 1,
        HEVC_BASE + 2,
        HEVC_BASE + 3,
        HEVC_BASE + 4,
        HEVC_BASE + 5,
        HEVC_BASE + 6,
        HEVC_BASE + 0x100,
        HEVC_BASE + 0x101,
    ];
    /// `LEVEL_HEVC_MAIN_5..5_2` and `LEVEL_HEVC_HIGH_5..5_2`.
    pub const HEVC_5_LEVELS: [u32; 6] = [
        HEVC_BASE + 7,
        HEVC_BASE + 8,
        HEVC_BASE + 9,
        HEVC_BASE + 0x102,
        HEVC_BASE + 0x103,
        HEVC_BASE + 0x104,
    ];
    /// `LEVEL_HEVC_MAIN_6..6_2` and `LEVEL_HEVC_HIGH_6..6_2`.
    pub const HEVC_6_LEVELS: [u32; 6] = [
        HEVC_BASE + 10,
        HEVC_BASE + 11,
        HEVC_BASE + 12,
        HEVC_BASE + 0x105,
        HEVC_BASE + 0x106,
        HEVC_BASE + 0x107,
    ];

    /// `LEVEL_VP9_1` through `LEVEL_VP9_4_1`.
    pub const VP9_BASE_LEVELS: [u32; 8] = [
        VP9_BASE,
        VP9_BASE + 1,
        VP9_BASE + 2,
        VP9_BASE + 3,
        VP9_BASE + 4,
        VP9_BASE + 5,
        VP9_BASE + 6,
        VP9_BASE + 7,
    ];
    /// `LEVEL_VP9_5` through `LEVEL_VP9_5_2`.
    pub const VP9_5_LEVELS: [u32; 3] = [VP9_BASE + 8, VP9_BASE + 9, VP9_BASE + 10];
    /// `LEVEL_VP9_6` through `LEVEL_VP9_6_2`.
    pub const VP9_6_LEVELS: [u32; 3] = [VP9_BASE + 11, VP9_BASE + 12, VP9_BASE + 13];

    /// `LEVEL_AV1_2` through `LEVEL_AV1_4_3`.
    pub const AV1_BASE_LEVELS: [u32; 12] = [
        AV1_BASE,
        AV1_BASE + 1,
        AV1_BASE + 2,
        AV1_BASE + 3,
        AV1_BASE + 4,
        AV1_BASE + 5,
        AV1_BASE + 6,
        AV1_BASE + 7,
        AV1_BASE + 8,
        AV1_BASE + 9,
        AV1_BASE + 10,
        AV1_BASE + 11,
    ];
    /// `LEVEL_AV1_5` through `LEVEL_AV1_5_3`.
    pub const AV1_5_LEVELS: [u32; 4] = [AV1_BASE + 12, AV1_BASE + 13, AV1_BASE + 14, AV1_BASE + 15];
    /// `LEVEL_AV1_6` through `LEVEL_AV1_6_3`.
    pub const AV1_6_LEVELS: [u32; 4] = [AV1_BASE + 16, AV1_BASE + 17, AV1_BASE + 18, AV1_BASE + 19];
}

/// `C2Color` enum values (`frameworks/av/media/codec2/core/include/C2Config.h`).
pub mod c2_color {
    /// `C2Color::RANGE_UNSPECIFIED`.
    pub const RANGE_UNSPECIFIED: u32 = 0;
    /// `C2Color::RANGE_FULL`.
    pub const RANGE_FULL: u32 = 1;
    /// `C2Color::RANGE_LIMITED`.
    pub const RANGE_LIMITED: u32 = 2;
    /// `C2Color::RANGE_OTHER`.
    pub const RANGE_OTHER: u32 = 0xff;

    /// `C2Color::PRIMARIES_UNSPECIFIED`.
    pub const PRIMARIES_UNSPECIFIED: u32 = 0;
    /// `C2Color::PRIMARIES_BT709`.
    pub const PRIMARIES_BT709: u32 = 1;
    /// `C2Color::PRIMARIES_BT470_M`.
    pub const PRIMARIES_BT470_M: u32 = 2;
    /// `C2Color::PRIMARIES_BT601_625`.
    pub const PRIMARIES_BT601_625: u32 = 3;
    /// `C2Color::PRIMARIES_BT601_525`.
    pub const PRIMARIES_BT601_525: u32 = 4;
    /// `C2Color::PRIMARIES_BT2020`.
    pub const PRIMARIES_BT2020: u32 = 6;
    /// `C2Color::PRIMARIES_OTHER`.
    pub const PRIMARIES_OTHER: u32 = 0xff;

    /// `C2Color::TRANSFER_UNSPECIFIED`.
    pub const TRANSFER_UNSPECIFIED: u32 = 0;
    /// `C2Color::TRANSFER_LINEAR`.
    pub const TRANSFER_LINEAR: u32 = 1;
    /// `C2Color::TRANSFER_SRGB`.
    pub const TRANSFER_SRGB: u32 = 2;
    /// `C2Color::TRANSFER_170M`.
    pub const TRANSFER_170M: u32 = 3;
    /// `C2Color::TRANSFER_ST2084`.
    pub const TRANSFER_ST2084: u32 = 6;
    /// `C2Color::TRANSFER_HLG`.
    pub const TRANSFER_HLG: u32 = 7;
    /// `C2Color::TRANSFER_OTHER`.
    pub const TRANSFER_OTHER: u32 = 0xff;

    /// `C2Color::MATRIX_UNSPECIFIED`.
    pub const MATRIX_UNSPECIFIED: u32 = 0;
    /// `C2Color::MATRIX_BT709`.
    pub const MATRIX_BT709: u32 = 1;
    /// `C2Color::MATRIX_BT601`.
    pub const MATRIX_BT601: u32 = 3;
    /// `C2Color::MATRIX_BT2020`.
    pub const MATRIX_BT2020: u32 = 5;
    /// `C2Color::MATRIX_BT2020_CONSTANT`.
    pub const MATRIX_BT2020_CONSTANT: u32 = 6;
    /// `C2Color::MATRIX_OTHER`.
    pub const MATRIX_OTHER: u32 = 0xff;
}

/// Supported profiles, levels, and defaults advertised by a Codec2 component interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileLevelTable {
    /// Supported `C2Config::profile_t` values.
    pub profiles: Vec<u32>,
    /// Supported `C2Config::level_t` values.
    pub levels: Vec<u32>,
    /// Default `C2Config::profile_t`.
    pub default_profile: u32,
    /// Default `C2Config::level_t` (highest supported level).
    pub default_level: u32,
}

/// Compute supported profiles and size-implied level ceilings for `codec` and `caps`.
pub fn profiles_and_levels(codec: Codec, caps: &CodecCaps) -> ProfileLevelTable {
    // MaxLumaPs / MaxPicSize ceilings per spec: 4K = 8,912,896, 8K = 35,651,584;
    // H.264 MaxFS: 5.x = 36,864 MBs (4096x2304), 6.x = 139,264 MBs.
    const SAMPLES_4K: u64 = 8_912_896;
    const SAMPLES_8K: u64 = 35_651_584;
    const AVC_5_SAMPLES: u64 = 36_864 * 256;
    const AVC_6_SAMPLES: u64 = 139_264 * 256;

    let (profiles, levels, default_profile, default_level) = match codec {
        Codec::Vp9 => {
            let mut profiles = vec![c2_profile::VP9_0];
            if caps.supports_10bit() {
                profiles.push(c2_profile::VP9_2);
            }
            let mut levels = c2_level::VP9_BASE_LEVELS.to_vec();
            let mut default_level = c2_level::VP9_BASE_LEVELS[c2_level::VP9_BASE_LEVELS.len() - 1];
            if caps.fits_samples(SAMPLES_4K) {
                levels.extend_from_slice(&c2_level::VP9_5_LEVELS);
                default_level = c2_level::VP9_5_LEVELS[c2_level::VP9_5_LEVELS.len() - 1];
            }
            if caps.fits_samples(SAMPLES_8K) {
                levels.extend_from_slice(&c2_level::VP9_6_LEVELS);
                default_level = c2_level::VP9_6_LEVELS[c2_level::VP9_6_LEVELS.len() - 1];
            }
            (profiles, levels, c2_profile::VP9_0, default_level)
        }
        Codec::Av1 => {
            let profiles = vec![c2_profile::AV1_0];
            let mut levels = c2_level::AV1_BASE_LEVELS.to_vec();
            let mut default_level = c2_level::AV1_BASE_LEVELS[c2_level::AV1_BASE_LEVELS.len() - 1];
            if caps.fits_samples(SAMPLES_4K) {
                levels.extend_from_slice(&c2_level::AV1_5_LEVELS);
                default_level = c2_level::AV1_5_LEVELS[c2_level::AV1_5_LEVELS.len() - 1];
            }
            if caps.fits_samples(SAMPLES_8K) {
                levels.extend_from_slice(&c2_level::AV1_6_LEVELS);
                default_level = c2_level::AV1_6_LEVELS[c2_level::AV1_6_LEVELS.len() - 1];
            }
            (profiles, levels, c2_profile::AV1_0, default_level)
        }
        Codec::Hevc => {
            let mut profiles = vec![c2_profile::HEVC_MAIN, c2_profile::HEVC_MAIN_STILL];
            if caps.supports_10bit() {
                profiles.push(c2_profile::HEVC_MAIN_10);
            }
            let mut levels = c2_level::HEVC_BASE_LEVELS.to_vec();
            let mut default_level =
                c2_level::HEVC_BASE_LEVELS[c2_level::HEVC_BASE_LEVELS.len() - 1];
            if caps.fits_samples(SAMPLES_4K) {
                levels.extend_from_slice(&c2_level::HEVC_5_LEVELS);
                default_level = c2_level::HEVC_5_LEVELS[c2_level::HEVC_5_LEVELS.len() - 1];
            }
            if caps.fits_samples(SAMPLES_8K) {
                levels.extend_from_slice(&c2_level::HEVC_6_LEVELS);
                default_level = c2_level::HEVC_6_LEVELS[c2_level::HEVC_6_LEVELS.len() - 1];
            }
            (profiles, levels, c2_profile::HEVC_MAIN, default_level)
        }
        Codec::H264 => {
            let profiles = vec![
                c2_profile::AVC_CONSTRAINED_BASELINE,
                c2_profile::AVC_BASELINE,
                c2_profile::AVC_MAIN,
                c2_profile::AVC_CONSTRAINED_HIGH,
                c2_profile::AVC_PROGRESSIVE_HIGH,
                c2_profile::AVC_HIGH,
            ];
            let mut levels = c2_level::AVC_BASE_LEVELS.to_vec();
            let mut default_level = c2_level::AVC_BASE_LEVELS[c2_level::AVC_BASE_LEVELS.len() - 1];
            if caps.fits_samples(AVC_5_SAMPLES) {
                levels.extend_from_slice(&c2_level::AVC_5_LEVELS);
                default_level = c2_level::AVC_5_LEVELS[c2_level::AVC_5_LEVELS.len() - 1];
            }
            if caps.fits_samples(AVC_6_SAMPLES) {
                levels.extend_from_slice(&c2_level::AVC_6_LEVELS);
                default_level = c2_level::AVC_6_LEVELS[c2_level::AVC_6_LEVELS.len() - 1];
            }
            (profiles, levels, c2_profile::AVC_HIGH, default_level)
        }
    };
    ProfileLevelTable {
        profiles,
        levels,
        default_profile,
        default_level,
    }
}

/// Output delay (`C2PortActualDelayTuning`) advertised for `codec`: 16 for reordering codecs
/// (H.264/HEVC DPB), 2 for VP9/AV1 (one hidden frame).
pub const fn actual_output_delay(codec: Codec) -> u32 {
    if codec.reorders() { 16 } else { 2 }
}

/// Supported HAL pixel formats for `caps`: `YCBCR_420_888`, optional `YCBCR_P010`, and
/// `IMPLEMENTATION_DEFINED`.
pub fn pixel_formats(caps: &CodecCaps) -> Vec<u32> {
    let mut formats = Vec::with_capacity(3);
    formats.push(hal_pixel_format::YCBCR_420_888);
    if caps.supports_10bit() {
        formats.push(hal_pixel_format::YCBCR_P010);
    }
    formats.push(hal_pixel_format::IMPLEMENTATION_DEFINED);
    formats
}

/// Compute `C2StreamMaxBufferSizeInfo::input` from configured max picture dimensions
/// (compression ratio >= 2 per AOSP `C2SoftVpxDec`, clamped to [`MIN_INPUT_BUFFER_SIZE`]).
pub fn max_input_buffer_size(max_width: u32, max_height: u32) -> u32 {
    let tiles_w = u64::from(max_width).saturating_add(63) / 64;
    let tiles_h = u64::from(max_height).saturating_add(63) / 64;
    let bytes = tiles_w.saturating_mul(tiles_h).saturating_mul(3072);
    let clamped = bytes.max(u64::from(MIN_INPUT_BUFFER_SIZE));
    u32::try_from(clamped).unwrap_or(u32::MAX)
}

/// Expected luma bit depth hinted by configured profile and output pixel format.
pub const fn bit_depth_hint(profile: u32, pixel_format: u32) -> u32 {
    match profile {
        c2_profile::VP9_2 | c2_profile::VP9_3 | c2_profile::HEVC_MAIN_10 => 10,
        _ => {
            if pixel_format == hal_pixel_format::YCBCR_P010 {
                10
            } else {
                8
            }
        }
    }
}

/// Initial session max dimensions from configured max and picture sizes (minimum 16x16).
pub const fn decoder_initial_max_size(
    max_width: u32,
    max_height: u32,
    size_width: u32,
    size_height: u32,
) -> (u32, u32) {
    let w = if max_width > size_width {
        max_width
    } else {
        size_width
    };
    let h = if max_height > size_height {
        max_height
    } else {
        size_height
    };
    (if w > 16 { w } else { 16 }, if h > 16 { h } else { 16 })
}

/// Codec2 color aspects (`C2Color::{range,primaries,transfer,matrix}_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorAspects {
    /// `C2Color::range_t`.
    pub range: u32,
    /// `C2Color::primaries_t`.
    pub primaries: u32,
    /// `C2Color::transfer_t`.
    pub transfer: u32,
    /// `C2Color::matrix_t`.
    pub matrix: u32,
}

/// Map ISO/IEC 23091-2 code points reported by `NvVideoPicture` into `C2Color` values.
pub const fn map_color_aspects(
    full_range: bool,
    primaries: u32,
    transfer: u32,
    matrix: u32,
) -> ColorAspects {
    let range = if full_range {
        c2_color::RANGE_FULL
    } else {
        c2_color::RANGE_LIMITED
    };
    let primaries = match primaries {
        1 => c2_color::PRIMARIES_BT709,
        4 => c2_color::PRIMARIES_BT470_M,
        5 => c2_color::PRIMARIES_BT601_625,
        6 | 7 => c2_color::PRIMARIES_BT601_525,
        9 => c2_color::PRIMARIES_BT2020,
        _ => c2_color::PRIMARIES_UNSPECIFIED,
    };
    let transfer = match transfer {
        1 | 6 | 14 | 15 => c2_color::TRANSFER_170M,
        8 => c2_color::TRANSFER_LINEAR,
        13 => c2_color::TRANSFER_SRGB,
        16 => c2_color::TRANSFER_ST2084,
        18 => c2_color::TRANSFER_HLG,
        _ => c2_color::TRANSFER_UNSPECIFIED,
    };
    let matrix = match matrix {
        1 => c2_color::MATRIX_BT709,
        5 | 6 => c2_color::MATRIX_BT601,
        9 => c2_color::MATRIX_BT2020,
        10 => c2_color::MATRIX_BT2020_CONSTANT,
        _ => c2_color::MATRIX_UNSPECIFIED,
    };
    ColorAspects {
        range,
        primaries,
        transfer,
        matrix,
    }
}

/// Clamp user-supplied default color aspects into `*_OTHER` ceilings.
pub const fn clamp_color_aspects(aspects: ColorAspects) -> ColorAspects {
    ColorAspects {
        range: if aspects.range > c2_color::RANGE_OTHER {
            c2_color::RANGE_OTHER
        } else {
            aspects.range
        },
        primaries: if aspects.primaries > c2_color::PRIMARIES_OTHER {
            c2_color::PRIMARIES_OTHER
        } else {
            aspects.primaries
        },
        transfer: if aspects.transfer > c2_color::TRANSFER_OTHER {
            c2_color::TRANSFER_OTHER
        } else {
            aspects.transfer
        },
        matrix: if aspects.matrix > c2_color::MATRIX_OTHER {
            c2_color::MATRIX_OTHER
        } else {
            aspects.matrix
        },
    }
}

/// Map a component fatal error kind to `c2_status_t` for `Listener::onError_nb`.
pub const fn c2_status_for_fatal_error(kind: FatalErrorKind) -> i32 {
    match kind {
        FatalErrorKind::NoMemory => c2_status::NO_MEMORY,
        FatalErrorKind::DeviceLost
        | FatalErrorKind::Unsupported
        | FatalErrorKind::Invalid
        | FatalErrorKind::PoolFailed
        | FatalErrorKind::FormatMismatch
        | FatalErrorKind::FenceTimeout
        | FatalErrorKind::Other => c2_status::CORRUPTED,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::RawCodecCaps;

    fn caps_4k_10bit() -> CodecCaps {
        CodecCaps::validate(
            Codec::Hevc,
            RawCodecCaps {
                supported: true,
                min_width: 16,
                min_height: 16,
                max_width: 4096,
                max_height: 2304,
                bit_depth_mask: (1 << 8) | (1 << 10),
                chroma_420_only: true,
                max_level: 0,
            },
        )
        .unwrap()
    }

    fn caps_8k_8bit() -> CodecCaps {
        CodecCaps::validate(
            Codec::H264,
            RawCodecCaps {
                supported: true,
                min_width: 48,
                min_height: 64,
                max_width: 8192,
                max_height: 8192,
                bit_depth_mask: 1 << 8,
                chroma_420_only: true,
                max_level: 0,
            },
        )
        .unwrap()
    }

    #[test]
    fn profile_level_tables_scale_with_caps() {
        let hevc = profiles_and_levels(Codec::Hevc, &caps_4k_10bit());
        assert_eq!(
            hevc.profiles,
            vec![
                c2_profile::HEVC_MAIN,
                c2_profile::HEVC_MAIN_STILL,
                c2_profile::HEVC_MAIN_10
            ]
        );
        assert_eq!(hevc.default_profile, c2_profile::HEVC_MAIN);
        assert_eq!(hevc.default_level, c2_level::HEVC_5_LEVELS[5]);

        let avc = profiles_and_levels(Codec::H264, &caps_8k_8bit());
        assert_eq!(avc.profiles.len(), 6);
        assert_eq!(avc.default_profile, c2_profile::AVC_HIGH);
        assert_eq!(avc.default_level, c2_level::AVC_6_LEVELS[2]);

        let vp9_8bit = profiles_and_levels(Codec::Vp9, &caps_8k_8bit());
        assert_eq!(vp9_8bit.profiles, vec![c2_profile::VP9_0]);
        assert_eq!(vp9_8bit.default_level, c2_level::VP9_6_LEVELS[2]);
    }

    #[test]
    fn sizing_and_bit_depth_helpers() {
        assert_eq!(max_input_buffer_size(320, 240), MIN_INPUT_BUFFER_SIZE);
        assert_eq!(max_input_buffer_size(3840, 2160), 60 * 34 * 3072);
        assert_eq!(
            bit_depth_hint(c2_profile::VP9_2, hal_pixel_format::YCBCR_420_888),
            10
        );
        assert_eq!(
            bit_depth_hint(c2_profile::HEVC_MAIN_10, hal_pixel_format::YCBCR_420_888),
            10
        );
        assert_eq!(
            bit_depth_hint(c2_profile::AV1_0, hal_pixel_format::YCBCR_P010),
            10
        );
        assert_eq!(
            bit_depth_hint(c2_profile::AV1_0, hal_pixel_format::YCBCR_420_888),
            8
        );
        assert_eq!(decoder_initial_max_size(0, 0, 8, 8), (16, 16));
        assert_eq!(decoder_initial_max_size(1920, 1080, 320, 240), (1920, 1080));
        assert_eq!(actual_output_delay(Codec::H264), 16);
        assert_eq!(actual_output_delay(Codec::Av1), 2);
    }

    #[test]
    fn color_mapping_and_clamping() {
        let bt2020_pq = map_color_aspects(true, 9, 16, 9);
        assert_eq!(
            bt2020_pq,
            ColorAspects {
                range: c2_color::RANGE_FULL,
                primaries: c2_color::PRIMARIES_BT2020,
                transfer: c2_color::TRANSFER_ST2084,
                matrix: c2_color::MATRIX_BT2020,
            }
        );
        let unknown = map_color_aspects(false, 99, 99, 99);
        assert_eq!(
            unknown,
            ColorAspects {
                range: c2_color::RANGE_LIMITED,
                primaries: c2_color::PRIMARIES_UNSPECIFIED,
                transfer: c2_color::TRANSFER_UNSPECIFIED,
                matrix: c2_color::MATRIX_UNSPECIFIED,
            }
        );
        assert_eq!(
            clamp_color_aspects(ColorAspects {
                range: 300,
                primaries: 300,
                transfer: 300,
                matrix: 300,
            }),
            ColorAspects {
                range: c2_color::RANGE_OTHER,
                primaries: c2_color::PRIMARIES_OTHER,
                transfer: c2_color::TRANSFER_OTHER,
                matrix: c2_color::MATRIX_OTHER,
            }
        );
    }

    #[test]
    fn fatal_error_status_preserves_no_memory() {
        assert_eq!(
            c2_status_for_fatal_error(FatalErrorKind::NoMemory),
            c2_status::NO_MEMORY
        );
        for kind in [
            FatalErrorKind::DeviceLost,
            FatalErrorKind::Unsupported,
            FatalErrorKind::Invalid,
            FatalErrorKind::PoolFailed,
            FatalErrorKind::FormatMismatch,
            FatalErrorKind::FenceTimeout,
            FatalErrorKind::Other,
        ] {
            assert_eq!(c2_status_for_fatal_error(kind), c2_status::CORRUPTED);
        }
    }
}
