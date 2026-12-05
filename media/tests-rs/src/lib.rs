// SPDX-License-Identifier: MIT
//! Pure bitstream framing, output-layout geometry, FNV-1a frame hashing, expected-hash parsing,
//! and HDR static metadata decoding for `real_codec_test` and `c2_smoke`.
//!
//! Free of `unsafe` code so Miri checks every parser and packing routine directly.
#![forbid(unsafe_code)]

use nv_rm_core::conv::usize_from_u32;

/// Output buffer pixel layout selected by `REAL_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Linear `NV12` dma-buf (`pitch = align_up(w, 256)`).
    Nv12,
    /// Linear `P010` dma-buf (`pitch = align_up(w * 2, 256)`).
    P010,
    /// Android `YV12` planar layout (`Y`, `Cr`, `Cb` in one dma-buf).
    Yv12,
}

impl OutputMode {
    /// Parses `REAL_MODE` (`"nv12"`, `"p010"`, or `"yv12"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nv12" => Some(Self::Nv12),
            "p010" => Some(Self::P010),
            "yv12" => Some(Self::Yv12),
            _ => None,
        }
    }

    /// Lowercase name matching `REAL_MODE`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nv12 => "nv12",
            Self::P010 => "p010",
            Self::Yv12 => "yv12",
        }
    }

    /// Bit depth per luma/chroma component (`10` for `P010`, `8` otherwise).
    pub const fn bit_depth(self) -> u32 {
        match self {
            Self::P010 => 10,
            Self::Nv12 | Self::Yv12 => 8,
        }
    }

    /// Bytes per sample (`2` for `P010`, `1` otherwise).
    pub const fn sample_bytes(self) -> usize {
        match self {
            Self::P010 => 2,
            Self::Nv12 | Self::Yv12 => 1,
        }
    }
}

/// Rounds `v` up to a multiple of power-of-two `align`.
pub const fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

/// Computed dma-buf geometry for one [`OutputMode`] and `w x h` display size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolLayout {
    /// Output layout mode.
    pub mode: OutputMode,
    /// Display width in pixels.
    pub width: u32,
    /// Display height in pixels.
    pub height: u32,
    /// Allocated block width (`align_up(w, 128)` for `YV12`, `w` otherwise).
    pub block_w: u32,
    /// Allocated block height (rounded up to even).
    pub block_h: u32,
    /// Semi-planar row pitch (`NV12`/`P010`).
    pub pitch: u32,
    /// Luma row count (`NV12`/`P010`).
    pub luma_rows: u32,
    /// `YV12` luma stride.
    pub y_stride: u32,
    /// `YV12` chroma stride.
    pub c_stride: u32,
    /// `YV12` `Cr` plane byte offset.
    pub cr_off: u32,
    /// `YV12` `Cb` plane byte offset.
    pub cb_off: u32,
    /// Total unaligned buffer byte size.
    pub size: usize,
}

impl PoolLayout {
    /// Computes the dma-buf buffer layout matching `HeapPool` in `real_codec_test`.
    pub const fn new(mode: OutputMode, width: u32, height: u32) -> Self {
        let block_w = match mode {
            OutputMode::Yv12 => align_up(width, 128),
            OutputMode::Nv12 | OutputMode::P010 => width,
        };
        let block_h = (height + 1) & !1;
        match mode {
            OutputMode::P010 => {
                let pitch = align_up(width * 2, 256);
                let luma_rows = block_h;
                let size = usize_from_u32(pitch) * usize_from_u32(luma_rows)
                    + usize_from_u32(pitch) * usize_from_u32(block_h / 2);
                Self {
                    mode,
                    width,
                    height,
                    block_w,
                    block_h,
                    pitch,
                    luma_rows,
                    y_stride: 0,
                    c_stride: 0,
                    cr_off: 0,
                    cb_off: 0,
                    size,
                }
            }
            OutputMode::Yv12 => {
                let y_stride = align_up(block_w, 16);
                let c_stride = align_up(y_stride / 2, 16);
                let v_plane_off = y_stride * block_h;
                let u_plane_off = v_plane_off + c_stride * (block_h / 2);
                let size = usize_from_u32(u_plane_off)
                    + usize_from_u32(c_stride) * usize_from_u32(block_h / 2);
                Self {
                    mode,
                    width,
                    height,
                    block_w,
                    block_h,
                    pitch: 0,
                    luma_rows: 0,
                    y_stride,
                    c_stride,
                    cr_off: v_plane_off,
                    cb_off: u_plane_off,
                    size,
                }
            }
            OutputMode::Nv12 => {
                let pitch = align_up(width, 256);
                let luma_rows = block_h;
                let size = usize_from_u32(pitch) * usize_from_u32(luma_rows) * 3 / 2;
                Self {
                    mode,
                    width,
                    height,
                    block_w,
                    block_h,
                    pitch,
                    luma_rows,
                    y_stride: 0,
                    c_stride: 0,
                    cr_off: 0,
                    cb_off: 0,
                    size,
                }
            }
        }
    }

    /// Tightly-packed display-frame byte size (`w * h * 3 / 2 * sample_bytes`).
    pub const fn ref_frame_bytes(self) -> usize {
        usize_from_u32(self.width) * usize_from_u32(self.height) * 3 / 2 * self.mode.sample_bytes()
    }

    /// Packs a strided mapped buffer `src` into tightly-packed `NV12`/`P010` bytes in `dst`.
    pub fn pack_display_frame(self, src: &[u8], dst: &mut [u8]) {
        let w = usize_from_u32(self.width);
        let h = usize_from_u32(self.height);
        match self.mode {
            OutputMode::Yv12 => {
                let ys = usize_from_u32(self.y_stride);
                let cs = usize_from_u32(self.c_stride);
                let u_base = usize_from_u32(self.cb_off);
                let v_base = usize_from_u32(self.cr_off);
                for y in 0..h {
                    dst[y * w..y * w + w].copy_from_slice(&src[y * ys..y * ys + w]);
                }
                let pc = &mut dst[w * h..];
                for cy in 0..h / 2 {
                    for cx in 0..w / 2 {
                        pc[cy * w + cx * 2] = src[u_base + cy * cs + cx];
                        pc[cy * w + cx * 2 + 1] = src[v_base + cy * cs + cx];
                    }
                }
            }
            OutputMode::Nv12 | OutputMode::P010 => {
                let sample = self.mode.sample_bytes();
                let row_bytes = w * sample;
                let pitch = usize_from_u32(self.pitch);
                let chroma_base = pitch * usize_from_u32(self.luma_rows);
                for y in 0..h {
                    dst[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(&src[y * pitch..y * pitch + row_bytes]);
                }
                let pc = &mut dst[w * h * sample..];
                for y in 0..h / 2 {
                    let src_off = chroma_base + y * pitch;
                    pc[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(&src[src_off..src_off + row_bytes]);
                }
            }
        }
    }
}

/// One Annex-B NAL unit span (`start..end`) with its payload offset after the start code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalUnit {
    /// Start offset including the 3- or 4-byte Annex-B start code.
    pub start: usize,
    /// Offset of the first payload byte immediately after `00 00 01`.
    pub payload: usize,
    /// Exclusive end offset with trailing zero padding stripped.
    pub end: usize,
}

/// Splits an Annex-B elementary stream into [`NalUnit`] ranges.
pub fn split_annexb(data: &[u8]) -> Vec<NalUnit> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let start = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
            starts.push((start, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &(start, payload)) in starts.iter().enumerate() {
        let mut end = if k + 1 < starts.len() {
            starts[k + 1].0
        } else {
            data.len()
        };
        while end > payload && data[end - 1] == 0 {
            end -= 1;
        }
        if end > payload {
            out.push(NalUnit {
                start,
                payload,
                end,
            });
        }
    }
    out
}

/// Groups an Annex-B H.264 (`hevc == false`) or HEVC (`hevc == true`) stream into access-unit
/// byte ranges `(start, end)`.
pub fn access_units(data: &[u8], hevc: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut has_slice = false;
    for nal in split_annexb(data) {
        let nal_type = if hevc {
            (data[nal.payload] >> 1) & 0x3f
        } else {
            data[nal.payload] & 0x1f
        };
        let vcl = if hevc {
            nal_type < 32
        } else {
            nal_type == 1 || nal_type == 5
        };
        let hdr_len = if hevc { 2usize } else { 1usize };
        let first =
            vcl && nal.end - nal.payload > hdr_len && (data[nal.payload + hdr_len] & 0x80) != 0;
        let prefix = if hevc {
            (32..=35).contains(&nal_type)
                || nal_type == 39
                || (41..=44).contains(&nal_type)
                || (48..=55).contains(&nal_type)
        } else {
            (6..=9).contains(&nal_type) || (14..=18).contains(&nal_type)
        };
        if has_slice && (prefix || first) {
            out.push((start, nal.start));
            start = nal.start;
            has_slice = false;
        }
        has_slice |= vcl;
    }
    if start < data.len() {
        out.push((start, data.len()));
    }
    out
}

/// Extracts frame payload ranges `(start, end)` from an IVF (`DKIF`) container.
pub fn ivf_units(data: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut off = 32usize;
    while off + 12 <= data.len() {
        let len = usize_from_u32(u32::from_le_bytes([
            data[off],
            data[off + 1],
            data[off + 2],
            data[off + 3],
        ]));
        if off + 12 + len > data.len() {
            break;
        }
        out.push((off + 12, off + 12 + len));
        off += 12 + len;
    }
    out
}

/// 64-bit FNV-1a hash matching `real_codec_test`'s pinned stream hashes.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(1_099_511_628_211);
    }
    h
}

/// Parses a newline-separated hex hash file (ignoring empty lines and `#` comments).
pub fn parse_expected_hashes(text: &str) -> Vec<u64> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Ok(v) = u64::from_str_radix(trimmed.trim_start_matches("0x"), 16) {
            out.push(v);
        }
    }
    out
}

/// Counts differing bytes between `actual` and `reference`.
pub fn diff_bytes(actual: &[u8], reference: &[u8]) -> usize {
    actual
        .iter()
        .zip(reference.iter())
        .filter(|&(a, b)| a != b)
        .count()
}

/// Decoded CTA-861.3 Type-1 HDR static info fields (25-byte `hdr-static-info` `MediaFormat` buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HdrStaticInfo {
    /// Descriptor type byte (1 for CTA-861.3 Type 1).
    pub descriptor_type: u8,
    /// Twelve little-endian `u16` fields: R/G/B/W `(x, y)`, maxL, minL, `MaxCLL`, `MaxFALL`.
    pub fields: [u16; 12],
}

impl HdrStaticInfo {
    /// Parses a 25-byte `AMEDIAFORMAT_KEY_HDR_STATIC_INFO` payload.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 25 {
            return None;
        }
        let mut fields = [0_u16; 12];
        for (i, slot) in fields.iter_mut().enumerate() {
            *slot = u16::from_le_bytes([bytes[1 + 2 * i], bytes[2 + 2 * i]]);
        }
        Some(Self {
            descriptor_type: bytes[0],
            fields,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_known_vectors() {
        // Uses the 19-digit offset basis `1469598103934665603` matching `media/test/streams/*.md5`.
        assert_eq!(fnv1a_64(b""), 1_469_598_103_934_665_603);
        assert_eq!(fnv1a_64(b"foobar"), 9_870_438_755_804_841_970);
    }

    #[test]
    fn annexb_h264_and_hevc_access_unit_splitting() {
        // SPS (type 7) + IDR first_mb_in_slice=0 (msb=1) + second slice (msb=0) + P-frame (msb=1).
        let h264 = [
            0, 0, 0, 1, 0x67, 0x42, 0x00, // SPS
            0, 0, 1, 0x65, 0x88, 0x11, // IDR slice 0
            0, 0, 1, 0x65, 0x01, 0x22, // IDR slice 1 (continuation)
            0, 0, 0, 1, 0x41, 0x9a, 0x33, // P-frame
        ];
        let units = access_units(&h264, false);
        assert_eq!(units, vec![(0, 19), (19, h264.len())]);

        // HEVC VPS (type 32 -> 0x40) + IDR_W_RADL (type 19 -> 0x26, first_slice_segment=1) + TRAIL_R (type 1 -> 0x02).
        let hevc = [
            0, 0, 0, 1, 0x40, 0x01, 0xaa, // VPS
            0, 0, 1, 0x26, 0x01, 0x80, 0xbb, // IDR
            0, 0, 0, 1, 0x02, 0x01, 0x80, 0xcc, // TRAIL_R
        ];
        let hevc_units = access_units(&hevc, true);
        assert_eq!(hevc_units, vec![(0, 14), (14, hevc.len())]);
    }

    #[test]
    fn ivf_frame_extraction() {
        let mut buf = vec![0u8; 32];
        buf[..4].copy_from_slice(b"DKIF");
        // Frame 0: 4 bytes
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&[1, 2, 3, 4]);
        // Frame 1: 2 bytes
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&[5, 6]);
        assert_eq!(ivf_units(&buf), vec![(44, 48), (60, 62)]);
    }

    #[test]
    fn pack_nv12_and_yv12_produce_identical_packed_nv12() {
        let (w, h) = (4u32, 4u32);
        let nv12 = PoolLayout::new(OutputMode::Nv12, w, h);
        let yv12 = PoolLayout::new(OutputMode::Yv12, w, h);
        let mut semi_planar = vec![0u8; nv12.size];
        let mut planar = vec![0u8; yv12.size];

        for y in 0..usize_from_u32(h) {
            for x in 0..usize_from_u32(w) {
                let luma = u8::try_from(y * 10 + x + 1).unwrap_or(0);
                semi_planar[y * usize_from_u32(nv12.pitch) + x] = luma;
                planar[y * usize_from_u32(yv12.y_stride) + x] = luma;
            }
        }
        let chroma_base = usize_from_u32(nv12.pitch) * usize_from_u32(nv12.luma_rows);
        for cy in 0..usize_from_u32(h / 2) {
            for cx in 0..usize_from_u32(w / 2) {
                let cb = u8::try_from(0x80 + cy * 4 + cx).unwrap_or(0);
                let cr = u8::try_from(0xc0 + cy * 4 + cx).unwrap_or(0);
                semi_planar[chroma_base + cy * usize_from_u32(nv12.pitch) + cx * 2] = cb;
                semi_planar[chroma_base + cy * usize_from_u32(nv12.pitch) + cx * 2 + 1] = cr;
                planar[usize_from_u32(yv12.cb_off) + cy * usize_from_u32(yv12.c_stride) + cx] = cb;
                planar[usize_from_u32(yv12.cr_off) + cy * usize_from_u32(yv12.c_stride) + cx] = cr;
            }
        }
        let mut packed_from_semi = vec![0u8; nv12.ref_frame_bytes()];
        let mut packed_from_planar = vec![0u8; yv12.ref_frame_bytes()];
        nv12.pack_display_frame(&semi_planar, &mut packed_from_semi);
        yv12.pack_display_frame(&planar, &mut packed_from_planar);
        assert_eq!(diff_bytes(&packed_from_semi, &packed_from_planar), 0);
    }

    #[test]
    fn expected_hash_and_hdr_parsers() {
        let hashes = parse_expected_hashes("# comment\n\n0123456789abcdef\n0xfedcba9876543210\n");
        assert_eq!(hashes, vec![0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]);

        let mut hdr_bytes = [0u8; 25];
        hdr_bytes[0] = 1;
        hdr_bytes[1..3].copy_from_slice(&34000u16.to_le_bytes());
        hdr_bytes[23..25].copy_from_slice(&400u16.to_le_bytes());
        let parsed = HdrStaticInfo::parse(&hdr_bytes);
        assert!(parsed.is_some());
        if let Some(info) = parsed {
            assert_eq!(info.descriptor_type, 1);
            assert_eq!(info.fields[0], 34000);
            assert_eq!(info.fields[11], 400);
        }
    }
}
