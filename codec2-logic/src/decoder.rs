// SPDX-License-Identifier: MIT
//! Codec-agnostic decoder state machine between the Codec2 front and the `nv_video` ABI.
//!
//! Unit bookkeeping:
//! - VP9 and AV1 never reorder: pictures leave in decode order of the units that display them,
//!   so when unit `N`'s picture appears, any still-pending unit decoded before `N` is finished
//!   empty.
//! - H.264 and HEVC reorder: a unit is finished when its picture appears, or at EOS/flush.
//! - Under ABI 2 `nv_video_decode` returns the number of displayable pictures produced by the
//!   unit; units producing `0` (parameter sets, hidden frames, skipped RASL, `pic_output_flag=0`)
//!   are retired empty immediately.
//!
//! Single-threaded per [`Decoder`] instance (callers serialise access).

use std::collections::VecDeque;
use thiserror::Error;

use crate::caps::{Codec, RawCodecCaps};

/// Output pixel layout matching `enum NvVideoFormat` in `rm/video/nv_video.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum VideoFormat {
    /// 8-bit Y plane + interleaved `CbCr` plane (`NV_VIDEO_FORMAT_NV12`).
    Nv12 = 1,
    /// 16-bit containers, 10 MSBs (`NV_VIDEO_FORMAT_P010`).
    P010 = 2,
    /// 8-bit planar Y, Cb, Cr (`NV_VIDEO_FORMAT_YUV420P`).
    Yuv420p = 3,
}

impl VideoFormat {
    /// Numeric `enum NvVideoFormat` discriminator.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::Nv12 => 1,
            Self::P010 => 2,
            Self::Yuv420p => 3,
        }
    }
}

impl TryFrom<u32> for VideoFormat {
    type Error = UnknownFormatError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Nv12),
            2 => Ok(Self::P010),
            3 => Ok(Self::Yuv420p),
            other => Err(UnknownFormatError(other)),
        }
    }
}

/// Returned when an integer does not match any `enum NvVideoFormat` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("unknown nv_video format id {0}")]
pub struct UnknownFormatError(pub u32);

/// Error codes returned by `nv_video_*` functions (`enum NvVideoError`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoError {
    /// `NV_VIDEO_E_INVALID` (-1).
    Invalid,
    /// `NV_VIDEO_E_UNSUPPORTED` (-2).
    Unsupported,
    /// `NV_VIDEO_E_BITSTREAM` (-3).
    Bitstream,
    /// `NV_VIDEO_E_NO_MEMORY` (-4).
    NoMemory,
    /// `NV_VIDEO_E_DEVICE_LOST` (-5).
    DeviceLost,
    /// `NV_VIDEO_E_AGAIN` (-6).
    Again,
    /// `NV_VIDEO_E_RESIZE` (-7).
    Resize,
    /// Any unrecognised negative error code.
    Unknown(i32),
}

impl VideoError {
    /// Convert a negative `NV_VIDEO_E_*` return code into a typed error.
    pub const fn from_raw(rc: i32) -> Self {
        match rc {
            -1 => Self::Invalid,
            -2 => Self::Unsupported,
            -3 => Self::Bitstream,
            -4 => Self::NoMemory,
            -5 => Self::DeviceLost,
            -6 => Self::Again,
            -7 => Self::Resize,
            other => Self::Unknown(other),
        }
    }

    /// Raw negative return code.
    pub const fn as_raw(self) -> i32 {
        match self {
            Self::Invalid => -1,
            Self::Unsupported => -2,
            Self::Bitstream => -3,
            Self::NoMemory => -4,
            Self::DeviceLost => -5,
            Self::Again => -6,
            Self::Resize => -7,
            Self::Unknown(rc) => rc,
        }
    }

    /// Diagnostic symbol name matching the `nv_video` error vocabulary.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Invalid => "INVALID",
            Self::Unsupported => "UNSUPPORTED",
            Self::Bitstream => "BITSTREAM",
            Self::NoMemory => "NO_MEMORY",
            Self::DeviceLost => "DEVICE_LOST",
            Self::Again => "AGAIN",
            Self::Resize => "RESIZE",
            Self::Unknown(_) => "unknown",
        }
    }

    /// Classify a terminal backend error into a [`FatalErrorKind`].
    pub const fn fatal_kind(self) -> FatalErrorKind {
        match self {
            Self::NoMemory => FatalErrorKind::NoMemory,
            Self::DeviceLost => FatalErrorKind::DeviceLost,
            Self::Unsupported => FatalErrorKind::Unsupported,
            Self::Invalid => FatalErrorKind::Invalid,
            Self::Bitstream | Self::Again | Self::Resize | Self::Unknown(_) => {
                FatalErrorKind::Other
            }
        }
    }
}

/// Classification of a terminal failure on a [`Decoder`] or component operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FatalErrorKind {
    /// Memory allocation failed (`NV_VIDEO_E_NO_MEMORY` or pool `ENOMEM`/`C2_NO_MEMORY`).
    NoMemory,
    /// GPU engine fault or lost channel (`NV_VIDEO_E_DEVICE_LOST`).
    DeviceLost,
    /// Codec, profile, size, or stream feature unsupported (`NV_VIDEO_E_UNSUPPORTED`).
    Unsupported,
    /// Invalid API state or parameter (`NV_VIDEO_E_INVALID`).
    Invalid,
    /// Output buffer pool fetch failed for a non-OOM reason.
    PoolFailed,
    /// Output pool returned a target format incompatible with the picture bit depth.
    FormatMismatch,
    /// Copy-out release fence timed out.
    FenceTimeout,
    /// Other unexpected terminal failure.
    Other,
}

/// Error returned when [`Decoder::create`] fails.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct DecoderCreateError {
    /// Terminal failure classification.
    pub kind: FatalErrorKind,
    /// Human-readable error message.
    pub message: String,
}

/// Result status of [`Decoder::queue`], [`Decoder::drain`], and [`Decoder::flush`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueStatus {
    /// Call completed normally.
    Ok,
    /// Output pool or DPB is temporarily full; caller retries once a buffer returns.
    Again,
    /// Terminal session failure; [`Decoder::error`] and [`Decoder::fatal_kind`] describe why.
    Error,
}

/// Configuration for creating a [`Decoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    /// Codec to decode.
    pub codec: Codec,
    /// Maximum coded width in pixels (grows on adaptive upswitch).
    pub max_width: u32,
    /// Maximum coded height in pixels (grows on adaptive upswitch).
    pub max_height: u32,
    /// Expected luma bit depth (8 or 10).
    pub bit_depth: u32,
    /// Extra output slots beyond the DPB.
    pub extra_output_slots: u32,
    /// Optional out-of-band codec configuration (avcC/hvcC/av1C/Annex-B PS).
    pub codec_config: Vec<u8>,
}

/// Decoded picture metadata matching `struct NvVideoPicture`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Picture {
    /// Opaque picture identifier for `copy_out` / `picture_hdr` / `picture_release`.
    pub id: u64,
    /// Timestamp (frame index) passed with the input unit that produced this picture.
    pub timestamp: u64,
    /// Coded width in pixels.
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Display crop left offset.
    pub crop_left: u32,
    /// Display crop top offset.
    pub crop_top: u32,
    /// Display crop width.
    pub crop_width: u32,
    /// Display crop height.
    pub crop_height: u32,
    /// Luma bit depth (8 or 10).
    pub bit_depth: u32,
    /// ISO/IEC 23091-2 colour primaries.
    pub color_primaries: u32,
    /// ISO/IEC 23091-2 transfer characteristics.
    pub transfer: u32,
    /// ISO/IEC 23091-2 matrix coefficients.
    pub matrix: u32,
    /// Non-zero when full range.
    pub full_range: u32,
    /// Non-zero for IDR/IRAP/key frames.
    pub keyframe: u32,
}

/// Coded mastering display colour volume matching `struct NvVideoMasteringDisplay`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MasteringDisplay {
    /// Coded display primary X coordinates (codec-dependent order and units).
    pub display_primaries_x: [u16; 3],
    /// Coded display primary Y coordinates.
    pub display_primaries_y: [u16; 3],
    /// Coded white point X coordinate.
    pub white_point_x: u16,
    /// Coded white point Y coordinate.
    pub white_point_y: u16,
    /// Coded maximum display mastering luminance.
    pub max_luminance: u32,
    /// Coded minimum display mastering luminance.
    pub min_luminance: u32,
}

/// Coded HDR static metadata matching `struct NvVideoHdrMetadata`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HdrMetadata {
    /// Non-zero when `mastering_display` is valid.
    pub has_mastering_display: bool,
    /// Mastering display colour volume.
    pub mastering_display: MasteringDisplay,
    /// Non-zero when content light levels are valid.
    pub has_content_light_level: bool,
    /// Maximum content light level in cd/m^2.
    pub max_content_light_level: u32,
    /// Maximum frame-average light level in cd/m^2.
    pub max_pic_average_light_level: u32,
}

/// HDR static metadata converted into Codec2's units (`C2HdrStaticMetadataStruct`: CIE 1931 xy
/// chromaticities, luminances and light levels in cd/m^2).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HdrStatic {
    /// Whether either mastering display or content light level metadata was declared.
    pub present: bool,
    /// Red primary `(x, y)`.
    pub red: [f32; 2],
    /// Green primary `(x, y)`.
    pub green: [f32; 2],
    /// Blue primary `(x, y)`.
    pub blue: [f32; 2],
    /// White point `(x, y)`.
    pub white: [f32; 2],
    /// Maximum display mastering luminance in cd/m^2.
    pub max_luminance: f32,
    /// Minimum display mastering luminance in cd/m^2.
    pub min_luminance: f32,
    /// Maximum content light level in cd/m^2.
    pub max_cll: f32,
    /// Maximum frame-average light level in cd/m^2.
    pub max_fall: f32,
}

impl HdrStatic {
    /// Whether all fields match `other` (used to avoid redundant `C2StreamHdrStaticInfo` updates).
    pub fn same_values(&self, other: &Self) -> bool {
        self.present == other.present
            && self.red[0].to_bits() == other.red[0].to_bits()
            && self.red[1].to_bits() == other.red[1].to_bits()
            && self.green[0].to_bits() == other.green[0].to_bits()
            && self.green[1].to_bits() == other.green[1].to_bits()
            && self.blue[0].to_bits() == other.blue[0].to_bits()
            && self.blue[1].to_bits() == other.blue[1].to_bits()
            && self.white[0].to_bits() == other.white[0].to_bits()
            && self.white[1].to_bits() == other.white[1].to_bits()
            && self.max_luminance.to_bits() == other.max_luminance.to_bits()
            && self.min_luminance.to_bits() == other.min_luminance.to_bits()
            && self.max_cll.to_bits() == other.max_cll.to_bits()
            && self.max_fall.to_bits() == other.max_fall.to_bits()
    }
}

/// Destination dma-buf layout matching `struct NvVideoTarget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    /// Plane 0 (Y) and plane 1 (`CbCr` / Cb) dma-buf fds.
    pub dmabuf_fd: [i32; 2],
    /// Byte offsets for plane 0 and plane 1.
    pub offset: [u64; 2],
    /// Row pitches in bytes for plane 0 and plane 1.
    pub pitch: [u32; 2],
    /// DRM format modifier (`0` = LINEAR).
    pub modifier: u64,
    /// `enum NvVideoFormat` (0 lets the decoder fill the picture's native format).
    pub format: u32,
    /// Buffer width in pixels.
    pub width: u32,
    /// Buffer height in pixels.
    pub height: u32,
    /// Acquire `sync_file` fd (`-1` if already signalled); consumed by `copy_out`.
    pub acquire_fence_fd: i32,
    /// Cr plane dma-buf fd (planar YUV420P only).
    pub cr_dmabuf_fd: i32,
    /// Cr plane row pitch in bytes.
    pub cr_pitch: u32,
    /// Cr plane byte offset.
    pub cr_offset: u64,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            dmabuf_fd: [-1, -1],
            offset: [0, 0],
            pitch: [0, 0],
            modifier: 0,
            format: 0,
            width: 0,
            height: 0,
            acquire_fence_fd: -1,
            cr_dmabuf_fd: -1,
            cr_pitch: 0,
            cr_offset: 0,
        }
    }
}

/// Destination buffer supplied by an [`OutputPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OutputBuffer {
    /// Target dma-buf layout.
    pub target: Target,
    /// Front-owned opaque cookie identifying the backing buffer.
    pub cookie: u64,
}

/// Failure modes of [`OutputPool::fetch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolError {
    /// No output buffer is free right now; caller retries later (`-EAGAIN`).
    Again,
    /// Buffer allocation ran out of memory (`-ENOMEM`).
    NoMemory(i32),
    /// Any other fatal pool error (negative errno).
    Failed(i32),
}

/// Output buffer supplier implemented by the Codec2 front or test harness.
pub trait OutputPool {
    /// Fetch a buffer of at least `width x height` in `format`.
    ///
    /// # Errors
    /// Returns [`PoolError::Again`] when no buffer is currently free, [`PoolError::NoMemory`]
    /// on allocation OOM, or [`PoolError::Failed`] on other fatal pool errors.
    fn fetch(
        &mut self,
        width: u32,
        height: u32,
        format: VideoFormat,
    ) -> Result<OutputBuffer, PoolError>;

    /// Return a fetched buffer that was not copied into (error path).
    fn discard(&mut self, buf: &OutputBuffer);
}

/// Payload of a completed [`Output`]: either no picture or a decoded frame copied into a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputPayload {
    /// No picture for this unit (hidden frame, codec config, corrupt unit, flushed, or empty EOS).
    Empty {
        /// True when the input unit failed bitstream decoding.
        corrupt: bool,
    },
    /// Decoded picture copied into `buffer`.
    Frame {
        /// Destination buffer holding the copied picture.
        buffer: OutputBuffer,
        /// Copy-out `sync_file` release fence owned by the receiver (`-1` if already complete).
        release_fence: i32,
        /// Decoded picture metadata.
        picture: Picture,
        /// Coded HDR static metadata.
        hdr: HdrMetadata,
        /// True on the first picture with a new display crop size.
        size_changed: bool,
    },
}

/// Completed unit output emitted by [`Decoder::queue`], [`Decoder::drain`], or [`Decoder::flush`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Output {
    /// Input unit frame index.
    pub index: u64,
    /// True for the end-of-stream marker output.
    pub eos: bool,
    /// Output payload (empty or frame).
    pub payload: OutputPayload,
}

impl Output {
    /// Construct an empty non-corrupt output for `index`.
    pub const fn empty(index: u64) -> Self {
        Self {
            index,
            eos: false,
            payload: OutputPayload::Empty { corrupt: false },
        }
    }

    /// Construct an empty corrupt output for `index`.
    pub const fn corrupt(index: u64) -> Self {
        Self {
            index,
            eos: false,
            payload: OutputPayload::Empty { corrupt: true },
        }
    }

    /// True when this output carries no decoded picture.
    pub const fn is_empty(&self) -> bool {
        matches!(self.payload, OutputPayload::Empty { .. })
    }

    /// True when this output represents a corrupt bitstream unit.
    pub const fn is_corrupt(&self) -> bool {
        matches!(self.payload, OutputPayload::Empty { corrupt: true })
    }
}

/// Safe abstraction over `rm/video/nv_video.h` so [`Decoder`] stays `#![forbid(unsafe_code)]`
/// and runs natively and under Miri against scripted mocks.
pub trait VideoBackend {
    /// Opaque decode session handle owned by [`Decoder`].
    type Session;

    /// Query capabilities for `codec`.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if the query fails.
    fn query_caps(&mut self, codec: Codec) -> Result<RawCodecCaps, (VideoError, String)>;
    /// Create a decode session for `cfg`.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if session creation fails.
    fn session_create(
        &mut self,
        cfg: &SessionConfig,
    ) -> Result<Self::Session, (VideoError, String)>;
    /// Destroy a decode session.
    fn session_destroy(&mut self, session: Self::Session);
    /// Submit one bitstream unit (or EOS drain when `data` is `None`).
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail on decode/backpressure/resize failure.
    fn decode(
        &mut self,
        session: &mut Self::Session,
        data: Option<&[u8]>,
        timestamp: u64,
        eos: bool,
    ) -> Result<u32, (VideoError, String)>;
    /// Read the coded size requested by a prior `NV_VIDEO_E_RESIZE`.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if no resize is pending.
    fn required_size(
        &mut self,
        session: &mut Self::Session,
    ) -> Result<(u32, u32), (VideoError, String)>;
    /// Pop the next display-order picture, or `None` when none is ready.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail on device loss or invalid state.
    fn next_picture(
        &mut self,
        session: &mut Self::Session,
    ) -> Result<Option<Picture>, (VideoError, String)>;
    /// Discard pending pictures and reset reference state.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if flushing fails.
    fn flush(&mut self, session: &mut Self::Session) -> Result<(), (VideoError, String)>;
    /// Copy picture `pic_id` into `target`, consuming `target.acquire_fence_fd` and returning
    /// the release `sync_file` fd (or `-1`).
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if the copy submission fails.
    fn copy_out(
        &mut self,
        session: &mut Self::Session,
        pic_id: u64,
        target: &mut Target,
    ) -> Result<i32, (VideoError, String)>;
    /// Read HDR static metadata for picture `pic_id`.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if `pic_id` is invalid.
    fn picture_hdr(
        &mut self,
        session: &mut Self::Session,
        pic_id: u64,
    ) -> Result<HdrMetadata, (VideoError, String)>;
    /// Release picture `pic_id` back to the session's DPB/output pool.
    ///
    /// # Errors
    /// Returns the `nv_video` error and diagnostic detail if releasing fails.
    fn picture_release(
        &mut self,
        session: &mut Self::Session,
        pic_id: u64,
    ) -> Result<(), (VideoError, String)>;
    /// Close a release fence fd discarded on an error path.
    fn close_fence(&mut self, fd: i32);
}

/// Native output format for a picture's luma bit depth (`> 8` -> P010, else NV12).
pub const fn output_format_for_depth(bit_depth: u32) -> VideoFormat {
    if bit_depth > 8 {
        VideoFormat::P010
    } else {
        VideoFormat::Nv12
    }
}

/// Convert a `u32` coded HDR value to IEEE-754 `f32`, matching C's `(float)uint32_t`.
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "C2HdrStaticMetadataStruct represents luminances and CLL in IEEE-754 f32"
)]
const fn f32_from_u32_lossy(v: u32) -> f32 {
    v as f32
}

/// Convert `nv_video`'s coded HDR static metadata into Codec2 units (`C2HdrStaticMetadataStruct`).
pub fn hdr_static(codec: Codec, meta: &HdrMetadata) -> HdrStatic {
    let mut out = HdrStatic::default();
    if meta.has_mastering_display {
        let d = &meta.mastering_display;
        out.present = true;
        let (chroma, max_l, min_l, r, g, b) = if codec == Codec::Av1 {
            // AV1 metadata_hdr_mdcv: 0.16 chromaticities, 24.8 / 18.14 luminances, R,G,B
            // (FFmpeg av1dec.c:1053-1060).
            (1.0f32 / 65536.0, 1.0f32 / 256.0, 1.0f32 / 16384.0, 0, 1, 2)
        } else {
            // H.264/HEVC SEI: chromaticities 0.00002, luminances 0.0001 cd/m^2, coded G,B,R
            // (H.265 D.3.28; FFmpeg h2645_sei.c:608 mapping {2, 0, 1}).
            (0.00002f32, 0.0001f32, 0.0001f32, 2, 0, 1)
        };
        out.red = [
            f32::from(d.display_primaries_x[r]) * chroma,
            f32::from(d.display_primaries_y[r]) * chroma,
        ];
        out.green = [
            f32::from(d.display_primaries_x[g]) * chroma,
            f32::from(d.display_primaries_y[g]) * chroma,
        ];
        out.blue = [
            f32::from(d.display_primaries_x[b]) * chroma,
            f32::from(d.display_primaries_y[b]) * chroma,
        ];
        out.white = [
            f32::from(d.white_point_x) * chroma,
            f32::from(d.white_point_y) * chroma,
        ];
        out.max_luminance = f32_from_u32_lossy(d.max_luminance) * max_l;
        out.min_luminance = f32_from_u32_lossy(d.min_luminance) * min_l;
    }
    if meta.has_content_light_level {
        out.present = true;
        out.max_cll = f32_from_u32_lossy(meta.max_content_light_level);
        out.max_fall = f32_from_u32_lossy(meta.max_pic_average_light_level);
    }
    out
}

#[derive(Debug)]
struct EosState {
    index: u64,
    submitted: bool,
    out: Option<Output>,
}

/// Stateful hardware decoder wrapper managing DPB drain, backpressure, adaptive resize, and EOS.
#[derive(Debug)]
pub struct Decoder<B: VideoBackend> {
    backend: B,
    session: Option<B::Session>,
    cfg: SessionConfig,
    /// In-band parameter-set units replayed after an adaptive resize re-creates the session.
    csd: Vec<Vec<u8>>,
    last_was_csd: bool,
    /// Pending adaptive upswitch `(required_width, required_height)` waiting for old-session drain.
    resize: Option<(u32, u32)>,
    /// Decode order of submitted units that have not yet produced an output.
    pending: VecDeque<u64>,
    /// Picture popped from the backend but waiting for a free output pool buffer.
    held: Option<Picture>,
    cur_w: u32,
    cur_h: u32,
    eos: Option<EosState>,
    /// Present once a terminal failure has occurred.
    fatal: Option<FatalErrorKind>,
    error: String,
}

impl<B: VideoBackend> Decoder<B> {
    fn open_session(
        backend: &mut B,
        cfg: &SessionConfig,
    ) -> Result<B::Session, DecoderCreateError> {
        let caps = backend
            .query_caps(cfg.codec)
            .map_err(|(err, detail)| DecoderCreateError {
                kind: err.fatal_kind(),
                message: format!(
                    "nv_video_query_caps(codec {}) failed: {}: {detail}",
                    cfg.codec.as_raw(),
                    err.name()
                ),
            })?;
        if !caps.supported {
            return Err(DecoderCreateError {
                kind: FatalErrorKind::Unsupported,
                message: format!(
                    "codec {} is not supported by this GPU (nv_video_query_caps)",
                    cfg.codec.as_raw()
                ),
            });
        }
        if cfg.max_width > caps.max_width
            || cfg.max_height > caps.max_height
            || cfg.max_width < caps.min_width
            || cfg.max_height < caps.min_height
        {
            return Err(DecoderCreateError {
                kind: FatalErrorKind::Unsupported,
                message: format!(
                    "requested {}x{} is outside the GPU's {}x{}..{}x{}",
                    cfg.max_width,
                    cfg.max_height,
                    caps.min_width,
                    caps.min_height,
                    caps.max_width,
                    caps.max_height
                ),
            });
        }
        let bit_supported = 1u32
            .checked_shl(cfg.bit_depth)
            .is_some_and(|bit| (caps.bit_depth_mask & bit) != 0);
        if !bit_supported {
            return Err(DecoderCreateError {
                kind: FatalErrorKind::Unsupported,
                message: format!(
                    "{}-bit is not supported for codec {}",
                    cfg.bit_depth,
                    cfg.codec.as_raw()
                ),
            });
        }
        backend
            .session_create(cfg)
            .map_err(|(err, detail)| DecoderCreateError {
                kind: err.fatal_kind(),
                message: format!("nv_video_session_create failed: {}: {detail}", err.name()),
            })
    }

    /// Validate `cfg` against `nv_video_query_caps` and create a decode session.
    ///
    /// # Errors
    /// Returns [`DecoderCreateError`] when caps query fails, the codec/size/bit-depth is
    /// unsupported, or `nv_video_session_create` fails.
    pub fn create(mut backend: B, cfg: SessionConfig) -> Result<Self, DecoderCreateError> {
        let session = Self::open_session(&mut backend, &cfg)?;
        Ok(Self {
            backend,
            session: Some(session),
            cfg,
            csd: Vec::new(),
            last_was_csd: false,
            resize: None,
            pending: VecDeque::new(),
            held: None,
            cur_w: 0,
            cur_h: 0,
            eos: None,
            fatal: None,
            error: String::new(),
        })
    }

    /// Whether this codec can reorder pictures (H.264 / HEVC).
    pub const fn reorders(&self) -> bool {
        self.cfg.codec.reorders()
    }

    /// Human-readable error message from the terminal failure, or `""` while healthy.
    pub fn error(&self) -> &str {
        &self.error
    }

    /// Classification of the terminal failure, or `None` while healthy.
    pub const fn fatal_kind(&self) -> Option<FatalErrorKind> {
        self.fatal
    }

    /// Borrow the underlying backend (used by tests to inspect mock counters).
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrow the underlying backend (used by tests to inject faults).
    pub const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn release_best_effort(&mut self, pic_id: u64) {
        if let Some(session) = self.session.as_mut()
            && let Err((err, detail)) = self.backend.picture_release(session, pic_id)
        {
            log::error!(
                "nv_video_picture_release({pic_id}) during cleanup failed: {} ({}): {detail}",
                err.name(),
                err.as_raw()
            );
        }
    }

    fn fail(&mut self, what: &str, err: VideoError, detail: &str) -> QueueStatus {
        self.fatal = Some(err.fatal_kind());
        self.error = format!("{what}: {} ({}): {detail}", err.name(), err.as_raw());
        QueueStatus::Error
    }

    fn fail_custom(&mut self, kind: FatalErrorKind, message: String) -> QueueStatus {
        self.fatal = Some(kind);
        self.error = message;
        QueueStatus::Error
    }

    fn finish_older_than(&mut self, index: u64, out: &mut Vec<Output>) {
        while let Some(&front) = self.pending.front() {
            if front == index {
                break;
            }
            self.pending.pop_front();
            out.push(Output::empty(front));
        }
    }

    fn finish_all(&mut self, out: &mut Vec<Output>) {
        let eos_idx = self.eos.as_ref().map(|e| e.index);
        while let Some(idx) = self.pending.pop_front() {
            if eos_idx == Some(idx) {
                continue;
            }
            out.push(Output::empty(idx));
        }
    }

    fn finish_resize(&mut self, pool: &mut dyn OutputPool, out: &mut Vec<Output>) -> QueueStatus {
        let Some((resize_w, resize_h)) = self.resize else {
            return QueueStatus::Ok;
        };
        let st = self.drain(pool, out);
        if st != QueueStatus::Ok {
            return st;
        }
        // Every picture decoded before the upswitch keyframe has left; remaining units cannot show.
        self.finish_all(out);
        if let Some(old) = self.session.take() {
            self.backend.session_destroy(old);
        }
        let mut next = self.cfg.clone();
        next.max_width = self.cfg.max_width.max(resize_w);
        next.max_height = self.cfg.max_height.max(resize_h);
        match Self::open_session(&mut self.backend, &next) {
            Ok(session) => {
                self.session = Some(session);
                self.cfg = next;
                self.resize = None;
            }
            Err(err) => {
                return self.fail_custom(
                    err.kind,
                    format!(
                        "re-creating the session at {}x{} for a size change: {}",
                        next.max_width, next.max_height, err.message
                    ),
                );
            }
        }
        // In-band parameter sets belong to the stream and are replayed into the replacement session.
        let csd_count = self.csd.len();
        for i in 0..csd_count {
            let Some(session) = self.session.as_mut() else {
                return self.fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
            };
            if let Err((err, detail)) = self.backend.decode(session, Some(&self.csd[i]), 0, false) {
                return self.fail(
                    "nv_video_decode(codec config after a size change)",
                    err,
                    &detail,
                );
            }
        }
        QueueStatus::Ok
    }

    fn fetch_and_validate_target(
        &mut self,
        pic: Picture,
        pool: &mut dyn OutputPool,
    ) -> Result<OutputBuffer, QueueStatus> {
        let fmt = output_format_for_depth(pic.bit_depth);
        let fmt_name = if fmt == VideoFormat::P010 {
            "P010"
        } else {
            "NV12"
        };
        let mut buf = match pool.fetch(pic.crop_width, pic.crop_height, fmt) {
            Ok(buf) => buf,
            Err(PoolError::Again) => {
                self.held = Some(pic);
                return Err(QueueStatus::Again);
            }
            Err(PoolError::NoMemory(rc)) => {
                self.release_best_effort(pic.id);
                self.held = None;
                return Err(self.fail_custom(
                    FatalErrorKind::NoMemory,
                    format!(
                        "output pool fetch failed ({rc}) for {}x{} {fmt_name}",
                        pic.crop_width, pic.crop_height
                    ),
                ));
            }
            Err(PoolError::Failed(rc)) => {
                self.release_best_effort(pic.id);
                self.held = None;
                return Err(self.fail_custom(
                    FatalErrorKind::PoolFailed,
                    format!(
                        "output pool fetch failed ({rc}) for {}x{} {fmt_name}",
                        pic.crop_width, pic.crop_height
                    ),
                ));
            }
        };
        self.held = None;

        // A front leaving target.format == 0 inherits the picture's format; an 8-bit picture may
        // also target planar YUV420P (Android YV12 CPU/ByteBuffer clients).
        if buf.target.format == 0 {
            buf.target.format = fmt.as_raw();
        }
        let target_ok = buf.target.format == fmt.as_raw()
            || (fmt == VideoFormat::Nv12 && buf.target.format == VideoFormat::Yuv420p.as_raw());
        if !target_ok {
            let got = buf.target.format;
            pool.discard(&buf);
            self.release_best_effort(pic.id);
            return Err(self.fail_custom(
                FatalErrorKind::FormatMismatch,
                format!(
                    "output pool returned target format {got} for a {}-bit picture (wants {})",
                    pic.bit_depth,
                    fmt.as_raw()
                ),
            ));
        }
        Ok(buf)
    }

    fn emit_picture(
        &mut self,
        pic: Picture,
        pool: &mut dyn OutputPool,
        out: &mut Vec<Output>,
    ) -> QueueStatus {
        let mut buf = match self.fetch_and_validate_target(pic, pool) {
            Ok(buf) => buf,
            Err(st) => return st,
        };

        let hdr = if let Some(session) = self.session.as_mut() {
            match self.backend.picture_hdr(session, pic.id) {
                Ok(hdr) => hdr,
                Err((err, detail)) => {
                    pool.discard(&buf);
                    self.release_best_effort(pic.id);
                    return self.fail("nv_video_picture_hdr", err, &detail);
                }
            }
        } else {
            pool.discard(&buf);
            return self.fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
        };
        let fence = if let Some(session) = self.session.as_mut() {
            match self.backend.copy_out(session, pic.id, &mut buf.target) {
                Ok(fence) => fence,
                Err((err, detail)) => {
                    pool.discard(&buf);
                    self.release_best_effort(pic.id);
                    return self.fail("nv_video_copy_out", err, &detail);
                }
            }
        } else {
            pool.discard(&buf);
            return self.fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
        };
        let release_res = match self.session.as_mut() {
            Some(session) => self.backend.picture_release(session, pic.id),
            None => Err((VideoError::Invalid, "missing decode session".into())),
        };
        if let Err((err, detail)) = release_res {
            if fence >= 0 {
                self.backend.close_fence(fence);
            }
            pool.discard(&buf);
            return self.fail("nv_video_picture_release", err, &detail);
        }

        if !self.reorders() {
            self.finish_older_than(pic.timestamp, out);
        }
        if let Some(pos) = self.pending.iter().position(|&idx| idx == pic.timestamp) {
            self.pending.remove(pos);
        }

        let size_changed = pic.crop_width != self.cur_w || pic.crop_height != self.cur_h;
        self.cur_w = pic.crop_width;
        self.cur_h = pic.crop_height;
        let output = Output {
            index: pic.timestamp,
            eos: false,
            payload: OutputPayload::Frame {
                buffer: buf,
                release_fence: fence,
                picture: pic,
                hdr,
                size_changed,
            },
        };
        if let Some(eos) = self.eos.as_mut()
            && pic.timestamp == eos.index
        {
            eos.out = Some(output);
        } else {
            out.push(output);
        }
        QueueStatus::Ok
    }

    /// Copy out any ready display-order pictures into buffers from `pool`.
    pub fn drain(&mut self, pool: &mut dyn OutputPool, out: &mut Vec<Output>) -> QueueStatus {
        if self.fatal.is_some() {
            return QueueStatus::Error;
        }
        loop {
            if let Some(pic) = self.held {
                let st = self.emit_picture(pic, pool, out);
                if st != QueueStatus::Ok {
                    return st;
                }
                continue;
            }
            let Some(session) = self.session.as_mut() else {
                return self.fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
            };
            let next = match self.backend.next_picture(session) {
                Ok(Some(pic)) => pic,
                Ok(None) => break,
                Err((err, detail)) => return self.fail("nv_video_next_picture", err, &detail),
            };
            let st = self.emit_picture(next, pool, out);
            if st != QueueStatus::Ok {
                return st;
            }
        }
        if self.eos.as_ref().is_some_and(|e| e.submitted) {
            self.finish_all(out);
            if let Some(eos) = self.eos.take() {
                let mut o = eos.out.unwrap_or_else(|| Output::empty(eos.index));
                o.index = eos.index;
                o.eos = true;
                out.push(o);
            }
        }
        QueueStatus::Ok
    }

    fn queue_codec_config(
        &mut self,
        data: Option<&[u8]>,
        index: u64,
        out: &mut Vec<Output>,
    ) -> QueueStatus {
        // Annex-B parameter sets (H.264/HEVC) go in-band; VP9/AV1 csd were supplied at create.
        if self.reorders()
            && let Some(bytes) = data
        {
            let Some(session) = self.session.as_mut() else {
                return self.fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
            };
            match self.backend.decode(session, Some(bytes), index, false) {
                Ok(_) => {}
                Err((VideoError::Bitstream, _)) => {
                    out.push(Output::corrupt(index));
                    return QueueStatus::Ok;
                }
                Err((err, detail)) => {
                    return self.fail("nv_video_decode(codec config)", err, &detail);
                }
            }
            // Consecutive csd units (e.g. SPS then PPS) accumulate; a new run replaces.
            if !self.last_was_csd {
                self.csd.clear();
            }
            self.csd.push(bytes.to_vec());
            self.last_was_csd = true;
        }
        out.push(Output::empty(index));
        QueueStatus::Ok
    }

    fn submit_unit(
        &mut self,
        data: Option<&[u8]>,
        index: u64,
        eos: bool,
        pool: &mut dyn OutputPool,
        out: &mut Vec<Output>,
    ) -> QueueStatus {
        loop {
            let Some(session) = self.session.as_mut() else {
                return self.fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
            };
            match self.backend.decode(session, data, index, eos) {
                Ok(shown) => {
                    if data.is_some() {
                        if shown > 0 || eos {
                            self.pending.push_back(index);
                        } else {
                            out.push(Output::empty(index));
                        }
                    }
                    if let Some(eos_state) = self.eos.as_mut()
                        && eos
                    {
                        eos_state.submitted = true;
                    }
                    return QueueStatus::Ok;
                }
                Err((VideoError::Again, _)) => {
                    let before = out.len();
                    let st = self.drain(pool, out);
                    if st == QueueStatus::Error {
                        return st;
                    }
                    if st == QueueStatus::Again || out.len() == before {
                        return QueueStatus::Again;
                    }
                }
                Err((VideoError::Bitstream, _)) => {
                    let o = Output::corrupt(index);
                    if eos {
                        let Some(session) = self.session.as_mut() else {
                            return self.fail_custom(
                                FatalErrorKind::Invalid,
                                "missing decode session".into(),
                            );
                        };
                        if let Err((err, detail)) = self.backend.decode(session, None, index, true)
                        {
                            return self.fail("nv_video_decode(end of stream)", err, &detail);
                        }
                        if let Some(eos_state) = self.eos.as_mut() {
                            eos_state.submitted = true;
                            eos_state.out = Some(o);
                        }
                        return QueueStatus::Ok;
                    }
                    out.push(o);
                    return QueueStatus::Ok;
                }
                Err((VideoError::Resize, _)) => {
                    let Some(session) = self.session.as_mut() else {
                        return self
                            .fail_custom(FatalErrorKind::Invalid, "missing decode session".into());
                    };
                    let req = match self.backend.required_size(session) {
                        Ok(size) => size,
                        Err((_, detail)) => {
                            return self.fail(
                                "nv_video_required_size",
                                VideoError::Invalid,
                                &detail,
                            );
                        }
                    };
                    if let Err((err, detail)) = self.backend.decode(session, None, index, true) {
                        return self.fail(
                            "nv_video_decode(drain before a size change)",
                            err,
                            &detail,
                        );
                    }
                    self.resize = Some(req);
                    let st = self.finish_resize(pool, out);
                    if st != QueueStatus::Ok {
                        return st;
                    }
                }
                Err((err, detail)) => return self.fail("nv_video_decode", err, &detail),
            }
        }
    }

    /// Submit one input unit to the decoder and emit any ready outputs.
    pub fn queue(
        &mut self,
        data: Option<&[u8]>,
        index: u64,
        eos: bool,
        codec_config: bool,
        pool: &mut dyn OutputPool,
        out: &mut Vec<Output>,
    ) -> QueueStatus {
        if self.fatal.is_some() {
            return QueueStatus::Error;
        }
        if self.resize.is_some() {
            let st = self.finish_resize(pool, out);
            if st != QueueStatus::Ok {
                return st;
            }
        }
        let non_empty = data.filter(|slice| !slice.is_empty());
        if codec_config && !eos {
            return self.queue_codec_config(non_empty, index, out);
        }

        self.last_was_csd = false;
        if eos {
            self.eos = Some(EosState {
                index,
                submitted: false,
                out: None,
            });
        }
        let st = self.submit_unit(non_empty, index, eos, pool, out);
        if st != QueueStatus::Ok {
            return st;
        }
        let drain_st = self.drain(pool, out);
        // The input unit itself was consumed; an empty pool only delays its picture.
        if drain_st == QueueStatus::Error {
            QueueStatus::Error
        } else {
            QueueStatus::Ok
        }
    }

    /// Discard pending pictures and reset reference state (seek/flush).
    pub fn flush(&mut self, out: &mut Vec<Output>) -> QueueStatus {
        if self.fatal.is_some() {
            return QueueStatus::Error;
        }
        if let Some(pic) = self.held.take() {
            self.release_best_effort(pic.id);
        }
        self.resize = None;
        let flush_res = match self.session.as_mut() {
            Some(session) => self.backend.flush(session),
            None => Err((VideoError::Invalid, "missing decode session".into())),
        };
        let eos_state = self.eos.take();
        self.finish_all(out);
        if let Some(eos) = eos_state {
            let mut o = eos.out.unwrap_or_else(|| Output::empty(eos.index));
            o.index = eos.index;
            o.eos = true;
            out.push(o);
        }
        if let Err((err, detail)) = flush_res {
            return self.fail("nv_video_flush", err, &detail);
        }
        QueueStatus::Ok
    }
}

impl<B: VideoBackend> Drop for Decoder<B> {
    fn drop(&mut self) {
        if let Some(pic) = self.held.take() {
            self.release_best_effort(pic.id);
        }
        if let Some(session) = self.session.take() {
            self.backend.session_destroy(session);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::rc::Rc;

    const KEY: u8 = 1;
    const SHOW: u8 = 2;
    const SHOWEX: u8 = 4;
    const CORRUPT: u8 = 8;
    const NO_OUT: u8 = 16;

    fn unit(flags: u8, w: u16, h: u16, poc: u8, depth: u8) -> Vec<u8> {
        let [w_lo, w_hi] = w.to_le_bytes();
        let [h_lo, h_hi] = h.to_le_bytes();
        vec![b'N', flags, w_lo, w_hi, h_lo, h_hi, poc, depth]
    }

    #[derive(Debug, Default)]
    struct StubState {
        caps: [RawCodecCaps; 5],
        dpb_slots: usize,
        reorder_depth: usize,
        device_lost: bool,
        inject_no_memory: bool,
        fence_fds: bool,
        decode_calls: usize,
        copies: usize,
        sessions_created: usize,
        sessions_destroyed: usize,
        outstanding_at_destroy: usize,
        last_copy_format: u32,
        last_codec_config: Vec<u8>,
        hdr: HdrMetadata,
        closed_fences: Vec<i32>,
    }

    impl StubState {
        fn new() -> Rc<RefCell<Self>> {
            let mut s = Self {
                dpb_slots: 4,
                reorder_depth: 2,
                ..Self::default()
            };
            for c in 1..=4 {
                s.caps[c] = RawCodecCaps {
                    supported: true,
                    max_width: 4096,
                    max_height: 4096,
                    min_width: 16,
                    min_height: 16,
                    bit_depth_mask: (1 << 8) | (1 << 10),
                    chroma_420_only: true,
                    max_level: 0,
                };
            }
            Rc::new(RefCell::new(s))
        }
    }

    #[derive(Debug)]
    struct StubSession {
        cfg: SessionConfig,
        ready: VecDeque<Picture>,
        hidden: VecDeque<Picture>,
        reorder: Vec<(u8, Picture)>,
        outstanding: usize,
        next_id: u64,
        need_key: bool,
        resize: Option<(u32, u32)>,
    }

    impl StubSession {
        fn reorder_out(&mut self, keep: usize) {
            while self.reorder.len() > keep {
                let min_idx = self
                    .reorder
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, &(poc, _))| poc)
                    .map(|(i, _)| i)
                    .unwrap();
                let (_, pic) = self.reorder.remove(min_idx);
                self.ready.push_back(pic);
            }
        }
    }

    #[derive(Debug, Clone)]
    struct StubBackend(Rc<RefCell<StubState>>);

    impl VideoBackend for StubBackend {
        type Session = StubSession;

        fn query_caps(&mut self, codec: Codec) -> Result<RawCodecCaps, (VideoError, String)> {
            let idx = usize::try_from(codec.as_raw()).unwrap();
            Ok(self.0.borrow().caps[idx])
        }

        fn session_create(
            &mut self,
            cfg: &SessionConfig,
        ) -> Result<Self::Session, (VideoError, String)> {
            let mut st = self.0.borrow_mut();
            if st.inject_no_memory {
                return Err((VideoError::NoMemory, "stub: out of VRAM".into()));
            }
            st.sessions_created += 1;
            if !cfg.codec_config.is_empty() {
                st.last_codec_config.clone_from(&cfg.codec_config);
            }
            Ok(StubSession {
                cfg: cfg.clone(),
                ready: VecDeque::new(),
                hidden: VecDeque::new(),
                reorder: Vec::new(),
                outstanding: 0,
                next_id: 1,
                need_key: true,
                resize: None,
            })
        }

        fn session_destroy(&mut self, session: Self::Session) {
            let mut st = self.0.borrow_mut();
            st.sessions_destroyed += 1;
            st.outstanding_at_destroy = session.outstanding + session.ready.len();
        }

        fn decode(
            &mut self,
            s: &mut Self::Session,
            data: Option<&[u8]>,
            ts: u64,
            eos: bool,
        ) -> Result<u32, (VideoError, String)> {
            let mut st = self.0.borrow_mut();
            st.decode_calls += 1;
            if st.device_lost {
                return Err((VideoError::DeviceLost, "stub: channel error".into()));
            }
            if st.inject_no_memory {
                return Err((VideoError::NoMemory, "stub: out of memory".into()));
            }
            if data.is_some() && s.resize.is_some() {
                return Err((
                    VideoError::Invalid,
                    "stub: session needs re-creation".into(),
                ));
            }
            let mut shown = 0u32;
            if let Some(d) = data {
                if d.len() < 8 || d[0] != b'N' {
                    if !d.is_empty() && d[0] == b'P' {
                        return Ok(0);
                    }
                    return Err((VideoError::Bitstream, "stub: not a stub unit".into()));
                }
                let limit = usize::try_from(s.cfg.extra_output_slots).unwrap() + st.dpb_slots;
                if s.outstanding + s.ready.len() + s.reorder.len() >= limit {
                    return Err((VideoError::Again, "stub: no free slot".into()));
                }
                let fl = d[1];
                if (fl & CORRUPT) != 0 {
                    return Err((VideoError::Bitstream, "stub: corrupt unit".into()));
                }
                if s.need_key && (fl & KEY) == 0 {
                    return Err((
                        VideoError::Bitstream,
                        "stub: first unit after flush is not a keyframe".into(),
                    ));
                }
                s.need_key = false;
                let w = u32::from(u16::from_le_bytes([d[2], d[3]]));
                let h = u32::from(u16::from_le_bytes([d[4], d[5]]));
                let poc = d[6];
                let depth = if d[7] == 0 { 8 } else { u32::from(d[7]) };
                let pic = Picture {
                    id: s.next_id,
                    timestamp: ts,
                    width: w,
                    height: h,
                    crop_width: w,
                    crop_height: h,
                    bit_depth: depth,
                    keyframe: u32::from(fl & KEY),
                    ..Picture::default()
                };
                s.next_id += 1;
                if pic.width > s.cfg.max_width || pic.height > s.cfg.max_height {
                    if (fl & KEY) != 0 {
                        s.resize = Some((pic.width, pic.height));
                        return Err((
                            VideoError::Resize,
                            "stub: keyframe larger than the session".into(),
                        ));
                    }
                    return Err((
                        VideoError::Unsupported,
                        "stub: stream larger than the session".into(),
                    ));
                }
                if s.cfg.codec.reorders() {
                    if (fl & NO_OUT) == 0 {
                        s.reorder.push((poc, pic));
                        s.reorder_out(st.reorder_depth);
                        shown = 1;
                    }
                } else if (fl & SHOWEX) != 0 {
                    let Some(mut hpic) = s.hidden.pop_front() else {
                        return Err((
                            VideoError::Bitstream,
                            "stub: show_existing without a hidden frame".into(),
                        ));
                    };
                    hpic.timestamp = ts;
                    s.ready.push_back(hpic);
                    shown = 1;
                } else if (fl & SHOW) != 0 {
                    s.ready.push_back(pic);
                    shown = 1;
                } else {
                    s.hidden.push_back(pic);
                }
            }
            if eos {
                s.reorder_out(0);
                s.hidden.clear();
            }
            Ok(shown)
        }

        fn required_size(
            &mut self,
            s: &mut Self::Session,
        ) -> Result<(u32, u32), (VideoError, String)> {
            s.resize
                .ok_or_else(|| (VideoError::Invalid, "stub: no resize pending".into()))
        }

        fn next_picture(
            &mut self,
            s: &mut Self::Session,
        ) -> Result<Option<Picture>, (VideoError, String)> {
            if self.0.borrow().device_lost {
                return Err((VideoError::DeviceLost, "stub: channel error".into()));
            }
            let Some(pic) = s.ready.pop_front() else {
                return Ok(None);
            };
            s.outstanding += 1;
            Ok(Some(pic))
        }

        fn flush(&mut self, s: &mut Self::Session) -> Result<(), (VideoError, String)> {
            s.ready.clear();
            s.hidden.clear();
            s.reorder.clear();
            s.need_key = true;
            s.resize = None;
            Ok(())
        }

        fn copy_out(
            &mut self,
            _s: &mut Self::Session,
            _pic_id: u64,
            target: &mut Target,
        ) -> Result<i32, (VideoError, String)> {
            let mut st = self.0.borrow_mut();
            st.copies += 1;
            target.acquire_fence_fd = -1;
            let fmt = VideoFormat::try_from(target.format)
                .map_err(|_err| (VideoError::Invalid, "stub: bad target format".into()))?;
            if target.dmabuf_fd[0] < 0
                || target.dmabuf_fd[1] < 0
                || (fmt == VideoFormat::Yuv420p && target.cr_dmabuf_fd < 0)
            {
                return Err((VideoError::Invalid, "stub: bad fd".into()));
            }
            st.last_copy_format = target.format;
            Ok(if st.fence_fds { 42 } else { -1 })
        }

        fn picture_hdr(
            &mut self,
            _s: &mut Self::Session,
            _pic_id: u64,
        ) -> Result<HdrMetadata, (VideoError, String)> {
            Ok(self.0.borrow().hdr)
        }

        fn picture_release(
            &mut self,
            s: &mut Self::Session,
            _pic_id: u64,
        ) -> Result<(), (VideoError, String)> {
            if s.outstanding == 0 {
                return Err((VideoError::Invalid, "stub: release without picture".into()));
            }
            s.outstanding -= 1;
            Ok(())
        }

        fn close_fence(&mut self, fd: i32) {
            self.0.borrow_mut().closed_fences.push(fd);
        }
    }

    struct TestPool {
        busy: Vec<bool>,
        fetches: usize,
        discards: usize,
        last_w: u32,
        last_h: u32,
        last_fmt: Option<VideoFormat>,
        target_fmt: u32,
    }

    impl TestPool {
        fn new(n: usize) -> Self {
            Self {
                busy: vec![false; n],
                fetches: 0,
                discards: 0,
                last_w: 0,
                last_h: 0,
                last_fmt: None,
                target_fmt: 0,
            }
        }

        fn give_back(&mut self, o: &Output) {
            if let OutputPayload::Frame { buffer, .. } = o.payload {
                let idx = usize::try_from(buffer.cookie).unwrap();
                self.busy[idx] = false;
            }
        }
    }

    impl OutputPool for TestPool {
        fn fetch(&mut self, w: u32, h: u32, fmt: VideoFormat) -> Result<OutputBuffer, PoolError> {
            self.fetches += 1;
            self.last_w = w;
            self.last_h = h;
            self.last_fmt = Some(fmt);
            for (i, busy) in self.busy.iter_mut().enumerate() {
                if !*busy {
                    *busy = true;
                    let fd = i32::try_from(10 + i).unwrap();
                    let mut target = Target {
                        dmabuf_fd: [fd, fd],
                        offset: [0, 4096],
                        pitch: [256, 256],
                        modifier: 0,
                        format: self.target_fmt,
                        width: w,
                        height: h,
                        acquire_fence_fd: -1,
                        cr_dmabuf_fd: -1,
                        cr_pitch: 0,
                        cr_offset: 0,
                    };
                    if self.target_fmt == VideoFormat::Yuv420p.as_raw() {
                        target.cr_dmabuf_fd = fd;
                        target.cr_offset = 8192;
                        target.cr_pitch = 128;
                    }
                    return Ok(OutputBuffer {
                        target,
                        cookie: u64::try_from(i).unwrap(),
                    });
                }
            }
            Err(PoolError::Again)
        }

        fn discard(&mut self, buf: &OutputBuffer) {
            self.discards += 1;
            let idx = usize::try_from(buf.cookie).unwrap();
            self.busy[idx] = false;
        }
    }

    fn make_decoder(
        state: &Rc<RefCell<StubState>>,
        codec: Codec,
        extra: u32,
    ) -> Decoder<StubBackend> {
        Decoder::create(
            StubBackend(Rc::clone(state)),
            SessionConfig {
                codec,
                max_width: 1920,
                max_height: 1088,
                bit_depth: 8,
                extra_output_slots: extra,
                codec_config: Vec::new(),
            },
        )
        .unwrap()
    }

    fn frame_info(o: &Output) -> (Picture, HdrMetadata, bool, i32) {
        match o.payload {
            OutputPayload::Frame {
                picture,
                hdr,
                size_changed,
                release_fence,
                ..
            } => (picture, hdr, size_changed, release_fence),
            OutputPayload::Empty { .. } => panic!("expected Frame output"),
        }
    }

    #[test]
    fn caps_gate_rejects_unsupported_size_and_depth() {
        let state = StubState::new();
        let av1_idx = usize::try_from(Codec::Av1.as_raw()).unwrap();
        state.borrow_mut().caps[av1_idx].supported = false;
        let cfg = SessionConfig {
            codec: Codec::Av1,
            max_width: 1920,
            max_height: 1080,
            bit_depth: 8,
            extra_output_slots: 4,
            codec_config: Vec::new(),
        };
        let err = Decoder::create(StubBackend(Rc::clone(&state)), cfg.clone()).unwrap_err();
        assert!(err.message.contains("not supported"));

        state.borrow_mut().caps[av1_idx].supported = true;
        let mut big = cfg.clone();
        big.max_width = 8192;
        let err = Decoder::create(StubBackend(Rc::clone(&state)), big).unwrap_err();
        assert!(err.message.contains("outside"));

        let mut bad_depth = cfg.clone();
        bad_depth.bit_depth = 12;
        assert!(Decoder::create(StubBackend(Rc::clone(&state)), bad_depth).is_err());

        let mut with_csd = cfg;
        with_csd.codec_config = vec![1, 2, 3];
        let dec = Decoder::create(StubBackend(Rc::clone(&state)), with_csd).unwrap();
        assert_eq!(state.borrow().last_codec_config, vec![1, 2, 3]);
        drop(dec);
        assert_eq!(state.borrow().sessions_destroyed, 1);
    }

    #[test]
    fn vp9_hidden_frames_retire_immediately() {
        let state = StubState::new();
        let mut pool = TestPool::new(8);
        let mut d = make_decoder(&state, Codec::Vp9, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 640, 360, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(!out[0].is_empty() && out[0].index == 0 && frame_info(&out[0]).2);
        pool.give_back(&out[0]);
        out.clear();

        assert_eq!(
            d.queue(
                Some(&unit(0, 640, 360, 0, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].index == 1 && out[0].is_empty());
        out.clear();

        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 640, 360, 0, 8)),
                2,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].index == 2 && !out[0].is_empty() && !frame_info(&out[0]).2);
        pool.give_back(&out[0]);
        out.clear();

        assert_eq!(
            d.queue(
                Some(&unit(SHOWEX, 640, 360, 0, 8)),
                3,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].index == 3 && !out[0].is_empty());
        pool.give_back(&out[0]);
        out.clear();

        assert_eq!(
            d.queue(None, 4, true, false, &mut pool, &mut out),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].eos && out[0].is_empty() && out[0].index == 4);
        drop(d);
        assert_eq!(state.borrow().outstanding_at_destroy, 0);
    }

    #[test]
    fn h264_reorder_and_eos_order() {
        let state = StubState::new();
        let mut pool = TestPool::new(8);
        let mut d = make_decoder(&state, Codec::H264, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(Some(&[b'P', 0x67]), 0, false, true, &mut pool, &mut out),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].is_empty() && out[0].index == 0);
        out.clear();

        let pocs = [0u8, 3, 1, 2];
        for (i, &poc) in pocs.iter().enumerate() {
            let flags = if i == 0 { KEY | SHOW } else { SHOW };
            let idx = 1 + u64::try_from(i).unwrap();
            assert_eq!(
                d.queue(
                    Some(&unit(flags, 1280, 720, poc, 8)),
                    idx,
                    false,
                    false,
                    &mut pool,
                    &mut out
                ),
                QueueStatus::Ok
            );
        }
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].index, out[1].index), (1, 3));
        for o in &out {
            pool.give_back(o);
        }
        out.clear();

        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 1280, 720, 4, 8)),
                5,
                true,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 3);
        assert_eq!((out[0].index, out[1].index, out[2].index), (4, 2, 5));
        assert!(!out[0].eos && !out[1].eos && out[2].eos && !out[2].is_empty());
    }

    #[test]
    fn flush_returns_pending_and_requires_keyframe() {
        let state = StubState::new();
        let mut pool = TestPool::new(8);
        let mut d = make_decoder(&state, Codec::Hevc, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 1280, 720, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 1280, 720, 2, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 0);
        assert_eq!(d.flush(&mut out), QueueStatus::Ok);
        let indices: BTreeSet<u64> = out
            .iter()
            .map(|o| {
                assert!(o.is_empty());
                o.index
            })
            .collect();
        assert_eq!(indices, BTreeSet::from([0, 1]));
        out.clear();

        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 1280, 720, 5, 8)),
                7,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].is_corrupt() && out[0].index == 7);
        out.clear();

        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 1280, 720, 0, 8)),
                8,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(None, 9, true, false, &mut pool, &mut out),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 2);
        assert!(out[0].index == 8 && !out[0].is_empty() && out[1].eos);
    }

    #[test]
    fn resolution_change_10bit_and_non_keyframe_oversize_error() {
        let state = StubState::new();
        let mut pool = TestPool::new(8);
        let mut d = make_decoder(&state, Codec::Av1, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 640, 360, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 640, 360, 0, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 1920, 1080, 0, 10)),
                2,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 3);
        assert!(frame_info(&out[0]).2 && !frame_info(&out[1]).2 && frame_info(&out[2]).2);
        assert_eq!(pool.last_w, 1920);
        assert_eq!(pool.last_h, 1080);
        assert_eq!(pool.last_fmt, Some(VideoFormat::P010));
        assert_eq!(state.borrow().last_copy_format, VideoFormat::P010.as_raw());

        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 4096, 2160, 0, 8)),
                3,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Error
        );
        assert!(d.error().contains("UNSUPPORTED"));
        assert!(d.error().contains("larger than the session"));
        assert_eq!(d.fatal_kind(), Some(FatalErrorKind::Unsupported));
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 640, 360, 0, 8)),
                4,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Error
        );
    }

    #[test]
    fn adaptive_upswitch_recreates_session_and_replays_csd() {
        let state = StubState::new();
        let mut pool = TestPool::new(8);
        let mut d = make_decoder(&state, Codec::Hevc, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(Some(&[b'P', 0x40]), 0, false, true, &mut pool, &mut out),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 1280, 720, 0, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 1280, 720, 1, 8)),
                2,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        for o in &out {
            pool.give_back(o);
        }
        out.clear();

        let created = state.borrow().sessions_created;
        let decodes = state.borrow().decode_calls;
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 3840, 2160, 0, 8)),
                3,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(state.borrow().sessions_created, created + 1);
        assert_eq!(state.borrow().sessions_destroyed, 1);
        assert_eq!(state.borrow().outstanding_at_destroy, 0);
        assert_eq!(state.borrow().decode_calls, decodes + 4);
        assert!(out.len() >= 2 && out[0].index == 1 && out[1].index == 2);
        for o in &out {
            pool.give_back(o);
        }
        out.clear();

        assert_eq!(
            d.queue(None, 4, true, false, &mut pool, &mut out),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 2);
        let (pic, _, size_changed, _) = frame_info(&out[0]);
        assert!(out[0].index == 3 && size_changed && pic.width == 3840 && out[1].eos);
    }

    #[test]
    fn adaptive_upswitch_resumes_after_pool_backpressure() {
        let state2 = StubState::new();
        let mut small = TestPool::new(1);
        let mut d2 = make_decoder(&state2, Codec::Vp9, 4);
        let mut out = Vec::new();
        assert_eq!(
            d2.queue(
                Some(&unit(KEY | SHOW, 1280, 720, 0, 8)),
                0,
                false,
                false,
                &mut small,
                &mut out
            ),
            QueueStatus::Ok
        );
        let held = out.pop().unwrap();
        assert_eq!(
            d2.queue(
                Some(&unit(SHOW, 1280, 720, 0, 8)),
                1,
                false,
                false,
                &mut small,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 0);
        assert_eq!(
            d2.queue(
                Some(&unit(KEY | SHOW, 2560, 1440, 0, 8)),
                2,
                false,
                false,
                &mut small,
                &mut out
            ),
            QueueStatus::Again
        );
        assert_eq!(state2.borrow().sessions_created, 1);
        small.give_back(&held);
        assert_eq!(
            d2.queue(
                Some(&unit(KEY | SHOW, 2560, 1440, 0, 8)),
                2,
                false,
                false,
                &mut small,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(state2.borrow().sessions_created, 2);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].index, 1);
        small.give_back(&out[0]);
        out.clear();
        assert_eq!(d2.drain(&mut small, &mut out), QueueStatus::Ok);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].index, 2);
        assert_eq!(frame_info(&out[0]).0.width, 2560);
    }

    #[test]
    fn non_output_unit_retires_and_hdr_converts() {
        let state = StubState::new();
        let mut pool = TestPool::new(8);
        let mut d = make_decoder(&state, Codec::Hevc, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 1280, 720, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(NO_OUT, 1280, 720, 1, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].index == 1 && out[0].is_empty());

        let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
        let hevc_hdr = HdrMetadata {
            has_mastering_display: true,
            mastering_display: MasteringDisplay {
                display_primaries_x: [13250, 7500, 34000],
                display_primaries_y: [34500, 3000, 16000],
                white_point_x: 15635,
                white_point_y: 16450,
                max_luminance: 10_000_000,
                min_luminance: 1,
            },
            has_content_light_level: true,
            max_content_light_level: 1000,
            max_pic_average_light_level: 400,
        };
        let h = hdr_static(Codec::Hevc, &hevc_hdr);
        assert!(h.present && near(h.red[0], 0.68) && near(h.red[1], 0.32));
        assert!(near(h.green[0], 0.265) && near(h.green[1], 0.69));
        assert!(near(h.blue[0], 0.15) && near(h.blue[1], 0.06));
        assert!(near(h.white[0], 0.3127) && near(h.white[1], 0.329));
        assert!(near(h.max_luminance, 1000.0) && near(h.min_luminance, 0.0001));
        assert_eq!((h.max_cll, h.max_fall), (1000.0, 400.0));
        assert!(h.same_values(&h));

        let av1_hdr = HdrMetadata {
            has_mastering_display: true,
            mastering_display: MasteringDisplay {
                display_primaries_x: [44564, 17367, 9830],
                display_primaries_y: [20972, 45220, 3932],
                white_point_x: 20493,
                white_point_y: 21561,
                max_luminance: 256_000,
                min_luminance: 2,
            },
            has_content_light_level: false,
            max_content_light_level: 0,
            max_pic_average_light_level: 0,
        };
        let ha = hdr_static(Codec::Av1, &av1_hdr);
        assert!(ha.present && near(ha.red[0], 0.68) && near(ha.green[1], 0.69));
        assert!(near(ha.max_luminance, 1000.0) && near(ha.min_luminance, 0.000_122));
        assert_eq!(ha.max_cll, 0.0);
        assert!(!hdr_static(Codec::Av1, &HdrMetadata::default()).present);
    }

    #[test]
    fn backpressure_drains_and_retries() {
        let state = StubState::new();
        state.borrow_mut().dpb_slots = 1;
        let mut pool = TestPool::new(1);
        let mut d = make_decoder(&state, Codec::Vp9, 1);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 320, 240, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        let first = out.pop().unwrap();
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 320, 240, 0, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 0);
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 320, 240, 0, 8)),
                2,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 320, 240, 0, 8)),
                3,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Again
        );
        pool.give_back(&first);
        let drain_st = d.drain(&mut pool, &mut out);
        assert_ne!(drain_st, QueueStatus::Error);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].index, 1);
        pool.give_back(&out[0]);
        out.clear();
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 320, 240, 0, 8)),
                3,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].index, 2);
        pool.give_back(&out[0]);
        out.clear();
        assert_eq!(d.drain(&mut pool, &mut out), QueueStatus::Ok);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].index, 3);
        pool.give_back(&out[0]);
        out.clear();
        assert_eq!(
            d.queue(None, 4, true, false, &mut pool, &mut out),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].eos);
        drop(d);
        assert_eq!(state.borrow().outstanding_at_destroy, 0);
    }

    #[test]
    fn device_lost_is_terminal() {
        let state = StubState::new();
        let mut pool = TestPool::new(4);
        let mut d = make_decoder(&state, Codec::Vp9, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 320, 240, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        state.borrow_mut().device_lost = true;
        assert_eq!(
            d.queue(
                Some(&unit(SHOW, 320, 240, 0, 8)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Error
        );
        assert!(d.error().contains("DEVICE_LOST") && d.error().contains("channel error"));
        assert_eq!(d.fatal_kind(), Some(FatalErrorKind::DeviceLost));
        assert_eq!(d.drain(&mut pool, &mut out), QueueStatus::Error);
    }

    #[test]
    fn front_target_format_fences_and_hdr_passthrough() {
        let state = StubState::new();
        state.borrow_mut().fence_fds = true;
        state.borrow_mut().hdr.has_mastering_display = true;
        state.borrow_mut().hdr.mastering_display.max_luminance = 10_000_000;
        state.borrow_mut().hdr.has_content_light_level = true;
        state.borrow_mut().hdr.max_content_light_level = 1000;
        let mut pool = TestPool::new(4);
        pool.target_fmt = VideoFormat::Yuv420p.as_raw();
        let mut d = make_decoder(&state, Codec::Av1, 4);
        let mut out = Vec::new();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 640, 360, 0, 8)),
                0,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Ok
        );
        assert_eq!(out.len(), 1);
        let (_, hdr, _, fence) = frame_info(&out[0]);
        assert_eq!(fence, 42);
        assert!(hdr.has_mastering_display && hdr.mastering_display.max_luminance == 10_000_000);
        assert_eq!(hdr.max_content_light_level, 1000);
        assert_eq!(pool.last_fmt, Some(VideoFormat::Nv12));
        assert_eq!(
            state.borrow().last_copy_format,
            VideoFormat::Yuv420p.as_raw()
        );
        pool.give_back(&out[0]);
        out.clear();
        assert_eq!(
            d.queue(
                Some(&unit(KEY | SHOW, 640, 360, 0, 10)),
                1,
                false,
                false,
                &mut pool,
                &mut out
            ),
            QueueStatus::Error
        );
        assert!(d.error().contains("output pool returned target format 3"));
        assert_eq!(pool.discards, 1);
    }
}
