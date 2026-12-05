// SPDX-License-Identifier: MIT
//! C ABI exported by `codec2` (`media/core/nv_c2_core.h`, generated via `cbindgen`).
//!
//! Every `extern "C"` function validates all C pointers once at entry and executes inside
//! `nv_ffi::guard` (or `nv_ffi::guard_or_abort` for void teardown functions) so no Rust panic
//! can unwind into C++. Opaque handles (`NvC2Store`, `NvC2Decoder`) carry a `FailFlag` and are
//! created with `Box::into_raw` and freed once in their matching destroy entry point.
//!
//! Threading:
//! - Pure policy/layout helpers are stateless and callable from any thread.
//! - `nv_c2_route_check` synchronises on one process-wide `Mutex<RouteTracker>`.
//! - `NvC2Store` is immutable after creation and safe to query from multiple threads.
//! - `NvC2Decoder` is single-threaded (caller serialises access).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::ptr::{self, NonNull};
use std::sync::{LazyLock, Mutex};

use codec2_logic::buffer::{GrallocHandleInfo, fetch_block_params, validate_gralloc_target};
use codec2_logic::caps::{
    Codec, CodecCaps, CodecEntry, EXIT_NO_NVDEC, NV_VIDEO_ABI_VERSION, RawCodecCaps,
    ServiceStartupDecision, supported_codecs, verify_service_startup_xml,
};
use codec2_logic::decoder::{
    Decoder, FatalErrorKind, HdrMetadata, HdrStatic, MasteringDisplay, Output, OutputBuffer,
    OutputPayload, OutputPool, Picture, PoolError, QueueStatus, SessionConfig, Target, VideoFormat,
    hdr_static,
};
use codec2_logic::policy::{
    COPY_FENCE_TIMEOUT_MS, ColorAspects, GRALLOC_USAGE_VIDEO_DECODER, MIN_INPUT_BUFFER_SIZE,
    actual_output_delay, bit_depth_hint, c2_status, c2_status_for_fatal_error, clamp_color_aspects,
    decoder_initial_max_size, map_color_aspects, max_input_buffer_size, pixel_formats,
    profiles_and_levels,
};
use codec2_logic::route::{RouteLogLevel, RouteTracker};
use codec2_sys as sys;
use nv_ffi::{FailFlag, Failable, guard, guard_or_abort};

use crate::Codec2Log;
use crate::backend::{RealVideoBackend, VideoDevice, wait_and_close_fence};

/// Return status for `nv_c2_decoder_{queue,drain,flush}`: call completed normally.
pub const NVC2_STATUS_OK: c_int = 0;
/// Return status for `nv_c2_decoder_{queue,drain}`: DPB or output pool temporarily full.
pub const NVC2_STATUS_AGAIN: c_int = 1;
/// Return status for `nv_c2_decoder_{queue,drain,flush}`: terminal session failure.
pub const NVC2_STATUS_ERROR: c_int = -1;

/// Return status for `nv_c2_store_open`: store opened with at least one supported decoder.
pub const NVC2_STORE_OK: c_int = 0;
/// Return status for `nv_c2_store_open`: GPU has no supported NVDEC decoders (capability gap).
pub const NVC2_STORE_NO_NVDEC: c_int = 3;
/// Return status for `nv_c2_store_open`: device open, ABI check, or caps query failed.
pub const NVC2_STORE_ERROR: c_int = -1;

/// Return status for `nv_c2_store_verify_xml_file`: XML matches live caps; start service.
pub const NVC2_STARTUP_START: c_int = 0;
/// Return status for `nv_c2_store_verify_xml_file`: no-decoder XML matches; log reason and exit 0.
pub const NVC2_STARTUP_EXIT_NO_NVDEC: c_int = 1;
/// Return status for `nv_c2_store_verify_xml_file`: XML missing or stale; log error and exit 1.
pub const NVC2_STARTUP_FAIL: c_int = -1;

/// Route check produced no log message (property unchanged).
pub const NVC2_ROUTE_LOG_NONE: c_int = 0;
/// Route check produced an informational log message (`ALOGI`).
pub const NVC2_ROUTE_LOG_INFO: c_int = 1;
/// Route check produced an error log message (`ALOGE`).
pub const NVC2_ROUTE_LOG_ERROR: c_int = 2;

/// `C2_OK` (`0`).
pub const NVC2_C2_OK: i32 = 0;
/// `C2_BAD_STATE` (`EPERM = 1`).
pub const NVC2_C2_BAD_STATE: i32 = 1;
/// `C2_NOT_FOUND` (`ENOENT = 2`).
pub const NVC2_C2_NOT_FOUND: i32 = 2;
/// `C2_BAD_INDEX` (`ENXIO = 6`).
pub const NVC2_C2_BAD_INDEX: i32 = 6;
/// `C2_BLOCKING` (`EWOULDBLOCK = 11`).
pub const NVC2_C2_BLOCKING: i32 = 11;
/// `C2_NO_MEMORY` (`ENOMEM = 12`).
pub const NVC2_C2_NO_MEMORY: i32 = 12;
/// `C2_CORRUPTED` (`EFAULT = 14`).
pub const NVC2_C2_CORRUPTED: i32 = 14;
/// `C2_BAD_VALUE` (`EINVAL = 22`).
pub const NVC2_C2_BAD_VALUE: i32 = 22;
/// `C2_OMITTED` (`ENOSYS = 38`).
pub const NVC2_C2_OMITTED: i32 = 38;
/// `C2_TIMED_OUT` (`ETIMEDOUT = 110`).
pub const NVC2_C2_TIMED_OUT: i32 = 110;

/// Minimum input buffer size advertised to Codec2 (`2 MiB`).
pub const NVC2_MIN_INPUT_BUFFER_SIZE: u32 = 2_097_152;
/// `BufferUsage::VIDEO_DECODER` (`1 << 22`).
pub const NVC2_GRALLOC_USAGE_VIDEO_DECODER: u64 = 4_194_304;
/// Copy-out `sync_file` wait timeout in milliseconds.
pub const NVC2_COPY_FENCE_TIMEOUT_MS: c_int = 2000;
/// Store component rank.
pub const NVC2_COMPONENT_RANK: u32 = 16;

// Pin every literal exported for cbindgen against its canonical definition in `codec2-logic`.
const _: () = {
    assert!(NVC2_STORE_NO_NVDEC == EXIT_NO_NVDEC);
    assert!(NVC2_C2_OK == c2_status::OK);
    assert!(NVC2_C2_BAD_STATE == c2_status::BAD_STATE);
    assert!(NVC2_C2_NOT_FOUND == c2_status::NOT_FOUND);
    assert!(NVC2_C2_BAD_INDEX == c2_status::BAD_INDEX);
    assert!(NVC2_C2_BLOCKING == c2_status::BLOCKING);
    assert!(NVC2_C2_NO_MEMORY == c2_status::NO_MEMORY);
    assert!(NVC2_C2_CORRUPTED == c2_status::CORRUPTED);
    assert!(NVC2_C2_BAD_VALUE == c2_status::BAD_VALUE);
    assert!(NVC2_C2_OMITTED == c2_status::OMITTED);
    assert!(NVC2_C2_TIMED_OUT == c2_status::TIMED_OUT);
    assert!(NVC2_MIN_INPUT_BUFFER_SIZE == MIN_INPUT_BUFFER_SIZE);
    assert!(NVC2_GRALLOC_USAGE_VIDEO_DECODER == GRALLOC_USAGE_VIDEO_DECODER);
    assert!(NVC2_COPY_FENCE_TIMEOUT_MS == COPY_FENCE_TIMEOUT_MS);
    assert!(NVC2_COMPONENT_RANK == codec2_logic::policy::COMPONENT_RANK);
};

/// Validated GPU capabilities for one codec, plus even-aligned 4:2:0 display bounds.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvC2Caps {
    /// `enum NvVideoCodec`.
    pub codec: u32,
    /// Non-zero when supported.
    pub supported: u32,
    /// Maximum coded width.
    pub max_width: u32,
    /// Maximum coded height.
    pub max_height: u32,
    /// Minimum coded width.
    pub min_width: u32,
    /// Minimum coded height.
    pub min_height: u32,
    /// Supported luma bit-depth bitmask.
    pub bit_depth_mask: u32,
    /// Non-zero when 4:2:0 only.
    pub chroma_420_only: u32,
    /// Codec-specific maximum level indication.
    pub max_level: u32,
    /// Even-aligned minimum display width.
    pub min_even_width: u32,
    /// Even-aligned minimum display height.
    pub min_even_height: u32,
    /// Even-aligned maximum display width.
    pub max_even_width: u32,
    /// Even-aligned maximum display height.
    pub max_even_height: u32,
}

/// One advertised Codec2 decoder entry. `name` and `mime` point to static NUL-terminated strings.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvC2CodecEntry {
    /// `enum NvVideoCodec`.
    pub codec: u32,
    /// Component name (`c2.nvprolapse.<x>.decoder`).
    pub name: *const c_char,
    /// MIME type.
    pub mime: *const c_char,
    /// Validated GPU capabilities.
    pub caps: NvC2Caps,
    /// `C2PortActualDelayTuning` output delay.
    pub actual_output_delay: u32,
    /// True for reordering codecs (H.264/HEVC).
    pub reorders: bool,
    /// True when out-of-band CSD is passed at session creation.
    pub uses_csd_at_create: bool,
}

/// Metadata reported when opening an `NvC2Store`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvC2StoreInfo {
    /// NVDEC engine class (`0` if unsupported).
    pub nvdec_class: u32,
    /// Usable NVDEC engine count.
    pub nvdec_engines: u32,
    /// Number of supported decoders advertised by this store.
    pub codec_count: usize,
    /// NUL-terminated GPU name.
    pub name: [c_char; 64],
}

/// Supported `C2Config::profile_t` and `C2Config::level_t` lists for one codec.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvC2ProfileLevelList {
    /// Supported `C2Config::profile_t` values (`0..profile_count`).
    pub profiles: [u32; 8],
    /// Number of valid entries in `profiles`.
    pub profile_count: usize,
    /// Supported `C2Config::level_t` values (`0..level_count`).
    pub levels: [u32; 32],
    /// Number of valid entries in `levels`.
    pub level_count: usize,
    /// Default `C2Config::profile_t`.
    pub default_profile: u32,
    /// Default `C2Config::level_t`.
    pub default_level: u32,
}

/// Supported HAL pixel formats for one codec.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvC2PixelFormatList {
    /// Supported `HAL_PIXEL_FORMAT_*` values (`0..count`).
    pub formats: [u32; 4],
    /// Number of valid entries in `formats`.
    pub count: usize,
}

/// Codec2 color aspects (`C2Color::{range,primaries,transfer,matrix}_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvC2ColorAspects {
    /// `C2Color::range_t`.
    pub range: u32,
    /// `C2Color::primaries_t`.
    pub primaries: u32,
    /// `C2Color::transfer_t`.
    pub transfer: u32,
    /// `C2Color::matrix_t`.
    pub matrix: u32,
}

/// HDR static metadata in Codec2 units (`C2HdrStaticMetadataStruct`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NvC2HdrStatic {
    /// True when either mastering display or content light levels were declared.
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

/// Parameters for `C2BlockPool::fetchGraphicBlock`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvC2BlockFetchParams {
    /// Aligned block width in pixels.
    pub block_width: u32,
    /// Even-aligned block height in pixels.
    pub block_height: u32,
    /// Android `HAL_PIXEL_FORMAT_*` value.
    pub hal_format: u32,
    /// True when `C2MemoryUsage::CPU_READ` must be requested.
    pub cpu_read: bool,
    /// True when the fetched block is Android YV12 written as `NV_VIDEO_FORMAT_YUV420P`.
    pub is_yv12: bool,
}

/// Fields extracted from `cros_gralloc_handle` for layout validation.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvC2GrallocHandle {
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
    /// Plane 0 and plane 1 dma-buf fds.
    pub fds: [c_int; 2],
    /// Plane 0 and plane 1 byte strides.
    pub strides: [u32; 2],
    /// Plane 0 and plane 1 byte offsets.
    pub offsets: [u32; 2],
    /// DRM format modifier.
    pub format_modifier: u64,
    /// Total allocated byte size.
    pub total_size: u64,
}

/// Destination dma-buf layout passed between the output pool and `nv_video_copy_out`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvC2Target {
    /// Plane 0 (Y) and plane 1 (`CbCr` / Cb) dma-buf fds.
    pub dmabuf_fd: [c_int; 2],
    /// Plane 0 and plane 1 byte offsets.
    pub offset: [u64; 2],
    /// Plane 0 and plane 1 byte pitches.
    pub pitch: [u32; 2],
    /// DRM format modifier (`0` = LINEAR).
    pub modifier: u64,
    /// `enum NvVideoFormat` (`0` = inherit picture format).
    pub format: u32,
    /// Buffer width in pixels.
    pub width: u32,
    /// Buffer height in pixels.
    pub height: u32,
    /// Acquire `sync_file` fd (`-1` if none).
    pub acquire_fence_fd: c_int,
    /// Cr plane dma-buf fd (planar YUV420P only).
    pub cr_dmabuf_fd: c_int,
    /// Cr plane pitch in bytes.
    pub cr_pitch: u32,
    /// Cr plane byte offset.
    pub cr_offset: u64,
}

/// Destination output buffer supplied by the front's pool callback.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvC2OutputBuffer {
    /// Target dma-buf layout.
    pub target: NvC2Target,
    /// Front-owned opaque buffer cookie.
    pub cookie: u64,
}

/// Decoded picture metadata returned in [`NvC2Output`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvC2Picture {
    /// Opaque picture identifier.
    pub id: u64,
    /// Input unit timestamp / frame index.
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
    /// Non-zero for keyframes.
    pub keyframe: u32,
}

/// Coded HDR static metadata returned in [`NvC2Output`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvC2HdrMetadata {
    /// Non-zero when mastering display fields are valid.
    pub has_mastering_display: u32,
    /// Coded display primary X coordinates.
    pub display_primaries_x: [u16; 3],
    /// Coded display primary Y coordinates.
    pub display_primaries_y: [u16; 3],
    /// Coded white point X coordinate.
    pub white_point_x: u16,
    /// Coded white point Y coordinate.
    pub white_point_y: u16,
    /// Coded maximum luminance.
    pub max_luminance: u32,
    /// Coded minimum luminance.
    pub min_luminance: u32,
    /// Non-zero when content light level fields are valid.
    pub has_content_light_level: u32,
    /// Maximum content light level in cd/m^2.
    pub max_content_light_level: u32,
    /// Maximum frame-average light level in cd/m^2.
    pub max_pic_average_light_level: u32,
}

/// One completed output unit returned by `nv_c2_decoder_{queue,drain,flush}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvC2Output {
    /// Input unit frame index.
    pub index: u64,
    /// True when no picture was produced for this unit.
    pub empty: bool,
    /// True when the input unit failed bitstream decoding.
    pub corrupt: bool,
    /// True for the end-of-stream marker output.
    pub eos: bool,
    /// True on the first picture with a new display crop size.
    pub size_changed: bool,
    /// Destination buffer (valid when `!empty`).
    pub buffer: NvC2OutputBuffer,
    /// Copy-out `sync_file` release fence owned by the receiver (`-1` if none).
    pub release_fence: c_int,
    /// Decoded picture metadata (valid when `!empty`).
    pub picture: NvC2Picture,
    /// Coded HDR static metadata (valid when `!empty`).
    pub hdr: NvC2HdrMetadata,
}

/// Configuration for `nv_c2_decoder_create`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvC2DecoderConfig {
    /// `enum NvVideoCodec`.
    pub codec: u32,
    /// Initial maximum coded width.
    pub max_width: u32,
    /// Initial maximum coded height.
    pub max_height: u32,
    /// Expected luma bit depth (8 or 10).
    pub bit_depth: u32,
    /// Extra output slots beyond the DPB.
    pub extra_output_slots: u32,
    /// Optional out-of-band codec config pointer (may be null when `codec_config_len == 0`).
    pub codec_config: *const u8,
    /// Byte length of `codec_config`.
    pub codec_config_len: usize,
}

/// Output buffer pool callbacks supplied by C/C++ during `nv_c2_decoder_{queue,drain}`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvC2PoolCallbacks {
    /// Opaque context pointer passed back to `fetch` and `discard`.
    pub user_data: *mut c_void,
    /// Fetch an output buffer of at least `width x height` in `format`.
    /// Returns `0` on success, `-EAGAIN` when no buffer is free, `-ENOMEM` on OOM, or another
    /// negative errno on fatal pool failure.
    pub fetch: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            width: u32,
            height: u32,
            format: u32,
            out: *mut NvC2OutputBuffer,
        ) -> c_int,
    >,
    /// Return a fetched buffer that was not copied into.
    pub discard: Option<unsafe extern "C" fn(user_data: *mut c_void, buf: *const NvC2OutputBuffer)>,
}

/// Struct size table returned by `nv_c2_abi_sizes` for C-header ABI tests.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvC2AbiSizes {
    /// `sizeof(NvC2Caps)`.
    pub caps: usize,
    /// `sizeof(NvC2CodecEntry)`.
    pub codec_entry: usize,
    /// `sizeof(NvC2StoreInfo)`.
    pub store_info: usize,
    /// `sizeof(NvC2ProfileLevelList)`.
    pub profile_level_list: usize,
    /// `sizeof(NvC2PixelFormatList)`.
    pub pixel_format_list: usize,
    /// `sizeof(NvC2ColorAspects)`.
    pub color_aspects: usize,
    /// `sizeof(NvC2HdrStatic)`.
    pub hdr_static: usize,
    /// `sizeof(NvC2BlockFetchParams)`.
    pub block_fetch_params: usize,
    /// `sizeof(NvC2GrallocHandle)`.
    pub gralloc_handle: usize,
    /// `sizeof(NvC2Target)`.
    pub target: usize,
    /// `sizeof(NvC2OutputBuffer)`.
    pub output_buffer: usize,
    /// `sizeof(NvC2Picture)`.
    pub picture: usize,
    /// `sizeof(NvC2HdrMetadata)`.
    pub hdr_metadata: usize,
    /// `sizeof(NvC2Output)`.
    pub output: usize,
    /// `sizeof(NvC2DecoderConfig)`.
    pub decoder_config: usize,
    /// `sizeof(NvC2PoolCallbacks)`.
    pub pool_callbacks: usize,
}

/// Opaque store handle owning the open `NvVideoDevice` and probed codec list.
#[derive(Debug)]
pub struct NvC2Store {
    device: VideoDevice,
    entries: Vec<CodecEntry>,
    fail: FailFlag,
}

impl Failable for NvC2Store {
    fn failed(&self) -> bool {
        self.fail.is_set()
    }
    fn mark_failed(&self) {
        self.fail.set();
    }
}

#[derive(Debug, Default)]
struct FailSlot(FailFlag);

impl Failable for FailSlot {
    fn failed(&self) -> bool {
        self.0.is_set()
    }
    fn mark_failed(&self) {
        self.0.set();
    }
}

#[derive(Debug)]
struct DecoderState {
    inner: Decoder<RealVideoBackend>,
    /// Reusable buffer of Rust outputs (zero heap allocation per frame after warmup).
    scratch: Vec<Output>,
    /// Reusable buffer of C-ABI outputs returned as a borrowed slice to the caller.
    outputs: Vec<NvC2Output>,
    /// Cached NUL-terminated error message for `nv_c2_decoder_last_error`.
    last_error: CString,
}

impl DecoderState {
    fn sync_error(&mut self) {
        let text = self.inner.error();
        if text.is_empty() {
            return;
        }
        let sanitized = text.replace('\0', "\u{fffd}");
        if let Ok(cstr) = CString::new(sanitized) {
            self.last_error = cstr;
        }
    }

    fn export_outputs(&mut self) {
        self.outputs.clear();
        for o in &self.scratch {
            self.outputs.push(c_output_from_rust(*o));
        }
    }
}

/// Opaque decoder handle wrapping `Decoder<RealVideoBackend>` with preallocated output storage.
#[derive(Debug)]
pub struct NvC2Decoder {
    fail: FailSlot,
    state: DecoderState,
}

impl Failable for NvC2Decoder {
    fn failed(&self) -> bool {
        self.fail.failed()
    }
    fn mark_failed(&self) {
        self.fail.mark_failed();
    }
}

static ROUTE_TRACKER: LazyLock<Mutex<RouteTracker>> =
    LazyLock::new(|| Mutex::new(RouteTracker::default()));

const fn as_failable<T: Failable>(v: &T) -> &dyn Failable {
    v
}

/// Copy a UTF-8 string into a caller-supplied C buffer with guaranteed NUL termination.
///
/// # Safety
/// If `buf` is non-null and `cap > 0`, `buf` must be valid for `cap` writable bytes.
unsafe fn write_c_string(buf: *mut c_char, cap: usize, text: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = text.as_bytes();
    let max_copy = cap - 1;
    let mut written = 0usize;
    for &b in bytes.iter().take(max_copy) {
        let ch = if b == 0 { b'?' } else { b };
        let dst_ch = c_char::from_ne_bytes([ch]);
        // SAFETY: `written < max_copy < cap` and `buf` spans `cap` bytes.
        let slot = unsafe { buf.add(written) };
        // SAFETY: `slot` is inside the caller's writable `cap`-byte buffer.
        unsafe { slot.write(dst_ch) };
        written += 1;
    }
    // SAFETY: `written <= cap - 1 < cap` and `buf` spans `cap` bytes.
    let nul_slot = unsafe { buf.add(written) };
    // SAFETY: `nul_slot` is inside the caller's writable `cap`-byte buffer.
    unsafe { nul_slot.write(0) };
}

fn codec_name_cstr(codec: Codec) -> *const c_char {
    match codec {
        Codec::Vp9 => c"c2.nvprolapse.vp9.decoder".as_ptr(),
        Codec::Av1 => c"c2.nvprolapse.av1.decoder".as_ptr(),
        Codec::Hevc => c"c2.nvprolapse.hevc.decoder".as_ptr(),
        Codec::H264 => c"c2.nvprolapse.avc.decoder".as_ptr(),
    }
}

fn codec_mime_cstr(codec: Codec) -> *const c_char {
    match codec {
        Codec::Vp9 => c"video/x-vnd.on2.vp9".as_ptr(),
        Codec::Av1 => c"video/av01".as_ptr(),
        Codec::Hevc => c"video/hevc".as_ptr(),
        Codec::H264 => c"video/avc".as_ptr(),
    }
}

fn c_caps_from_rust(codec: Codec, caps: &CodecCaps) -> NvC2Caps {
    let (min_even_width, min_even_height, max_even_width, max_even_height) =
        caps.even_size_bounds();
    NvC2Caps {
        codec: codec.as_raw(),
        supported: 1,
        max_width: caps.max_width(),
        max_height: caps.max_height(),
        min_width: caps.min_width(),
        min_height: caps.min_height(),
        bit_depth_mask: caps.bit_depth_mask(),
        chroma_420_only: u32::from(caps.chroma_420_only()),
        max_level: caps.max_level(),
        min_even_width,
        min_even_height,
        max_even_width,
        max_even_height,
    }
}

fn c_entry_from_rust(entry: &CodecEntry) -> NvC2CodecEntry {
    NvC2CodecEntry {
        codec: entry.codec.as_raw(),
        name: codec_name_cstr(entry.codec),
        mime: codec_mime_cstr(entry.codec),
        caps: c_caps_from_rust(entry.codec, &entry.caps),
        actual_output_delay: actual_output_delay(entry.codec),
        reorders: entry.codec.reorders(),
        uses_csd_at_create: entry.codec.uses_csd_at_create(),
    }
}

fn rust_caps_from_c(raw: &NvC2Caps) -> Option<(Codec, CodecCaps)> {
    let codec = Codec::try_from(raw.codec).ok()?;
    let caps = CodecCaps::validate(
        codec,
        RawCodecCaps {
            supported: raw.supported != 0,
            max_width: raw.max_width,
            max_height: raw.max_height,
            min_width: raw.min_width,
            min_height: raw.min_height,
            bit_depth_mask: raw.bit_depth_mask,
            chroma_420_only: raw.chroma_420_only != 0,
            max_level: raw.max_level,
        },
    )
    .ok()?;
    Some((codec, caps))
}

fn c_target_from_rust(t: Target) -> NvC2Target {
    NvC2Target {
        dmabuf_fd: t.dmabuf_fd,
        offset: t.offset,
        pitch: t.pitch,
        modifier: t.modifier,
        format: t.format,
        width: t.width,
        height: t.height,
        acquire_fence_fd: t.acquire_fence_fd,
        cr_dmabuf_fd: t.cr_dmabuf_fd,
        cr_pitch: t.cr_pitch,
        cr_offset: t.cr_offset,
    }
}

fn rust_target_from_c(t: NvC2Target) -> Target {
    Target {
        dmabuf_fd: t.dmabuf_fd,
        offset: t.offset,
        pitch: t.pitch,
        modifier: t.modifier,
        format: t.format,
        width: t.width,
        height: t.height,
        acquire_fence_fd: t.acquire_fence_fd,
        cr_dmabuf_fd: t.cr_dmabuf_fd,
        cr_pitch: t.cr_pitch,
        cr_offset: t.cr_offset,
    }
}

fn c_picture_from_rust(p: Picture) -> NvC2Picture {
    NvC2Picture {
        id: p.id,
        timestamp: p.timestamp,
        width: p.width,
        height: p.height,
        crop_left: p.crop_left,
        crop_top: p.crop_top,
        crop_width: p.crop_width,
        crop_height: p.crop_height,
        bit_depth: p.bit_depth,
        color_primaries: p.color_primaries,
        transfer: p.transfer,
        matrix: p.matrix,
        full_range: p.full_range,
        keyframe: p.keyframe,
    }
}

fn c_hdr_meta_from_rust(m: HdrMetadata) -> NvC2HdrMetadata {
    NvC2HdrMetadata {
        has_mastering_display: u32::from(m.has_mastering_display),
        display_primaries_x: m.mastering_display.display_primaries_x,
        display_primaries_y: m.mastering_display.display_primaries_y,
        white_point_x: m.mastering_display.white_point_x,
        white_point_y: m.mastering_display.white_point_y,
        max_luminance: m.mastering_display.max_luminance,
        min_luminance: m.mastering_display.min_luminance,
        has_content_light_level: u32::from(m.has_content_light_level),
        max_content_light_level: m.max_content_light_level,
        max_pic_average_light_level: m.max_pic_average_light_level,
    }
}

fn rust_hdr_meta_from_c(m: &NvC2HdrMetadata) -> HdrMetadata {
    HdrMetadata {
        has_mastering_display: m.has_mastering_display != 0,
        mastering_display: MasteringDisplay {
            display_primaries_x: m.display_primaries_x,
            display_primaries_y: m.display_primaries_y,
            white_point_x: m.white_point_x,
            white_point_y: m.white_point_y,
            max_luminance: m.max_luminance,
            min_luminance: m.min_luminance,
        },
        has_content_light_level: m.has_content_light_level != 0,
        max_content_light_level: m.max_content_light_level,
        max_pic_average_light_level: m.max_pic_average_light_level,
    }
}

fn c_hdr_static_from_rust(h: HdrStatic) -> NvC2HdrStatic {
    NvC2HdrStatic {
        present: h.present,
        red: h.red,
        green: h.green,
        blue: h.blue,
        white: h.white,
        max_luminance: h.max_luminance,
        min_luminance: h.min_luminance,
        max_cll: h.max_cll,
        max_fall: h.max_fall,
    }
}

fn rust_hdr_static_from_c(h: &NvC2HdrStatic) -> HdrStatic {
    HdrStatic {
        present: h.present,
        red: h.red,
        green: h.green,
        blue: h.blue,
        white: h.white,
        max_luminance: h.max_luminance,
        min_luminance: h.min_luminance,
        max_cll: h.max_cll,
        max_fall: h.max_fall,
    }
}

fn c_output_from_rust(o: Output) -> NvC2Output {
    let default_buf = NvC2OutputBuffer {
        target: c_target_from_rust(Target::default()),
        cookie: 0,
    };
    match o.payload {
        OutputPayload::Empty { corrupt } => NvC2Output {
            index: o.index,
            empty: true,
            corrupt,
            eos: o.eos,
            size_changed: false,
            buffer: default_buf,
            release_fence: -1,
            picture: NvC2Picture::default(),
            hdr: NvC2HdrMetadata::default(),
        },
        OutputPayload::Frame {
            buffer,
            release_fence,
            picture,
            hdr,
            size_changed,
        } => NvC2Output {
            index: o.index,
            empty: false,
            corrupt: false,
            eos: o.eos,
            size_changed,
            buffer: NvC2OutputBuffer {
                target: c_target_from_rust(buffer.target),
                cookie: buffer.cookie,
            },
            release_fence,
            picture: c_picture_from_rust(picture),
            hdr: c_hdr_meta_from_rust(hdr),
        },
    }
}

fn queue_status_to_c(st: QueueStatus) -> c_int {
    match st {
        QueueStatus::Ok => NVC2_STATUS_OK,
        QueueStatus::Again => NVC2_STATUS_AGAIN,
        QueueStatus::Error => NVC2_STATUS_ERROR,
    }
}

struct CallbackPool {
    cbs: NvC2PoolCallbacks,
}

impl OutputPool for CallbackPool {
    fn fetch(
        &mut self,
        width: u32,
        height: u32,
        format: VideoFormat,
    ) -> Result<OutputBuffer, PoolError> {
        let Some(fetch_fn) = self.cbs.fetch else {
            return Err(PoolError::Failed(-22));
        };
        let mut raw = NvC2OutputBuffer {
            target: c_target_from_rust(Target::default()),
            cookie: 0,
        };
        // SAFETY: `fetch_fn` and `user_data` were supplied by the caller for the duration of
        // `nv_c2_decoder_{queue,drain}`; `raw` is a valid writable stack local.
        let rc = unsafe {
            fetch_fn(
                self.cbs.user_data,
                width,
                height,
                format.as_raw(),
                &raw mut raw,
            )
        };
        let neg_eagain = -i32::try_from(sys::EAGAIN).expect("EAGAIN fits i32");
        let neg_enomem = -i32::try_from(sys::ENOMEM).expect("ENOMEM fits i32");
        if rc == 0 {
            Ok(OutputBuffer {
                target: rust_target_from_c(raw.target),
                cookie: raw.cookie,
            })
        } else if rc == neg_eagain {
            Err(PoolError::Again)
        } else if rc == neg_enomem {
            Err(PoolError::NoMemory(rc))
        } else {
            Err(PoolError::Failed(rc))
        }
    }

    fn discard(&mut self, buf: &OutputBuffer) {
        if let Some(discard_fn) = self.cbs.discard {
            let raw = NvC2OutputBuffer {
                target: c_target_from_rust(buf.target),
                cookie: buf.cookie,
            };
            // SAFETY: `discard_fn` and `user_data` are valid for the duration of the call; `raw`
            // is a valid readable stack local.
            unsafe { discard_fn(self.cbs.user_data, &raw const raw) };
        }
    }
}

/// Recover a shared reference to a live [`NvC2Store`] pointer, rejecting null.
///
/// # Safety
/// If non-null, `ptr` must point to a live `NvC2Store` created by [`nv_c2_store_open`].
unsafe fn store_ref<'a>(ptr: *const NvC2Store) -> Option<&'a NvC2Store> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Non-null and valid per caller contract; immutable after open.
    Some(unsafe { &*ptr })
}

/// Recover a mutable reference to a live [`NvC2Decoder`] pointer, rejecting null.
///
/// # Safety
/// If non-null, `ptr` must point to a live `NvC2Decoder` created by [`nv_c2_decoder_create`]
/// with exclusive access for the duration of the call.
unsafe fn decoder_mut<'a>(ptr: *mut NvC2Decoder) -> Option<&'a mut NvC2Decoder> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Non-null and exclusively borrowed per single-threaded decoder contract.
    Some(unsafe { &mut *ptr })
}

/// Return the Rust-side sizes of every exported `#[repr(C)]` struct for C ABI tests.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_abi_sizes() -> NvC2AbiSizes {
    guard_or_abort::<Codec2Log, _>("nv_c2_abi_sizes", || NvC2AbiSizes {
        caps: size_of::<NvC2Caps>(),
        codec_entry: size_of::<NvC2CodecEntry>(),
        store_info: size_of::<NvC2StoreInfo>(),
        profile_level_list: size_of::<NvC2ProfileLevelList>(),
        pixel_format_list: size_of::<NvC2PixelFormatList>(),
        color_aspects: size_of::<NvC2ColorAspects>(),
        hdr_static: size_of::<NvC2HdrStatic>(),
        block_fetch_params: size_of::<NvC2BlockFetchParams>(),
        gralloc_handle: size_of::<NvC2GrallocHandle>(),
        target: size_of::<NvC2Target>(),
        output_buffer: size_of::<NvC2OutputBuffer>(),
        picture: size_of::<NvC2Picture>(),
        hdr_metadata: size_of::<NvC2HdrMetadata>(),
        output: size_of::<NvC2Output>(),
        decoder_config: size_of::<NvC2DecoderConfig>(),
        pool_callbacks: size_of::<NvC2PoolCallbacks>(),
    })
}

/// Open the GPU device, verify ABI version, and query every supported codec.
///
/// Ownership: on `NVC2_STORE_OK` (0) or `NVC2_STORE_NO_NVDEC` (3), `*out_store` receives a
/// heap-allocated handle that the caller must release once with [`nv_c2_store_close`]. On
/// `NVC2_STORE_ERROR` (-1), `*out_store` is set to null and `err_buf` receives a NUL-terminated
/// diagnostic message.
///
/// # Safety
/// `out_store` must be a valid writable pointer; if `out_info` is non-null it must be writable;
/// if `err_buf` is non-null it must be writable for `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_open(
    out_store: *mut *mut NvC2Store,
    out_info: *mut NvC2StoreInfo,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    guard::<Codec2Log, _>(
        "nv_c2_store_open",
        None,
        || NVC2_STORE_ERROR,
        || {
            if out_store.is_null() {
                // SAFETY: `err_buf`/`err_cap` validated by caller contract.
                unsafe { write_c_string(err_buf, err_cap, "nv_c2_store_open: null out_store") };
                return NVC2_STORE_ERROR;
            }
            // SAFETY: `out_store` is non-null and writable per caller contract.
            unsafe { out_store.write(ptr::null_mut()) };

            let device = match VideoDevice::open() {
                Ok(dev) => dev,
                Err((rc, detail)) => {
                    let msg = format!("nv_video_device_open failed ({rc}): {detail}");
                    // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                    unsafe { write_c_string(err_buf, err_cap, &msg) };
                    return NVC2_STORE_ERROR;
                }
            };
            let info = device.info();
            if info.abi_version != NV_VIDEO_ABI_VERSION {
                let msg = format!(
                    "nv_video backend ABI {}, this service was built for {NV_VIDEO_ABI_VERSION}",
                    info.abi_version
                );
                // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                unsafe { write_c_string(err_buf, err_cap, &msg) };
                return NVC2_STORE_ERROR;
            }
            let entries = if info.nvdec_class == 0 {
                Vec::new()
            } else {
                match supported_codecs(|codec| device.query_caps(codec)) {
                    Ok(entries) => entries,
                    Err(err) => {
                        let msg = err.to_string();
                        // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                        unsafe { write_c_string(err_buf, err_cap, &msg) };
                        return NVC2_STORE_ERROR;
                    }
                }
            };
            let status = if entries.is_empty() {
                NVC2_STORE_NO_NVDEC
            } else {
                NVC2_STORE_OK
            };
            if !out_info.is_null() {
                let mut name_buf: [c_char; 64] = [0; 64];
                // SAFETY: `name_buf` is a 64-byte stack array.
                unsafe { write_c_string(name_buf.as_mut_ptr(), name_buf.len(), &info.name) };
                let c_info = NvC2StoreInfo {
                    nvdec_class: info.nvdec_class,
                    nvdec_engines: info.nvdec_engines,
                    codec_count: entries.len(),
                    name: name_buf,
                };
                // SAFETY: `out_info` is non-null and writable per caller contract.
                unsafe { out_info.write(c_info) };
            }
            let boxed = Box::new(NvC2Store {
                device,
                entries,
                fail: FailFlag::default(),
            });
            // SAFETY: `out_store` is non-null and writable per caller contract.
            unsafe { out_store.write(Box::into_raw(boxed)) };
            status
        },
    )
}

/// Destroy an [`NvC2Store`] returned by [`nv_c2_store_open`] (no-op on null).
///
/// Ownership: consumes `store`. All decoders created from `store`'s device must be destroyed first.
///
/// # Safety
/// `store` must be null or a pointer previously returned by [`nv_c2_store_open`] and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_close(store: *mut NvC2Store) {
    guard_or_abort::<Codec2Log, _>("nv_c2_store_close", || {
        if store.is_null() {
            return;
        }
        // SAFETY: `store` was created by `Box::into_raw` in `nv_c2_store_open` and is freed once.
        drop(unsafe { Box::from_raw(store) });
    });
}

/// Return the underlying `NvVideoDevice*` owned by `store` (borrows `store`'s lifetime).
///
/// # Safety
/// `store` must be null or a live pointer returned by [`nv_c2_store_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_device(store: *const NvC2Store) -> *mut sys::NvVideoDevice {
    // SAFETY: Caller guarantees `store` is null or live.
    let s = unsafe { store_ref(store) };
    guard::<Codec2Log, _>(
        "nv_c2_store_device",
        s.map(as_failable),
        ptr::null_mut,
        || s.map_or(ptr::null_mut(), |v| v.device.as_ptr()),
    )
}

/// Return the number of supported codecs advertised by `store`.
///
/// # Safety
/// `store` must be null or a live pointer returned by [`nv_c2_store_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_count(store: *const NvC2Store) -> usize {
    // SAFETY: Caller guarantees `store` is null or live.
    let s = unsafe { store_ref(store) };
    guard::<Codec2Log, _>(
        "nv_c2_store_count",
        s.map(as_failable),
        || 0,
        || s.map_or(0, |v| v.entries.len()),
    )
}

/// Copy the `index`-th supported codec entry into `*out`, returning `true` when in bounds.
///
/// # Safety
/// `store` must be null or live; `out` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_entry(
    store: *const NvC2Store,
    index: usize,
    out: *mut NvC2CodecEntry,
) -> bool {
    // SAFETY: Caller guarantees `store` is null or live.
    let s = unsafe { store_ref(store) };
    guard::<Codec2Log, _>(
        "nv_c2_store_entry",
        s.map(as_failable),
        || false,
        || {
            let Some(s) = s else {
                return false;
            };
            if out.is_null() {
                return false;
            }
            let Some(entry) = s.entries.get(index) else {
                return false;
            };
            // SAFETY: `out` is non-null and writable per caller contract.
            unsafe { out.write(c_entry_from_rust(entry)) };
            true
        },
    )
}

/// Look up a supported codec entry by component `name` (`c2.nvprolapse.<x>.decoder`).
///
/// # Safety
/// `store` must be null or live; `name` must be null or a NUL-terminated C string; `out` must be
/// null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_find(
    store: *const NvC2Store,
    name: *const c_char,
    out: *mut NvC2CodecEntry,
) -> bool {
    // SAFETY: Caller guarantees `store` is null or live.
    let s = unsafe { store_ref(store) };
    guard::<Codec2Log, _>(
        "nv_c2_store_find",
        s.map(as_failable),
        || false,
        || {
            let Some(s) = s else {
                return false;
            };
            if name.is_null() || out.is_null() {
                return false;
            }
            // SAFETY: `name` is non-null and NUL-terminated per caller contract.
            let Ok(name_str) = unsafe { CStr::from_ptr(name) }.to_str() else {
                return false;
            };
            let Some(entry) = s.entries.iter().find(|e| e.name() == name_str) else {
                return false;
            };
            // SAFETY: `out` is non-null and writable per caller contract.
            unsafe { out.write(c_entry_from_rust(entry)) };
            true
        },
    )
}

/// Read `xml_path` and verify it against the live GPU caps in `store`.
///
/// Returns `NVC2_STARTUP_START` (0), `NVC2_STARTUP_EXIT_NO_NVDEC` (1), or `NVC2_STARTUP_FAIL` (-1).
/// On `EXIT_NO_NVDEC` or `FAIL`, writes the NUL-terminated diagnostic message into `msg_buf`.
///
/// # Safety
/// `store` must be null or live; `xml_path` must be a valid NUL-terminated C string; if `msg_buf`
/// is non-null it must be writable for `msg_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_store_verify_xml_file(
    store: *const NvC2Store,
    xml_path: *const c_char,
    msg_buf: *mut c_char,
    msg_cap: usize,
) -> c_int {
    // SAFETY: Caller guarantees `store` is null or live.
    let s = unsafe { store_ref(store) };
    guard::<Codec2Log, _>(
        "nv_c2_store_verify_xml_file",
        s.map(as_failable),
        || NVC2_STARTUP_FAIL,
        || {
            let Some(s) = s else {
                // SAFETY: `msg_buf`/`msg_cap` valid per caller contract.
                unsafe { write_c_string(msg_buf, msg_cap, "null store") };
                return NVC2_STARTUP_FAIL;
            };
            if xml_path.is_null() {
                // SAFETY: `msg_buf`/`msg_cap` valid per caller contract.
                unsafe { write_c_string(msg_buf, msg_cap, "null xml_path") };
                return NVC2_STARTUP_FAIL;
            }
            // SAFETY: `xml_path` is non-null and NUL-terminated per caller contract.
            let Ok(path_str) = unsafe { CStr::from_ptr(xml_path) }.to_str() else {
                // SAFETY: `msg_buf`/`msg_cap` valid per caller contract.
                unsafe { write_c_string(msg_buf, msg_cap, "non-UTF-8 xml_path") };
                return NVC2_STARTUP_FAIL;
            };
            let have = fs::read_to_string(path_str).ok();
            let info = s.device.info();
            match verify_service_startup_xml(
                path_str,
                have.as_deref(),
                &info.name,
                info.nvdec_class,
                &s.entries,
            ) {
                ServiceStartupDecision::StartService => NVC2_STARTUP_START,
                ServiceStartupDecision::ExitNoNvdec { reason } => {
                    // SAFETY: `msg_buf`/`msg_cap` valid per caller contract.
                    unsafe { write_c_string(msg_buf, msg_cap, &reason) };
                    NVC2_STARTUP_EXIT_NO_NVDEC
                }
                ServiceStartupDecision::Fail { error } => {
                    // SAFETY: `msg_buf`/`msg_cap` valid per caller contract.
                    unsafe { write_c_string(msg_buf, msg_cap, &error) };
                    NVC2_STARTUP_FAIL
                }
            }
        },
    )
}

/// Create a stateful decoder handle on `dev` with configuration `cfg`.
///
/// Ownership: on success returns a non-null [`NvC2Decoder`] handle that the caller must destroy
/// once with [`nv_c2_decoder_destroy`]; `dev` must outlive the decoder. On failure returns null,
/// writes the diagnostic text to `err_buf`, and (when `out_c2_status` is non-null) writes the
/// corresponding `c2_status_t`.
///
/// # Safety
/// `dev` must be a live `NvVideoDevice*` that outlives the returned decoder; `cfg` must be a valid
/// readable pointer; if `cfg->codec_config_len > 0`, `cfg->codec_config` must point to that many
/// readable bytes; `out_c2_status` (if non-null) must be writable; `err_buf` (if non-null) must be
/// writable for `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_create(
    dev: *mut sys::NvVideoDevice,
    cfg: *const NvC2DecoderConfig,
    out_c2_status: *mut i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut NvC2Decoder {
    guard::<Codec2Log, _>("nv_c2_decoder_create", None, ptr::null_mut, || {
        let write_status = |st: i32| {
            if !out_c2_status.is_null() {
                // SAFETY: `out_c2_status` is non-null and writable per caller contract.
                unsafe { out_c2_status.write(st) };
            }
        };
        let Some(dev_nn) = NonNull::new(dev) else {
            write_status(c2_status_for_fatal_error(FatalErrorKind::Invalid));
            // SAFETY: `err_buf`/`err_cap` valid per caller contract.
            unsafe { write_c_string(err_buf, err_cap, "nv_c2_decoder_create: null device") };
            return ptr::null_mut();
        };
        if cfg.is_null() {
            write_status(c2_status_for_fatal_error(FatalErrorKind::Invalid));
            // SAFETY: `err_buf`/`err_cap` valid per caller contract.
            unsafe { write_c_string(err_buf, err_cap, "nv_c2_decoder_create: null config") };
            return ptr::null_mut();
        }
        // SAFETY: `cfg` is non-null and readable per caller contract.
        let cfg = unsafe { &*cfg };
        let Ok(codec) = Codec::try_from(cfg.codec) else {
            write_status(c2_status_for_fatal_error(FatalErrorKind::Invalid));
            let msg = format!("nv_c2_decoder_create: unknown codec {}", cfg.codec);
            // SAFETY: `err_buf`/`err_cap` valid per caller contract.
            unsafe { write_c_string(err_buf, err_cap, &msg) };
            return ptr::null_mut();
        };
        let codec_config = if cfg.codec_config_len == 0 {
            Vec::new()
        } else if cfg.codec_config.is_null() {
            write_status(c2_status_for_fatal_error(FatalErrorKind::Invalid));
            // SAFETY: `err_buf`/`err_cap` valid per caller contract.
            unsafe {
                write_c_string(
                    err_buf,
                    err_cap,
                    "nv_c2_decoder_create: null codec_config with non-zero length",
                );
            }
            return ptr::null_mut();
        } else {
            // SAFETY: `codec_config` is non-null and valid for `codec_config_len` bytes.
            unsafe { std::slice::from_raw_parts(cfg.codec_config, cfg.codec_config_len) }.to_vec()
        };
        // SAFETY: `dev_nn` is live for the decoder's lifetime per caller contract.
        let backend = unsafe { RealVideoBackend::from_raw(dev_nn) };
        let session_cfg = SessionConfig {
            codec,
            max_width: cfg.max_width,
            max_height: cfg.max_height,
            bit_depth: cfg.bit_depth,
            extra_output_slots: cfg.extra_output_slots,
            codec_config,
        };
        match Decoder::create(backend, session_cfg) {
            Ok(inner) => {
                write_status(NVC2_C2_OK);
                Box::into_raw(Box::new(NvC2Decoder {
                    fail: FailSlot::default(),
                    state: DecoderState {
                        inner,
                        scratch: Vec::with_capacity(32),
                        outputs: Vec::with_capacity(32),
                        last_error: CString::default(),
                    },
                }))
            }
            Err(err) => {
                write_status(c2_status_for_fatal_error(err.kind));
                // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                unsafe { write_c_string(err_buf, err_cap, &err.message) };
                ptr::null_mut()
            }
        }
    })
}

/// Destroy an [`NvC2Decoder`] handle returned by [`nv_c2_decoder_create`] (no-op on null).
///
/// # Safety
/// `decoder` must be null or a pointer previously returned by [`nv_c2_decoder_create`] and not
/// yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_destroy(decoder: *mut NvC2Decoder) {
    guard_or_abort::<Codec2Log, _>("nv_c2_decoder_destroy", || {
        if decoder.is_null() {
            return;
        }
        // SAFETY: `decoder` came from `Box::into_raw` in `nv_c2_decoder_create` and is freed once.
        drop(unsafe { Box::from_raw(decoder) });
    });
}

/// Submit one input unit to `decoder` and expose any emitted outputs via `*out_ptr` / `*out_len`.
///
/// Lifetime: `*out_ptr` borrows internal preallocated storage owned by `decoder` and remains valid
/// until the next `nv_c2_decoder_{queue,drain,flush,destroy}` call on this decoder.
///
/// # Safety
/// `decoder` must be live (single-threaded); `pool`, `out_ptr`, and `out_len` must be valid
/// pointers; if `len > 0`, `data` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_queue(
    decoder: *mut NvC2Decoder,
    data: *const u8,
    len: usize,
    index: u64,
    eos: bool,
    codec_config: bool,
    pool: *const NvC2PoolCallbacks,
    out_ptr: *mut *const NvC2Output,
    out_len: *mut usize,
) -> c_int {
    // SAFETY: Caller guarantees `decoder` is null or exclusively owned for this call.
    let dec = unsafe { decoder_mut(decoder) };
    let (failable, state) = match dec {
        Some(d) => (Some(as_failable(&d.fail)), Some(&mut d.state)),
        None => (None, None),
    };
    guard::<Codec2Log, _>(
        "nv_c2_decoder_queue",
        failable,
        || NVC2_STATUS_ERROR,
        || {
            if !out_ptr.is_null() {
                // SAFETY: `out_ptr` is non-null and writable per caller contract.
                unsafe { out_ptr.write(ptr::null()) };
            }
            if !out_len.is_null() {
                // SAFETY: `out_len` is non-null and writable per caller contract.
                unsafe { out_len.write(0) };
            }
            let Some(state) = state else {
                return NVC2_STATUS_ERROR;
            };
            if pool.is_null() || out_ptr.is_null() || out_len.is_null() {
                return NVC2_STATUS_ERROR;
            }
            let slice = if len == 0 {
                None
            } else if data.is_null() {
                return NVC2_STATUS_ERROR;
            } else {
                // SAFETY: `data` is non-null and readable for `len` bytes per caller contract.
                Some(unsafe { std::slice::from_raw_parts(data, len) })
            };
            // SAFETY: `pool` is non-null and readable per caller contract.
            let cbs = unsafe { *pool };
            let mut cb_pool = CallbackPool { cbs };
            state.scratch.clear();
            let st = state.inner.queue(
                slice,
                index,
                eos,
                codec_config,
                &mut cb_pool,
                &mut state.scratch,
            );
            state.sync_error();
            state.export_outputs();
            // SAFETY: `out_ptr` is non-null and writable per caller contract.
            unsafe { out_ptr.write(state.outputs.as_ptr()) };
            // SAFETY: `out_len` is non-null and writable per caller contract.
            unsafe { out_len.write(state.outputs.len()) };
            queue_status_to_c(st)
        },
    )
}

/// Drain ready display-order pictures from `decoder` into buffers supplied by `pool`.
///
/// Lifetime: `*out_ptr` borrows internal storage of `decoder` until the next decoder call.
///
/// # Safety
/// `decoder` must be live (single-threaded); `pool`, `out_ptr`, and `out_len` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_drain(
    decoder: *mut NvC2Decoder,
    pool: *const NvC2PoolCallbacks,
    out_ptr: *mut *const NvC2Output,
    out_len: *mut usize,
) -> c_int {
    // SAFETY: Caller guarantees `decoder` is null or exclusively owned for this call.
    let dec = unsafe { decoder_mut(decoder) };
    let (failable, state) = match dec {
        Some(d) => (Some(as_failable(&d.fail)), Some(&mut d.state)),
        None => (None, None),
    };
    guard::<Codec2Log, _>(
        "nv_c2_decoder_drain",
        failable,
        || NVC2_STATUS_ERROR,
        || {
            if !out_ptr.is_null() {
                // SAFETY: `out_ptr` is non-null and writable per caller contract.
                unsafe { out_ptr.write(ptr::null()) };
            }
            if !out_len.is_null() {
                // SAFETY: `out_len` is non-null and writable per caller contract.
                unsafe { out_len.write(0) };
            }
            let Some(state) = state else {
                return NVC2_STATUS_ERROR;
            };
            if pool.is_null() || out_ptr.is_null() || out_len.is_null() {
                return NVC2_STATUS_ERROR;
            }
            // SAFETY: `pool` is non-null and readable per caller contract.
            let cbs = unsafe { *pool };
            let mut cb_pool = CallbackPool { cbs };
            state.scratch.clear();
            let st = state.inner.drain(&mut cb_pool, &mut state.scratch);
            state.sync_error();
            state.export_outputs();
            // SAFETY: `out_ptr` is non-null and writable per caller contract.
            unsafe { out_ptr.write(state.outputs.as_ptr()) };
            // SAFETY: `out_len` is non-null and writable per caller contract.
            unsafe { out_len.write(state.outputs.len()) };
            queue_status_to_c(st)
        },
    )
}

/// Flush pending units and reset reference state on `decoder`.
///
/// Lifetime: `*out_ptr` borrows internal storage of `decoder` until the next decoder call.
///
/// # Safety
/// `decoder` must be live (single-threaded); `out_ptr` and `out_len` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_flush(
    decoder: *mut NvC2Decoder,
    out_ptr: *mut *const NvC2Output,
    out_len: *mut usize,
) -> c_int {
    // SAFETY: Caller guarantees `decoder` is null or exclusively owned for this call.
    let dec = unsafe { decoder_mut(decoder) };
    let (failable, state) = match dec {
        Some(d) => (Some(as_failable(&d.fail)), Some(&mut d.state)),
        None => (None, None),
    };
    guard::<Codec2Log, _>(
        "nv_c2_decoder_flush",
        failable,
        || NVC2_STATUS_ERROR,
        || {
            if !out_ptr.is_null() {
                // SAFETY: `out_ptr` is non-null and writable per caller contract.
                unsafe { out_ptr.write(ptr::null()) };
            }
            if !out_len.is_null() {
                // SAFETY: `out_len` is non-null and writable per caller contract.
                unsafe { out_len.write(0) };
            }
            let Some(state) = state else {
                return NVC2_STATUS_ERROR;
            };
            if out_ptr.is_null() || out_len.is_null() {
                return NVC2_STATUS_ERROR;
            }
            state.scratch.clear();
            let st = state.inner.flush(&mut state.scratch);
            state.sync_error();
            state.export_outputs();
            // SAFETY: `out_ptr` is non-null and writable per caller contract.
            unsafe { out_ptr.write(state.outputs.as_ptr()) };
            // SAFETY: `out_len` is non-null and writable per caller contract.
            unsafe { out_len.write(state.outputs.len()) };
            queue_status_to_c(st)
        },
    )
}

/// Return the NUL-terminated error message for `decoder` (borrowed until the next decoder call).
///
/// # Safety
/// `decoder` must be null or a live `NvC2Decoder*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_last_error(decoder: *const NvC2Decoder) -> *const c_char {
    if decoder.is_null() {
        return c"".as_ptr();
    }
    // SAFETY: Non-null and live per caller contract.
    let dec = unsafe { &*decoder };
    guard::<Codec2Log, _>(
        "nv_c2_decoder_last_error",
        Some(dec),
        || c"internal decoder panic".as_ptr(),
        || dec.state.last_error.as_ptr(),
    )
}

/// Return the `c2_status_t` corresponding to `decoder`'s terminal error (`NVC2_C2_OK` if healthy).
///
/// # Safety
/// `decoder` must be null or a live `NvC2Decoder*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_decoder_fatal_c2_status(decoder: *const NvC2Decoder) -> i32 {
    if decoder.is_null() {
        return NVC2_C2_CORRUPTED;
    }
    // SAFETY: Non-null and live per caller contract.
    let dec = unsafe { &*decoder };
    guard::<Codec2Log, _>(
        "nv_c2_decoder_fatal_c2_status",
        Some(dec),
        || NVC2_C2_CORRUPTED,
        || {
            dec.state
                .inner
                .fatal_kind()
                .map_or(NVC2_C2_OK, c2_status_for_fatal_error)
        },
    )
}

/// Compute supported `C2Config::profile_t` and `C2Config::level_t` lists for `caps`.
///
/// # Safety
/// `caps` and `out` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_profiles_and_levels(
    caps: *const NvC2Caps,
    out: *mut NvC2ProfileLevelList,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_profiles_and_levels",
        None,
        || false,
        || {
            if caps.is_null() || out.is_null() {
                return false;
            }
            // SAFETY: `caps` is non-null and readable per caller contract.
            let Some((codec, validated)) = rust_caps_from_c(unsafe { &*caps }) else {
                return false;
            };
            let table = profiles_and_levels(codec, &validated);
            let mut res = NvC2ProfileLevelList {
                profiles: [0; 8],
                profile_count: table.profiles.len().min(8),
                levels: [0; 32],
                level_count: table.levels.len().min(32),
                default_profile: table.default_profile,
                default_level: table.default_level,
            };
            res.profiles[..res.profile_count].copy_from_slice(&table.profiles[..res.profile_count]);
            res.levels[..res.level_count].copy_from_slice(&table.levels[..res.level_count]);
            // SAFETY: `out` is non-null and writable per caller contract.
            unsafe { out.write(res) };
            true
        },
    )
}

/// Compute supported HAL pixel formats for `caps`.
///
/// # Safety
/// `caps` and `out` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_pixel_formats(
    caps: *const NvC2Caps,
    out: *mut NvC2PixelFormatList,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_pixel_formats",
        None,
        || false,
        || {
            if caps.is_null() || out.is_null() {
                return false;
            }
            // SAFETY: `caps` is non-null and readable per caller contract.
            let Some((_, validated)) = rust_caps_from_c(unsafe { &*caps }) else {
                return false;
            };
            let formats = pixel_formats(&validated);
            let mut res = NvC2PixelFormatList {
                formats: [0; 4],
                count: formats.len().min(4),
            };
            res.formats[..res.count].copy_from_slice(&formats[..res.count]);
            // SAFETY: `out` is non-null and writable per caller contract.
            unsafe { out.write(res) };
            true
        },
    )
}

/// Compute `C2StreamMaxBufferSizeInfo::input` from configured max picture dimensions.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_max_input_size(max_width: u32, max_height: u32) -> u32 {
    guard::<Codec2Log, _>(
        "nv_c2_max_input_size",
        None,
        || MIN_INPUT_BUFFER_SIZE,
        || max_input_buffer_size(max_width, max_height),
    )
}

/// Compute expected luma bit depth from configured profile and pixel format.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_bit_depth_hint(profile: u32, pixel_format: u32) -> u32 {
    guard::<Codec2Log, _>(
        "nv_c2_bit_depth_hint",
        None,
        || 8,
        || bit_depth_hint(profile, pixel_format),
    )
}

/// Compute initial session max dimensions (minimum 16x16).
///
/// # Safety
/// `out_width` and `out_height` must be valid non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_initial_max_size(
    max_width: u32,
    max_height: u32,
    size_width: u32,
    size_height: u32,
    out_width: *mut u32,
    out_height: *mut u32,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_initial_max_size",
        None,
        || false,
        || {
            if out_width.is_null() || out_height.is_null() {
                return false;
            }
            let (w, h) = decoder_initial_max_size(max_width, max_height, size_width, size_height);
            // SAFETY: `out_width` is non-null and writable per caller contract.
            unsafe { out_width.write(w) };
            // SAFETY: `out_height` is non-null and writable per caller contract.
            unsafe { out_height.write(h) };
            true
        },
    )
}

/// Map ISO/IEC 23091-2 picture colour code points into `C2Color` values.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_map_color_aspects(
    full_range: u32,
    primaries: u32,
    transfer: u32,
    matrix: u32,
) -> NvC2ColorAspects {
    guard::<Codec2Log, _>(
        "nv_c2_map_color_aspects",
        None,
        NvC2ColorAspects::default,
        || {
            let a = map_color_aspects(full_range != 0, primaries, transfer, matrix);
            NvC2ColorAspects {
                range: a.range,
                primaries: a.primaries,
                transfer: a.transfer,
                matrix: a.matrix,
            }
        },
    )
}

/// Clamp user-supplied default color aspects into `*_OTHER` ceilings.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_clamp_color_aspects(aspects: NvC2ColorAspects) -> NvC2ColorAspects {
    guard::<Codec2Log, _>(
        "nv_c2_clamp_color_aspects",
        None,
        NvC2ColorAspects::default,
        || {
            let c = clamp_color_aspects(ColorAspects {
                range: aspects.range,
                primaries: aspects.primaries,
                transfer: aspects.transfer,
                matrix: aspects.matrix,
            });
            NvC2ColorAspects {
                range: c.range,
                primaries: c.primaries,
                transfer: c.transfer,
                matrix: c.matrix,
            }
        },
    )
}

/// Convert coded HDR static metadata into Codec2 units (`C2HdrStaticMetadataStruct`).
///
/// # Safety
/// `meta` must be null or a valid readable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_hdr_static(
    codec: u32,
    meta: *const NvC2HdrMetadata,
) -> NvC2HdrStatic {
    guard::<Codec2Log, _>("nv_c2_hdr_static", None, NvC2HdrStatic::default, || {
        if meta.is_null() {
            return NvC2HdrStatic::default();
        }
        let Ok(codec) = Codec::try_from(codec) else {
            return NvC2HdrStatic::default();
        };
        // SAFETY: `meta` is non-null and readable per caller contract.
        let m = rust_hdr_meta_from_c(unsafe { &*meta });
        c_hdr_static_from_rust(hdr_static(codec, &m))
    })
}

/// Compare two [`NvC2HdrStatic`] values field-by-field (exact IEEE-754 bit equality).
///
/// # Safety
/// `a` and `b` must be null or valid readable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_hdr_static_equal(
    a: *const NvC2HdrStatic,
    b: *const NvC2HdrStatic,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_hdr_static_equal",
        None,
        || false,
        || {
            if a.is_null() || b.is_null() {
                return false;
            }
            // SAFETY: `a` is non-null and readable per caller contract.
            let lhs = rust_hdr_static_from_c(unsafe { &*a });
            // SAFETY: `b` is non-null and readable per caller contract.
            let rhs = rust_hdr_static_from_c(unsafe { &*b });
            lhs.same_values(&rhs)
        },
    )
}

/// Compute `fetchGraphicBlock` arguments for a decoded picture.
///
/// # Safety
/// `out` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_fetch_block_params(
    width: u32,
    height: u32,
    nv_format: u32,
    is_cpu_client: bool,
    out: *mut NvC2BlockFetchParams,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_fetch_block_params",
        None,
        || false,
        || {
            if out.is_null() {
                return false;
            }
            let Ok(fmt) = VideoFormat::try_from(nv_format) else {
                return false;
            };
            let Ok(p) = fetch_block_params(width, height, fmt, is_cpu_client) else {
                return false;
            };
            // SAFETY: `out` is non-null and writable per caller contract.
            unsafe {
                out.write(NvC2BlockFetchParams {
                    block_width: p.block_width,
                    block_height: p.block_height,
                    hal_format: p.hal_format,
                    cpu_read: p.cpu_read,
                    is_yv12: p.is_yv12,
                });
            }
            true
        },
    )
}

/// Validate a minigbm `cros_gralloc_handle` and fill `*out_target`.
///
/// On failure returns `false` and writes the diagnostic message into `err_buf`.
///
/// # Safety
/// `handle` and `out_target` must be valid pointers; if `err_buf` is non-null it must be writable
/// for `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_validate_gralloc_target(
    handle: *const NvC2GrallocHandle,
    nv_format: u32,
    is_yv12: bool,
    out_target: *mut NvC2Target,
    err_buf: *mut c_char,
    err_cap: usize,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_validate_gralloc_target",
        None,
        || false,
        || {
            if handle.is_null() || out_target.is_null() {
                // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                unsafe { write_c_string(err_buf, err_cap, "null handle or target") };
                return false;
            }
            let Ok(fmt) = VideoFormat::try_from(nv_format) else {
                // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                unsafe { write_c_string(err_buf, err_cap, "unknown video format") };
                return false;
            };
            // SAFETY: `handle` is non-null and readable per caller contract.
            let h = unsafe { &*handle };
            let info = GrallocHandleInfo {
                magic: h.magic,
                num_fds: h.num_fds,
                num_planes: h.num_planes,
                width: h.width,
                height: h.height,
                fds: h.fds,
                strides: h.strides,
                offsets: h.offsets,
                format_modifier: h.format_modifier,
                total_size: h.total_size,
            };
            match validate_gralloc_target(&info, fmt, is_yv12) {
                Ok(target) => {
                    // SAFETY: `out_target` is non-null and writable per caller contract.
                    unsafe { out_target.write(c_target_from_rust(target)) };
                    true
                }
                Err(err) => {
                    let msg = err.to_string();
                    // SAFETY: `err_buf`/`err_cap` valid per caller contract.
                    unsafe { write_c_string(err_buf, err_cap, &msg) };
                    false
                }
            }
        },
    )
}

/// Evaluate `persist.waydroid.nvidia_video_decode` (`prop_value`) and report state transitions.
///
/// Returns `true` when hardware decoding is routed to `c2.nvprolapse.*`. When the property value
/// changed since the previous call, writes the diagnostic message to `log_buf` and sets
/// `*out_log_level` to `NVC2_ROUTE_LOG_INFO` or `NVC2_ROUTE_LOG_ERROR` (otherwise `NONE`).
///
/// # Safety
/// `prop_value` must be null or a valid NUL-terminated C string; if `log_buf` is non-null it must
/// be writable for `log_cap` bytes; if `out_log_level` is non-null it must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_c2_route_check(
    prop_value: *const c_char,
    log_buf: *mut c_char,
    log_cap: usize,
    out_log_level: *mut c_int,
) -> bool {
    guard::<Codec2Log, _>(
        "nv_c2_route_check",
        None,
        || false,
        || {
            if !out_log_level.is_null() {
                // SAFETY: `out_log_level` is non-null and writable per caller contract.
                unsafe { out_log_level.write(NVC2_ROUTE_LOG_NONE) };
            }
            let value = if prop_value.is_null() {
                ""
            } else {
                // SAFETY: `prop_value` is non-null and NUL-terminated per caller contract.
                match unsafe { CStr::from_ptr(prop_value) }.to_str() {
                    Ok(s) => s,
                    Err(_) => return false,
                }
            };
            let Ok(mut tracker) = ROUTE_TRACKER.lock() else {
                return false;
            };
            let (enabled, log_entry) = tracker.evaluate(value);
            if let Some((level, msg)) = log_entry {
                // SAFETY: `log_buf`/`log_cap` valid per caller contract.
                unsafe { write_c_string(log_buf, log_cap, &msg) };
                if !out_log_level.is_null() {
                    let code = match level {
                        RouteLogLevel::Info => NVC2_ROUTE_LOG_INFO,
                        RouteLogLevel::Error => NVC2_ROUTE_LOG_ERROR,
                    };
                    // SAFETY: `out_log_level` is non-null and writable per caller contract.
                    unsafe { out_log_level.write(code) };
                }
            }
            enabled
        },
    )
}

/// Wait on a `sync_file` release fence fd within `timeout_ms` and unconditionally close `fd`.
///
/// Returns `0` when `fd < 0` or the fence signalled, `-1` on timeout or poll error.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_wait_fence(fd: c_int, timeout_ms: c_int) -> c_int {
    guard::<Codec2Log, _>(
        "nv_c2_wait_fence",
        None,
        || -1,
        || {
            if wait_and_close_fence(fd, timeout_ms) {
                0
            } else {
                -1
            }
        },
    )
}

/// Map a `C2BlockPool::fetchGraphicBlock` error status to a pool callback errno (`-EAGAIN`,
/// `-ENOMEM`, or `-EIO`).
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_pool_errno_for_c2_status(status: i32) -> c_int {
    const NEG_EIO: c_int = -5;
    const NEG_EAGAIN: c_int = -11;
    const NEG_ENOMEM: c_int = -12;
    const _: () = {
        assert!(sys::EIO == 5);
        assert!(sys::EAGAIN == 11);
        assert!(sys::ENOMEM == 12);
    };
    guard::<Codec2Log, _>(
        "nv_c2_pool_errno_for_c2_status",
        None,
        || NEG_EIO,
        || {
            if status == NVC2_C2_BLOCKING || status == NVC2_C2_TIMED_OUT {
                NEG_EAGAIN
            } else if status == NVC2_C2_NO_MEMORY {
                NEG_ENOMEM
            } else {
                NEG_EIO
            }
        },
    )
}

/// Map a `GetCodec2BlockPool` or component-level `c2_status_t` failure into the fatal status
/// reported by `Listener::onError_nb`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_c2_fatal_status_for_c2_error(status: i32) -> i32 {
    guard::<Codec2Log, _>(
        "nv_c2_fatal_status_for_c2_error",
        None,
        || NVC2_C2_CORRUPTED,
        || {
            let kind = if status == NVC2_C2_NO_MEMORY {
                FatalErrorKind::NoMemory
            } else {
                FatalErrorKind::PoolFailed
            };
            c2_status_for_fatal_error(kind)
        },
    )
}

// Compile-time ABI layout pins on both 64-bit (`x86_64`) and 32-bit (`i686`) targets (RUST.md §4).
const _: () = {
    assert!(size_of::<NvC2Caps>() == 52);
    assert!(align_of::<NvC2Caps>() == 4);
    assert!(offset_of!(NvC2Caps, min_even_width) == 36);

    assert!(size_of::<NvC2ColorAspects>() == 16);
    assert!(align_of::<NvC2ColorAspects>() == 4);

    assert!(size_of::<NvC2HdrStatic>() == 52);
    assert!(align_of::<NvC2HdrStatic>() == 4);
    assert!(offset_of!(NvC2HdrStatic, red) == 4);
    assert!(offset_of!(NvC2HdrStatic, max_fall) == 48);

    assert!(size_of::<NvC2BlockFetchParams>() == 16);
    assert!(align_of::<NvC2BlockFetchParams>() == 4);

    assert!(size_of::<NvC2Picture>() == 64);
    assert!(align_of::<NvC2Picture>() == align_of::<u64>());
    assert!(offset_of!(NvC2Picture, width) == 16);
    assert!(offset_of!(NvC2Picture, keyframe) == 60);

    assert!(size_of::<NvC2HdrMetadata>() == 40);
    assert!(align_of::<NvC2HdrMetadata>() == 4);
    assert!(offset_of!(NvC2HdrMetadata, max_luminance) == 20);
    assert!(offset_of!(NvC2HdrMetadata, has_content_light_level) == 28);
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<NvC2CodecEntry>() == 88);
    assert!(align_of::<NvC2CodecEntry>() == 8);
    assert!(offset_of!(NvC2CodecEntry, name) == 8);
    assert!(offset_of!(NvC2CodecEntry, mime) == 16);
    assert!(offset_of!(NvC2CodecEntry, caps) == 24);
    assert!(offset_of!(NvC2CodecEntry, actual_output_delay) == 76);

    assert!(size_of::<NvC2StoreInfo>() == 80);
    assert!(align_of::<NvC2StoreInfo>() == 8);
    assert!(offset_of!(NvC2StoreInfo, codec_count) == 8);
    assert!(offset_of!(NvC2StoreInfo, name) == 16);

    assert!(size_of::<NvC2ProfileLevelList>() == 184);
    assert!(align_of::<NvC2ProfileLevelList>() == 8);
    assert!(offset_of!(NvC2ProfileLevelList, profile_count) == 32);
    assert!(offset_of!(NvC2ProfileLevelList, levels) == 40);
    assert!(offset_of!(NvC2ProfileLevelList, level_count) == 168);

    assert!(size_of::<NvC2PixelFormatList>() == 24);
    assert!(align_of::<NvC2PixelFormatList>() == 8);
    assert!(offset_of!(NvC2PixelFormatList, count) == 16);

    assert!(size_of::<NvC2GrallocHandle>() == 64);
    assert!(align_of::<NvC2GrallocHandle>() == 8);
    assert!(offset_of!(NvC2GrallocHandle, format_modifier) == 48);
    assert!(offset_of!(NvC2GrallocHandle, total_size) == 56);

    assert!(size_of::<NvC2Target>() == 72);
    assert!(align_of::<NvC2Target>() == 8);
    assert!(offset_of!(NvC2Target, offset) == 8);
    assert!(offset_of!(NvC2Target, modifier) == 32);
    assert!(offset_of!(NvC2Target, cr_offset) == 64);

    assert!(size_of::<NvC2OutputBuffer>() == 80);
    assert!(align_of::<NvC2OutputBuffer>() == 8);
    assert!(offset_of!(NvC2OutputBuffer, cookie) == 72);

    assert!(size_of::<NvC2Output>() == 208);
    assert!(align_of::<NvC2Output>() == 8);
    assert!(offset_of!(NvC2Output, buffer) == 16);
    assert!(offset_of!(NvC2Output, release_fence) == 96);
    assert!(offset_of!(NvC2Output, picture) == 104);
    assert!(offset_of!(NvC2Output, hdr) == 168);

    assert!(size_of::<NvC2DecoderConfig>() == 40);
    assert!(align_of::<NvC2DecoderConfig>() == 8);
    assert!(offset_of!(NvC2DecoderConfig, codec_config) == 24);
    assert!(offset_of!(NvC2DecoderConfig, codec_config_len) == 32);

    assert!(size_of::<NvC2PoolCallbacks>() == 24);
    assert!(align_of::<NvC2PoolCallbacks>() == 8);
};

#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(size_of::<NvC2CodecEntry>() == 72);
    assert!(align_of::<NvC2CodecEntry>() == 4);
    assert!(offset_of!(NvC2CodecEntry, name) == 4);
    assert!(offset_of!(NvC2CodecEntry, mime) == 8);
    assert!(offset_of!(NvC2CodecEntry, caps) == 12);

    assert!(size_of::<NvC2StoreInfo>() == 76);
    assert!(align_of::<NvC2StoreInfo>() == 4);

    assert!(size_of::<NvC2ProfileLevelList>() == 176);
    assert!(align_of::<NvC2ProfileLevelList>() == 4);

    assert!(size_of::<NvC2PixelFormatList>() == 20);
    assert!(align_of::<NvC2PixelFormatList>() == 4);

    assert!(size_of::<NvC2DecoderConfig>() == 28);
    assert!(align_of::<NvC2DecoderConfig>() == 4);

    assert!(size_of::<NvC2PoolCallbacks>() == 12);
    assert!(align_of::<NvC2PoolCallbacks>() == 4);
};

#[cfg(test)]
mod tests {
    use super::*;
    use codec2_logic::buffer::CROS_GRALLOC_MAGIC;
    use codec2_logic::caps::{media_codecs_xml, no_decoder_xml};
    use codec2_logic::policy::{c2_color, c2_profile, hal_pixel_format};

    #[test]
    fn null_pointers_are_rejected_cleanly() {
        let mut status = 0;
        let mut err: [c_char; 128] = [0; 128];
        // SAFETY: Passing explicit null pointers to test entry-point null guards; `status` and
        // `err` are valid writable stack locals.
        let dec = unsafe {
            nv_c2_decoder_create(
                ptr::null_mut(),
                ptr::null(),
                &raw mut status,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert!(dec.is_null());
        assert_eq!(status, NVC2_C2_CORRUPTED);

        // SAFETY: Null handle destroy is a documented no-op.
        unsafe { nv_c2_decoder_destroy(ptr::null_mut()) };
        // SAFETY: Null store destroy is a documented no-op.
        unsafe { nv_c2_store_close(ptr::null_mut()) };
        // SAFETY: Null store queries return safe defaults.
        let cnt = unsafe { nv_c2_store_count(ptr::null()) };
        assert_eq!(cnt, 0);
        // SAFETY: Null store device returns null.
        let dev_ptr = unsafe { nv_c2_store_device(ptr::null()) };
        assert!(dev_ptr.is_null());
        // SAFETY: Null store entry lookup returns false.
        let has_entry = unsafe { nv_c2_store_entry(ptr::null(), 0, ptr::null_mut()) };
        assert!(!has_entry);
        // SAFETY: Null store find returns false.
        let found = unsafe { nv_c2_store_find(ptr::null(), ptr::null(), ptr::null_mut()) };
        assert!(!found);
        // SAFETY: Null decoder error string returns empty string.
        let err_ptr = unsafe { nv_c2_decoder_last_error(ptr::null()) };
        assert!(!err_ptr.is_null());
        // SAFETY: `err_ptr` points to static empty C string.
        let err_cstr = unsafe { CStr::from_ptr(err_ptr) };
        assert_eq!(err_cstr, c"");
        // SAFETY: Null decoder fatal status returns C2_CORRUPTED.
        let fatal = unsafe { nv_c2_decoder_fatal_c2_status(ptr::null()) };
        assert_eq!(fatal, NVC2_C2_CORRUPTED);
        // SAFETY: Null queue returns NVC2_STATUS_ERROR.
        let q_rc = unsafe {
            nv_c2_decoder_queue(
                ptr::null_mut(),
                ptr::null(),
                0,
                0,
                false,
                false,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(q_rc, NVC2_STATUS_ERROR);
        // SAFETY: Null drain returns NVC2_STATUS_ERROR.
        let d_rc = unsafe {
            nv_c2_decoder_drain(
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(d_rc, NVC2_STATUS_ERROR);
        // SAFETY: Null flush returns NVC2_STATUS_ERROR.
        let f_rc =
            unsafe { nv_c2_decoder_flush(ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) };
        assert_eq!(f_rc, NVC2_STATUS_ERROR);
    }

    #[test]
    fn policy_and_buffer_ffi_entries_round_trip() {
        let caps = NvC2Caps {
            codec: Codec::Hevc.as_raw(),
            supported: 1,
            max_width: 8192,
            max_height: 8192,
            min_width: 144,
            min_height: 144,
            bit_depth_mask: (1 << 8) | (1 << 10),
            chroma_420_only: 1,
            max_level: 0,
            min_even_width: 144,
            min_even_height: 144,
            max_even_width: 8192,
            max_even_height: 8192,
        };
        let mut pl = NvC2ProfileLevelList {
            profiles: [0; 8],
            profile_count: 0,
            levels: [0; 32],
            level_count: 0,
            default_profile: 0,
            default_level: 0,
        };
        // SAFETY: `caps` and `pl` are valid stack locals.
        assert!(unsafe { nv_c2_profiles_and_levels(&raw const caps, &raw mut pl) });
        assert_eq!(pl.profile_count, 3);
        assert_eq!(pl.default_profile, c2_profile::HEVC_MAIN);
        assert_eq!(pl.level_count, 21);

        let mut pf = NvC2PixelFormatList {
            formats: [0; 4],
            count: 0,
        };
        // SAFETY: `caps` and `pf` are valid stack locals.
        assert!(unsafe { nv_c2_pixel_formats(&raw const caps, &raw mut pf) });
        assert_eq!(pf.count, 3);
        assert_eq!(pf.formats[1], hal_pixel_format::YCBCR_P010);

        assert_eq!(nv_c2_max_input_size(320, 240), NVC2_MIN_INPUT_BUFFER_SIZE);
        assert_eq!(
            nv_c2_bit_depth_hint(c2_profile::HEVC_MAIN_10, hal_pixel_format::YCBCR_420_888),
            10
        );

        let (mut iw, mut ih) = (0u32, 0u32);
        // SAFETY: `iw` and `ih` are valid writable stack locals.
        assert!(unsafe { nv_c2_initial_max_size(0, 0, 8, 8, &raw mut iw, &raw mut ih) });
        assert_eq!((iw, ih), (16, 16));

        let color = nv_c2_map_color_aspects(1, 9, 16, 9);
        assert_eq!(color.range, c2_color::RANGE_FULL);
        assert_eq!(color.primaries, c2_color::PRIMARIES_BT2020);
        let clamped = nv_c2_clamp_color_aspects(NvC2ColorAspects {
            range: 999,
            primaries: 999,
            transfer: 999,
            matrix: 999,
        });
        assert_eq!(clamped.range, c2_color::RANGE_OTHER);

        let meta = NvC2HdrMetadata {
            has_mastering_display: 1,
            display_primaries_x: [13250, 7500, 34000],
            display_primaries_y: [34500, 3000, 16000],
            white_point_x: 15635,
            white_point_y: 16450,
            max_luminance: 10_000_000,
            min_luminance: 1,
            has_content_light_level: 1,
            max_content_light_level: 1000,
            max_pic_average_light_level: 400,
        };
        // SAFETY: `meta` is a valid stack local.
        let hdr = unsafe { nv_c2_hdr_static(Codec::Hevc.as_raw(), &raw const meta) };
        assert!(hdr.present);
        // SAFETY: `hdr` is a valid stack local.
        assert!(unsafe { nv_c2_hdr_static_equal(&raw const hdr, &raw const hdr) });

        let mut fetch = NvC2BlockFetchParams::default();
        // SAFETY: `fetch` is a valid writable stack local.
        assert!(unsafe {
            nv_c2_fetch_block_params(320, 180, VideoFormat::Nv12.as_raw(), true, &raw mut fetch)
        });
        assert!(fetch.is_yv12 && fetch.cpu_read);
        assert_eq!(fetch.block_width, 384);

        let handle = NvC2GrallocHandle {
            magic: CROS_GRALLOC_MAGIC,
            num_fds: 1,
            num_planes: 1,
            width: 384,
            height: 180,
            fds: [5, -1],
            strides: [384, 0],
            offsets: [0, 0],
            format_modifier: 0,
            total_size: 384 * 180 + 192 * 90 * 2,
        };
        let mut target = c_target_from_rust(Target::default());
        let mut err: [c_char; 256] = [0; 256];
        // SAFETY: `handle`, `target`, and `err` are valid stack locals.
        let valid = unsafe {
            nv_c2_validate_gralloc_target(
                &raw const handle,
                VideoFormat::Nv12.as_raw(),
                true,
                &raw mut target,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert!(valid);
        assert_eq!(target.format, VideoFormat::Yuv420p.as_raw());
        assert_eq!(target.cr_offset, 384 * 180);
    }

    #[test]
    fn route_check_and_callback_pool_bridge() {
        struct Ctx {
            fetched: u32,
            discarded: u32,
        }
        unsafe extern "C" fn fetch_cb(
            ud: *mut c_void,
            w: u32,
            h: u32,
            fmt: u32,
            out: *mut NvC2OutputBuffer,
        ) -> c_int {
            // SAFETY: `ud` points to our local `Ctx`.
            let ctx = unsafe { &mut *ud.cast::<Ctx>() };
            ctx.fetched += 1;
            if ctx.fetched == 2 {
                return -i32::try_from(sys::EAGAIN).unwrap();
            }
            if ctx.fetched == 3 {
                return -i32::try_from(sys::ENOMEM).unwrap();
            }
            // SAFETY: `out` is valid per `CallbackPool::fetch`.
            unsafe {
                out.write(NvC2OutputBuffer {
                    target: c_target_from_rust(Target {
                        dmabuf_fd: [3, 3],
                        format: fmt,
                        width: w,
                        height: h,
                        ..Target::default()
                    }),
                    cookie: 77,
                });
            }
            0
        }
        unsafe extern "C" fn discard_cb(ud: *mut c_void, buf: *const NvC2OutputBuffer) {
            // SAFETY: `ud` points to our local `Ctx`.
            let ctx = unsafe { &mut *ud.cast::<Ctx>() };
            // SAFETY: `buf` is valid per `CallbackPool::discard`.
            let cookie = unsafe { (*buf).cookie };
            assert_eq!(cookie, 77);
            ctx.discarded += 1;
        }

        let mut log: [c_char; 256] = [0; 256];
        let mut level = -1;
        // SAFETY: `c"on"`, `log`, and `level` are valid for the call.
        let routed = unsafe {
            nv_c2_route_check(c"on".as_ptr(), log.as_mut_ptr(), log.len(), &raw mut level)
        };
        assert!(routed);
        assert_eq!(level, NVC2_ROUTE_LOG_INFO);

        // SAFETY: Calling again with the same value emits no duplicate log.
        let routed2 = unsafe {
            nv_c2_route_check(c"on".as_ptr(), log.as_mut_ptr(), log.len(), &raw mut level)
        };
        assert!(routed2);
        assert_eq!(level, NVC2_ROUTE_LOG_NONE);

        let mut ctx = Ctx {
            fetched: 0,
            discarded: 0,
        };
        let mut pool = CallbackPool {
            cbs: NvC2PoolCallbacks {
                user_data: (&raw mut ctx).cast::<c_void>(),
                fetch: Some(fetch_cb),
                discard: Some(discard_cb),
            },
        };
        let buf = pool.fetch(640, 360, VideoFormat::Nv12).unwrap();
        assert_eq!(buf.cookie, 77);
        pool.discard(&buf);
        assert!(matches!(
            pool.fetch(640, 360, VideoFormat::Nv12),
            Err(PoolError::Again)
        ));
        assert!(matches!(
            pool.fetch(640, 360, VideoFormat::Nv12),
            Err(PoolError::NoMemory(_))
        ));
        assert_eq!(ctx.discarded, 1);
    }

    unsafe extern "C" fn test_fetch_ok(
        _ud: *mut c_void,
        w: u32,
        h: u32,
        fmt: u32,
        out: *mut NvC2OutputBuffer,
    ) -> c_int {
        // SAFETY: `out` is valid per `CallbackPool::fetch`.
        unsafe {
            out.write(NvC2OutputBuffer {
                target: c_target_from_rust(Target {
                    dmabuf_fd: [3, 3],
                    format: fmt,
                    width: w,
                    height: h,
                    ..Target::default()
                }),
                cookie: 99,
            });
        }
        0
    }

    #[test]
    fn store_and_decoder_c_abi_lifecycle() {
        crate::backend::test_stub::reset();
        let mut store: *mut NvC2Store = ptr::null_mut();
        let mut info = NvC2StoreInfo {
            nvdec_class: 0,
            nvdec_engines: 0,
            codec_count: 0,
            name: [0; 64],
        };
        let mut err: [c_char; 128] = [0; 128];
        // SAFETY: All pointers are valid stack locals.
        let open_rc =
            unsafe { nv_c2_store_open(&raw mut store, &raw mut info, err.as_mut_ptr(), err.len()) };
        assert_eq!(open_rc, NVC2_STORE_OK);
        assert!(!store.is_null());
        assert_eq!(info.codec_count, 4);

        // SAFETY: `store` is live.
        assert_eq!(unsafe { nv_c2_store_count(store) }, 4);
        let mut entry = NvC2CodecEntry {
            codec: 0,
            name: ptr::null(),
            mime: ptr::null(),
            caps: NvC2Caps::default(),
            actual_output_delay: 0,
            reorders: false,
            uses_csd_at_create: false,
        };
        // SAFETY: `store` is live and `entry` is writable.
        assert!(unsafe {
            nv_c2_store_find(store, c"c2.nvprolapse.vp9.decoder".as_ptr(), &raw mut entry)
        });
        assert_eq!(entry.codec, Codec::Vp9.as_raw());

        // SAFETY: `store` is live.
        let dev = unsafe { nv_c2_store_device(store) };
        let cfg = NvC2DecoderConfig {
            codec: Codec::Vp9.as_raw(),
            max_width: 1920,
            max_height: 1080,
            bit_depth: 8,
            extra_output_slots: 0,
            codec_config: ptr::null(),
            codec_config_len: 0,
        };
        let mut c2_st = -1;
        // SAFETY: `dev`, `cfg`, `c2_st`, and `err` are valid.
        let dec = unsafe {
            nv_c2_decoder_create(
                dev,
                &raw const cfg,
                &raw mut c2_st,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert!(!dec.is_null());
        assert_eq!(c2_st, NVC2_C2_OK);

        let pool = NvC2PoolCallbacks {
            user_data: ptr::null_mut(),
            fetch: Some(test_fetch_ok),
            discard: None,
        };
        let unit = [1u8, 2, 3, 4];
        let mut out_ptr: *const NvC2Output = ptr::null();
        let mut out_len = 0usize;
        // SAFETY: `dec`, `unit`, `pool`, `out_ptr`, and `out_len` are valid.
        let q_rc = unsafe {
            nv_c2_decoder_queue(
                dec,
                unit.as_ptr(),
                unit.len(),
                17,
                false,
                false,
                &raw const pool,
                &raw mut out_ptr,
                &raw mut out_len,
            )
        };
        assert_eq!(q_rc, NVC2_STATUS_OK);
        assert_eq!(out_len, 1);
        assert!(!out_ptr.is_null());
        // SAFETY: `out_ptr` points to `out_len` outputs valid until the next call on `dec`.
        let first = unsafe { &*out_ptr };
        assert_eq!(first.index, 17);
        assert!(!first.empty && first.buffer.cookie == 99);

        // SAFETY: `dec`, `out_ptr`, `out_len` are valid.
        let f_rc = unsafe { nv_c2_decoder_flush(dec, &raw mut out_ptr, &raw mut out_len) };
        assert_eq!(f_rc, NVC2_STATUS_OK);
        assert_eq!(out_len, 0);

        // SAFETY: `dec` was created by `nv_c2_decoder_create` and freed once before `store`.
        unsafe { nv_c2_decoder_destroy(dec) };
        // SAFETY: `store` was created by `nv_c2_store_open` and freed once.
        unsafe { nv_c2_store_close(store) };
    }

    #[test]
    fn wait_fence_negative_fd_is_immediate_ok() {
        assert_eq!(nv_c2_wait_fence(-1, 2000), 0);
        assert_eq!(
            nv_c2_pool_errno_for_c2_status(NVC2_C2_BLOCKING),
            -i32::try_from(sys::EAGAIN).unwrap()
        );
        assert_eq!(
            nv_c2_pool_errno_for_c2_status(NVC2_C2_NO_MEMORY),
            -i32::try_from(sys::ENOMEM).unwrap()
        );
        assert_eq!(nv_c2_abi_sizes().output, size_of::<NvC2Output>());
    }

    unsafe extern "C" fn test_fetch_enomem(
        _user_data: *mut c_void,
        _width: u32,
        _height: u32,
        _format: u32,
        _out: *mut NvC2OutputBuffer,
    ) -> c_int {
        -i32::try_from(sys::ENOMEM).unwrap()
    }

    #[test]
    fn no_memory_maps_to_c2_no_memory_across_c_abi() {
        assert_eq!(
            nv_c2_fatal_status_for_c2_error(NVC2_C2_NO_MEMORY),
            NVC2_C2_NO_MEMORY
        );
        assert_eq!(
            nv_c2_fatal_status_for_c2_error(NVC2_C2_BAD_VALUE),
            NVC2_C2_CORRUPTED
        );

        let mut store: *mut NvC2Store = ptr::null_mut();
        let mut err: [c_char; 128] = [0; 128];
        // SAFETY: `store` and `err` are valid stack slots.
        let rc = unsafe {
            nv_c2_store_open(&raw mut store, ptr::null_mut(), err.as_mut_ptr(), err.len())
        };
        assert_eq!(rc, NVC2_STORE_OK);
        // SAFETY: `store` is valid.
        let dev = unsafe { nv_c2_store_device(store) };
        let cfg = NvC2DecoderConfig {
            codec: Codec::Vp9.as_raw(),
            max_width: 1920,
            max_height: 1080,
            bit_depth: 8,
            extra_output_slots: 0,
            codec_config: ptr::null(),
            codec_config_len: 0,
        };
        let mut c2_st = -1;
        // SAFETY: `dev`, `cfg`, `c2_st`, and `err` are valid.
        let dec = unsafe {
            nv_c2_decoder_create(
                dev,
                &raw const cfg,
                &raw mut c2_st,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert!(!dec.is_null());

        let pool = NvC2PoolCallbacks {
            user_data: ptr::null_mut(),
            fetch: Some(test_fetch_enomem),
            discard: None,
        };
        let unit = [1u8, 2, 3, 4];
        let mut out_ptr: *const NvC2Output = ptr::null();
        let mut out_len = 0usize;
        // SAFETY: `dec`, `unit`, `pool`, `out_ptr`, and `out_len` are valid.
        let q_rc = unsafe {
            nv_c2_decoder_queue(
                dec,
                unit.as_ptr(),
                unit.len(),
                1,
                false,
                false,
                &raw const pool,
                &raw mut out_ptr,
                &raw mut out_len,
            )
        };
        assert_eq!(q_rc, NVC2_STATUS_ERROR);
        // SAFETY: `dec` is a valid decoder returned by `nv_c2_decoder_create`.
        let fatal_st = unsafe { nv_c2_decoder_fatal_c2_status(dec) };
        assert_eq!(fatal_st, NVC2_C2_NO_MEMORY);

        // SAFETY: `dec` was created by `nv_c2_decoder_create` and freed once before `store`.
        unsafe { nv_c2_decoder_destroy(dec) };
        // SAFETY: `store` was created by `nv_c2_store_open` and freed once.
        unsafe { nv_c2_store_close(store) };
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "writes XML fixtures to disk when NVC2_WRITE_TEST_XML_DIR is set"
    )]
    fn generate_xml_fixtures_when_requested() {
        let Ok(dir) = std::env::var("NVC2_WRITE_TEST_XML_DIR") else {
            return;
        };
        let entries = supported_codecs(|c| {
            Ok(match c {
                Codec::Av1 => RawCodecCaps::default(),
                Codec::H264 => RawCodecCaps {
                    supported: true,
                    min_width: 33,
                    min_height: 17,
                    max_width: 4096,
                    max_height: 4096,
                    bit_depth_mask: 1 << 8,
                    chroma_420_only: true,
                    max_level: 0,
                },
                Codec::Vp9 | Codec::Hevc => RawCodecCaps {
                    supported: true,
                    min_width: 33,
                    min_height: 17,
                    max_width: 8192,
                    max_height: 8192,
                    bit_depth_mask: (1 << 8) | (1 << 10),
                    chroma_420_only: true,
                    max_level: 0,
                },
            })
        })
        .unwrap();
        let dir = std::path::Path::new(&dir);
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("media_codecs_c2.xml"), media_codecs_xml(&entries)).unwrap();
        fs::write(
            dir.join("media_codecs_c2.none.xml"),
            no_decoder_xml("stub", 0),
        )
        .unwrap();
        fs::write(
            dir.join("media_codecs_c2.unsupported.xml"),
            no_decoder_xml("stub", 0xc3b0),
        )
        .unwrap();
    }
}
