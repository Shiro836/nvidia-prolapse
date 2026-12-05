// SPDX-License-Identifier: MIT
//! Safe Rust wrapper around `codec2-sys` (`nv_video_*`, `poll`, `close`).
//!
//! Owns [`VideoDevice`] (`nv_video_device_open` / `nv_video_device_close`) and implements
//! [`codec2_logic::decoder::VideoBackend`] over a borrowed `*mut NvVideoDevice`.
//! Single-threaded per session; [`VideoDevice`] may be shared across sessions on different
//! threads per `rm/video/nv_video.h`.

use std::io;
use std::ptr::NonNull;

use codec2_logic::caps::{Codec, DeviceInfo, RawCodecCaps};
use codec2_logic::decoder::{
    HdrMetadata, Picture, SessionConfig, Target, VideoBackend, VideoError,
};
use codec2_sys as sys;

#[cfg(not(test))]
use std::ffi::CStr;
#[cfg(not(test))]
use std::ptr;

#[cfg(not(test))]
use codec2_logic::decoder::MasteringDisplay;

#[cfg(not(test))]
fn last_error_string() -> String {
    // SAFETY: `nv_video_last_error` takes no arguments and returns either null or a valid
    // NUL-terminated string living in thread-local storage until the next `nv_video_*` call.
    let ptr = unsafe { sys::nv_video_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: `ptr` is non-null and NUL-terminated for the duration of this borrow.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_string_lossy().into_owned()
}

#[cfg(not(test))]
fn c_char_array_to_string(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&ch| ch != 0)
        .map(|&ch| ch.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Owned handle returned by `nv_video_device_open`, closed on [`Drop`].
#[derive(Debug)]
pub struct VideoDevice {
    raw: NonNull<sys::NvVideoDevice>,
    info: DeviceInfo,
}

// SAFETY: `rm/video/nv_video.h` documents that a device handle may be used concurrently from
// different threads (only individual sessions are single-threaded); `VideoDevice` only closes the
// device in `Drop` once all borrows have ended.
unsafe impl Send for VideoDevice {}
// SAFETY: See `Send` impl above; concurrent read-only queries and session creation on the device
// are thread-safe by `nv_video.h`'s threading contract.
unsafe impl Sync for VideoDevice {}

impl VideoDevice {
    /// Open the GPU through `nv_video_device_open`.
    ///
    /// # Errors
    /// Returns `(rc, last_error)` if `nv_video_device_open` fails or returns a null handle.
    #[cfg(not(test))]
    pub fn open() -> Result<Self, (i32, String)> {
        let mut raw: *mut sys::NvVideoDevice = ptr::null_mut();
        let mut info = sys::NvVideoDeviceInfo {
            abi_version: 0,
            pci_vendor: 0,
            pci_device: 0,
            chipset: 0,
            nvdec_class: 0,
            nvdec_engines: 0,
            name: [0; 64],
        };
        // SAFETY: `raw` and `info` are valid, aligned, writable stack locals for the call.
        let rc = unsafe { sys::nv_video_device_open(&raw mut raw, &raw mut info) };
        if rc != 0 {
            return Err((rc, last_error_string()));
        }
        let Some(raw) = NonNull::new(raw) else {
            return Err((
                sys::NV_VIDEO_E_INVALID,
                "nv_video_device_open returned null handle".to_owned(),
            ));
        };
        Ok(Self {
            raw,
            info: DeviceInfo {
                abi_version: info.abi_version,
                pci_vendor: info.pci_vendor,
                pci_device: info.pci_device,
                chipset: info.chipset,
                nvdec_class: info.nvdec_class,
                nvdec_engines: info.nvdec_engines,
                name: c_char_array_to_string(&info.name),
            },
        })
    }

    /// Open a mock device during unit/Miri tests (no real GPU or `libnv_bionic_native.so`).
    ///
    /// # Errors
    /// Returns `(rc, detail)` when the thread-local test stub is configured to fail `open`.
    #[cfg(test)]
    pub fn open() -> Result<Self, (i32, String)> {
        Ok(test_stub::open_device())
    }

    /// Metadata reported when opening this device.
    pub const fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Raw C device pointer for creating sessions.
    pub const fn as_ptr(&self) -> *mut sys::NvVideoDevice {
        self.raw.as_ptr()
    }

    /// Query capabilities for `codec` through `nv_video_query_caps`.
    ///
    /// # Errors
    /// Returns `(rc, last_error)` when `nv_video_query_caps` fails.
    pub fn query_caps(&self, codec: Codec) -> Result<RawCodecCaps, (i32, String)> {
        query_caps_raw(self.raw.as_ptr(), codec)
    }
}

impl Drop for VideoDevice {
    #[cfg(not(test))]
    fn drop(&mut self) {
        // SAFETY: `self.raw` was obtained from `nv_video_device_open` and is closed once here.
        unsafe { sys::nv_video_device_close(self.raw.as_ptr()) };
    }

    #[cfg(test)]
    fn drop(&mut self) {
        test_stub::close_device(self.raw);
    }
}

#[cfg(not(test))]
pub(crate) fn query_caps_raw(
    dev: *mut sys::NvVideoDevice,
    codec: Codec,
) -> Result<RawCodecCaps, (i32, String)> {
    let mut caps = sys::NvVideoCaps {
        codec: 0,
        supported: 0,
        max_width: 0,
        max_height: 0,
        min_width: 0,
        min_height: 0,
        bit_depth_mask: 0,
        chroma_420_only: 0,
        max_level: 0,
        reserved: [0; 7],
    };
    // SAFETY: `dev` is a valid open `NvVideoDevice` (guaranteed by callers of this module-private
    // helper) and `caps` is a valid writable stack local.
    let rc = unsafe { sys::nv_video_query_caps(dev, codec.as_raw(), &raw mut caps) };
    if rc != 0 {
        return Err((rc, last_error_string()));
    }
    Ok(RawCodecCaps {
        supported: caps.supported != 0,
        max_width: caps.max_width,
        max_height: caps.max_height,
        min_width: caps.min_width,
        min_height: caps.min_height,
        bit_depth_mask: caps.bit_depth_mask,
        chroma_420_only: caps.chroma_420_only != 0,
        max_level: caps.max_level,
    })
}

#[cfg(test)]
pub(crate) fn query_caps_raw(
    _dev: *mut sys::NvVideoDevice,
    codec: Codec,
) -> Result<RawCodecCaps, (i32, String)> {
    test_stub::query_caps(codec)
}

/// [`VideoBackend`] implementation calling `libnv_bionic_native.so` (`nv_video_*`).
#[derive(Debug)]
pub struct RealVideoBackend {
    dev: NonNull<sys::NvVideoDevice>,
}

// SAFETY: `RealVideoBackend` only holds a non-owning pointer to a thread-safe `NvVideoDevice`
// that outlives the decoder (enforced by caller ownership contract on `nv_c2_decoder_create`).
unsafe impl Send for RealVideoBackend {}

impl RealVideoBackend {
    /// Wrap a caller-owned `NvVideoDevice` pointer.
    ///
    /// # Safety
    /// `dev` must be a live handle returned by `nv_video_device_open` that remains valid for the
    /// entire lifetime of this `RealVideoBackend`.
    pub const unsafe fn from_raw(dev: NonNull<sys::NvVideoDevice>) -> Self {
        Self { dev }
    }
}

/// Owned `NvVideoSession` pointer wrapper for [`RealVideoBackend`].
#[derive(Debug)]
pub struct RawSession(NonNull<sys::NvVideoSession>);

// SAFETY: `nv_video.h` documents that a session is single-threaded (serialised by the owning
// decoder); moving the handle across threads while not concurrently accessed is sound.
unsafe impl Send for RawSession {}

#[cfg(not(test))]
impl VideoBackend for RealVideoBackend {
    type Session = RawSession;

    fn query_caps(&mut self, codec: Codec) -> Result<RawCodecCaps, (VideoError, String)> {
        query_caps_raw(self.dev.as_ptr(), codec)
            .map_err(|(rc, detail)| (VideoError::from_raw(rc), detail))
    }

    fn session_create(
        &mut self,
        cfg: &SessionConfig,
    ) -> Result<Self::Session, (VideoError, String)> {
        let info = sys::NvVideoSessionInfo {
            codec: cfg.codec.as_raw(),
            max_width: cfg.max_width,
            max_height: cfg.max_height,
            bit_depth: cfg.bit_depth,
            extra_output_slots: cfg.extra_output_slots,
            codec_config: if cfg.codec_config.is_empty() {
                ptr::null()
            } else {
                cfg.codec_config.as_ptr()
            },
            codec_config_len: cfg.codec_config.len(),
            reserved: [0; 8],
        };
        let mut session: *mut sys::NvVideoSession = ptr::null_mut();
        // SAFETY: `self.dev` is live per `from_raw`; `info` and `session` are valid locals, and
        // `info.codec_config` is valid for `info.codec_config_len` bytes during this call.
        let rc = unsafe {
            sys::nv_video_session_create(self.dev.as_ptr(), &raw const info, &raw mut session)
        };
        if rc != 0 {
            return Err((VideoError::from_raw(rc), last_error_string()));
        }
        let Some(non_null) = NonNull::new(session) else {
            return Err((
                VideoError::Invalid,
                "nv_video_session_create returned null session".to_owned(),
            ));
        };
        Ok(RawSession(non_null))
    }

    fn session_destroy(&mut self, session: Self::Session) {
        // SAFETY: `session.0` was created by `nv_video_session_create` and is destroyed once here.
        unsafe { sys::nv_video_session_destroy(session.0.as_ptr()) };
    }

    fn decode(
        &mut self,
        session: &mut Self::Session,
        data: Option<&[u8]>,
        timestamp: u64,
        eos: bool,
    ) -> Result<u32, (VideoError, String)> {
        let (ptr, len) = match data {
            Some(bytes) if !bytes.is_empty() => (bytes.as_ptr(), bytes.len()),
            _ => (ptr::null(), 0),
        };
        let flags = if eos {
            sys::NV_VIDEO_DECODE_END_OF_STREAM
        } else {
            0
        };
        // SAFETY: `session.0` is live; `ptr` is either null with `len == 0` or points to `len`
        // readable bytes for the duration of this call.
        let rc = unsafe { sys::nv_video_decode(session.0.as_ptr(), ptr, len, timestamp, flags) };
        match u32::try_from(rc) {
            Ok(shown) => Ok(shown),
            Err(_neg) => Err((VideoError::from_raw(rc), last_error_string())),
        }
    }

    fn required_size(
        &mut self,
        session: &mut Self::Session,
    ) -> Result<(u32, u32), (VideoError, String)> {
        let mut w = 0u32;
        let mut h = 0u32;
        // SAFETY: `session.0` is live and `w`/`h` are valid writable stack locals.
        let rc = unsafe { sys::nv_video_required_size(session.0.as_ptr(), &raw mut w, &raw mut h) };
        if rc < 0 {
            Err((VideoError::from_raw(rc), last_error_string()))
        } else {
            Ok((w, h))
        }
    }

    fn next_picture(
        &mut self,
        session: &mut Self::Session,
    ) -> Result<Option<Picture>, (VideoError, String)> {
        let mut pic = sys::NvVideoPicture {
            id: 0,
            timestamp: 0,
            width: 0,
            height: 0,
            crop_left: 0,
            crop_top: 0,
            crop_width: 0,
            crop_height: 0,
            bit_depth: 0,
            color_primaries: 0,
            transfer: 0,
            matrix: 0,
            full_range: 0,
            keyframe: 0,
            reserved: [0; 5],
        };
        // SAFETY: `session.0` is live and `pic` is a valid writable stack local.
        let rc = unsafe { sys::nv_video_next_picture(session.0.as_ptr(), &raw mut pic) };
        if rc < 0 {
            return Err((VideoError::from_raw(rc), last_error_string()));
        }
        if rc == 0 {
            return Ok(None);
        }
        Ok(Some(Picture {
            id: pic.id,
            timestamp: pic.timestamp,
            width: pic.width,
            height: pic.height,
            crop_left: pic.crop_left,
            crop_top: pic.crop_top,
            crop_width: pic.crop_width,
            crop_height: pic.crop_height,
            bit_depth: pic.bit_depth,
            color_primaries: pic.color_primaries,
            transfer: pic.transfer,
            matrix: pic.matrix,
            full_range: pic.full_range,
            keyframe: pic.keyframe,
        }))
    }

    fn flush(&mut self, session: &mut Self::Session) -> Result<(), (VideoError, String)> {
        // SAFETY: `session.0` is live.
        let rc = unsafe { sys::nv_video_flush(session.0.as_ptr()) };
        if rc != 0 {
            Err((VideoError::from_raw(rc), last_error_string()))
        } else {
            Ok(())
        }
    }

    fn copy_out(
        &mut self,
        session: &mut Self::Session,
        pic_id: u64,
        target: &mut Target,
    ) -> Result<i32, (VideoError, String)> {
        let raw_target = sys::NvVideoTarget {
            dmabuf_fd: target.dmabuf_fd,
            offset: target.offset,
            pitch: target.pitch,
            modifier: target.modifier,
            format: target.format,
            width: target.width,
            height: target.height,
            acquire_fence_fd: target.acquire_fence_fd,
            cr_dmabuf_fd: target.cr_dmabuf_fd,
            cr_pitch: target.cr_pitch,
            cr_offset: target.cr_offset,
            reserved: [0; 2],
        };
        let mut fence = -1;
        // SAFETY: `session.0` is live; `raw_target` and `fence` are valid stack locals.
        let rc = unsafe {
            sys::nv_video_copy_out(
                session.0.as_ptr(),
                pic_id,
                &raw const raw_target,
                &raw mut fence,
            )
        };
        // `copy_out` consumed (or ignored) the acquire fence; close it so the caller cannot reuse it.
        if target.acquire_fence_fd >= 0 {
            // SAFETY: `acquire_fence_fd` is owned by the target handed into `copy_out`.
            unsafe { sys::close(target.acquire_fence_fd) };
            target.acquire_fence_fd = -1;
        }
        if rc != 0 {
            Err((VideoError::from_raw(rc), last_error_string()))
        } else {
            Ok(fence)
        }
    }

    fn picture_hdr(
        &mut self,
        session: &mut Self::Session,
        pic_id: u64,
    ) -> Result<HdrMetadata, (VideoError, String)> {
        let mut meta = sys::NvVideoHdrMetadata {
            has_mastering_display: 0,
            mastering_display: sys::NvVideoMasteringDisplay {
                display_primaries_x: [0; 3],
                display_primaries_y: [0; 3],
                white_point_x: 0,
                white_point_y: 0,
                max_luminance: 0,
                min_luminance: 0,
            },
            has_content_light_level: 0,
            max_content_light_level: 0,
            max_pic_average_light_level: 0,
            reserved: [0; 6],
        };
        // SAFETY: `session.0` is live and `meta` is a valid writable stack local.
        let rc = unsafe { sys::nv_video_picture_hdr(session.0.as_ptr(), pic_id, &raw mut meta) };
        if rc < 0 {
            return Err((VideoError::from_raw(rc), last_error_string()));
        }
        Ok(HdrMetadata {
            has_mastering_display: meta.has_mastering_display != 0,
            mastering_display: MasteringDisplay {
                display_primaries_x: meta.mastering_display.display_primaries_x,
                display_primaries_y: meta.mastering_display.display_primaries_y,
                white_point_x: meta.mastering_display.white_point_x,
                white_point_y: meta.mastering_display.white_point_y,
                max_luminance: meta.mastering_display.max_luminance,
                min_luminance: meta.mastering_display.min_luminance,
            },
            has_content_light_level: meta.has_content_light_level != 0,
            max_content_light_level: meta.max_content_light_level,
            max_pic_average_light_level: meta.max_pic_average_light_level,
        })
    }

    fn picture_release(
        &mut self,
        session: &mut Self::Session,
        pic_id: u64,
    ) -> Result<(), (VideoError, String)> {
        // SAFETY: `session.0` is live.
        let rc = unsafe { sys::nv_video_picture_release(session.0.as_ptr(), pic_id) };
        if rc != 0 {
            Err((VideoError::from_raw(rc), last_error_string()))
        } else {
            Ok(())
        }
    }

    fn close_fence(&mut self, fd: i32) {
        if fd >= 0 {
            // SAFETY: `fd` is a release sync_file fd owned by this call.
            unsafe { sys::close(fd) };
        }
    }
}

#[cfg(test)]
impl VideoBackend for RealVideoBackend {
    type Session = RawSession;

    fn query_caps(&mut self, codec: Codec) -> Result<RawCodecCaps, (VideoError, String)> {
        query_caps_raw(self.dev.as_ptr(), codec)
            .map_err(|(rc, detail)| (VideoError::from_raw(rc), detail))
    }

    fn session_create(
        &mut self,
        cfg: &SessionConfig,
    ) -> Result<Self::Session, (VideoError, String)> {
        test_stub::session_create(cfg)
    }

    fn session_destroy(&mut self, session: Self::Session) {
        test_stub::session_destroy(&session);
    }

    fn decode(
        &mut self,
        session: &mut Self::Session,
        data: Option<&[u8]>,
        timestamp: u64,
        eos: bool,
    ) -> Result<u32, (VideoError, String)> {
        test_stub::decode(session, data, timestamp, eos)
    }

    fn required_size(
        &mut self,
        _session: &mut Self::Session,
    ) -> Result<(u32, u32), (VideoError, String)> {
        Err((VideoError::Invalid, "stub: no resize".to_owned()))
    }

    fn next_picture(
        &mut self,
        session: &mut Self::Session,
    ) -> Result<Option<Picture>, (VideoError, String)> {
        Ok(test_stub::next_picture(session))
    }

    fn flush(&mut self, session: &mut Self::Session) -> Result<(), (VideoError, String)> {
        test_stub::flush(session);
        Ok(())
    }

    fn copy_out(
        &mut self,
        _session: &mut Self::Session,
        _pic_id: u64,
        target: &mut Target,
    ) -> Result<i32, (VideoError, String)> {
        target.acquire_fence_fd = -1;
        test_stub::copy_out()
    }

    fn picture_hdr(
        &mut self,
        _session: &mut Self::Session,
        _pic_id: u64,
    ) -> Result<HdrMetadata, (VideoError, String)> {
        Ok(HdrMetadata::default())
    }

    fn picture_release(
        &mut self,
        _session: &mut Self::Session,
        _pic_id: u64,
    ) -> Result<(), (VideoError, String)> {
        Ok(())
    }

    fn close_fence(&mut self, _fd: i32) {}
}

/// Wait for a `sync_file` fd to signal within `timeout_ms` (retrying on `EINTR`) and close `fd`.
///
/// Returns `true` when `fd < 0` or `poll` reports `POLLIN`; returns `false` on timeout or
/// poll error. Always closes `fd` when `fd >= 0`.
pub fn wait_and_close_fence(fd: i32, timeout_ms: i32) -> bool {
    if fd < 0 {
        return true;
    }
    let Ok(pollin) = i16::try_from(sys::POLLIN) else {
        // SAFETY: `fd` is owned by this call and closed unconditionally.
        unsafe { sys::close(fd) };
        return false;
    };
    let mut pfd = sys::pollfd {
        fd,
        events: pollin,
        revents: 0,
    };
    let eintr = i32::try_from(sys::EINTR).ok();
    let rc = loop {
        // SAFETY: `pfd` is a valid 1-element `pollfd` buffer for the duration of `poll`.
        let r = unsafe { sys::poll(&raw mut pfd, 1, timeout_ms) };
        if r < 0 && eintr.is_some() && io::Error::last_os_error().raw_os_error() == eintr {
            continue;
        }
        break r;
    };
    // SAFETY: `fd` is owned by this call and closed unconditionally after waiting.
    unsafe { sys::close(fd) };
    rc == 1
}

#[cfg(test)]
pub(crate) mod test_stub {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    #[derive(Debug)]
    pub(crate) struct Config {
        pub(crate) nvdec_class: u32,
        pub(crate) inject_caps_error: Option<i32>,
        pub(crate) inject_create_error: Option<VideoError>,
        pub(crate) inject_decode_error: Option<VideoError>,
        pub(crate) inject_copy_error: Option<VideoError>,
        pub(crate) ready: VecDeque<Picture>,
    }

    impl Default for Config {
        fn default() -> Self {
            Self {
                nvdec_class: 0xcfb0,
                inject_caps_error: None,
                inject_create_error: None,
                inject_decode_error: None,
                inject_copy_error: None,
                ready: VecDeque::new(),
            }
        }
    }

    thread_local! {
        pub(crate) static STATE: RefCell<Config> = RefCell::new(Config::default());
    }

    pub(crate) fn reset() {
        STATE.with(|s| *s.borrow_mut() = Config::default());
    }

    pub(crate) fn open_device() -> VideoDevice {
        let nvdec_class = STATE.with(|s| s.borrow().nvdec_class);
        let dummy = Box::into_raw(Box::new(0u8)).cast::<sys::NvVideoDevice>();
        let raw = NonNull::new(dummy).expect("Box::into_raw is non-null");
        VideoDevice {
            raw,
            info: DeviceInfo {
                abi_version: codec2_logic::caps::NV_VIDEO_ABI_VERSION,
                pci_vendor: 0x10de,
                pci_device: 0x2b85,
                chipset: 0x1b2,
                nvdec_class,
                nvdec_engines: 1,
                name: "stub".to_owned(),
            },
        }
    }

    pub(crate) fn close_device(raw: NonNull<sys::NvVideoDevice>) {
        // SAFETY: `raw` was allocated by `Box::into_raw(Box::new(0u8))` in `open_device`.
        drop(unsafe { Box::from_raw(raw.as_ptr().cast::<u8>()) });
    }

    pub(crate) fn query_caps(_codec: Codec) -> Result<RawCodecCaps, (i32, String)> {
        if let Some(rc) = STATE.with(|s| s.borrow().inject_caps_error) {
            return Err((rc, "stub caps error".to_owned()));
        }
        let supported = STATE.with(|s| s.borrow().nvdec_class != 0);
        Ok(RawCodecCaps {
            supported,
            max_width: 8192,
            max_height: 8192,
            min_width: 64,
            min_height: 64,
            bit_depth_mask: (1 << 8) | (1 << 10),
            chroma_420_only: true,
            max_level: 0,
        })
    }

    pub(crate) fn session_create(_cfg: &SessionConfig) -> Result<RawSession, (VideoError, String)> {
        if let Some(err) = STATE.with(|s| s.borrow().inject_create_error) {
            return Err((err, format!("stub create {}", err.name())));
        }
        let dummy = Box::into_raw(Box::new(0u8)).cast::<sys::NvVideoSession>();
        let raw = NonNull::new(dummy).expect("Box::into_raw is non-null");
        Ok(RawSession(raw))
    }

    pub(crate) fn session_destroy(session: &RawSession) {
        // SAFETY: `session.0` was allocated by `Box::into_raw(Box::new(0u8))` in `session_create`.
        drop(unsafe { Box::from_raw(session.0.as_ptr().cast::<u8>()) });
    }

    pub(crate) fn decode(
        _session: &mut RawSession,
        data: Option<&[u8]>,
        timestamp: u64,
        _eos: bool,
    ) -> Result<u32, (VideoError, String)> {
        if let Some(err) = STATE.with(|s| s.borrow().inject_decode_error) {
            return Err((err, format!("stub decode {}", err.name())));
        }
        if data.is_some() {
            STATE.with(|s| {
                s.borrow_mut().ready.push_back(Picture {
                    id: timestamp + 1,
                    timestamp,
                    width: 640,
                    height: 360,
                    crop_width: 640,
                    crop_height: 360,
                    bit_depth: 8,
                    keyframe: 1,
                    ..Picture::default()
                });
            });
            return Ok(1);
        }
        Ok(0)
    }

    pub(crate) fn next_picture(_session: &mut RawSession) -> Option<Picture> {
        STATE.with(|s| s.borrow_mut().ready.pop_front())
    }

    pub(crate) fn flush(_session: &mut RawSession) {
        STATE.with(|s| s.borrow_mut().ready.clear());
    }

    pub(crate) fn copy_out() -> Result<i32, (VideoError, String)> {
        if let Some(err) = STATE.with(|s| s.borrow().inject_copy_error) {
            return Err((err, format!("stub copy {}", err.name())));
        }
        Ok(-1)
    }
}
