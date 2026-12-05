// SPDX-License-Identifier: MIT
//! Guest smoke test of the Codec2 NVDEC HAL through the public Android `MediaCodec` NDK on a
//! `ByteBuffer` output (no Surface).
//!
//!   `c2_smoke <in.mp4> [codec name, e.g. c2.nvprolapse.hevc.decoder]`

use std::process::ExitCode;

#[cfg(not(target_os = "android"))]
fn main() -> ExitCode {
    vk_probes::io_util::errln(format_args!("c2_smoke is an Android-only guest binary"));
    ExitCode::from(2)
}

#[cfg(target_os = "android")]
mod android_impl {
    use std::env;
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::mem::zeroed;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::ptr;
    use std::slice;

    use media_tests::HdrStaticInfo;
    use vk_probes::io_util::{errln, outln};
    use vk_test_sys::{
        AMEDIA_OK, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
        AMEDIAFORMAT_KEY_HDR_STATIC_INFO, AMEDIAFORMAT_KEY_HEIGHT, AMEDIAFORMAT_KEY_MIME,
        AMEDIAFORMAT_KEY_WIDTH, AMediaCodec, AMediaCodec_configure, AMediaCodec_createCodecByName,
        AMediaCodec_createDecoderByType, AMediaCodec_delete, AMediaCodec_dequeueInputBuffer,
        AMediaCodec_dequeueOutputBuffer, AMediaCodec_getInputBuffer, AMediaCodec_getOutputBuffer,
        AMediaCodec_getOutputFormat, AMediaCodec_queueInputBuffer, AMediaCodec_releaseOutputBuffer,
        AMediaCodec_start, AMediaCodec_stop, AMediaCodecBufferInfo, AMediaExtractor,
        AMediaExtractor_advance, AMediaExtractor_delete, AMediaExtractor_getSampleTime,
        AMediaExtractor_getTrackCount, AMediaExtractor_getTrackFormat, AMediaExtractor_new,
        AMediaExtractor_readSampleData, AMediaExtractor_selectTrack,
        AMediaExtractor_setDataSourceFd, AMediaFormat, AMediaFormat_delete, AMediaFormat_getBuffer,
        AMediaFormat_getInt32, AMediaFormat_getInt64, AMediaFormat_getString, off64_t,
    };

    unsafe fn format_int(fmt: *mut AMediaFormat, key: *const c_char, dflt: i32) -> i32 {
        let mut val = dflt;
        // SAFETY: `fmt` and `key` are valid per caller contract.
        if unsafe { AMediaFormat_getInt32(fmt, key, &raw mut val) } {
            return val;
        }
        let mut wide = i64::from(dflt);
        // SAFETY: `fmt` and `key` are valid per caller contract.
        if unsafe { AMediaFormat_getInt64(fmt, key, &raw mut wide) } {
            return i32::try_from(wide).unwrap_or(dflt);
        }
        dflt
    }

    unsafe fn select_first_video_track(
        ex: *mut AMediaExtractor,
    ) -> Option<(usize, *mut AMediaFormat, CString)> {
        // SAFETY: `ex` is a live `AMediaExtractor`.
        let ntracks = unsafe { AMediaExtractor_getTrackCount(ex) };
        for i in 0..ntracks {
            // SAFETY: `i < ntracks`.
            let f = unsafe { AMediaExtractor_getTrackFormat(ex, i) };
            if f.is_null() {
                continue;
            }
            let mut mime_ptr: *const c_char = ptr::null();
            // SAFETY: reads NDK static `AMEDIAFORMAT_KEY_MIME` pointer.
            let key_mime = unsafe { AMEDIAFORMAT_KEY_MIME };
            // SAFETY: `f` is live and `key_mime` is a NDK static C string.
            let has_mime = unsafe { AMediaFormat_getString(f, key_mime, &raw mut mime_ptr) };
            if has_mime && !mime_ptr.is_null() {
                // SAFETY: `AMediaFormat_getString` returned a valid NUL-terminated string.
                let mime = unsafe { CStr::from_ptr(mime_ptr) };
                if mime.to_bytes().starts_with(b"video/") {
                    return Some((i, f, mime.to_owned()));
                }
            }
            // SAFETY: deletes non-video track format.
            unsafe { AMediaFormat_delete(f) };
        }
        None
    }

    unsafe fn log_output_format(codec: *mut AMediaCodec) {
        // SAFETY: `codec` is live.
        let of = unsafe { AMediaCodec_getOutputFormat(codec) };
        if of.is_null() {
            return;
        }
        // SAFETY: reads NDK static `AMEDIAFORMAT_KEY_WIDTH` pointer.
        let key_w = unsafe { AMEDIAFORMAT_KEY_WIDTH };
        // SAFETY: `of` is live.
        let ow = unsafe { format_int(of, key_w, 0) };
        // SAFETY: reads NDK static `AMEDIAFORMAT_KEY_HEIGHT` pointer.
        let key_h = unsafe { AMEDIAFORMAT_KEY_HEIGHT };
        // SAFETY: `of` is live.
        let oh = unsafe { format_int(of, key_h, 0) };
        outln(format_args!("output format: {ow}x{oh}"));

        let mut hdr_ptr: *mut c_void = ptr::null_mut();
        let mut hdr_len = 0_usize;
        // SAFETY: reads NDK static `AMEDIAFORMAT_KEY_HDR_STATIC_INFO` pointer.
        let key_hdr = unsafe { AMEDIAFORMAT_KEY_HDR_STATIC_INFO };
        // SAFETY: queries `hdr-static-info` buffer on `of`.
        let has_hdr =
            unsafe { AMediaFormat_getBuffer(of, key_hdr, &raw mut hdr_ptr, &raw mut hdr_len) };
        if has_hdr && !hdr_ptr.is_null() && hdr_len >= 25 {
            // SAFETY: `AMediaFormat_getBuffer` returned `hdr_len` readable bytes valid while `of` lives.
            let bytes = unsafe { slice::from_raw_parts(hdr_ptr.cast::<u8>(), hdr_len) };
            if let Some(h) = HdrStaticInfo::parse(bytes) {
                let f = h.fields;
                outln(format_args!(
                    "hdr-static-info: type {} R({},{}) G({},{}) B({},{}) W({},{}) maxL {} minL {} MaxCLL {} MaxFALL {}",
                    h.descriptor_type,
                    f[0],
                    f[1],
                    f[2],
                    f[3],
                    f[4],
                    f[5],
                    f[6],
                    f[7],
                    f[8],
                    f[9],
                    f[10],
                    f[11]
                ));
            }
        }
        // SAFETY: deletes `of`.
        unsafe { AMediaFormat_delete(of) };
    }

    unsafe fn decode_loop(
        ex: *mut AMediaExtractor,
        codec: *mut AMediaCodec,
        w: i32,
        h: i32,
    ) -> (usize, usize, bool) {
        let mut info: AMediaCodecBufferInfo = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        let min_frame_bytes =
            usize::try_from(w).unwrap_or(0) * usize::try_from(h).unwrap_or(0) * 3 / 2;
        let mut frames = 0_usize;
        let mut bad = 0_usize;
        let mut input_done = false;
        let mut eos_queued = false;

        for _ in 0..10_000 {
            if !input_done {
                // SAFETY: `codec` is started.
                let in_idx = unsafe { AMediaCodec_dequeueInputBuffer(codec, 10_000) };
                if let Ok(idx) = usize::try_from(in_idx) {
                    let mut cap = 0_usize;
                    // SAFETY: `idx` was dequeued from `codec`.
                    let p = unsafe { AMediaCodec_getInputBuffer(codec, idx, &raw mut cap) };
                    // SAFETY: `p` has capacity `cap` writable bytes.
                    let n = unsafe { AMediaExtractor_readSampleData(ex, p, cap) };
                    if let Ok(n_usize) = usize::try_from(n) {
                        // SAFETY: reads current extractor sample timestamp.
                        let pts = unsafe { AMediaExtractor_getSampleTime(ex) };
                        let pts_u = u64::try_from(pts).unwrap_or(0);
                        // SAFETY: queues filled input buffer back to `codec`.
                        let _st = unsafe {
                            AMediaCodec_queueInputBuffer(codec, idx, 0, n_usize, pts_u, 0)
                        };
                        // SAFETY: advances extractor to next sample.
                        let _adv = unsafe { AMediaExtractor_advance(ex) };
                    } else {
                        // SAFETY: queues EOS marker on `idx`.
                        let _st = unsafe {
                            AMediaCodec_queueInputBuffer(
                                codec,
                                idx,
                                0,
                                0,
                                0,
                                AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                            )
                        };
                        input_done = true;
                        eos_queued = true;
                    }
                }
            }
            // SAFETY: `codec` is started and `info` is writable.
            let out_idx = unsafe { AMediaCodec_dequeueOutputBuffer(codec, &raw mut info, 10_000) };
            if let Ok(idx) = usize::try_from(out_idx) {
                if info.size > 0 {
                    let mut cap = 0_usize;
                    // SAFETY: `idx` was dequeued from `codec`.
                    let data = unsafe { AMediaCodec_getOutputBuffer(codec, idx, &raw mut cap) };
                    let sz = usize::try_from(info.size).unwrap_or(0);
                    if data.is_null() || sz < min_frame_bytes {
                        bad += 1;
                    }
                    frames += 1;
                }
                // SAFETY: releases output buffer `idx`.
                let _rel = unsafe { AMediaCodec_releaseOutputBuffer(codec, idx, false) };
                if (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0 {
                    break;
                }
            } else if out_idx
                == isize::try_from(AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED).unwrap_or(-2)
            {
                // SAFETY: `codec` reported output format change.
                unsafe { log_output_format(codec) };
            }
        }
        (frames, bad, eos_queued)
    }

    pub(crate) fn run() -> i32 {
        let args: Vec<String> = env::args().collect();
        if args.len() < 2 {
            errln(format_args!(
                "usage: c2_smoke <in.mp4> [codec name, e.g. c2.nvprolapse.hevc.decoder]"
            ));
            return 2;
        }
        let Ok(cpath) = CString::new(args[1].as_str()) else {
            errln(format_args!("open({}) failed", args[1]));
            return 2;
        };
        // SAFETY: `cpath` is a valid NUL-terminated path.
        let raw_fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if raw_fd < 0 {
            errln(format_args!("open({}) failed", args[1]));
            return 2;
        }
        // SAFETY: `raw_fd` is freshly opened and owned here.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut st: libc::stat = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `fd` is open and `st` is writable.
        if unsafe { libc::fstat(fd.as_raw_fd(), &raw mut st) } != 0 {
            errln(format_args!("open({}) failed", args[1]));
            return 2;
        }

        // SAFETY: creates a new `AMediaExtractor`.
        let ex = unsafe { AMediaExtractor_new() };
        if ex.is_null() {
            errln(format_args!("AMediaExtractor_new failed"));
            return 2;
        }
        let size_off = off64_t::from(st.st_size);
        // SAFETY: `ex` and `fd` are valid.
        if unsafe { AMediaExtractor_setDataSourceFd(ex, fd.as_raw_fd(), 0, size_off) } != AMEDIA_OK
        {
            errln(format_args!("setDataSourceFd({}) failed", args[1]));
            // SAFETY: deletes `ex`.
            let _del = unsafe { AMediaExtractor_delete(ex) };
            return 2;
        }
        // SAFETY: `ex` has a valid data source.
        let Some((track, fmt, mime)) = (unsafe { select_first_video_track(ex) }) else {
            errln(format_args!("no video track"));
            // SAFETY: deletes `ex`.
            let _del = unsafe { AMediaExtractor_delete(ex) };
            return 2;
        };
        // SAFETY: selects `track`.
        let _sel = unsafe { AMediaExtractor_selectTrack(ex, track) };
        // SAFETY: reads NDK static `AMEDIAFORMAT_KEY_WIDTH` pointer.
        let key_w = unsafe { AMEDIAFORMAT_KEY_WIDTH };
        // SAFETY: `fmt` is live.
        let w = unsafe { format_int(fmt, key_w, 0) };
        // SAFETY: reads NDK static `AMEDIAFORMAT_KEY_HEIGHT` pointer.
        let key_h = unsafe { AMEDIAFORMAT_KEY_HEIGHT };
        // SAFETY: `fmt` is live.
        let h = unsafe { format_int(fmt, key_h, 0) };
        let mime_str = mime.to_string_lossy();

        let codec = if let Some(name) = args.get(2) {
            let Ok(cname) = CString::new(name.as_str()) else {
                errln(format_args!("invalid codec name {name}"));
                return 2;
            };
            // SAFETY: `cname` is a valid NUL-terminated string.
            unsafe { AMediaCodec_createCodecByName(cname.as_ptr()) }
        } else {
            // SAFETY: `mime` is a valid NUL-terminated MIME string.
            unsafe { AMediaCodec_createDecoderByType(mime.as_ptr()) }
        };
        if codec.is_null() {
            errln(format_args!("no decoder for {mime_str}"));
            // SAFETY: cleans up `fmt` and `ex`.
            let _fdel = unsafe { AMediaFormat_delete(fmt) };
            // SAFETY: deletes `ex`.
            let _edel = unsafe { AMediaExtractor_delete(ex) };
            return 77;
        }
        // SAFETY: configures `codec` with `fmt` for ByteBuffer output (no Surface).
        if unsafe { AMediaCodec_configure(codec, fmt, ptr::null_mut(), ptr::null_mut(), 0) }
            != AMEDIA_OK
        {
            errln(format_args!("configure({mime_str}) failed"));
            // SAFETY: cleans up `codec`, `fmt`, `ex`.
            let _cdel = unsafe { AMediaCodec_delete(codec) };
            // SAFETY: cleans up `fmt`.
            let _fdel = unsafe { AMediaFormat_delete(fmt) };
            // SAFETY: cleans up `ex`.
            let _edel = unsafe { AMediaExtractor_delete(ex) };
            return 2;
        }
        // SAFETY: starts configured `codec`.
        if unsafe { AMediaCodec_start(codec) } != AMEDIA_OK {
            errln(format_args!("start failed"));
            // SAFETY: cleans up `codec`.
            let _cdel = unsafe { AMediaCodec_delete(codec) };
            // SAFETY: cleans up `fmt`.
            let _fdel = unsafe { AMediaFormat_delete(fmt) };
            // SAFETY: cleans up `ex`.
            let _edel = unsafe { AMediaExtractor_delete(ex) };
            return 2;
        }

        // SAFETY: `ex` and `codec` are started and valid.
        let (frames, bad, eos_queued) = unsafe { decode_loop(ex, codec, w, h) };
        // SAFETY: stops `codec`.
        let _stop = unsafe { AMediaCodec_stop(codec) };
        // SAFETY: deletes `codec`.
        let _cdel = unsafe { AMediaCodec_delete(codec) };
        // SAFETY: deletes `fmt`.
        let _fdel = unsafe { AMediaFormat_delete(fmt) };
        // SAFETY: deletes `ex`.
        let _edel = unsafe { AMediaExtractor_delete(ex) };

        if !eos_queued {
            errln(format_args!("{mime_str}: never reached end of stream"));
            return 1;
        }
        outln(format_args!(
            "{mime_str}: {frames} frames, {w}x{h}, {bad} bad buffers"
        ));
        i32::from(!(frames > 0 && bad == 0))
    }
}

#[cfg(target_os = "android")]
fn main() -> ExitCode {
    let code = android_impl::run();
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}
