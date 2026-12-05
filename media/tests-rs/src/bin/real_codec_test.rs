// SPDX-License-Identifier: MIT
//! Host end-to-end test of the Rust `codec2` decoder wrapper on the real `nv_video` backend
//! (`libnv_bionic_native.so`) and GPU, for every codec the Codec2 HAL advertises.
//!
//!   `real_codec_test <h264|hevc|vp9|av1> <stream> <ref.raw|-> <w> <h> [pool buffers]`
//!
//! Exit: 0 PASS, 1 FAIL, 2 usage/environment, 77 codec or bit depth not supported by this GPU.

use std::collections::BTreeSet;
use std::env;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs;
use std::mem::zeroed;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::process::ExitCode;
use std::ptr;
use std::slice;

use codec2::abi::{
    NVC2_STATUS_AGAIN, NVC2_STATUS_ERROR, NVC2_STATUS_OK, NvC2DecoderConfig, NvC2Output,
    NvC2OutputBuffer, NvC2PoolCallbacks, NvC2Target, nv_c2_decoder_create, nv_c2_decoder_destroy,
    nv_c2_decoder_drain, nv_c2_decoder_last_error, nv_c2_decoder_queue, nv_c2_wait_fence,
};
use codec2_sys::{
    NV_VIDEO_CODEC_AV1, NV_VIDEO_CODEC_H264, NV_VIDEO_CODEC_HEVC, NV_VIDEO_CODEC_VP9,
    NV_VIDEO_FORMAT_NV12, NV_VIDEO_FORMAT_P010, NV_VIDEO_FORMAT_YUV420P, NvVideoCaps,
    NvVideoDevice, NvVideoDeviceInfo, nv_video_device_close, nv_video_device_open,
    nv_video_last_error, nv_video_query_caps,
};
use media_tests::{
    OutputMode, PoolLayout, access_units, align_up, diff_bytes, fnv1a_64, ivf_units,
    parse_expected_hashes,
};
use nv_rm_core::conv::u64_from_usize;
use vk_probes::io_util::{cbuf_to_string, errln, outln};
use vk_test_sys::{VK_TEST_SYS_DMA_HEAP_IOCTL_ALLOC, dma_heap_allocation_data};

struct HeapBuf {
    fd: OwnedFd,
    size: usize,
    busy: bool,
}

struct HeapPool {
    bufs: Vec<HeapBuf>,
    layout: PoolLayout,
}

impl HeapPool {
    fn alloc(count: usize, layout: PoolLayout) -> Result<Self, String> {
        // SAFETY: opens `/dev/dma_heap/system` for dma-buf allocation.
        let raw_heap = unsafe {
            libc::open(
                c"/dev/dma_heap/system".as_ptr(),
                libc::O_RDWR | libc::O_CLOEXEC,
            )
        };
        if raw_heap < 0 {
            return Err(format!(
                "/dev/dma_heap/system: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `raw_heap` is freshly opened and owned here.
        let heap = unsafe { OwnedFd::from_raw_fd(raw_heap) };

        let alloc_len = (layout.size + 4095) & !4095_usize;
        let mut bufs = Vec::with_capacity(count);
        for _ in 0..count {
            let mut req = dma_heap_allocation_data {
                len: u64_from_usize(alloc_len),
                fd: 0,
                fd_flags: u32::try_from(libc::O_RDWR | libc::O_CLOEXEC).unwrap_or(0),
                heap_flags: 0,
            };
            #[cfg(target_os = "android")]
            let ioctl_req: c_int =
                c_int::from_ne_bytes(VK_TEST_SYS_DMA_HEAP_IOCTL_ALLOC.to_ne_bytes());
            #[cfg(not(target_os = "android"))]
            let ioctl_req: libc::c_ulong = libc::c_ulong::from(VK_TEST_SYS_DMA_HEAP_IOCTL_ALLOC);
            // SAFETY: `DMA_HEAP_IOCTL_ALLOC` writes `req.fd` on success.
            let rc = unsafe { libc::ioctl(heap.as_raw_fd(), ioctl_req, &raw mut req) };
            if rc != 0 {
                return Err(format!(
                    "DMA_HEAP_IOCTL_ALLOC: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let raw_fd = c_int::try_from(req.fd).unwrap_or(-1);
            // SAFETY: `raw_fd` was freshly allocated by `DMA_HEAP_IOCTL_ALLOC`.
            let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            bufs.push(HeapBuf {
                fd,
                size: usize::try_from(req.len).unwrap_or(alloc_len),
                busy: false,
            });
        }
        Ok(Self { bufs, layout })
    }

    unsafe extern "C" fn fetch_cb(
        ud: *mut c_void,
        fw: u32,
        fh: u32,
        format: u32,
        out: *mut NvC2OutputBuffer,
    ) -> c_int {
        if ud.is_null() || out.is_null() {
            return -libc::EINVAL;
        }
        // SAFETY: `ud` points to our live `HeapPool` on the caller stack for the call duration.
        let pool = unsafe { &mut *ud.cast::<Self>() };
        let want = if pool.layout.mode == OutputMode::P010 {
            NV_VIDEO_FORMAT_P010
        } else {
            NV_VIDEO_FORMAT_NV12
        };
        if format != want || fw > pool.layout.width || fh > pool.layout.height {
            return -libc::EINVAL;
        }
        for (i, buf) in pool.bufs.iter_mut().enumerate() {
            if buf.busy {
                continue;
            }
            buf.busy = true;
            let fd = buf.fd.as_raw_fd();
            let target = if pool.layout.mode == OutputMode::Yv12 {
                NvC2Target {
                    dmabuf_fd: [fd, fd],
                    offset: [0, u64::from(pool.layout.cb_off)],
                    pitch: [pool.layout.y_stride, pool.layout.c_stride],
                    modifier: 0,
                    format: NV_VIDEO_FORMAT_YUV420P,
                    width: pool.layout.block_w,
                    height: pool.layout.block_h,
                    acquire_fence_fd: -1,
                    cr_dmabuf_fd: fd,
                    cr_pitch: pool.layout.c_stride,
                    cr_offset: u64::from(pool.layout.cr_off),
                }
            } else {
                NvC2Target {
                    dmabuf_fd: [fd, fd],
                    offset: [
                        0,
                        u64::from(pool.layout.pitch) * u64::from(pool.layout.luma_rows),
                    ],
                    pitch: [pool.layout.pitch, pool.layout.pitch],
                    modifier: 0,
                    format: want,
                    width: pool.layout.width,
                    height: pool.layout.height,
                    acquire_fence_fd: -1,
                    cr_dmabuf_fd: -1,
                    cr_pitch: 0,
                    cr_offset: 0,
                }
            };
            let buf_out = NvC2OutputBuffer {
                target,
                cookie: u64_from_usize(i),
            };
            // SAFETY: `out` is a valid writable `NvC2OutputBuffer` pointer from `codec2`.
            unsafe { ptr::write(out, buf_out) };
            return 0;
        }
        -libc::EAGAIN
    }

    unsafe extern "C" fn discard_cb(ud: *mut c_void, b: *const NvC2OutputBuffer) {
        if ud.is_null() || b.is_null() {
            return;
        }
        // SAFETY: `ud` points to our live `HeapPool`.
        let pool = unsafe { &mut *ud.cast::<Self>() };
        // SAFETY: `b` points to a valid `NvC2OutputBuffer` from `codec2`.
        let cookie = unsafe { (*b).cookie };
        if let Ok(idx) = usize::try_from(cookie)
            && let Some(slot) = pool.bufs.get_mut(idx)
        {
            slot.busy = false;
        }
    }

    fn callbacks(&mut self) -> NvC2PoolCallbacks {
        NvC2PoolCallbacks {
            user_data: (&raw mut *self).cast::<c_void>(),
            fetch: Some(Self::fetch_cb),
            discard: Some(Self::discard_cb),
        }
    }
}

fn cstr_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: `nv_video_last_error` / `nv_c2_decoder_last_error` return NUL-terminated C strings.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

struct CliArgs {
    codec_name: String,
    codec: u32,
    stream_path: String,
    stream: Vec<u8>,
    ref_bytes: Vec<u8>,
    width: u32,
    height: u32,
    npool: usize,
    mode: OutputMode,
    expect_hashes: Vec<u64>,
    print_hashes: bool,
    combined_eos: bool,
}

fn parse_cli() -> Result<CliArgs, i32> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        errln(format_args!(
            "usage: real_codec_test <h264|hevc|vp9|av1> <stream> <ref.raw|-> <w> <h> [pool]\n       REAL_MODE=nv12|p010|yv12 (default nv12), REAL_EXPECT=<hashes>"
        ));
        return Err(2);
    }
    let codec_name = args[1].clone();
    let codec = match codec_name.as_str() {
        "h264" => NV_VIDEO_CODEC_H264,
        "hevc" => NV_VIDEO_CODEC_HEVC,
        "vp9" => NV_VIDEO_CODEC_VP9,
        "av1" => NV_VIDEO_CODEC_AV1,
        _ => {
            errln(format_args!("unknown codec {codec_name}"));
            return Err(2);
        }
    };
    let stream_path = args[2].clone();
    let stream = fs::read(&stream_path).map_err(|e| {
        errln(format_args!("{stream_path}: {e}"));
        2
    })?;
    let ref_bytes = if args[3] == "-" {
        Vec::new()
    } else {
        fs::read(&args[3]).map_err(|e| {
            errln(format_args!("{}: {e}", args[3]));
            2
        })?
    };
    let width: u32 = args[4].parse().unwrap_or(0);
    let height: u32 = args[5].parse().unwrap_or(0);
    let npool: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(3);
    let mode_env = env::var("REAL_MODE").unwrap_or_else(|_| "nv12".to_owned());
    let Some(mode) = OutputMode::parse(&mode_env) else {
        errln(format_args!("REAL_MODE={mode_env}: nv12, p010 or yv12"));
        return Err(2);
    };
    let expect_hashes = match env::var("REAL_EXPECT") {
        Ok(path) => {
            let text = fs::read_to_string(&path).map_err(|e| {
                errln(format_args!("{path}: {e}"));
                2
            })?;
            parse_expected_hashes(&text)
        }
        Err(_) => Vec::new(),
    };
    let print_hashes = env::var_os("REAL_PRINT_HASHES").is_some();
    let combined_eos = env::var_os("REAL_EOS_ON_LAST").is_some();

    Ok(CliArgs {
        codec_name,
        codec,
        stream_path,
        stream,
        ref_bytes,
        width,
        height,
        npool,
        mode,
        expect_hashes,
        print_hashes,
        combined_eos,
    })
}

struct DecodeState {
    layout: PoolLayout,
    ref_frame: usize,
    ref_frames: usize,
    packed: Vec<u8>,
    returned: BTreeSet<u64>,
    shown: usize,
    empties: usize,
    bad_frames: usize,
    agains: usize,
    eos_seen: bool,
    order_ok: bool,
}

impl DecodeState {
    fn new(layout: PoolLayout, ref_len: usize) -> Self {
        let ref_frame = layout.ref_frame_bytes();
        let ref_frames = ref_len.checked_div(ref_frame).unwrap_or(0);
        Self {
            layout,
            ref_frame,
            ref_frames,
            packed: vec![0_u8; ref_frame],
            returned: BTreeSet::new(),
            shown: 0,
            empties: 0,
            bad_frames: 0,
            agains: 0,
            eos_seen: false,
            order_ok: true,
        }
    }

    fn consume_outputs(
        &mut self,
        outs: &[NvC2Output],
        pool: &mut HeapPool,
        cli: &CliArgs,
    ) -> Result<(), i32> {
        let have_ref = !cli.ref_bytes.is_empty();
        for o in outs {
            if self.returned.contains(&o.index) || self.eos_seen {
                self.order_ok = false;
            }
            self.returned.insert(o.index);
            if o.eos {
                self.eos_seen = true;
            }
            if o.empty {
                if !o.eos {
                    self.empties += 1;
                }
                continue;
            }
            if o.release_fence >= 0 && nv_c2_wait_fence(o.release_fence, 2000) != 0 {
                errln(format_args!("copy fence timeout"));
                return Err(1);
            }
            let idx = usize::try_from(o.buffer.cookie).unwrap_or(usize::MAX);
            let Some(buf) = pool.bufs.get_mut(idx) else {
                errln(format_args!("invalid buffer cookie {}", o.buffer.cookie));
                return Err(1);
            };
            // SAFETY: maps `buf.size` readable bytes of the pool dma-buf.
            let mapped = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    buf.size,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    buf.fd.as_raw_fd(),
                    0,
                )
            };
            if mapped == libc::MAP_FAILED {
                errln(format_args!("mmap: {}", std::io::Error::last_os_error()));
                return Err(1);
            }
            {
                // SAFETY: `mapped` covers `buf.size` readable bytes until `munmap`.
                let src = unsafe { slice::from_raw_parts(mapped.cast::<u8>(), buf.size) };
                self.layout.pack_display_frame(src, &mut self.packed);
            }
            // SAFETY: unmaps `mapped` returned by `libc::mmap`.
            let _rc: c_int = unsafe { libc::munmap(mapped, buf.size) };

            if have_ref {
                if cli.print_hashes {
                    outln(format_args!("{:016x}", fnv1a_64(&self.packed)));
                }
                if self.shown >= self.ref_frames {
                    errln(format_args!("more pictures than reference frames"));
                    return Err(1);
                }
                let ref_slice =
                    &cli.ref_bytes[self.shown * self.ref_frame..(self.shown + 1) * self.ref_frame];
                let diff = diff_bytes(&self.packed, ref_slice);
                if diff != 0 {
                    self.bad_frames += 1;
                    errln(format_args!(
                        "picture {} (unit {}): {diff} bytes differ",
                        self.shown, o.index
                    ));
                }
            } else if !cli.expect_hashes.is_empty() || cli.print_hashes {
                let got = fnv1a_64(&self.packed);
                if cli.print_hashes {
                    outln(format_args!("{got:016x}"));
                }
                if !cli.expect_hashes.is_empty() {
                    if self.shown >= cli.expect_hashes.len() {
                        errln(format_args!("more pictures than expected hashes"));
                        return Err(1);
                    }
                    let want = cli.expect_hashes[self.shown];
                    if got != want {
                        self.bad_frames += 1;
                        errln(format_args!(
                            "picture {} (unit {}): hash {got:016x} != {want:016x}",
                            self.shown, o.index
                        ));
                    }
                }
            }
            self.shown += 1;
            buf.busy = false;
        }
        Ok(())
    }
}

fn split_units(cli: &CliArgs) -> Result<Vec<(usize, usize)>, i32> {
    let units = if cli.codec == NV_VIDEO_CODEC_VP9 || cli.codec == NV_VIDEO_CODEC_AV1 {
        if cli.stream.len() < 32 || &cli.stream[..4] != b"DKIF" {
            errln(format_args!("{} needs an IVF stream", cli.codec_name));
            return Err(2);
        }
        ivf_units(&cli.stream)
    } else {
        access_units(&cli.stream, cli.codec == NV_VIDEO_CODEC_HEVC)
    };
    if units.is_empty() {
        errln(format_args!("no input units in {}", cli.stream_path));
        return Err(2);
    }
    Ok(units)
}

unsafe fn drain_step(
    dec: *mut codec2::abi::NvC2Decoder,
    pool: &mut HeapPool,
    state: &mut DecodeState,
    cli: &CliArgs,
) -> Result<usize, i32> {
    let cbs = pool.callbacks();
    let mut outs_ptr: *const NvC2Output = ptr::null();
    let mut count = 0_usize;
    // SAFETY: `dec` and `cbs` are valid; `outs_ptr` is valid until the next decoder call.
    let st = unsafe { nv_c2_decoder_drain(dec, &raw const cbs, &raw mut outs_ptr, &raw mut count) };
    let outs = if count > 0 && !outs_ptr.is_null() {
        // SAFETY: `codec2` returned `count` valid `NvC2Output` entries.
        unsafe { slice::from_raw_parts(outs_ptr, count) }
    } else {
        &[]
    };
    state.consume_outputs(outs, pool, cli)?;
    if st == NVC2_STATUS_ERROR {
        // SAFETY: `dec` is live.
        let msg = cstr_lossy(unsafe { nv_c2_decoder_last_error(dec) });
        errln(format_args!("drain: {msg}"));
        return Err(2);
    }
    Ok(count)
}

unsafe fn drive_decode(
    dec: *mut codec2::abi::NvC2Decoder,
    units: &[(usize, usize)],
    pool: &mut HeapPool,
    state: &mut DecodeState,
    cli: &CliArgs,
) -> Result<(), i32> {
    for (u, &(start, end)) in units.iter().enumerate() {
        let slice_data = &cli.stream[start..end];
        let last = cli.combined_eos && u + 1 == units.len();
        loop {
            let cbs = pool.callbacks();
            let mut outs_ptr: *const NvC2Output = ptr::null();
            let mut count = 0_usize;
            // SAFETY: `dec`, `slice_data`, and `cbs` are valid.
            let st = unsafe {
                nv_c2_decoder_queue(
                    dec,
                    slice_data.as_ptr(),
                    slice_data.len(),
                    u64_from_usize(u),
                    last,
                    false,
                    &raw const cbs,
                    &raw mut outs_ptr,
                    &raw mut count,
                )
            };
            let outs = if count > 0 && !outs_ptr.is_null() {
                // SAFETY: `codec2` returned `count` valid `NvC2Output` entries.
                unsafe { slice::from_raw_parts(outs_ptr, count) }
            } else {
                &[]
            };
            state.consume_outputs(outs, pool, cli)?;
            if st == NVC2_STATUS_ERROR {
                // SAFETY: `dec` is live.
                let msg = cstr_lossy(unsafe { nv_c2_decoder_last_error(dec) });
                errln(format_args!("queue(unit {u}): {msg}"));
                return Err(2);
            }
            if st == NVC2_STATUS_OK {
                break;
            }
            state.agains += 1;
            // SAFETY: `dec` is live.
            let _drained = unsafe { drain_step(dec, pool, state, cli) }?;
        }
    }

    if !cli.combined_eos {
        let cbs = pool.callbacks();
        let mut outs_ptr: *const NvC2Output = ptr::null();
        let mut count = 0_usize;
        // SAFETY: sends empty EOS unit to live `dec`.
        let st = unsafe {
            nv_c2_decoder_queue(
                dec,
                ptr::null(),
                0,
                u64_from_usize(units.len()),
                true,
                false,
                &raw const cbs,
                &raw mut outs_ptr,
                &raw mut count,
            )
        };
        let outs = if count > 0 && !outs_ptr.is_null() {
            // SAFETY: `codec2` returned `count` valid `NvC2Output` entries.
            unsafe { slice::from_raw_parts(outs_ptr, count) }
        } else {
            &[]
        };
        state.consume_outputs(outs, pool, cli)?;
        if st == NVC2_STATUS_ERROR {
            // SAFETY: `dec` is live.
            let msg = cstr_lossy(unsafe { nv_c2_decoder_last_error(dec) });
            errln(format_args!("queue(EOS): {msg}"));
            return Err(2);
        }
        if st == NVC2_STATUS_AGAIN {
            state.agains += 1;
        }
    }

    while !state.eos_seen {
        // SAFETY: `dec` is live.
        let count = unsafe { drain_step(dec, pool, state, cli) }?;
        if count == 0 && !state.eos_seen {
            errln(format_args!("stuck: EOS never returned"));
            return Err(2);
        }
    }
    Ok(())
}

fn open_and_check_caps(cli: &CliArgs) -> Result<(*mut NvVideoDevice, NvVideoDeviceInfo), i32> {
    let mut dev: *mut NvVideoDevice = ptr::null_mut();
    let mut info: NvVideoDeviceInfo = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: opens the host `nv_video` device.
    if unsafe { nv_video_device_open(&raw mut dev, &raw mut info) } != 0 {
        // SAFETY: reads thread-local backend error string.
        let msg = cstr_lossy(unsafe { nv_video_last_error() });
        errln(format_args!("device_open: {msg}"));
        return Err(2);
    }

    let mut caps: NvVideoCaps = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `dev` is live.
    if unsafe { nv_video_query_caps(dev, cli.codec, &raw mut caps) } != 0 {
        // SAFETY: reads backend error string.
        let msg = cstr_lossy(unsafe { nv_video_last_error() });
        errln(format_args!("query_caps({}): {msg}", cli.codec_name));
        // SAFETY: closes `dev`.
        unsafe { nv_video_device_close(dev) };
        return Err(2);
    }
    let bit_depth = cli.mode.bit_depth();
    if caps.supported == 0 {
        outln(format_args!(
            "SKIP {}: not supported by this GPU (nvidia-smi/query_caps)",
            cli.codec_name
        ));
        // SAFETY: closes `dev`.
        unsafe { nv_video_device_close(dev) };
        return Err(77);
    }
    if (caps.bit_depth_mask & (1_u32 << bit_depth)) == 0 {
        outln(format_args!(
            "SKIP {} {bit_depth}-bit: not supported by this GPU (bit_depth_mask 0x{:x})",
            cli.codec_name, caps.bit_depth_mask
        ));
        // SAFETY: closes `dev`.
        unsafe { nv_video_device_close(dev) };
        return Err(77);
    }
    Ok((dev, info))
}

fn run() -> i32 {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(code) => return code,
    };
    let (dev, info) = match open_and_check_caps(&cli) {
        Ok(pair) => pair,
        Err(code) => return code,
    };

    let annexb = cli.codec == NV_VIDEO_CODEC_H264 || cli.codec == NV_VIDEO_CODEC_HEVC;
    let cfg = NvC2DecoderConfig {
        codec: cli.codec,
        max_width: if annexb {
            align_up(cli.width, 16)
        } else {
            cli.width
        },
        max_height: if annexb {
            align_up(cli.height, 16)
        } else {
            cli.height
        },
        bit_depth: cli.mode.bit_depth(),
        extra_output_slots: 0,
        codec_config: ptr::null(),
        codec_config_len: 0,
    };
    let mut err_buf = [c_char::default(); 512];
    // SAFETY: `dev`, `cfg`, and `err_buf` are valid.
    let dec = unsafe {
        nv_c2_decoder_create(
            dev,
            &raw const cfg,
            ptr::null_mut(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if dec.is_null() {
        errln(format_args!("create: {}", cbuf_to_string(&err_buf)));
        // SAFETY: closes `dev`.
        unsafe { nv_video_device_close(dev) };
        return 2;
    }

    let layout = PoolLayout::new(cli.mode, cli.width, cli.height);
    let mut pool = match HeapPool::alloc(cli.npool, layout) {
        Ok(p) => p,
        Err(msg) => {
            errln(format_args!("{msg}"));
            // SAFETY: destroys `dec`.
            unsafe { nv_c2_decoder_destroy(dec) };
            // SAFETY: closes `dev`.
            unsafe { nv_video_device_close(dev) };
            return 2;
        }
    };
    let units = match split_units(&cli) {
        Ok(u) => u,
        Err(code) => {
            // SAFETY: destroys `dec`.
            unsafe { nv_c2_decoder_destroy(dec) };
            // SAFETY: closes `dev`.
            unsafe { nv_video_device_close(dev) };
            return code;
        }
    };

    let mut state = DecodeState::new(layout, cli.ref_bytes.len());
    // SAFETY: `dec` is live and owned by this function.
    let decode_res = unsafe { drive_decode(dec, &units, &mut pool, &mut state, &cli) };
    // SAFETY: destroys `dec`.
    unsafe { nv_c2_decoder_destroy(dec) };
    // SAFETY: closes `dev`.
    unsafe { nv_video_device_close(dev) };

    if let Err(code) = decode_res {
        return code;
    }

    let want_frames = if cli.ref_bytes.is_empty() {
        cli.expect_hashes.len()
    } else {
        state.ref_frames
    };
    let want_returned = units.len() + usize::from(!cli.combined_eos);
    let gpu_name = cbuf_to_string(&info.name);
    let order_str = if state.order_ok { "ok" } else { "BAD" };
    outln(format_args!(
        "real_codec_test {} {}x{} {} on {gpu_name}: {} units, {} pictures (ref {want_frames}), {} empty, {} AGAIN retries, {} returned, order {order_str}, {} mismatching pictures",
        cli.codec_name,
        cli.width,
        cli.height,
        cli.mode.name(),
        units.len(),
        state.shown,
        state.empties,
        state.agains,
        state.returned.len(),
        state.bad_frames
    ));
    let ok = state.shown == want_frames
        && state.returned.len() == want_returned
        && state.order_ok
        && state.bad_frames == 0
        && state.eos_seen;
    outln(format_args!("{}", if ok { "PASS" } else { "FAIL" }));
    i32::from(!ok)
}

fn main() -> ExitCode {
    let code = run();
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}
