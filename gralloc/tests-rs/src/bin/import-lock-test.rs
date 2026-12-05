// SPDX-License-Identifier: MIT
//! Host cross-process import/lock test for minigbm's `gbm_mesa` core (`libhostmg.so`).
//!
//! Allocates GPU/codec-only `NV12` and `P010` buffers in one process, passes the dma-buf fds and
//! layout over an `AF_UNIX` `SOCK_SEQPACKET` socket (`SCM_RIGHTS`) to a freshly `exec`'d child
//! process, and verifies `drv_bo_import` + `drv_bo_map(READ / READ_WRITE)` in both processes.

use std::env;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{size_of, zeroed};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::ptr;
use std::slice;
use std::sync::OnceLock;

use gralloc_tests::patterns::MgLayout;
use gralloc_tests::sys_info::{MappedFd, dmabuf_sync, open_nvidia_render_node};
use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::io_util::{errln, outln};
use vk_test_sys::{
    DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_START, DMA_BUF_SYNC_WRITE,
    VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR, VK_TEST_SYS_DRM_FORMAT_NV12, VK_TEST_SYS_DRM_FORMAT_P010,
};

static GPU_NODE: OnceLock<String> = OnceLock::new();

/// Exports Android's `property_get` symbol for host-compiled minigbm (`libhostmg.so`), returning
/// the sysfs-discovered NVIDIA render node for `"gralloc.gbm.device"`.
///
/// # Safety
/// `key` must be a valid NUL-terminated C string; `value` must point to at least 92 writable
/// bytes (`PROPERTY_VALUE_MAX`); `default_value` is either null or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn property_get(
    key: *const c_char,
    value: *mut c_char,
    default_value: *const c_char,
) -> c_int {
    if key.is_null() || value.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `key` is a valid NUL-terminated C string.
    let key_str = unsafe { CStr::from_ptr(key) };
    let src_bytes: &[u8] = if key_str == c"gralloc.gbm.device"
        && let Some(node) = GPU_NODE.get()
    {
        node.as_bytes()
    } else if !default_value.is_null() {
        // SAFETY: caller guarantees non-null `default_value` is NUL-terminated.
        unsafe { CStr::from_ptr(default_value) }.to_bytes()
    } else {
        b""
    };
    let n = src_bytes.len().min(80);
    // SAFETY: `value` has capacity >= 92 bytes (`PROPERTY_VALUE_MAX`).
    let dst = unsafe { slice::from_raw_parts_mut(value.cast::<u8>(), 92) };
    dst[..n].copy_from_slice(&src_bytes[..n]);
    dst[n] = 0;
    c_int::try_from(n).unwrap_or(0)
}

#[repr(C)]
struct MgDriver {
    _private: [u8; 0],
}
#[repr(C)]
struct MgBo {
    _private: [u8; 0],
}
#[repr(C)]
struct MgMapping {
    _private: [u8; 0],
}

type UseHwDecFn = unsafe extern "C" fn() -> u64;
type DrvCreateFn = unsafe extern "C" fn(c_int) -> *mut MgDriver;
type DrvDestroyFn = unsafe extern "C" fn(*mut MgDriver);
type BoCreateFn =
    unsafe extern "C" fn(*mut MgDriver, u32, u32, u32, u64, *mut MgLayout, *mut c_int) -> *mut MgBo;
type BoImportFn = unsafe extern "C" fn(*mut MgDriver, *const MgLayout, *const c_int) -> *mut MgBo;
type BoMapFn = unsafe extern "C" fn(*mut MgBo, u32, u32, c_int, *mut *mut MgMapping) -> *mut c_void;
type BoUnmapFn = unsafe extern "C" fn(*mut MgBo, *mut MgMapping);
type BoDestroyFn = unsafe extern "C" fn(*mut MgBo);

struct HostMg {
    _lib: DynLib,
    use_hw_dec: UseHwDecFn,
    drv_create: DrvCreateFn,
    drv_destroy: DrvDestroyFn,
    bo_create: BoCreateFn,
    bo_import: BoImportFn,
    bo_map: BoMapFn,
    bo_unmap: BoUnmapFn,
    bo_destroy: BoDestroyFn,
}

impl HostMg {
    fn open() -> Result<Self, String> {
        let so_path = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("libhostmg.so")))
            .filter(|p| p.exists())
            .unwrap_or_else(|| PathBuf::from("libhostmg.so"));
        let lib = DynLib::open(&so_path.to_string_lossy())?;
        // SAFETY: all symbols are exported by `gralloc/test/minigbm-shim.c` with matching C ABIs.
        let use_hw_dec = unsafe { lib.dlsym_fn(c"mg_use_hw_video_decoder") }
            .ok_or_else(|| "missing mg_use_hw_video_decoder".to_owned())?;
        // SAFETY: see above.
        let drv_create = unsafe { lib.dlsym_fn(c"mg_drv_create") }
            .ok_or_else(|| "missing mg_drv_create".to_owned())?;
        // SAFETY: see above.
        let drv_destroy = unsafe { lib.dlsym_fn(c"mg_drv_destroy") }
            .ok_or_else(|| "missing mg_drv_destroy".to_owned())?;
        // SAFETY: see above.
        let bo_create = unsafe { lib.dlsym_fn(c"mg_bo_create") }
            .ok_or_else(|| "missing mg_bo_create".to_owned())?;
        // SAFETY: see above.
        let bo_import = unsafe { lib.dlsym_fn(c"mg_bo_import") }
            .ok_or_else(|| "missing mg_bo_import".to_owned())?;
        // SAFETY: see above.
        let bo_map =
            unsafe { lib.dlsym_fn(c"mg_bo_map") }.ok_or_else(|| "missing mg_bo_map".to_owned())?;
        // SAFETY: see above.
        let bo_unmap = unsafe { lib.dlsym_fn(c"mg_bo_unmap") }
            .ok_or_else(|| "missing mg_bo_unmap".to_owned())?;
        // SAFETY: see above.
        let bo_destroy = unsafe { lib.dlsym_fn(c"mg_bo_destroy") }
            .ok_or_else(|| "missing mg_bo_destroy".to_owned())?;
        Ok(Self {
            _lib: lib,
            use_hw_dec,
            drv_create,
            drv_destroy,
            bo_create,
            bo_import,
            bo_map,
            bo_unmap,
            bo_destroy,
        })
    }
}

fn cmsg_space_fds(count: usize) -> usize {
    let bytes = u32::try_from(count * size_of::<c_int>()).unwrap_or(0);
    // SAFETY: pure layout macro in libc.
    usize::try_from(unsafe { libc::CMSG_SPACE(bytes) }).unwrap_or(0)
}

fn cmsg_len_fds(count: usize) -> usize {
    let bytes = u32::try_from(count * size_of::<c_int>()).unwrap_or(0);
    // SAFETY: pure layout macro in libc.
    usize::try_from(unsafe { libc::CMSG_LEN(bytes) }).unwrap_or(0)
}

fn send_bo(sock: c_int, layout: &MgLayout, fds: &[c_int; 4]) -> bool {
    let nplanes = usize_from_u32(layout.num_planes.min(4));
    let mut cbuf = vec![0_u64; cmsg_space_fds(4).div_ceil(size_of::<u64>())];
    let mut iov = libc::iovec {
        iov_base: (&raw const *layout).cast::<c_void>().cast_mut(),
        iov_len: size_of::<MgLayout>(),
    };
    let mut msg: libc::msghdr = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr().cast::<c_void>();
    msg.msg_controllen = cmsg_space_fds(nplanes);
    // SAFETY: `msg.msg_control` is aligned and sized by `CMSG_SPACE`.
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&raw const msg) };
    if cmsg.is_null() {
        return false;
    }
    // SAFETY: `cmsg` is valid and exclusively writable within `cbuf`.
    let hdr = unsafe { &mut *cmsg };
    hdr.cmsg_level = libc::SOL_SOCKET;
    hdr.cmsg_type = libc::SCM_RIGHTS;
    hdr.cmsg_len = cmsg_len_fds(nplanes);
    // SAFETY: `CMSG_DATA` points to `nplanes * sizeof(int)` writable bytes.
    let data = unsafe { libc::CMSG_DATA(cmsg) };
    // SAFETY: copies `nplanes` file descriptors into control buffer.
    unsafe {
        ptr::copy_nonoverlapping(
            fds.as_ptr().cast::<u8>(),
            data,
            nplanes * size_of::<c_int>(),
        );
    };
    // SAFETY: `sock` and `msg` are valid.
    let sent = unsafe { libc::sendmsg(sock, &raw const msg, 0) };
    sent == isize::try_from(size_of::<MgLayout>()).unwrap_or(-1)
}

fn recv_bo(sock: c_int) -> Option<(MgLayout, [c_int; 4])> {
    let mut layout = MgLayout::default();
    let mut fds = [-1_i32; 4];
    let mut cbuf = vec![0_u64; cmsg_space_fds(4).div_ceil(size_of::<u64>())];
    let mut iov = libc::iovec {
        iov_base: (&raw mut layout).cast::<c_void>(),
        iov_len: size_of::<MgLayout>(),
    };
    let mut msg: libc::msghdr = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr().cast::<c_void>();
    msg.msg_controllen = cbuf.len() * size_of::<u64>();
    // SAFETY: `sock` and `msg` are valid.
    let got = unsafe { libc::recvmsg(sock, &raw mut msg, 0) };
    if got != isize::try_from(size_of::<MgLayout>()).unwrap_or(-1) {
        return None;
    }
    // SAFETY: `msg` was populated by `recvmsg`.
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&raw const msg) };
    if cmsg.is_null() {
        return None;
    }
    // SAFETY: `cmsg` is non-null and within `cbuf`.
    let ctype = unsafe { (*cmsg).cmsg_type };
    if ctype != libc::SCM_RIGHTS {
        return None;
    }
    let nplanes = usize_from_u32(layout.num_planes.min(4));
    // SAFETY: `CMSG_DATA` holds `nplanes` received fds.
    let data = unsafe { libc::CMSG_DATA(cmsg) };
    // SAFETY: copies `nplanes` fds into `fds`.
    unsafe {
        ptr::copy_nonoverlapping(
            data,
            fds.as_mut_ptr().cast::<u8>(),
            nplanes * size_of::<c_int>(),
        );
    };
    Some((layout, fds))
}

fn close_fds(fds: &[c_int; 4], count: u32) {
    for &fd in fds.iter().take(usize_from_u32(count.min(4))) {
        if fd >= 0 {
            // SAFETY: closes owned dma-buf fd.
            unsafe { libc::close(fd) };
        }
    }
}

fn client_main(mg: &HostMg, rfd: c_int, sock: c_int) -> i32 {
    let Some((layout, fds)) = recv_bo(sock) else {
        errln(format_args!("client: recv failed"));
        return 2;
    };
    // SAFETY: `rfd` is an open NVIDIA render node fd.
    let drv = unsafe { (mg.drv_create)(rfd) };
    if drv.is_null() {
        errln(format_args!("client: drv_create failed"));
        close_fds(&fds, layout.num_planes);
        return 2;
    }
    // SAFETY: `drv`, `layout`, and `fds` are valid.
    let bo = unsafe { (mg.bo_import)(drv, &raw const layout, fds.as_ptr()) };
    if bo.is_null() {
        errln(format_args!("client: drv_bo_import failed"));
        // SAFETY: `drv` is live.
        unsafe { (mg.drv_destroy)(drv) };
        close_fds(&fds, layout.num_planes);
        return 2;
    }

    let mut rc = 0_i32;
    let total = usize::try_from(layout.total_size).unwrap_or(0);
    let mut mapping: *mut MgMapping = ptr::null_mut();
    // SAFETY: `bo` is live; maps READ.
    let addr = unsafe { (mg.bo_map)(bo, layout.width, layout.height, 0, &raw mut mapping) };
    if addr.is_null() {
        errln(format_args!("client: lock(READ) failed"));
        rc = 1;
    } else {
        // SAFETY: `addr` points to plane 0 (`base + offsets[0]`); subtracting `offsets[0]` yields base.
        let base = unsafe { addr.cast::<u8>().sub(usize_from_u32(layout.offsets[0])) };
        // SAFETY: `base` covers `total` readable bytes for this mapping.
        let slice = unsafe { slice::from_raw_parts(base, total) };
        let bad = layout.check_planes(slice, 1);
        outln(format_args!(
            "  client lock(READ): {bad} bad bytes of {}",
            layout.total_size
        ));
        if bad != 0 {
            rc = 1;
        }
        // SAFETY: unmaps `mapping`.
        unsafe { (mg.bo_unmap)(bo, mapping) };
    }

    if rc == 0 {
        mapping = ptr::null_mut();
        // SAFETY: `bo` is live; maps READ|WRITE.
        let addr2 = unsafe { (mg.bo_map)(bo, layout.width, layout.height, 1, &raw mut mapping) };
        if addr2.is_null() {
            errln(format_args!("client: lock(READ|WRITE) failed"));
            rc = 1;
        } else {
            // SAFETY: `addr2` points to `base + offsets[0]`.
            let base = unsafe { addr2.cast::<u8>().sub(usize_from_u32(layout.offsets[0])) };
            // SAFETY: `base` covers `total` writable bytes for this mapping.
            let slice = unsafe { slice::from_raw_parts_mut(base, total) };
            layout.fill_planes(slice, 2);
            // SAFETY: unmaps `mapping`.
            unsafe { (mg.bo_unmap)(bo, mapping) };
            outln(format_args!("  client lock(READ|WRITE): wrote pattern 2"));
        }
    }

    // SAFETY: destroys `bo`.
    unsafe { (mg.bo_destroy)(bo) };
    // SAFETY: destroys `drv`.
    unsafe { (mg.drv_destroy)(drv) };
    close_fds(&fds, layout.num_planes);

    let ok_byte: u8 = 1;
    // SAFETY: writes 1-byte completion acknowledgement to parent socket.
    let wr = unsafe { libc::write(sock, (&raw const ok_byte).cast::<c_void>(), 1) };
    if wr != 1 {
        rc = 2;
    }
    rc
}

fn verify_after_client(
    mg: &HostMg,
    bo: *mut MgBo,
    raw: &MappedFd,
    layout: MgLayout,
    fd0: c_int,
    total: usize,
) -> i32 {
    let mut rc = 0_i32;
    dmabuf_sync(fd0, u64::from(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ));
    let bad = layout.check_planes(raw.as_slice(), 2);
    dmabuf_sync(fd0, u64::from(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ));
    outln(format_args!(
        "  allocator reads client's pattern 2: {bad} bad bytes"
    ));
    if bad != 0 {
        rc = 1;
    }

    let mut mapping: *mut MgMapping = ptr::null_mut();
    // SAFETY: `bo` is live; maps READ in allocator process.
    let addr = unsafe { (mg.bo_map)(bo, layout.width, layout.height, 0, &raw mut mapping) };
    if addr.is_null() {
        outln(format_args!("  allocator lock(READ) failed"));
        rc = 1;
    } else {
        // SAFETY: `addr` points to `base + offsets[0]`.
        let base = unsafe { addr.cast::<u8>().sub(usize_from_u32(layout.offsets[0])) };
        // SAFETY: `base` covers `total` readable bytes until `bo_unmap`.
        let slice = unsafe { slice::from_raw_parts(base, total) };
        let bad2 = layout.check_planes(slice, 2);
        outln(format_args!("  allocator lock(READ): {bad2} bad bytes"));
        if bad2 != 0 {
            rc = 1;
        }
        // SAFETY: unmaps `mapping`.
        unsafe { (mg.bo_unmap)(bo, mapping) };
    }
    rc
}

fn spawn_and_wait_client(sv: [c_int; 2], layout: &MgLayout, fds: &[c_int; 4]) -> i32 {
    let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("/proc/self/exe"));
    let mut child = match Command::new(exe)
        .args(["--client", &sv[1].to_string()])
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            errln(format_args!("spawn client: {e}"));
            // SAFETY: closes socket pair.
            unsafe { libc::close(sv[0]) };
            // SAFETY: closes socket pair.
            unsafe { libc::close(sv[1]) };
            return 2;
        }
    };
    // SAFETY: child inherited `sv[1]`; parent closes its copy.
    unsafe { libc::close(sv[1]) };

    let mut rc = if send_bo(sv[0], layout, fds) { 0 } else { 2 };
    let mut ack = 0_u8;
    if rc == 0 {
        // SAFETY: reads 1-byte completion acknowledgement from child.
        let _n: isize = unsafe { libc::read(sv[0], (&raw mut ack).cast::<c_void>(), 1) };
    }
    match child.wait() {
        Ok(status) => {
            if !status.success() {
                outln(format_args!("  client exit {status}"));
                rc = 1;
            }
        }
        Err(e) => {
            errln(format_args!("wait child: {e}"));
            rc = 2;
        }
    }
    // SAFETY: closes parent socket endpoint.
    unsafe { libc::close(sv[0]) };
    rc
}

fn run_case(mg: &HostMg, drv: *mut MgDriver, format: u32, name: &str, w: u32, h: u32) -> i32 {
    outln(format_args!(
        "== {name} {w}x{h}, allocation usage HW_VIDEO_DECODER only"
    ));
    let mut sv = [-1_i32; 2];
    // SAFETY: creates a connected UNIX seqpacket socket pair.
    if unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0, sv.as_mut_ptr()) } != 0 {
        return 2;
    }
    // SAFETY: returns `BO_USE_HW_VIDEO_DECODER` constant.
    let use_flags = unsafe { (mg.use_hw_dec)() };
    let mut layout = MgLayout::default();
    let mut fds = [-1_i32; 4];
    // SAFETY: `drv`, `layout`, and `fds` are valid.
    let bo = unsafe {
        (mg.bo_create)(
            drv,
            w,
            h,
            format,
            use_flags,
            &raw mut layout,
            fds.as_mut_ptr(),
        )
    };
    if bo.is_null() {
        errln(format_args!("drv_bo_create({name}) failed"));
        // SAFETY: closes socket pair.
        unsafe { libc::close(sv[0]) };
        // SAFETY: closes socket pair.
        unsafe { libc::close(sv[1]) };
        return 1;
    }
    outln(format_args!(
        "  layout: planes {}, strides {}/{}, offsets {}/{}, modifier 0x{:x}, total {}",
        layout.num_planes,
        layout.strides[0],
        layout.strides[1],
        layout.offsets[0],
        layout.offsets[1],
        layout.modifier,
        layout.total_size
    ));
    if layout.num_planes != 2 || layout.modifier != VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR {
        errln(format_args!("unexpected layout"));
        close_fds(&fds, layout.num_planes);
        // SAFETY: destroys `bo`.
        unsafe { (mg.bo_destroy)(bo) };
        // SAFETY: closes socket pair.
        unsafe { libc::close(sv[0]) };
        // SAFETY: closes socket pair.
        unsafe { libc::close(sv[1]) };
        return 1;
    }

    let total = usize::try_from(layout.total_size).unwrap_or(0);
    let mut raw = match MappedFd::map(fds[0], total, true) {
        Ok(m) => m,
        Err(e) => {
            errln(format_args!("{e}"));
            close_fds(&fds, layout.num_planes);
            // SAFETY: destroys `bo`.
            unsafe { (mg.bo_destroy)(bo) };
            // SAFETY: closes socket pair.
            unsafe { libc::close(sv[0]) };
            // SAFETY: closes socket pair.
            unsafe { libc::close(sv[1]) };
            return 1;
        }
    };
    dmabuf_sync(fds[0], u64::from(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE));
    layout.fill_planes(raw.as_mut_slice(), 1);
    dmabuf_sync(fds[0], u64::from(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE));

    let mut rc = spawn_and_wait_client(sv, &layout, &fds);
    if rc == 0 {
        rc = verify_after_client(mg, bo, &raw, layout, fds[0], total);
    }

    drop(raw);
    close_fds(&fds, layout.num_planes);
    // SAFETY: destroys `bo`.
    unsafe { (mg.bo_destroy)(bo) };
    outln(format_args!("  {}", if rc == 0 { "PASS" } else { "FAIL" }));
    rc
}

fn main() -> ExitCode {
    let Some(node) = open_nvidia_render_node() else {
        errln(format_args!("no render node with PCI vendor 0x10de"));
        return ExitCode::from(2);
    };
    drop(GPU_NODE.set(node.path.clone()));

    let mg = match HostMg::open() {
        Ok(m) => m,
        Err(e) => {
            errln(format_args!("load libhostmg.so: {e}"));
            return ExitCode::from(2);
        }
    };

    let args: Vec<String> = env::args().collect();
    if args.len() == 3 && args[1] == "--client" {
        let sock: c_int = args[2].parse().unwrap_or(-1);
        let code = client_main(&mg, node.fd.as_raw_fd(), sock);
        return ExitCode::from(u8::try_from(code).unwrap_or(1));
    }

    outln(format_args!(
        "NVIDIA render node (vendor 0x10de): {}",
        node.path
    ));
    // SAFETY: `node.fd` is an open NVIDIA render node fd.
    let drv = unsafe { (mg.drv_create)(node.fd.as_raw_fd()) };
    if drv.is_null() {
        errln(format_args!("drv_create failed"));
        return ExitCode::from(2);
    }

    let cases = [
        (VK_TEST_SYS_DRM_FORMAT_NV12, "NV12", 854_u32, 480_u32),
        (VK_TEST_SYS_DRM_FORMAT_NV12, "NV12", 1920, 1080),
        (VK_TEST_SYS_DRM_FORMAT_P010, "P010", 1280, 720),
        (VK_TEST_SYS_DRM_FORMAT_P010, "P010", 3840, 2160),
    ];
    let mut fails = 0_u32;
    for (fmt, name, w, h) in cases {
        if run_case(&mg, drv, fmt, name, w, h) != 0 {
            fails += 1;
        }
    }
    // SAFETY: destroys `drv`.
    unsafe { (mg.drv_destroy)(drv) };
    let status = if fails == 0 { "PASS" } else { "FAIL" };
    let plural = if fails == 1 { "" } else { "s" };
    outln(format_args!(
        "import-lock-test: {status} ({fails} failing case{plural})"
    ));
    ExitCode::from(u8::from(fails != 0))
}
