// SPDX-License-Identifier: MIT
//! Linux sysfs/procfs helpers, render-node discovery, dma-buf sync/mmap wrappers, and check logger.

use std::ffi::{CString, c_int, c_void};
use std::fmt;
use std::fs;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::slice;
use std::time::Instant;

use nv_rm_core::conv::u64_from_usize;
use vk_probes::io_util::{errln, outln};
use vk_test_sys::{VK_TEST_SYS_DMA_BUF_IOCTL_SYNC, dma_buf_sync};

/// Opened NVIDIA DRM render node discovered via sysfs PCI vendor `0x10de`.
#[derive(Debug)]
pub struct RenderNode {
    /// Open file descriptor for `/dev/dri/renderD*` (`O_RDWR | O_CLOEXEC`).
    pub fd: OwnedFd,
    /// `st_rdev` of the render node for matching Vulkan/EGL devices.
    pub rdev: u64,
    /// Device path, e.g. `/dev/dri/renderD128`.
    pub path: String,
    /// PCI address basename, e.g. `0000:01:00.0`.
    pub pci: String,
}

/// Finds and opens the first `/dev/dri/renderD*` whose sysfs PCI vendor is `0x10de`.
pub fn open_nvidia_render_node() -> Option<RenderNode> {
    let mut entries: Vec<String> = fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("renderD"))
        .collect();
    entries.sort();

    for name in entries {
        let vendor_path = format!("/sys/class/drm/{name}/device/vendor");
        let Ok(vendor_txt) = fs::read_to_string(&vendor_path) else {
            continue;
        };
        let vendor = u32::from_str_radix(vendor_txt.trim().trim_start_matches("0x"), 16).ok();
        if vendor != Some(0x10de) {
            continue;
        }
        let dev_path = format!("/dev/dri/{name}");
        let Ok(cpath) = CString::new(dev_path.as_str()) else {
            continue;
        };
        // SAFETY: `cpath` is a valid NUL-terminated path.
        let raw_fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if raw_fd < 0 {
            continue;
        }
        // SAFETY: `raw_fd` is freshly opened and owned exclusively here.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut st: libc::stat = {
            // SAFETY: `libc::stat` is a plain C struct.
            unsafe { std::mem::zeroed() }
        };
        // SAFETY: `raw_fd` is valid and `st` is writable.
        if unsafe { libc::fstat(fd.as_raw_fd(), &raw mut st) } != 0 {
            continue;
        }
        let pci = fs::canonicalize(format!("/sys/class/drm/{name}/device"))
            .ok()
            .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
            .unwrap_or_default();
        return Some(RenderNode {
            fd,
            rdev: st.st_rdev,
            path: dev_path,
            pci,
        });
    }
    None
}

/// Returns the major device number of a Linux `st_rdev` (UAPI `<sys/sysmacros.h>` encoding).
pub const fn dev_major(dev: u64) -> u32 {
    let hi = ((dev >> 32) & 0xffff_f000).to_le_bytes();
    let lo = ((dev >> 8) & 0x0000_0fff).to_le_bytes();
    u32::from_le_bytes([hi[0] | lo[0], hi[1] | lo[1], hi[2] | lo[2], hi[3] | lo[3]])
}

/// Returns the minor device number of a Linux `st_rdev` (UAPI `<sys/sysmacros.h>` encoding).
pub const fn dev_minor(dev: u64) -> u32 {
    let hi = ((dev >> 12) & 0xffff_ff00).to_le_bytes();
    let lo = (dev & 0x0000_00ff).to_le_bytes();
    u32::from_le_bytes([hi[0] | lo[0], hi[1] | lo[1], hi[2] | lo[2], hi[3] | lo[3]])
}

/// Returns `(is_dmabuf, link_target)` for file descriptor `fd`.
pub fn is_dmabuf_fd(fd: RawFd) -> (bool, String) {
    let path = format!("/proc/self/fd/{fd}");
    match fs::read_link(path) {
        Ok(target) => {
            let s = target.to_string_lossy().into_owned();
            let ok = s.contains("dmabuf");
            (ok, s)
        }
        Err(_) => (false, String::new()),
    }
}

/// Queries the byte size of a dma-buf fd via `lseek(fd, 0, SEEK_END)`.
pub fn fd_size(fd: RawFd) -> u64 {
    // SAFETY: `fd` is an open dma-buf descriptor; `SEEK_END` returns its size.
    let sz = unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
    if sz < 0 {
        return 0;
    }
    // SAFETY: reset offset to 0 on the same descriptor.
    let _off: libc::off_t = unsafe { libc::lseek(fd, 0, libc::SEEK_SET) };
    u64::try_from(sz).unwrap_or(0)
}

/// Queries whether `FD_CLOEXEC` is set on `fd`.
pub fn is_cloexec(fd: RawFd) -> bool {
    // SAFETY: `fcntl(F_GETFD)` reads descriptor flags without side effects.
    let fl = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    fl >= 0 && (fl & libc::FD_CLOEXEC) != 0
}

/// Counts open file descriptors in `/proc/self/fd`, excluding the directory handle itself.
pub fn count_fds() -> i32 {
    let Ok(rd) = fs::read_dir("/proc/self/fd") else {
        return -1;
    };
    let n = rd.filter_map(Result::ok).count();
    i32::try_from(n.saturating_sub(1)).unwrap_or(-1)
}

/// Reads a numeric kB field (e.g. `"VmRSS:"`) from `/proc/self/status`.
pub fn status_kb(key: &str) -> i64 {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else {
        return -1;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix(key)
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(val) = tok.parse::<i64>()
        {
            return val;
        }
    }
    -1
}

/// Reads `MemAvailable` from `/proc/meminfo` in MiB.
pub fn mem_available_mib() -> i64 {
    let Ok(txt) = fs::read_to_string("/proc/meminfo") else {
        return -1;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(kb) = tok.parse::<i64>()
        {
            return kb / 1024;
        }
    }
    -1
}

/// Reads `nvidia-smi` `memory.used` (MiB) for the GPU matching `gpu_pci`.
pub fn gpu_mem_mib(gpu_pci: &str) -> i64 {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return -1;
    };
    if !out.status.success() {
        return -1;
    }
    let want_tail = gpu_pci.split_once(':').map(|(_, tail)| tail);
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut found = -1_i64;
    for line in txt.lines() {
        let Some((bus, mib_s)) = line.split_once(',') else {
            continue;
        };
        let bus_tail = bus.trim().split_once(':').map(|(_, tail)| tail);
        if let (Some(a), Some(b)) = (bus_tail, want_tail)
            && a.eq_ignore_ascii_case(b)
            && let Ok(mib) = mib_s.trim().parse::<i64>()
        {
            found = mib;
        }
    }
    found
}

/// Issues `DMA_BUF_IOCTL_SYNC` with `flags` on `fd`.
pub fn dmabuf_sync(fd: RawFd, flags: u64) -> c_int {
    let mut sync = dma_buf_sync { flags };
    #[cfg(target_os = "android")]
    let req: c_int = c_int::from_ne_bytes(VK_TEST_SYS_DMA_BUF_IOCTL_SYNC.to_ne_bytes());
    #[cfg(not(target_os = "android"))]
    let req: libc::c_ulong = libc::c_ulong::from(VK_TEST_SYS_DMA_BUF_IOCTL_SYNC);
    // SAFETY: `DMA_BUF_IOCTL_SYNC` takes a pointer to `dma_buf_sync`.
    unsafe { libc::ioctl(fd, req, &raw mut sync) }
}

/// RAII `mmap` mapping of a dma-buf fd.
#[derive(Debug)]
pub struct MappedFd {
    ptr: *mut u8,
    len: usize,
}

impl MappedFd {
    /// Maps `len` bytes of `fd` at offset 0 with `PROT_READ | PROT_WRITE` (or `PROT_READ`).
    ///
    /// # Errors
    /// Returns an error string when `mmap` fails.
    pub fn map(fd: RawFd, len: usize, writable: bool) -> Result<Self, String> {
        let prot = if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        // SAFETY: `mmap` maps `len` bytes of `fd` starting at offset 0.
        let p = unsafe { libc::mmap(ptr::null_mut(), len, prot, libc::MAP_SHARED, fd, 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap({len}): {}", std::io::Error::last_os_error()));
        }
        Ok(Self {
            ptr: p.cast::<u8>(),
            len,
        })
    }

    /// Immutable byte slice over the mapping.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: mapping covers `self.len` readable bytes for `&self`.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Mutable byte slice over the mapping.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: mapping covers `self.len` writable bytes for `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for MappedFd {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came from `libc::mmap`.
        let _rc: c_int = unsafe { libc::munmap(self.ptr.cast::<c_void>(), self.len) };
    }
}

/// Sets `MESA_SHADER_CACHE_DISABLE=true` before any Mesa library loads so background disk-cache
/// threads never race whole-process `/proc/self/fd` counts.
///
/// # Errors
/// Returns an error string when `setenv` fails.
pub fn disable_mesa_shader_cache() -> Result<(), String> {
    let key = c"MESA_SHADER_CACHE_DISABLE";
    let val = c"true";
    // SAFETY: called single-threaded at process start before spawning threads or dlopening drivers.
    let rc = unsafe { libc::setenv(key.as_ptr(), val.as_ptr(), 1) };
    if rc != 0 {
        return Err(format!(
            "setenv MESA_SHADER_CACHE_DISABLE: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

/// Resolves a relative library path against the current working directory if it exists.
pub fn resolve_abs_path(path: &str) -> String {
    if Path::new(path).is_absolute() {
        return path.to_owned();
    }
    fs::canonicalize(path).map_or_else(|_| path.to_owned(), |p| p.to_string_lossy().into_owned())
}

/// Elapsed milliseconds since `start`.
pub fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

/// Median of a non-empty mutable slice of `f64` samples (sorts in place).
pub fn median_f64(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    (samples[n / 2], samples[0], samples[n - 1])
}

/// Prints a fatal error and exits with code 2.
pub fn fatal(msg: fmt::Arguments<'_>) -> ! {
    errln(format_args!("FATAL: {msg}"));
    std::process::exit(2);
}

/// Simple PASS/FAIL check counter matching the C gralloc harnesses' output format.
#[derive(Debug, Default)]
pub struct Checks {
    failures: u32,
}

impl Checks {
    /// Creates a counter with zero failures.
    pub const fn new() -> Self {
        Self { failures: 0 }
    }

    /// Records a passing check.
    pub fn pass(&mut self, msg: fmt::Arguments<'_>) {
        outln(format_args!("  PASS {msg}"));
    }

    /// Records a failing check.
    pub fn fail(&mut self, msg: fmt::Arguments<'_>) {
        outln(format_args!("  FAIL {msg}"));
        self.failures += 1;
    }

    /// Records PASS if `cond` is true, otherwise FAIL.
    pub fn expect(&mut self, cond: bool, msg: fmt::Arguments<'_>) {
        if cond {
            self.pass(msg);
        } else {
            self.fail(msg);
        }
    }

    /// Number of recorded failures.
    pub const fn failures(&self) -> u32 {
        self.failures
    }

    /// Prints the final summary line and returns the process exit code (`0` or `1`).
    pub fn finish(&self) -> i32 {
        let label = if self.failures == 0 {
            "ALL PASSED"
        } else {
            "FAILED"
        };
        outln(format_args!("{label}: {} failure(s)", self.failures));
        i32::from(self.failures != 0)
    }
}

/// Converts a positive `c_int` pixel dimension to `usize` safely.
pub fn checked_dim_usize(v: c_int) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// Converts a byte slice length to `u64` losslessly.
pub const fn len_u64(len: usize) -> u64 {
    u64_from_usize(len)
}
