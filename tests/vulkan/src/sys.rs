// SPDX-License-Identifier: MIT
//! OS, descriptor accounting, sync-file, dma-buf, sysfs GPU discovery, and clock helpers shared
//! across Vulkan, HAL, and gralloc probes/tests.
//!
//! Stateless utility functions; `disable_mesa_shader_cache` must be called on the main thread
//! before loading any Mesa library or spawning threads.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::os::fd::RawFd;
use std::path::Path;
use std::process::Command;

use nv_rm_core::conv::{i64_from_isize, u64_from_usize};
use vk_test_sys::{
    VK_TEST_SYS_DMA_BUF_IOCTL_SYNC, VK_TEST_SYS_SYNC_IOC_FILE_INFO, dma_buf_sync, sync_file_info,
};

use crate::io_util::errln;

/// Disable Mesa's background shader disk-cache threads (`MESA_SHADER_CACHE_DISABLE=true`) before
/// loading any Mesa library so whole-process fd counts are deterministic.
///
/// Must be called on the main thread before spawning worker threads.
///
/// # Errors
/// Returns an error string if `setenv` fails.
pub fn disable_mesa_shader_cache() -> Result<(), String> {
    let key = c"MESA_SHADER_CACHE_DISABLE";
    let val = c"true";
    // SAFETY: called at startup on the single main thread before any library or worker threads start.
    let rc = unsafe { libc::setenv(key.as_ptr(), val.as_ptr(), 1) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "setenv MESA_SHADER_CACHE_DISABLE: {}",
            std::io::Error::last_os_error()
        ))
    }
}

/// Count open file descriptors in `/proc/self/fd`, excluding the directory handle itself.
///
/// # Errors
/// Returns an error string if `/proc/self/fd` cannot be opened.
pub fn open_fd_count() -> Result<usize, String> {
    let entries = fs::read_dir("/proc/self/fd").map_err(|e| format!("open /proc/self/fd: {e}"))?;
    let mut count = 0_usize;
    for entry in entries {
        if entry.is_ok() {
            count += 1;
        }
    }
    Ok(count.saturating_sub(1))
}

/// Count open file descriptors whose `/proc/self/fd/<n>` symlink target starts with `prefix`.
pub fn count_fds_matching(prefix: &str) -> usize {
    let Ok(entries) = fs::read_dir("/proc/self/fd") else {
        return 0;
    };
    let mut count = 0_usize;
    for entry in entries.flatten() {
        if let Ok(target) = fs::read_link(entry.path())
            && target.to_string_lossy().starts_with(prefix)
        {
            count += 1;
        }
    }
    count
}

/// Read the `/proc/self/fd/<fd>` symlink target, returning an empty string on error.
pub fn fd_target(fd: RawFd) -> String {
    fs::read_link(format!("/proc/self/fd/{fd}"))
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Print every currently open file descriptor (excluding the reader dir fd) to stderr.
pub fn dump_fds() {
    let Ok(entries) = fs::read_dir("/proc/self/fd") else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if let Ok(target) = fs::read_link(entry.path()) {
            let tgt = target.to_string_lossy();
            if tgt == "/proc/self/fd" || tgt.ends_with("/fd") {
                continue;
            }
            errln(format_args!("remaining fd {name_str} -> {tgt}"));
        }
    }
}

/// Snapshot of `/proc/self/fd` targets to report fds opened or closed across a section.
#[derive(Debug, Default)]
pub struct FdSnapshot {
    entries: BTreeMap<i32, String>,
}

impl FdSnapshot {
    /// Capture all currently open file descriptors and their symlink targets.
    pub fn capture() -> Self {
        let mut entries = BTreeMap::new();
        if let Ok(dir) = fs::read_dir("/proc/self/fd") {
            for entry in dir.flatten() {
                if let Ok(fd) = entry.file_name().to_string_lossy().parse::<i32>()
                    && let Ok(target) = fs::read_link(entry.path())
                {
                    let tgt = target.to_string_lossy().into_owned();
                    if !tgt.ends_with("/fd") {
                        entries.insert(fd, tgt);
                    }
                }
            }
        }
        Self { entries }
    }

    /// Print any fds opened or closed since this snapshot was captured.
    pub fn diff(&self, what: &str) {
        let now = Self::capture();
        for (&fd, target) in &now.entries {
            if self.entries.get(&fd) != Some(target) {
                crate::io_util::outln(format_args!("    {what}: new fd {fd} -> {target}"));
            }
        }
        for (&fd, target) in &self.entries {
            if !now.entries.contains_key(&fd) {
                crate::io_util::outln(format_args!("    {what}: closed fd {fd} (was {target})"));
            }
        }
    }
}

/// Close Android's `liblog.so` logger socket if `liblog.so` is loaded (no-op on glibc hosts).
pub fn android_logger_close() {
    #[cfg(target_os = "android")]
    {
        if let Some(lib) = crate::dl::DynLib::open_noload("liblog.so") {
            type CloseLog = unsafe extern "C" fn();
            // SAFETY: `__android_log_close` in Android `liblog` has signature `void (*)(void)`.
            let close_log: CloseLog = unsafe { lib.dlsym_fn(c"__android_log_close") }
                .unwrap_or_else(|| {
                    crate::io_util::die("loaded Android liblog lacks __android_log_close")
                });
            // SAFETY: `close_log` is valid while `lib` is loaded.
            unsafe { close_log() };
        }
    }
}

/// Eagerly initialise Android's process-lifetime `atrace` descriptor via `libcutils.so` so
/// per-run fd accounting does not attribute one-time tracing setup to the Vulkan driver.
pub fn android_runtime_init() {
    #[cfg(target_os = "android")]
    {
        type AtraceInit = unsafe extern "C" fn();
        let lib = crate::dl::DynLib::open("libcutils.so").unwrap_or_else(|e| {
            crate::io_util::die(format!("Android tracing runtime libcutils: {e}"))
        });
        // SAFETY: `atrace_init` in Android `cutils/trace.h` has signature `void (*)(void)`.
        let init: AtraceInit = unsafe { lib.dlsym_fn(c"atrace_init") }
            .unwrap_or_else(|| crate::io_util::die("Android libcutils lacks public atrace_init"));
        let before = open_fd_count().unwrap_or_else(|e| crate::io_util::die(e));
        // SAFETY: `init` is valid while `lib` is loaded.
        unsafe { init() };
        android_logger_close();
        let once = open_fd_count().unwrap_or_else(|e| crate::io_util::die(e));
        // SAFETY: `atrace_init` is idempotent (`pthread_once`).
        unsafe { init() };
        android_logger_close();
        let twice = open_fd_count().unwrap_or_else(|e| crate::io_util::die(e));
        crate::io_util::outln(format_args!(
            "Android process tracing descriptors {before} -> {once} -> {twice}"
        ));
        if once != twice {
            crate::io_util::die("repeated atrace_init retained additional descriptors");
        }
        // Retain libcutils.so for the process lifetime, matching its runtime trace_marker fd.
        let _lib_raw: *mut std::ffi::c_void = lib.into_raw();
    }
}

/// Query `SYNC_IOC_FILE_INFO` on a Linux `sync_file` fd.
///
/// # Errors
/// Returns the raw OS errno if the `ioctl` fails.
pub fn query_sync_file_info(fd: RawFd) -> Result<sync_file_info, i32> {
    let mut info = sync_file_info {
        name: [0; 32],
        status: 0,
        flags: 0,
        num_fences: 0,
        pad: 0,
        sync_fence_info: 0,
    };
    #[cfg(target_env = "gnu")]
    let req = libc::c_ulong::from(VK_TEST_SYS_SYNC_IOC_FILE_INFO);
    #[cfg(not(target_env = "gnu"))]
    let req = i32::from_ne_bytes(VK_TEST_SYS_SYNC_IOC_FILE_INFO.to_ne_bytes());
    // SAFETY: `info` is a valid writable `sync_file_info` struct for `SYNC_IOC_FILE_INFO`.
    let rc = unsafe { libc::ioctl(fd, req, &raw mut info) };
    if rc == 0 {
        Ok(info)
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    }
}

/// Issue `DMA_BUF_IOCTL_SYNC` on a dma-buf fd.
///
/// # Errors
/// Returns the raw OS errno if the `ioctl` fails.
pub fn dmabuf_sync(fd: RawFd, flags: u64) -> Result<(), i32> {
    let mut sync = dma_buf_sync { flags };
    #[cfg(target_env = "gnu")]
    let req = libc::c_ulong::from(VK_TEST_SYS_DMA_BUF_IOCTL_SYNC);
    #[cfg(not(target_env = "gnu"))]
    let req = i32::from_ne_bytes(VK_TEST_SYS_DMA_BUF_IOCTL_SYNC.to_ne_bytes());
    // SAFETY: `sync` is a valid `dma_buf_sync` struct for `DMA_BUF_IOCTL_SYNC`.
    let rc = unsafe { libc::ioctl(fd, req, &raw mut sync) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    }
}

/// Poll a single file descriptor for `POLLIN`, returning `(poll_rc, revents)`.
pub fn poll_in(fd: RawFd, timeout_ms: i32) -> (i32, i16) {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `pfd` points to one valid `pollfd` entry.
    let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
    (rc, pfd.revents)
}

/// Duplicate a file descriptor with `F_DUPFD_CLOEXEC`.
///
/// # Errors
/// Returns the raw OS errno if `fcntl` fails.
pub fn dup_cloexec(fd: RawFd) -> Result<RawFd, i32> {
    // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` takes a single integer minimum-fd argument.
    let duped = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if duped >= 0 {
        Ok(duped)
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    }
}

/// Close a raw file descriptor (no-op if negative).
pub fn close_fd(fd: RawFd) {
    if fd >= 0 {
        // SAFETY: caller transfers ownership of `fd` to close.
        let _rc = unsafe { libc::close(fd) };
    }
}

/// Query the byte size of a seekable fd (such as a dma-buf) via `lseek(SEEK_END)` then reset to 0.
pub fn fd_size(fd: RawFd) -> u64 {
    // SAFETY: `lseek` on a valid fd does not dereference pointers.
    let end = unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
    // SAFETY: restore file offset to 0.
    let _reset = unsafe { libc::lseek(fd, 0, libc::SEEK_SET) };
    u64::try_from(end).unwrap_or(0)
}

/// Check whether `fd` is a `/dmabuf:` descriptor and return `(is_dmabuf, target)`.
pub fn is_dmabuf_fd(fd: RawFd) -> (bool, String) {
    let target = fd_target(fd);
    let ok = target.starts_with("/dmabuf:");
    (ok, target)
}

/// Discovered NVIDIA DRM render node (selected by PCI vendor ID `0x10de` in sysfs).
#[derive(Debug)]
pub struct RenderNode {
    /// Device node path (e.g. `/dev/dri/renderD128`).
    pub path: String,
    /// PCI address from sysfs (e.g. `0000:01:00.0`).
    pub pci_addr: String,
    /// Raw device number (`st_rdev`) for matching `VkPhysicalDeviceDrmPropertiesEXT`.
    pub rdev: u64,
    /// Open `O_RDWR | O_CLOEXEC` file descriptor.
    pub fd: RawFd,
}

impl Drop for RenderNode {
    fn drop(&mut self) {
        close_fd(self.fd);
        self.fd = -1;
    }
}

/// Locate the first DRM render node whose sysfs PCI vendor is NVIDIA (`0x10de`) and open it
/// `O_RDWR | O_CLOEXEC`. Never hardcodes a `/dev/dri/renderD*` path.
///
/// # Errors
/// Returns an error if `/sys/class/drm` cannot be read, no NVIDIA render node is present, or
/// opening/stating the node fails.
pub fn open_nvidia_render_node() -> Result<RenderNode, String> {
    let mut entries: Vec<String> = fs::read_dir("/sys/class/drm")
        .map_err(|e| format!("read /sys/class/drm: {e}"))?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with("renderD").then_some(name)
        })
        .collect();
    entries.sort();

    for name in entries {
        let vendor_path = format!("/sys/class/drm/{name}/device/vendor");
        let Ok(vendor_text) = fs::read_to_string(&vendor_path) else {
            continue;
        };
        let vendor =
            u32::from_str_radix(vendor_text.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        if vendor != 0x10de {
            continue;
        }
        let dev_path = format!("/dev/dri/{name}");
        let cpath = CString::new(dev_path.as_str())
            .map_err(|err| format!("NUL byte in render node path {dev_path}: {err}"))?;
        // SAFETY: `cpath` is a valid NUL-terminated path; `O_RDWR | O_CLOEXEC` takes no mode arg.
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(format!(
                "open({dev_path}): {}",
                std::io::Error::last_os_error()
            ));
        }
        let mut st: libc::stat = {
            // SAFETY: `libc::stat` is a plain C struct where zero initialisation is valid.
            unsafe { std::mem::zeroed() }
        };
        // SAFETY: `st` is a valid writable `stat` buffer.
        let rc = unsafe { libc::fstat(fd, &raw mut st) };
        if rc != 0 {
            close_fd(fd);
            return Err(format!(
                "fstat({dev_path}): {}",
                std::io::Error::last_os_error()
            ));
        }
        let pci_addr = fs::canonicalize(format!("/sys/class/drm/{name}/device"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        return Ok(RenderNode {
            path: dev_path,
            pci_addr,
            rdev: st.st_rdev,
            fd,
        });
    }
    Err(String::from("no render node with sysfs vendor 0x10de"))
}

/// Extract the major device number from a Linux `dev_t`.
pub const fn dev_major(dev: u64) -> u32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Linux dev_t major number is a 32-bit bitfield extracted from a 64-bit dev_t"
    )]
    {
        (((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff)) as u32
    }
}

/// Extract the minor device number from a Linux `dev_t`.
pub const fn dev_minor(dev: u64) -> u32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Linux dev_t minor number is a 32-bit bitfield extracted from a 64-bit dev_t"
    )]
    {
        ((dev & 0xff) | ((dev >> 12) & !0xff)) as u32
    }
}

/// Read a `<key> <N> kB` field from `/proc/self/status`, or `-1` on error.
pub fn status_kb(key: &str) -> i64 {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        return -1;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key)
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(kb) = tok.parse::<i64>()
        {
            return kb;
        }
    }
    -1
}

/// Read `VmRSS` in KiB from `/proc/self/status`, or `-1` on error.
pub fn vm_rss_kb() -> i64 {
    status_kb("VmRSS:")
}

/// Read `MemAvailable` in MiB from `/proc/meminfo`, or `-1` on error.
pub fn mem_available_mib() -> i64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return -1;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(kb) = tok.parse::<i64>()
        {
            return kb / 1024;
        }
    }
    -1
}

/// Query whole-device `memory.used` in MiB for the GPU matching `gpu_pci` via `nvidia-smi`.
pub fn gpu_mem_mib(gpu_pci: &str) -> i64 {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return -1;
    };
    if !output.status.success() {
        return -1;
    }
    let Some(want_suffix) = gpu_pci.find(':').map(|i| &gpu_pci[i..]) else {
        return -1;
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut found = -1_i64;
    for line in text.lines() {
        let Some((bus, mib_str)) = line.split_once(',') else {
            continue;
        };
        let bus = bus.trim();
        if let Some(bus_suffix) = bus.find(':').map(|i| &bus[i..])
            && bus_suffix.eq_ignore_ascii_case(want_suffix)
            && let Ok(mib) = mib_str.trim().parse::<i64>()
        {
            found = mib;
        }
    }
    found
}

/// Thread CPU, process CPU, and monotonic wall clocks in nanoseconds.
#[derive(Debug, Clone, Copy)]
pub struct Clock {
    /// Calling thread CPU time (`CLOCK_THREAD_CPUTIME_ID`), ns.
    pub thread: u64,
    /// Whole-process user + system CPU time (`getrusage(RUSAGE_SELF)`), ns.
    pub process: u64,
    /// Monotonic wall clock (`CLOCK_MONOTONIC`), ns.
    pub wall: u64,
}

fn timespec_ns(ts: libc::timespec) -> u64 {
    let sec = u64::try_from(ts.tv_sec).unwrap_or(0);
    let nsec = u64::try_from(ts.tv_nsec).unwrap_or(0);
    sec.saturating_mul(1_000_000_000).saturating_add(nsec)
}

fn timeval_ns(tv: libc::timeval) -> u64 {
    let sec = u64::try_from(tv.tv_sec).unwrap_or(0);
    let usec = u64::try_from(tv.tv_usec).unwrap_or(0);
    sec.saturating_mul(1_000_000_000)
        .saturating_add(usec.saturating_mul(1_000))
}

impl Clock {
    /// Sample thread CPU, process CPU, and monotonic wall clocks.
    ///
    /// # Errors
    /// Returns `"clock"` if `clock_gettime` or `getrusage` fails.
    pub fn now() -> Result<Self, &'static str> {
        let mut thread = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let mut wall = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let mut usage: libc::rusage = {
            // SAFETY: `libc::rusage` is a plain C struct valid when zero-initialised.
            unsafe { std::mem::zeroed() }
        };
        // SAFETY: `thread` is a valid writable `timespec`.
        let r1 = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut thread) };
        // SAFETY: `wall` is a valid writable `timespec`.
        let r2 = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut wall) };
        // SAFETY: `usage` is a valid writable `rusage`.
        let r3 = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
        if r1 != 0 || r2 != 0 || r3 != 0 {
            return Err("clock");
        }
        Ok(Self {
            thread: timespec_ns(thread),
            process: timeval_ns(usage.ru_utime).saturating_add(timeval_ns(usage.ru_stime)),
            wall: timespec_ns(wall),
        })
    }
}

/// Current monotonic time in milliseconds.
pub fn now_ms() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec`.
    let _rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts) };
    let ns = timespec_ns(ts);
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "diagnostic millisecond timestamps use IEEE 754 f64, matching the C test harnesses"
    )]
    {
        (ns as f64) / 1e6
    }
}

/// Convert a byte length `usize` into `libc::size_t` / `u64` cleanly.
pub fn usize_to_u64(n: usize) -> u64 {
    u64_from_usize(n)
}

/// Check if a file path exists and is canonicalizable, returning its absolute path string.
pub fn canonical_or_self(path: &str) -> String {
    if Path::new(path).is_absolute() {
        return path.to_owned();
    }
    fs::canonicalize(path).map_or_else(|_| path.to_owned(), |p| p.to_string_lossy().into_owned())
}

/// Convert `isize` to `i64` losslessly on 32/64-bit targets.
pub fn isize_to_i64(v: isize) -> i64 {
    i64_from_isize(v)
}

#[cfg(test)]
mod tests {
    use super::{dev_major, dev_minor};

    #[test]
    fn dev_major_minor_match_linux_encoding() {
        // Render node major 226 (0xe2), minor 128 (0x80).
        let rdev = (0xe2_u64 << 8) | 0x80_u64;
        assert_eq!(dev_major(rdev), 226);
        assert_eq!(dev_minor(rdev), 128);
    }
}
