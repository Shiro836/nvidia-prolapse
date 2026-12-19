// SPDX-License-Identifier: MIT
//! Safe POSIX wrappers for file descriptors (`O_CLOEXEC`), dynamic library loading (`dlopen`/`dlsym`),
//! Unix socket `SCM_RIGHTS` message passing, and fork-safe process binding (RUST.md §2, §13).
//!
//! All returned file descriptors are `O_CLOEXEC` (`OwnedFd`). `dlsym_fn` is the sole `dlsym`
//! pointer-to-function conversion helper in the crate (RUST.md §2).

use std::{
    ffi::{CStr, CString, c_int, c_void},
    io,
    os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd},
    path::Path,
    ptr,
    sync::atomic::{AtomicU32, Ordering},
};

use framegen_logic::ipc::{
    IpcWireError, MAX_PAYLOAD_BYTES, MAX_RING_SLOTS, MsgKind, WIRE_HEADER_BYTES, WireHeader,
    decode_header, encode_frame,
};
use nv_rm_core::conv::usize_from_u32;
use thiserror::Error;

/// Maximum ancillary file descriptors sent or received in one IPC message.
pub const MAX_SCM_FDS: usize = MAX_RING_SLOTS;

/// Errors returned by POSIX / IPC transport helpers.
#[derive(Debug, Error)]
pub enum OsError {
    /// Failed to duplicate a file descriptor with `F_DUPFD_CLOEXEC`.
    #[error("fcntl(F_DUPFD_CLOEXEC) failed on fd {fd}: errno {errno}")]
    DupFailed {
        /// Source descriptor.
        fd: RawFd,
        /// POSIX errno.
        errno: i32,
    },
    /// `dlopen` failed to load a shared library.
    #[error("dlopen({name}) failed: {detail}")]
    DlOpenFailed {
        /// Library name.
        name: String,
        /// `dlerror()` text.
        detail: String,
    },
    /// `dlsym` could not resolve a required symbol.
    #[error("dlsym({symbol}) failed: {detail}")]
    DlSymFailed {
        /// Symbol name.
        symbol: String,
        /// `dlerror()` text.
        detail: String,
    },
    /// Socket I/O error.
    #[error("IPC socket I/O failed: {0}")]
    Io(#[from] io::Error),
    /// Remote peer closed the Unix socket cleanly.
    #[error("IPC peer disconnected")]
    Disconnected,
    /// Wire protocol framing error.
    #[error("IPC wire error: {0}")]
    Wire(#[from] IpcWireError),
    /// `pthread_atfork` registration failed.
    #[error("pthread_atfork failed: errno {0}")]
    AtForkFailed(i32),
}

/// Fork-generation counter incremented in child processes after `fork(2)` (RUST.md §13).
static FORK_GEN: AtomicU32 = AtomicU32::new(0);
static ATFORK_INSTALLED: std::sync::OnceLock<Result<(), i32>> = std::sync::OnceLock::new();

extern "C" fn on_fork_child() {
    // Relaxed: only the single surviving thread runs in the child after fork(2).
    FORK_GEN.fetch_add(1, Ordering::Relaxed);
}

/// Token binding a context to the process generation that created it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProcessBound {
    pid: u32,
    fork_gen: u32,
}

impl ProcessBound {
    /// Capture current process identity and install the `pthread_atfork` hook once.
    pub(crate) fn new() -> Result<Self, OsError> {
        let installed = *ATFORK_INSTALLED.get_or_init(|| {
            // SAFETY: `on_fork_child` is async-signal-safe (single atomic increment).
            let rc = unsafe { libc::pthread_atfork(None, None, Some(on_fork_child)) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        });
        installed.map_err(OsError::AtForkFailed)?;
        Ok(Self {
            pid: std::process::id(),
            // Relaxed: pairs with `on_fork_child` on this process.
            fork_gen: FORK_GEN.load(Ordering::Relaxed),
        })
    }

    /// True if still executing in the creating process (not a forked child).
    pub(crate) fn is_current(self) -> bool {
        // Relaxed: checked against process-local fork generation.
        self.pid == std::process::id() && self.fork_gen == FORK_GEN.load(Ordering::Relaxed)
    }

    /// PID that created this handle.
    pub(crate) const fn creator_pid(self) -> u32 {
        self.pid
    }
}

/// Duplicate a borrowed file descriptor with `O_CLOEXEC`.
///
/// # Errors
/// Returns [`OsError::DupFailed`] if `fd` is negative or `fcntl(F_DUPFD_CLOEXEC)` fails.
pub fn dup_fd_cloexec(fd: RawFd) -> Result<OwnedFd, OsError> {
    if fd < 0 {
        return Err(OsError::DupFailed {
            fd,
            errno: libc::EBADF,
        });
    }
    // SAFETY: `F_DUPFD_CLOEXEC` with third argument 0 is a standard POSIX fcntl call.
    let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup < 0 {
        let errno = io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        return Err(OsError::DupFailed { fd, errno });
    }
    // SAFETY: `dup` is a freshly created valid descriptor owned exclusively by us.
    Ok(unsafe { OwnedFd::from_raw_fd(dup) })
}

/// Convert an `OwnedFd` into a raw fd handed to the C caller (caller takes ownership).
pub fn into_raw_c_fd(fd: OwnedFd) -> i32 {
    fd.into_raw_fd()
}

/// Dynamically loaded shared library handle (never unloaded to keep ICD/driver state valid).
#[derive(Debug)]
pub struct SharedLib {
    handle: *mut c_void,
}

// SAFETY: `dlopen` handles are thread-safe to query with `dlsym` across threads.
unsafe impl Send for SharedLib {}
// SAFETY: `dlsym` on a live handle does not mutate Rust-visible memory.
unsafe impl Sync for SharedLib {}

impl SharedLib {
    /// Open a shared library with `RTLD_NOW | RTLD_LOCAL`.
    ///
    /// # Errors
    /// Returns [`OsError::DlOpenFailed`] if `name` contains NUL or `dlopen` returns null.
    pub fn open(name: &str) -> Result<Self, OsError> {
        let cname = CString::new(name).map_err(|_err| OsError::DlOpenFailed {
            name: name.to_owned(),
            detail: "interior NUL byte".to_owned(),
        })?;
        // SAFETY: `cname` is a valid NUL-terminated C string.
        let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(OsError::DlOpenFailed {
                name: name.to_owned(),
                detail: last_dlerror(),
            });
        }
        Ok(Self { handle })
    }

    /// Resolve a raw symbol pointer.
    ///
    /// # Errors
    /// Returns [`OsError::DlSymFailed`] if `symbol` is not exported by the library.
    pub fn raw_sym(&self, symbol: &CStr) -> Result<*mut c_void, OsError> {
        // SAFETY: `self.handle` is a valid `dlopen` handle and `symbol` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(self.handle, symbol.as_ptr()) };
        if ptr.is_null() {
            return Err(OsError::DlSymFailed {
                symbol: symbol.to_string_lossy().into_owned(),
                detail: last_dlerror(),
            });
        }
        Ok(ptr)
    }

    /// Resolve a typed function pointer from `dlsym` (sole transmute exception per RUST.md §2).
    ///
    /// # Errors
    /// Returns [`OsError::DlSymFailed`] if `symbol` is not exported.
    ///
    /// # Safety
    /// `T` must be the exact C function-pointer type declared for `symbol` in its C header
    /// (e.g. `PFN_vkGetInstanceProcAddr` in `<vulkan/vulkan_core.h>`).
    pub unsafe fn sym_fn<T: Copy>(&self, symbol: &CStr) -> Result<T, OsError> {
        let ptr = self.raw_sym(symbol)?;
        // SAFETY: caller guarantees `T` matches the exact C signature of `symbol` and
        // `size_of::<T>() == size_of::<*mut c_void>()` on POSIX targets.
        Ok(unsafe { ptr_to_fn::<T>(ptr) })
    }
}

/// Convert a non-null `dlsym` / `vkGet*ProcAddr` pointer to its declared C function-pointer type.
///
/// Sole `transmute_copy` helper per RUST.md §2 (`std` offers no other conversion from a raw
/// dynamic-loader symbol pointer to a C `extern "C" fn` pointer).
///
/// # Safety
/// `raw` must be a valid function pointer matching the exact C signature of `T` from the
/// corresponding header (`vulkan_core.h` or `libnvidia-present.so`).
pub unsafe fn ptr_to_fn<T: Copy>(raw: *const c_void) -> T {
    debug_assert!(!raw.is_null());
    debug_assert_eq!(size_of::<T>(), size_of::<*const c_void>());
    // SAFETY: caller guarantees `raw` is a non-null C function pointer with ABI type `T`.
    unsafe { core::mem::transmute_copy::<*const c_void, T>(&raw) }
}

fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either NULL or a valid C string pointer for this thread.
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown dlerror".to_owned()
    } else {
        // SAFETY: non-null pointer returned by `dlerror` is NUL-terminated.
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Connect to a `SOCK_STREAM` Unix domain socket with `SOCK_CLOEXEC` and bounded I/O timeouts.
///
/// # Errors
/// Returns [`OsError::Io`] if socket creation, timeout setup, or `connect(2)` fails.
pub fn connect_unix_stream(path: &Path, timeout_ms: u64) -> Result<OwnedFd, OsError> {
    // SAFETY: `socket` with AF_UNIX | SOCK_STREAM | SOCK_CLOEXEC has no pointer preconditions.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `fd` is a newly created valid socket descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    set_socket_timeout(owned.as_raw_fd(), timeout_ms)?;

    let addr = make_sockaddr_un(path)?;
    let addr_len = socklen_for_un(&addr);
    // SAFETY: `addr` is a properly initialized `sockaddr_un` with length `addr_len`.
    let rc = unsafe {
        libc::connect(
            owned.as_raw_fd(),
            ptr::from_ref(&addr).cast::<libc::sockaddr>(),
            addr_len,
        )
    };
    if rc < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    Ok(owned)
}

/// Bind and listen on a `SOCK_STREAM` Unix domain socket with `SOCK_CLOEXEC`.
///
/// # Errors
/// Returns [`OsError::Io`] if `socket(2)`, `bind(2)`, or `listen(2)` fails.
pub fn bind_unix_listener(path: &Path) -> Result<OwnedFd, OsError> {
    // SAFETY: standard POSIX socket creation.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `fd` is a newly created valid socket descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };

    let addr = make_sockaddr_un(path)?;
    let addr_len = socklen_for_un(&addr);
    // SAFETY: `addr` is a properly initialized `sockaddr_un` with length `addr_len`.
    let rc = unsafe {
        libc::bind(
            owned.as_raw_fd(),
            ptr::from_ref(&addr).cast::<libc::sockaddr>(),
            addr_len,
        )
    };
    if rc < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `owned` is a bound AF_UNIX stream socket.
    let lrc = unsafe { libc::listen(owned.as_raw_fd(), 8) };
    if lrc < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    Ok(owned)
}

/// Accept one client connection on a listening Unix socket with `SOCK_CLOEXEC`.
///
/// # Errors
/// Returns [`OsError::Io`] if `accept4(2)` or socket timeout configuration fails.
pub fn accept_unix_client(listener_fd: RawFd, timeout_ms: u64) -> Result<OwnedFd, OsError> {
    // SAFETY: `accept4` with NULL peer addr pointers and `SOCK_CLOEXEC` is standard Linux POSIX.
    let client = unsafe {
        libc::accept4(
            listener_fd,
            ptr::null_mut(),
            ptr::null_mut(),
            libc::SOCK_CLOEXEC,
        )
    };
    if client < 0 {
        return Err(OsError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `client` is a newly accepted socket descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(client) };
    if timeout_ms > 0 {
        set_socket_timeout(owned.as_raw_fd(), timeout_ms)?;
    }
    Ok(owned)
}

/// Configure `SO_RCVTIMEO` and `SO_SNDTIMEO` on a socket so waits are bounded (RUST.md §7).
///
/// # Errors
/// Returns [`OsError::Io`] if `setsockopt(2)` fails.
pub fn set_socket_timeout(fd: RawFd, timeout_ms: u64) -> Result<(), OsError> {
    let secs = libc::time_t::try_from(timeout_ms / 1000).unwrap_or(5);
    let usecs = libc::suseconds_t::try_from((timeout_ms % 1000) * 1000).unwrap_or(0);
    let tv = libc::timeval {
        tv_sec: secs,
        tv_usec: usecs,
    };
    let len = libc::socklen_t::try_from(size_of::<libc::timeval>()).unwrap_or(16);
    for opt in [libc::SO_RCVTIMEO, libc::SO_SNDTIMEO] {
        // SAFETY: `tv` is valid for `len` bytes for the duration of `setsockopt`.
        let rc = unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                opt,
                ptr::from_ref(&tv).cast::<c_void>(),
                len,
            )
        };
        if rc < 0 {
            return Err(OsError::Io(io::Error::last_os_error()));
        }
    }
    Ok(())
}

/// Send one framed IPC message plus optional `SCM_RIGHTS` file descriptors over a Unix stream socket.
///
/// # Errors
/// Returns [`OsError::Wire`] if `fds` or `payload` exceeds limits, or [`OsError::Io`] on socket failure.
pub fn send_ipc_msg(
    sock_fd: RawFd,
    kind: MsgKind,
    payload: &[u8],
    fds: &[RawFd],
) -> Result<(), OsError> {
    if fds.len() > MAX_SCM_FDS {
        return Err(OsError::Wire(IpcWireError::FdCountMismatch {
            got: fds.len(),
            expected: MAX_SCM_FDS,
        }));
    }
    let fd_count = u32::try_from(fds.len()).map_err(|_err| {
        OsError::Wire(IpcWireError::FdCountMismatch {
            got: fds.len(),
            expected: MAX_SCM_FDS,
        })
    })?;
    let wire = encode_frame(kind, fd_count, payload)?;
    send_all_with_fds(sock_fd, &wire, fds)
}

/// Send an already-encoded wire frame (header + payload) plus optional `SCM_RIGHTS` fds.
///
/// # Errors
/// Returns [`OsError::Io`] or [`OsError::Disconnected`] if `sendmsg(2)` fails.
pub fn send_all_with_fds(sock_fd: RawFd, wire: &[u8], fds: &[RawFd]) -> Result<(), OsError> {
    let mut offset = 0usize;
    let mut fds_sent = false;
    while offset < wire.len() {
        let chunk = &wire[offset..];
        let mut iov = libc::iovec {
            iov_base: chunk.as_ptr().cast_mut().cast::<c_void>(),
            iov_len: chunk.len(),
        };
        let mut cmsg_buf = [0u64; 16];
        let mut msg: libc::msghdr = zeroed_msghdr();
        msg.msg_iov = ptr::from_mut(&mut iov);
        msg.msg_iovlen = 1;

        if !fds_sent && !fds.is_empty() {
            let fds_bytes = size_of_val(fds);
            // SAFETY: `CMSG_SPACE` is a pure size calculation macro.
            let space = unsafe { libc::CMSG_SPACE(u32::try_from(fds_bytes).unwrap_or(0)) };
            let space_usize = usize_from_u32(space);
            debug_assert!(space_usize <= size_of_val(&cmsg_buf));
            msg.msg_control = cmsg_buf.as_mut_ptr().cast::<c_void>();
            msg.msg_controllen = cmsg_len_from_usize(space_usize);
            // SAFETY: `msg.msg_control` points to aligned zeroed `cmsg_buf` of `space_usize` bytes.
            let cmsg = unsafe { libc::CMSG_FIRSTHDR(&raw const msg) };
            if !cmsg.is_null() {
                let fds_bytes_u32 = u32::try_from(fds_bytes).unwrap_or(0);
                // SAFETY: `CMSG_LEN` is a pure size calculation for `fds_bytes_u32`.
                let cmsg_len_u32 = unsafe { libc::CMSG_LEN(fds_bytes_u32) };
                // SAFETY: `cmsg` is non-null, aligned, and points into our exclusively owned `cmsg_buf`.
                let hdr = unsafe { &mut *cmsg };
                hdr.cmsg_level = libc::SOL_SOCKET;
                hdr.cmsg_type = libc::SCM_RIGHTS;
                hdr.cmsg_len = cmsg_len_from_usize(usize_from_u32(cmsg_len_u32));
                // SAFETY: `CMSG_DATA` returns the payload buffer inside `cmsg_buf`.
                let data = unsafe { libc::CMSG_DATA(cmsg) };
                // SAFETY: `data` has space for `fds_bytes` non-overlapping bytes.
                unsafe {
                    ptr::copy_nonoverlapping(fds.as_ptr().cast::<u8>(), data, fds_bytes);
                }
            }
        }

        // SAFETY: `msg` references valid `iov` and `cmsg_buf` for the duration of `sendmsg`.
        let n = unsafe { libc::sendmsg(sock_fd, &raw const msg, libc::MSG_NOSIGNAL) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(OsError::Io(err));
        }
        let sent = usize::try_from(n).map_err(|_err| OsError::Disconnected)?;
        if sent == 0 {
            return Err(OsError::Disconnected);
        }
        fds_sent = true;
        offset += sent;
    }
    Ok(())
}

/// Receive one framed IPC message plus any `SCM_RIGHTS` file descriptors (`MSG_CMSG_CLOEXEC`).
///
/// # Errors
/// Returns [`OsError::Disconnected`], [`OsError::Io`], or [`OsError::Wire`] on transport or framing errors.
pub fn recv_ipc_msg(
    sock_fd: RawFd,
) -> Result<(MsgKind, WireHeader, Vec<u8>, Vec<OwnedFd>), OsError> {
    let mut hdr_buf = [0u8; WIRE_HEADER_BYTES];
    let mut fds = Vec::new();
    recv_exact_with_fds(sock_fd, &mut hdr_buf, &mut fds)?;
    let (kind, hdr) = decode_header(&hdr_buf)?;
    let payload_len = usize_from_u32(hdr.payload_len);
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(OsError::Wire(IpcWireError::BadPayloadLen {
            got: payload_len,
            expected: MAX_PAYLOAD_BYTES,
        }));
    }
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        recv_exact_with_fds(sock_fd, &mut payload, &mut fds)?;
    }
    let expected_fds = usize_from_u32(hdr.fd_count);
    if fds.len() != expected_fds {
        return Err(OsError::Wire(IpcWireError::FdCountMismatch {
            got: fds.len(),
            expected: expected_fds,
        }));
    }
    Ok((kind, hdr, payload, fds))
}

fn recv_exact_with_fds(
    sock_fd: RawFd,
    dst: &mut [u8],
    out_fds: &mut Vec<OwnedFd>,
) -> Result<(), OsError> {
    let mut offset = 0usize;
    while offset < dst.len() {
        let slice = &mut dst[offset..];
        let mut iov = libc::iovec {
            iov_base: slice.as_mut_ptr().cast::<c_void>(),
            iov_len: slice.len(),
        };
        let mut cmsg_buf = [0u64; 24];
        let mut msg = zeroed_msghdr();
        msg.msg_iov = ptr::from_mut(&mut iov);
        msg.msg_iovlen = 1;
        msg.msg_control = cmsg_buf.as_mut_ptr().cast::<c_void>();
        msg.msg_controllen = cmsg_len_from_usize(size_of_val(&cmsg_buf));

        // SAFETY: `msg` points to valid `iov` and `cmsg_buf`; `MSG_CMSG_CLOEXEC` sets O_CLOEXEC.
        let n = unsafe { libc::recvmsg(sock_fd, &raw mut msg, libc::MSG_CMSG_CLOEXEC) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(OsError::Io(err));
        }
        let got = usize::try_from(n).map_err(|_err| OsError::Disconnected)?;
        if got == 0 {
            return Err(OsError::Disconnected);
        }
        extract_scm_fds(&msg, out_fds);
        offset += got;
    }
    Ok(())
}

fn extract_scm_fds(msg: &libc::msghdr, out_fds: &mut Vec<OwnedFd>) {
    // SAFETY: `msg` was just populated by `recvmsg`.
    let mut cmsg = unsafe { libc::CMSG_FIRSTHDR(ptr::from_ref(msg)) };
    while !cmsg.is_null() {
        // SAFETY: `cmsg` is a valid control header returned by `CMSG_FIRSTHDR`/`CMSG_NXTHDR`.
        let hdr = unsafe { &*cmsg };
        let (level, ty, len) = (hdr.cmsg_level, hdr.cmsg_type, hdr.cmsg_len);
        if level == libc::SOL_SOCKET && ty == libc::SCM_RIGHTS {
            // SAFETY: `CMSG_LEN(0)` computes the control header offset.
            let hdr_size = usize_from_u32(unsafe { libc::CMSG_LEN(0) });
            let total_len = usize_from_cmsg_len(len);
            if total_len > hdr_size {
                let data_bytes = total_len - hdr_size;
                let count = data_bytes / size_of::<RawFd>();
                // SAFETY: `CMSG_DATA` points to the `RawFd` payload inside `msg.msg_control`.
                let data_ptr = unsafe { libc::CMSG_DATA(cmsg) };
                for idx in 0..count {
                    let mut raw_fd: RawFd = -1;
                    // SAFETY: `idx * size_of::<RawFd>()` stays within `data_bytes` inside `cmsg_buf`.
                    let src = unsafe { data_ptr.add(idx * size_of::<RawFd>()) };
                    // SAFETY: `src` is readable for `size_of::<RawFd>()` bytes, non-overlapping with `raw_fd`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            src,
                            ptr::from_mut(&mut raw_fd).cast::<u8>(),
                            size_of::<RawFd>(),
                        );
                    }
                    if raw_fd >= 0 {
                        // SAFETY: `raw_fd` was received via `SCM_RIGHTS` with `MSG_CMSG_CLOEXEC`.
                        out_fds.push(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                    }
                }
            }
        }
        // SAFETY: advancing to the next control header within `msg.msg_control`.
        cmsg = unsafe { libc::CMSG_NXTHDR(ptr::from_ref(msg), cmsg) };
    }
}

fn zeroed_msghdr() -> libc::msghdr {
    // SAFETY: `libc::msghdr` is a plain C struct where all-zeroes is valid.
    unsafe { core::mem::zeroed() }
}

#[cfg(target_pointer_width = "64")]
const fn cmsg_len_from_usize(v: usize) -> usize {
    v
}

#[cfg(target_pointer_width = "64")]
const fn usize_from_cmsg_len(v: usize) -> usize {
    v
}

#[cfg(target_pointer_width = "32")]
const fn cmsg_len_from_usize(v: usize) -> usize {
    v
}

#[cfg(target_pointer_width = "32")]
const fn usize_from_cmsg_len(v: usize) -> usize {
    v
}

fn make_sockaddr_un(path: &Path) -> Result<libc::sockaddr_un, OsError> {
    use std::os::unix::ffi::OsStrExt as _;
    let bytes = path.as_os_str().as_bytes();
    // SAFETY: `sockaddr_un` is a plain C struct where all-zeroes is valid.
    let mut addr: libc::sockaddr_un = unsafe { core::mem::zeroed() };
    if bytes.is_empty() || bytes.len() >= addr.sun_path.len() {
        return Err(OsError::Io(io::Error::from_raw_os_error(
            libc::ENAMETOOLONG,
        )));
    }
    addr.sun_family = u16::try_from(libc::AF_UNIX).unwrap_or(1);
    for (dst, &b) in addr.sun_path.iter_mut().zip(bytes.iter()) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_wrap,
            reason = "Unix sun_path element is c_char (i8 on x86 Linux/Android); byte copy preserves path bits"
        )]
        let ch = b as libc::c_char;
        *dst = ch;
    }
    Ok(addr)
}

fn socklen_for_un(addr: &libc::sockaddr_un) -> libc::socklen_t {
    let base = core::mem::offset_of!(libc::sockaddr_un, sun_path);
    let path_len = addr.sun_path.iter().position(|&c| c == 0).unwrap_or(0);
    libc::socklen_t::try_from(base + path_len + 1).unwrap_or(110)
}

/// Wait up to `timeout_ms` milliseconds for a `sync_file` fd to signal (`POLLIN`), retrying `EINTR`.
pub(crate) fn wait_sync_fd_bounded(fd: RawFd, timeout_ms: i32) -> bool {
    if fd < 0 {
        return true;
    }
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        // SAFETY: `pfd` points to a valid single `pollfd` struct with a bounded timeout.
        let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
        if rc > 0 {
            return true;
        }
        if rc == 0 {
            return false;
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return false;
        }
    }
}

/// Convert a POSIX positive errno to its negative `i32` ABI return code.
pub const fn neg_errno(errno: c_int) -> i32 {
    -errno
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_bound_matches_current_process() {
        let bound = ProcessBound::new().expect("atfork");
        assert!(bound.is_current());
        assert_eq!(bound.creator_pid(), std::process::id());
    }

    #[test]
    #[cfg_attr(miri, ignore = "issues real Unix socketpair / SCM_RIGHTS syscalls")]
    fn scm_rights_roundtrip_over_unix_socketpair() {
        let mut pair = [-1i32; 2];
        // SAFETY: `socketpair` writes two valid fds into `pair`.
        let rc = unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
                0,
                pair.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        // SAFETY: both descriptors were just created by `socketpair`.
        let s0 = unsafe { OwnedFd::from_raw_fd(pair[0]) };
        // SAFETY: both descriptors were just created by `socketpair`.
        let s1 = unsafe { OwnedFd::from_raw_fd(pair[1]) };

        let dup = dup_fd_cloexec(s0.as_raw_fd()).expect("dup");
        send_ipc_msg(s0.as_raw_fd(), MsgKind::Reset, b"ping", &[dup.as_raw_fd()]).expect("send");
        let (kind, hdr, payload, fds) = recv_ipc_msg(s1.as_raw_fd()).expect("recv");
        assert_eq!(kind, MsgKind::Reset);
        assert_eq!(hdr.fd_count, 1);
        assert_eq!(payload, b"ping");
        assert_eq!(fds.len(), 1);
    }
}
