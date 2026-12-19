// SPDX-License-Identifier: MIT
//! `nvpresent-daemon`: windowless Linux Smooth Motion IPC daemon.
//!
//! Zero `libwayland` or X11 dependency. Listens on `--socket <path>` (default:
//! `$XDG_RUNTIME_DIR/waydroid-nvpresent-fg.sock`), lazily initializes Vulkan/Smooth Motion ONLY
//! when the first client registers an output ring, and removes the socket cleanly on
//! `SIGTERM`/`SIGINT`.

#[cfg(not(target_os = "android"))]
mod smooth_motion;
#[cfg(not(target_os = "android"))]
mod vk_shim;

#[cfg(target_os = "android")]
fn main() {
    // Host-only binary; Android target is a no-op stub so `--workspace --all-targets` compiles.
}

#[cfg(not(target_os = "android"))]
#[expect(
    clippy::too_many_lines,
    reason = "daemon CLI, signal setup, IPC accept loop, and message dispatch"
)]
fn main() -> std::process::ExitCode {
    use std::{
        env, fs,
        io::Write as _,
        os::{
            fd::{AsRawFd as _, OwnedFd},
            unix::fs::PermissionsExt as _,
        },
        path::{Path, PathBuf},
        process::ExitCode,
        sync::atomic::{AtomicBool, Ordering},
    };

    use framegen_logic::{
        config::ABI_VERSION,
        ipc::{
            MsgKind, WireEvictReq, WireFrameResp, WireHelloReq, WireHelloResp, WireProcessReq,
            WireStatusResp, decode_exact, decode_register_ring, expected_process_req_fds,
        },
    };
    use nv_framegen::os::{
        OsError, accept_unix_client, bind_unix_listener, connect_unix_stream, recv_ipc_msg,
        send_ipc_msg,
    };
    use zerocopy::IntoBytes as _;

    use crate::smooth_motion::{SmoothMotionEngine, probe_nvpresent_library_exists};

    static STOP: AtomicBool = AtomicBool::new(false);

    extern "C" fn on_signal(_sig: libc::c_int) {
        // Relaxed: polled by the accept loop to initiate clean shutdown.
        STOP.store(true, Ordering::Relaxed);
    }

    fn parse_socket_arg() -> Result<PathBuf, String> {
        let mut args = env::args().skip(1);
        let mut socket_path: Option<PathBuf> = None;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--socket" => {
                    let val = args
                        .next()
                        .ok_or_else(|| "--socket requires a path argument".to_owned())?;
                    socket_path = Some(PathBuf::from(val));
                }
                "--help" | "-h" => {
                    return Err("usage: nvpresent-daemon [--socket <path>]".to_owned());
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        if let Some(p) = socket_path {
            return Ok(p);
        }
        if let Ok(xdg) = env::var("XDG_RUNTIME_DIR")
            && !xdg.is_empty()
        {
            return Ok(PathBuf::from(xdg).join("waydroid-nvpresent-fg.sock"));
        }
        Ok(PathBuf::from("/tmp/waydroid-nvpresent-fg.sock"))
    }

    fn prepare_socket_path(path: &Path) -> Result<(), String> {
        if path.exists() {
            match connect_unix_stream(path, 250) {
                Ok(_live) => {
                    return Err(format!(
                        "another nvpresent-daemon is already listening on {}",
                        path.display()
                    ));
                }
                Err(_) => {
                    fs::remove_file(path).map_err(|e| {
                        format!("failed to remove stale socket {}: {e}", path.display())
                    })?;
                }
            }
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create socket dir {}: {e}", parent.display()))?;
        }
        Ok(())
    }

    fn log_line(msg: std::fmt::Arguments<'_>) {
        let mut err = std::io::stderr().lock();
        writeln!(err, "nvpresent-daemon: {msg}").unwrap_or(());
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles all five client IPC request variants over one connection loop"
    )]
    fn handle_client(sock: &OwnedFd, engine_slot: &mut Option<SmoothMotionEngine>) {
        let fd = sock.as_raw_fd();
        loop {
            if STOP.load(Ordering::Relaxed) {
                break;
            }
            let (kind, _hdr, payload, mut fds) = match recv_ipc_msg(fd) {
                Ok(m) => m,
                Err(OsError::Disconnected) => break,
                Err(OsError::Io(e))
                    if matches!(e.raw_os_error(), Some(libc::EAGAIN | libc::EINTR)) =>
                {
                    continue;
                }
                Err(e) => {
                    log_line(format_args!("client recv error: {e}"));
                    break;
                }
            };

            match kind {
                MsgKind::Hello => {
                    let req = decode_exact::<WireHelloReq>(&payload);
                    let resp = match req {
                        Ok(r) if r.abi_version == ABI_VERSION => WireHelloResp {
                            status: 0,
                            abi_version: ABI_VERSION,
                            sm_available: u32::from(probe_nvpresent_library_exists()),
                            flags: 0,
                        },
                        _ => WireHelloResp {
                            status: -libc::EINVAL,
                            abi_version: ABI_VERSION,
                            sm_available: 0,
                            flags: 0,
                        },
                    };
                    if send_ipc_msg(fd, MsgKind::ReplyHello, resp.as_bytes(), &[]).is_err() {
                        break;
                    }
                }
                MsgKind::RegisterRing => {
                    let resp = match decode_register_ring(&payload, fds.len()) {
                        Ok(metas) => {
                            // Lazily initialize Vulkan + Smooth Motion ONLY on first REGISTER_RING.
                            if engine_slot.is_none() {
                                match SmoothMotionEngine::new() {
                                    Ok(eng) => {
                                        log_line(format_args!(
                                            "Smooth Motion engine initialized (windowless shim VkSwapchainKHR)"
                                        ));
                                        *engine_slot = Some(eng);
                                    }
                                    Err(e) => {
                                        log_line(format_args!(
                                            "Smooth Motion lazy init failed: {e}"
                                        ));
                                    }
                                }
                            }
                            if let Some(eng) = engine_slot.as_mut() {
                                match eng.register_ring(&metas, &fds) {
                                    Ok(()) => {
                                        let (rw, rh) =
                                            metas.first().map_or((0, 0), |m| (m.width, m.height));
                                        log_line(format_args!(
                                            "registered output ring {rw}x{rh} ({} slots)",
                                            metas.len()
                                        ));
                                        WireStatusResp {
                                            status: 0,
                                            sm_ready: 1,
                                        }
                                    }
                                    Err(e) => {
                                        log_line(format_args!("register_ring failed: {e}"));
                                        WireStatusResp {
                                            status: -libc::EIO,
                                            sm_ready: 0,
                                        }
                                    }
                                }
                            } else {
                                WireStatusResp {
                                    status: 0,
                                    sm_ready: 0,
                                }
                            }
                        }
                        Err(e) => {
                            log_line(format_args!("bad REGISTER_RING: {e}"));
                            WireStatusResp {
                                status: -libc::EINVAL,
                                sm_ready: 0,
                            }
                        }
                    };
                    if send_ipc_msg(fd, MsgKind::ReplyStatus, resp.as_bytes(), &[]).is_err() {
                        break;
                    }
                }
                MsgKind::EvictInput => {
                    let status = match decode_exact::<WireEvictReq>(&payload) {
                        Ok(r) => {
                            if let Some(eng) = engine_slot.as_mut() {
                                eng.evict_input(r.buffer_id);
                            }
                            0
                        }
                        Err(_) => -libc::EINVAL,
                    };
                    let resp = WireStatusResp {
                        status,
                        sm_ready: u32::from(engine_slot.is_some()),
                    };
                    if send_ipc_msg(fd, MsgKind::ReplyStatus, resp.as_bytes(), &[]).is_err() {
                        break;
                    }
                }
                MsgKind::Reset => {
                    let status = if let Some(eng) = engine_slot.as_mut() {
                        match eng.reset_history() {
                            Ok(()) => 0,
                            Err(e) => {
                                log_line(format_args!("reset_history failed: {e}"));
                                -libc::EIO
                            }
                        }
                    } else {
                        0
                    };
                    let resp = WireStatusResp {
                        status,
                        sm_ready: u32::from(engine_slot.is_some()),
                    };
                    if send_ipc_msg(fd, MsgKind::ReplyStatus, resp.as_bytes(), &[]).is_err() {
                        break;
                    }
                }
                MsgKind::ProcessFrame => {
                    let mut reply_fds: Vec<OwnedFd> = Vec::new();
                    let resp = match decode_exact::<WireProcessReq>(&payload) {
                        Ok(req) if expected_process_req_fds(&req) == fds.len() => {
                            let mut iter = fds.drain(..);
                            let in_fd = if req.has_input_fd != 0 {
                                iter.next()
                            } else {
                                None
                            };
                            let acq_fd = if req.has_acquire_fence != 0 {
                                iter.next()
                            } else {
                                None
                            };
                            if let Some(eng) = engine_slot.as_mut() {
                                match eng.process_frame(&req, in_fd, acq_fd) {
                                    Ok(out) => {
                                        let has_gen = out.gen_fence.is_some();
                                        let has_real = out.real_fence.is_some();
                                        if let Some(f) = out.gen_fence {
                                            reply_fds.push(f);
                                        }
                                        if let Some(f) = out.real_fence {
                                            reply_fds.push(f);
                                        }
                                        WireFrameResp {
                                            status: 0,
                                            action: out.action,
                                            gen_count: out.gen_count,
                                            gen_slot: out.gen_slot,
                                            real_slot: out.real_slot,
                                            has_gen_fence: u32::from(has_gen),
                                            has_real_fence: u32::from(has_real),
                                            bypass_reason: out.bypass_reason,
                                            flow_gpu_us_bits: out.flow_gpu_us.to_bits(),
                                            upscale_gpu_us_bits: out.upscale_gpu_us.to_bits(),
                                        }
                                    }
                                    Err(e) => {
                                        log_line(format_args!("process_frame failed: {e}"));
                                        error_frame_resp(-libc::EIO)
                                    }
                                }
                            } else {
                                error_frame_resp(-libc::ENODEV)
                            }
                        }
                        Ok(_) | Err(_) => error_frame_resp(-libc::EINVAL),
                    };
                    let raw_fds: Vec<i32> = reply_fds.iter().map(OwnedFd::as_raw_fd).collect();
                    if send_ipc_msg(fd, MsgKind::ReplyFrame, resp.as_bytes(), &raw_fds).is_err() {
                        break;
                    }
                }
                MsgKind::ReplyHello | MsgKind::ReplyStatus | MsgKind::ReplyFrame => break,
            }
        }

        // Release client swapchain/buffers on disconnect so reconnects start cleanly.
        if let Some(eng) = engine_slot.as_mut() {
            eng.reset_client_state();
        }
    }

    fn error_frame_resp(status: i32) -> WireFrameResp {
        WireFrameResp {
            status,
            action: 0,
            gen_count: 0,
            gen_slot: 0,
            real_slot: 0,
            has_gen_fence: 0,
            has_real_fence: 0,
            bypass_reason: 0,
            flow_gpu_us_bits: 0,
            upscale_gpu_us_bits: 0,
        }
    }

    // Set NVPRESENT_ENABLE_SMOOTH_MOTION=1 before any thread exists or libnvidia-present loads.
    // SAFETY: single-threaded process startup before spawning any threads.
    unsafe {
        libc::setenv(c"NVPRESENT_ENABLE_SMOOTH_MOTION".as_ptr(), c"1".as_ptr(), 0);
    }

    let socket_path = match parse_socket_arg() {
        Ok(p) => p,
        Err(msg) => {
            log_line(format_args!("{msg}"));
            return ExitCode::FAILURE;
        }
    };

    if let Err(msg) = prepare_socket_path(&socket_path) {
        log_line(format_args!("{msg}"));
        return ExitCode::FAILURE;
    }

    // Install SIGTERM/SIGINT handlers so socket cleanup runs reliably.
    #[expect(
        clippy::as_conversions,
        reason = "libc::sighandler_t is usize on Linux; passing async-signal-safe fn ptr"
    )]
    let handler = on_signal as *const () as libc::sighandler_t;
    for sig in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: `on_signal` only performs a single Relaxed atomic store (async-signal-safe).
        unsafe { libc::signal(sig, handler) };
    }
    // SAFETY: ignore SIGPIPE so disconnected clients return EPIPE instead of terminating the daemon.
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };

    let listener = match bind_unix_listener(&socket_path) {
        Ok(l) => l,
        Err(e) => {
            log_line(format_args!(
                "failed to bind {}: {e}",
                socket_path.display()
            ));
            return ExitCode::FAILURE;
        }
    };
    // The parent runtime directory ($XDG_RUNTIME_DIR) is 0700 host-user-owned; mode 0666 lets
    // the Android composer HAL (container UID 1000) connect even when host UID != 1000.
    if let Err(e) = fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o666)) {
        log_line(format_args!(
            "warning: failed to chmod 0666 {}: {e}",
            socket_path.display()
        ));
    }
    log_line(format_args!(
        "listening on {} (lazy GPU init; Smooth Motion lib present={})",
        socket_path.display(),
        probe_nvpresent_library_exists()
    ));

    let mut engine: Option<SmoothMotionEngine> = None;
    let mut pfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };

    while !STOP.load(Ordering::Relaxed) {
        pfd.revents = 0;
        // SAFETY: polling our listening Unix socket fd with a bounded 250 ms slice.
        let prc = unsafe { libc::poll(&raw mut pfd, 1, 250) };
        if prc <= 0 {
            continue;
        }
        if (pfd.revents & libc::POLLIN) != 0 {
            match accept_unix_client(listener.as_raw_fd(), 500) {
                Ok(client) => handle_client(&client, &mut engine),
                Err(e) => log_line(format_args!("accept failed: {e}")),
            }
        }
    }

    drop(engine);
    drop(listener);
    if let Err(e) = fs::remove_file(&socket_path)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        log_line(format_args!("failed to unlink socket: {e}"));
    }
    log_line(format_args!("exited cleanly"));
    ExitCode::SUCCESS
}
