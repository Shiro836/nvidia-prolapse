// SPDX-License-Identifier: MIT
//! Lazy Unix-socket IPC client for `nvpresent-daemon` (windowless NVIDIA Smooth Motion).
//!
//! Connects on first Smooth Motion / Auto request to `$NV_FRAMEGEN_SOCKET`,
//! `$XDG_RUNTIME_DIR/waydroid-nvpresent-fg.sock`, or `/run/xdg/waydroid-nvpresent-fg.sock`
//! (falling back to `/run/waydroid-nvpresent-fg.sock` when only that path exists).
//! Tracks cached input `buffer_id`s so `dma-buf` fds are sent over `SCM_RIGHTS` only once per
//! unique buffer.

use std::{
    collections::HashSet,
    env,
    os::fd::{AsRawFd, OwnedFd, RawFd},
    path::PathBuf,
};

use framegen_logic::{
    config::{ABI_VERSION, UpscaleMode},
    ipc::{
        MsgKind, WireDmabufMeta, WireEvictReq, WireFrameResp, WireHelloReq, WireHelloResp,
        WireProcessReq, WireStatusResp, decode_exact, encode_register_ring,
        expected_frame_resp_fds,
    },
};
use thiserror::Error;
use zerocopy::IntoBytes as _;

use crate::os::{OsError, connect_unix_stream, recv_ipc_msg, send_all_with_fds, send_ipc_msg};

/// Bounded socket timeout for daemon calls (3 seconds, covers initial CUDA/NVP warmup).
const IPC_TIMEOUT_MS: u64 = 3_000;

/// Errors returned by the Smooth Motion IPC client.
#[derive(Debug, Error)]
pub(crate) enum IpcClientError {
    /// Transport or wire framing error.
    #[error("nvpresent-daemon IPC error: {0}")]
    Os(#[from] OsError),
    /// Daemon reported an explicit negative errno status.
    #[error("nvpresent-daemon returned status {0}")]
    DaemonStatus(i32),
    /// Daemon does not have Smooth Motion available on this GPU/driver.
    #[error("nvpresent-daemon reports Smooth Motion unavailable on this host")]
    SmoothMotionUnavailable,
    /// Unexpected reply message kind.
    #[error("unexpected IPC reply kind {0:?}")]
    UnexpectedReply(MsgKind),
}

/// Output produced by one `nvpresent-daemon` `PROCESS_FRAME` roundtrip.
#[derive(Debug)]
pub(crate) struct DaemonFrameReply {
    pub(crate) action: u32,
    pub(crate) gen_count: u32,
    pub(crate) gen_slot: u32,
    pub(crate) gen_fence: Option<OwnedFd>,
    pub(crate) real_slot: u32,
    pub(crate) real_fence: Option<OwnedFd>,
    pub(crate) bypass_reason: u32,
    pub(crate) flow_gpu_us: f32,
    pub(crate) upscale_gpu_us: f32,
}

/// Client connection to `nvpresent-daemon`.
#[derive(Debug)]
pub(crate) struct SmIpcClient {
    sock: OwnedFd,
    sm_ready: bool,
    ring_registered: bool,
    cached_inputs: HashSet<u64>,
}

impl SmIpcClient {
    /// Resolve the default daemon Unix socket path.
    pub(crate) fn socket_path() -> PathBuf {
        if let Ok(custom) = env::var("NV_FRAMEGEN_SOCKET")
            && !custom.is_empty()
        {
            return PathBuf::from(custom);
        }
        if let Ok(xdg) = env::var("XDG_RUNTIME_DIR")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("waydroid-nvpresent-fg.sock");
        }
        let xdg_default = PathBuf::from("/run/xdg/waydroid-nvpresent-fg.sock");
        if xdg_default.exists() {
            return xdg_default;
        }
        let legacy = PathBuf::from("/run/waydroid-nvpresent-fg.sock");
        if legacy.exists() {
            return legacy;
        }
        xdg_default
    }

    /// Connect to `nvpresent-daemon` and complete the `HELLO` handshake.
    pub(crate) fn connect() -> Result<Self, IpcClientError> {
        let path = Self::socket_path();
        let sock = connect_unix_stream(&path, IPC_TIMEOUT_MS)?;
        let req = WireHelloReq {
            abi_version: ABI_VERSION,
            flags: 0,
        };
        send_ipc_msg(sock.as_raw_fd(), MsgKind::Hello, req.as_bytes(), &[])?;
        let (kind, _hdr, payload, _fds) = recv_ipc_msg(sock.as_raw_fd())?;
        if kind != MsgKind::ReplyHello {
            return Err(IpcClientError::UnexpectedReply(kind));
        }
        let resp: WireHelloResp = decode_exact(&payload).map_err(OsError::Wire)?;
        if resp.status != 0 {
            return Err(IpcClientError::DaemonStatus(resp.status));
        }
        if resp.sm_available == 0 {
            return Err(IpcClientError::SmoothMotionUnavailable);
        }
        Ok(Self {
            sock,
            sm_ready: false,
            ring_registered: false,
            cached_inputs: HashSet::new(),
        })
    }

    /// Whether the daemon initialized Smooth Motion and registered our output ring.
    pub(crate) const fn is_ready(&self) -> bool {
        self.sm_ready && self.ring_registered
    }

    /// Register the output ring with the daemon (`fds.len() == slots.len()`).
    pub(crate) fn register_ring(
        &mut self,
        slots: &[WireDmabufMeta],
        fds: &[RawFd],
    ) -> Result<(), IpcClientError> {
        let wire = encode_register_ring(slots).map_err(OsError::Wire)?;
        send_all_with_fds(self.sock.as_raw_fd(), &wire, fds)?;
        let (kind, _hdr, payload, _rfds) = recv_ipc_msg(self.sock.as_raw_fd())?;
        if kind != MsgKind::ReplyStatus {
            return Err(IpcClientError::UnexpectedReply(kind));
        }
        let resp: WireStatusResp = decode_exact(&payload).map_err(OsError::Wire)?;
        if resp.status != 0 {
            return Err(IpcClientError::DaemonStatus(resp.status));
        }
        if resp.sm_ready == 0 {
            return Err(IpcClientError::SmoothMotionUnavailable);
        }
        self.sm_ready = true;
        self.ring_registered = true;
        self.cached_inputs.clear();
        Ok(())
    }

    /// Evict a cached input buffer from the daemon.
    pub(crate) fn evict_input(&mut self, buffer_id: u64) -> Result<(), IpcClientError> {
        self.cached_inputs.remove(&buffer_id);
        let req = WireEvictReq { buffer_id };
        send_ipc_msg(
            self.sock.as_raw_fd(),
            MsgKind::EvictInput,
            req.as_bytes(),
            &[],
        )?;
        let (kind, _hdr, payload, _rfds) = recv_ipc_msg(self.sock.as_raw_fd())?;
        if kind != MsgKind::ReplyStatus {
            return Err(IpcClientError::UnexpectedReply(kind));
        }
        let resp: WireStatusResp = decode_exact(&payload).map_err(OsError::Wire)?;
        if resp.status != 0 {
            return Err(IpcClientError::DaemonStatus(resp.status));
        }
        Ok(())
    }

    /// Reset temporal history on the daemon.
    pub(crate) fn reset_history(&mut self) -> Result<(), IpcClientError> {
        send_ipc_msg(self.sock.as_raw_fd(), MsgKind::Reset, &[], &[])?;
        let (kind, _hdr, payload, _rfds) = recv_ipc_msg(self.sock.as_raw_fd())?;
        if kind != MsgKind::ReplyStatus {
            return Err(IpcClientError::UnexpectedReply(kind));
        }
        let resp: WireStatusResp = decode_exact(&payload).map_err(OsError::Wire)?;
        if resp.status != 0 {
            return Err(IpcClientError::DaemonStatus(resp.status));
        }
        Ok(())
    }

    /// Submit one input frame to `nvpresent-daemon` for Smooth Motion 2x (+ optional SGSR 1).
    pub(crate) fn process_frame(
        &mut self,
        input: WireDmabufMeta,
        input_fd: RawFd,
        acquire_fence_fd: Option<RawFd>,
        upscale: UpscaleMode,
        sharpness: f32,
    ) -> Result<DaemonFrameReply, IpcClientError> {
        let send_input_fd = !self.cached_inputs.contains(&input.buffer_id);
        let mut fds = Vec::with_capacity(2);
        if send_input_fd {
            fds.push(input_fd);
        }
        if let Some(acq) = acquire_fence_fd {
            fds.push(acq);
        }

        let req = WireProcessReq {
            input,
            upscale: upscale.as_raw(),
            has_input_fd: u32::from(send_input_fd),
            has_acquire_fence: u32::from(acquire_fence_fd.is_some()),
            flags: 0,
            sharpness_bits: sharpness.to_bits(),
            pad: 0,
        };
        send_ipc_msg(
            self.sock.as_raw_fd(),
            MsgKind::ProcessFrame,
            req.as_bytes(),
            &fds,
        )?;
        let (kind, _hdr, payload, mut rfds) = recv_ipc_msg(self.sock.as_raw_fd())?;
        if kind != MsgKind::ReplyFrame {
            return Err(IpcClientError::UnexpectedReply(kind));
        }
        let resp: WireFrameResp = decode_exact(&payload).map_err(OsError::Wire)?;
        if resp.status != 0 {
            return Err(IpcClientError::DaemonStatus(resp.status));
        }
        let expected = expected_frame_resp_fds(&resp);
        if rfds.len() != expected {
            return Err(IpcClientError::Os(OsError::Wire(
                framegen_logic::ipc::IpcWireError::FdCountMismatch {
                    got: rfds.len(),
                    expected,
                },
            )));
        }
        if send_input_fd {
            self.cached_inputs.insert(input.buffer_id);
        }

        let mut fd_iter = rfds.drain(..);
        let gen_fence = if resp.has_gen_fence != 0 {
            fd_iter.next()
        } else {
            None
        };
        let real_fence = if resp.has_real_fence != 0 {
            fd_iter.next()
        } else {
            None
        };

        Ok(DaemonFrameReply {
            action: resp.action,
            gen_count: resp.gen_count,
            gen_slot: resp.gen_slot,
            gen_fence,
            real_slot: resp.real_slot,
            real_fence,
            bypass_reason: resp.bypass_reason,
            flow_gpu_us: f32::from_bits(resp.flow_gpu_us_bits),
            upscale_gpu_us: f32::from_bits(resp.upscale_gpu_us_bits),
        })
    }
}
