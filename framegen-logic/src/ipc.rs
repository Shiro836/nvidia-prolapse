// SPDX-License-Identifier: MIT
//! Checked binary IPC wire protocol for communicating with `nvpresent-daemon` over Unix sockets
//! (`SCM_RIGHTS` for `dma-buf` and `SYNC_FD` file descriptors).
//!
//! Pure byte encoding/decoding using `zerocopy`; no socket syscalls or unsafe code.

use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use thiserror::Error;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Protocol magic bytes (`NVFG`).
pub const IPC_MAGIC: [u8; 4] = *b"NVFG";
/// Protocol version.
pub const IPC_VERSION: u32 = 1;
/// Maximum output ring slots accepted in one `REGISTER_RING` message.
pub const MAX_RING_SLOTS: usize = 16;
/// Maximum wire payload bytes accepted by either endpoint.
pub const MAX_PAYLOAD_BYTES: usize = 4096;

/// Wire framing and validation errors.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum IpcWireError {
    /// Header buffer is shorter than [`WireHeader`] bytes.
    #[error("truncated IPC header: got {0} bytes")]
    TruncatedHeader(usize),
    /// Magic bytes did not match `NVFG`.
    #[error("invalid IPC magic: {0:?}")]
    BadMagic([u8; 4]),
    /// Protocol version mismatch.
    #[error("unsupported IPC protocol version {0} (expected {IPC_VERSION})")]
    BadVersion(u32),
    /// Unknown message kind discriminant.
    #[error("unknown IPC message kind {0}")]
    UnknownKind(u32),
    /// Payload size exceeds [`MAX_PAYLOAD_BYTES`] or does not match expected struct size.
    #[error("invalid IPC payload length {got} (expected {expected})")]
    BadPayloadLen {
        /// Actual byte count received.
        got: usize,
        /// Expected byte count.
        expected: usize,
    },
    /// Ring slot count is zero or exceeds [`MAX_RING_SLOTS`].
    #[error("invalid ring slot count {0} (must be 1..={MAX_RING_SLOTS})")]
    InvalidSlotCount(u32),
    /// Ancillary fd count did not match what the message requires.
    #[error("IPC fd count mismatch: got {got}, expected {expected}")]
    FdCountMismatch {
        /// Actual fds received.
        got: usize,
        /// Expected fd count.
        expected: usize,
    },
}

/// IPC message kinds exchanged between `libnv_framegen.so` and `nvpresent-daemon`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgKind {
    /// Client -> Daemon handshake.
    Hello,
    /// Client -> Daemon output ring registration (`SCM_RIGHTS` carries `slot_count` dma-buf fds).
    RegisterRing,
    /// Client -> Daemon evict a cached input dma-buf by `buffer_id`.
    EvictInput,
    /// Client -> Daemon reset Smooth Motion swapchain/temporal history.
    Reset,
    /// Client -> Daemon process one frame (optional input dma-buf fd + optional acquire fence fd).
    ProcessFrame,
    /// Daemon -> Client handshake reply.
    ReplyHello,
    /// Daemon -> Client generic status reply.
    ReplyStatus,
    /// Daemon -> Client processed-frame reply (carries `gen_fence` and/or `real_fence` fds).
    ReplyFrame,
}

impl MsgKind {
    /// Raw wire discriminant.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::Hello => 1,
            Self::RegisterRing => 2,
            Self::EvictInput => 3,
            Self::Reset => 4,
            Self::ProcessFrame => 5,
            Self::ReplyHello => 101,
            Self::ReplyStatus => 102,
            Self::ReplyFrame => 103,
        }
    }
}

impl TryFrom<u32> for MsgKind {
    type Error = IpcWireError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Hello),
            2 => Ok(Self::RegisterRing),
            3 => Ok(Self::EvictInput),
            4 => Ok(Self::Reset),
            5 => Ok(Self::ProcessFrame),
            101 => Ok(Self::ReplyHello),
            102 => Ok(Self::ReplyStatus),
            103 => Ok(Self::ReplyFrame),
            other => Err(IpcWireError::UnknownKind(other)),
        }
    }
}

/// Fixed 20-byte header preceding every IPC payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireHeader {
    /// Magic bytes [`IPC_MAGIC`].
    pub magic: [u8; 4],
    /// Protocol version [`IPC_VERSION`].
    pub version: u32,
    /// Message kind ([`MsgKind::as_raw`]).
    pub kind: u32,
    /// Byte length of payload immediately following this header.
    pub payload_len: u32,
    /// Number of file descriptors accompanying this message via `SCM_RIGHTS`.
    pub fd_count: u32,
}

/// Size of [`WireHeader`] in bytes.
pub const WIRE_HEADER_BYTES: usize = size_of::<WireHeader>();

/// Wire metadata for one dma-buf image (40 bytes, matching `nv_fg_dmabuf_t` without local fd).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireDmabufMeta {
    /// Stable caller-assigned buffer identifier.
    pub buffer_id: u64,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row stride in bytes.
    pub stride: u32,
    /// Plane byte offset.
    pub offset: u32,
    /// DRM fourcc format code.
    pub drm_format: u32,
    /// Reserved alignment padding (zero).
    pub pad: u32,
    /// DRM format modifier.
    pub modifier: u64,
}

/// `HELLO` request payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireHelloReq {
    /// Client ABI version (`NV_FRAMEGEN_ABI_VERSION`).
    pub abi_version: u32,
    /// Reserved flags (0).
    pub flags: u32,
}

/// `REPLY_HELLO` payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireHelloResp {
    /// `0` on success or negative errno.
    pub status: i32,
    /// Daemon ABI version.
    pub abi_version: u32,
    /// Non-zero if host reports NVIDIA Smooth Motion library present/ready.
    pub sm_available: u32,
    /// Reserved flags.
    pub flags: u32,
}

/// `REGISTER_RING` payload prefix (followed by `slot_count` [`WireDmabufMeta`] items).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireRegisterRingHeader {
    /// Number of output slots (`1..=MAX_RING_SLOTS`).
    pub slot_count: u32,
    /// Reserved padding (0).
    pub pad: u32,
}

/// `EVICT_INPUT` request payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireEvictReq {
    /// Buffer identifier to evict from the daemon's input dma-buf cache.
    pub buffer_id: u64,
}

/// `PROCESS_FRAME` request payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireProcessReq {
    /// Input dma-buf metadata.
    pub input: WireDmabufMeta,
    /// Requested spatial upscaler (`nv_fg_upscale_t`).
    pub upscale: u32,
    /// `1` if the input dma-buf fd is attached as the first `SCM_RIGHTS` fd (cache miss).
    pub has_input_fd: u32,
    /// `1` if an acquire `SYNC_FD` is attached after any input fd.
    pub has_acquire_fence: u32,
    /// Reserved flags.
    pub flags: u32,
    /// `f32::to_bits` of SGSR 1 sharpness.
    pub sharpness_bits: u32,
    /// Reserved padding.
    pub pad: u32,
}

/// `REPLY_STATUS` payload for `REGISTER_RING`, `EVICT_INPUT`, and `RESET`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireStatusResp {
    /// `0` on success or negative errno.
    pub status: i32,
    /// Non-zero if Smooth Motion swapchain is initialized and ready.
    pub sm_ready: u32,
}

/// `REPLY_FRAME` payload returned by `PROCESS_FRAME`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct WireFrameResp {
    /// `0` on success or negative errno.
    pub status: i32,
    /// `NV_FG_ACTION_*`.
    pub action: u32,
    /// Number of generated frames (0 or 1 for Smooth Motion 2x).
    pub gen_count: u32,
    /// Output ring slot holding generated frame (when `gen_count > 0`).
    pub gen_slot: u32,
    /// Output ring slot holding real frame.
    pub real_slot: u32,
    /// `1` if generated release `SYNC_FD` is attached via `SCM_RIGHTS`.
    pub has_gen_fence: u32,
    /// `1` if real release `SYNC_FD` is attached via `SCM_RIGHTS`.
    pub has_real_fence: u32,
    /// `NV_FG_BYPASS_*`.
    pub bypass_reason: u32,
    /// `f32::to_bits` of measured Smooth Motion GPU/submission time in us.
    pub flow_gpu_us_bits: u32,
    /// `f32::to_bits` of measured upscale GPU time in us.
    pub upscale_gpu_us_bits: u32,
}

/// Encode a header and raw payload into one contiguous wire buffer.
///
/// # Errors
/// Returns [`IpcWireError::BadPayloadLen`] if `payload` exceeds [`MAX_PAYLOAD_BYTES`].
pub fn encode_frame(kind: MsgKind, fd_count: u32, payload: &[u8]) -> Result<Vec<u8>, IpcWireError> {
    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(IpcWireError::BadPayloadLen {
            got: payload.len(),
            expected: MAX_PAYLOAD_BYTES,
        });
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_err| IpcWireError::BadPayloadLen {
        got: payload.len(),
        expected: MAX_PAYLOAD_BYTES,
    })?;
    let header = WireHeader {
        magic: IPC_MAGIC,
        version: IPC_VERSION,
        kind: kind.as_raw(),
        payload_len,
        fd_count,
    };
    let mut out = Vec::with_capacity(WIRE_HEADER_BYTES + payload.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Encode a `REGISTER_RING` payload (`WireRegisterRingHeader` + slice of [`WireDmabufMeta`]).
///
/// # Errors
/// Returns [`IpcWireError::InvalidSlotCount`] if `slots` is empty or exceeds [`MAX_RING_SLOTS`].
pub fn encode_register_ring(slots: &[WireDmabufMeta]) -> Result<Vec<u8>, IpcWireError> {
    if slots.is_empty() || slots.len() > MAX_RING_SLOTS {
        let raw = u32::try_from(slots.len()).unwrap_or(u32::MAX);
        return Err(IpcWireError::InvalidSlotCount(raw));
    }
    let slot_count =
        u32::try_from(slots.len()).map_err(|_err| IpcWireError::InvalidSlotCount(0))?;
    let prefix = WireRegisterRingHeader { slot_count, pad: 0 };
    let mut payload = Vec::with_capacity(size_of::<WireRegisterRingHeader>() + size_of_val(slots));
    payload.extend_from_slice(prefix.as_bytes());
    payload.extend_from_slice(slots.as_bytes());
    encode_frame(MsgKind::RegisterRing, slot_count, &payload)
}

/// Decode and validate a 20-byte [`WireHeader`].
///
/// # Errors
/// Returns [`IpcWireError`] on truncated input, invalid magic/version/kind, or oversized payload.
pub fn decode_header(bytes: &[u8]) -> Result<(MsgKind, WireHeader), IpcWireError> {
    if bytes.len() < WIRE_HEADER_BYTES {
        return Err(IpcWireError::TruncatedHeader(bytes.len()));
    }
    let header = WireHeader::read_from_prefix(bytes)
        .map_err(|_err| IpcWireError::TruncatedHeader(bytes.len()))?
        .0;
    if header.magic != IPC_MAGIC {
        return Err(IpcWireError::BadMagic(header.magic));
    }
    if header.version != IPC_VERSION {
        return Err(IpcWireError::BadVersion(header.version));
    }
    let kind = MsgKind::try_from(header.kind)?;
    let payload_len = usize_from_u32(header.payload_len);
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(IpcWireError::BadPayloadLen {
            got: payload_len,
            expected: MAX_PAYLOAD_BYTES,
        });
    }
    Ok((kind, header))
}

/// Decode a fixed-size typed payload from exact bytes.
///
/// # Errors
/// Returns [`IpcWireError::BadPayloadLen`] if `payload.len() != size_of::<T>()`.
pub fn decode_exact<T: FromBytes + KnownLayout + Immutable>(
    payload: &[u8],
) -> Result<T, IpcWireError> {
    let expected = size_of::<T>();
    if payload.len() != expected {
        return Err(IpcWireError::BadPayloadLen {
            got: payload.len(),
            expected,
        });
    }
    T::read_from_bytes(payload).map_err(|_err| IpcWireError::BadPayloadLen {
        got: payload.len(),
        expected,
    })
}

/// Decode a `REGISTER_RING` payload into its validated [`WireDmabufMeta`] slots.
///
/// # Errors
/// Returns [`IpcWireError`] if the payload length, slot count, or ancillary fd count is invalid.
pub fn decode_register_ring(
    payload: &[u8],
    received_fds: usize,
) -> Result<Vec<WireDmabufMeta>, IpcWireError> {
    let hdr_len = size_of::<WireRegisterRingHeader>();
    if payload.len() < hdr_len {
        return Err(IpcWireError::BadPayloadLen {
            got: payload.len(),
            expected: hdr_len,
        });
    }
    let (hdr, rest) = WireRegisterRingHeader::read_from_prefix(payload).map_err(|_err| {
        IpcWireError::BadPayloadLen {
            got: payload.len(),
            expected: hdr_len,
        }
    })?;
    let count = usize_from_u32(hdr.slot_count);
    if count == 0 || count > MAX_RING_SLOTS {
        return Err(IpcWireError::InvalidSlotCount(hdr.slot_count));
    }
    let expected_rest = count
        .checked_mul(size_of::<WireDmabufMeta>())
        .ok_or(IpcWireError::InvalidSlotCount(hdr.slot_count))?;
    if rest.len() != expected_rest {
        return Err(IpcWireError::BadPayloadLen {
            got: payload.len(),
            expected: hdr_len + expected_rest,
        });
    }
    if received_fds != count {
        return Err(IpcWireError::FdCountMismatch {
            got: received_fds,
            expected: count,
        });
    }
    let mut slots = Vec::with_capacity(count);
    let slot_size = size_of::<WireDmabufMeta>();
    for chunk in rest.chunks_exact(slot_size) {
        let slot = decode_exact::<WireDmabufMeta>(chunk)?;
        slots.push(slot);
    }
    Ok(slots)
}

/// Expected number of `SCM_RIGHTS` fds for a `PROCESS_FRAME` request.
pub const fn expected_process_req_fds(req: &WireProcessReq) -> usize {
    let a = if req.has_input_fd != 0 { 1 } else { 0 };
    let b = if req.has_acquire_fence != 0 { 1 } else { 0 };
    a + b
}

/// Expected number of `SCM_RIGHTS` fds for a `REPLY_FRAME` response.
pub fn expected_frame_resp_fds(resp: &WireFrameResp) -> usize {
    usize::from(resp.has_gen_fence != 0) + usize::from(resp.has_real_fence != 0)
}

/// Helper to build a `WireHeader` byte count constant check.
pub const fn wire_header_u32() -> u32 {
    const_u32_from_usize(WIRE_HEADER_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_hello_and_process_frame() {
        let req = WireHelloReq {
            abi_version: 1,
            flags: 0,
        };
        let wire = encode_frame(MsgKind::Hello, 0, req.as_bytes()).expect("encode");
        let (kind, hdr) = decode_header(&wire[..WIRE_HEADER_BYTES]).expect("hdr");
        assert_eq!(kind, MsgKind::Hello);
        assert_eq!(hdr.fd_count, 0);
        let decoded: WireHelloReq = decode_exact(&wire[WIRE_HEADER_BYTES..]).expect("payload");
        assert_eq!(decoded, req);

        let proc_req = WireProcessReq {
            input: WireDmabufMeta {
                buffer_id: 42,
                width: 1920,
                height: 1080,
                stride: 7680,
                offset: 0,
                drm_format: 0x3432_4241,
                pad: 0,
                modifier: 0,
            },
            upscale: 1,
            has_input_fd: 1,
            has_acquire_fence: 1,
            flags: 0,
            sharpness_bits: 2.0f32.to_bits(),
            pad: 0,
        };
        let pwire = encode_frame(MsgKind::ProcessFrame, 2, proc_req.as_bytes()).expect("encode");
        let (pkind, phdr) = decode_header(&pwire[..WIRE_HEADER_BYTES]).expect("hdr");
        assert_eq!(pkind, MsgKind::ProcessFrame);
        assert_eq!(phdr.fd_count, 2);
        let pdec: WireProcessReq = decode_exact(&pwire[WIRE_HEADER_BYTES..]).expect("payload");
        assert_eq!(pdec, proc_req);
        assert_eq!(expected_process_req_fds(&pdec), 2);
    }

    #[test]
    fn roundtrips_register_ring_and_rejects_malformed() {
        let slots = [
            WireDmabufMeta {
                buffer_id: 1,
                width: 1280,
                height: 720,
                stride: 5120,
                offset: 0,
                drm_format: 0x3432_4241,
                pad: 0,
                modifier: 0,
            },
            WireDmabufMeta {
                buffer_id: 2,
                width: 1280,
                height: 720,
                stride: 5120,
                offset: 0,
                drm_format: 0x3432_4241,
                pad: 0,
                modifier: 0,
            },
        ];
        let wire = encode_register_ring(&slots).expect("encode ring");
        let (kind, hdr) = decode_header(&wire[..WIRE_HEADER_BYTES]).expect("hdr");
        assert_eq!(kind, MsgKind::RegisterRing);
        assert_eq!(hdr.fd_count, 2);
        let dec = decode_register_ring(&wire[WIRE_HEADER_BYTES..], 2).expect("decode ring");
        assert_eq!(dec, slots);

        // Wrong fd count rejected.
        assert_eq!(
            decode_register_ring(&wire[WIRE_HEADER_BYTES..], 1),
            Err(IpcWireError::FdCountMismatch {
                got: 1,
                expected: 2
            })
        );
        // Empty ring rejected.
        assert_eq!(
            encode_register_ring(&[]),
            Err(IpcWireError::InvalidSlotCount(0))
        );
        // Bad magic rejected.
        let mut bad = wire;
        bad[0] = b'X';
        assert!(matches!(
            decode_header(&bad),
            Err(IpcWireError::BadMagic(_))
        ));
    }
}
